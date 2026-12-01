//! Capture, validate and publish a metrics snapshot for an authorised export job.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use jiff::Timestamp;
use lillm_registry::specs::JobSpec;
use lillm_registry::{ExportKind, ExportRecord, ExportStatus};
use lillm_telemetry::events::{EventKind, JobProgressPayload, StreamId, StreamKind};
use lillm_telemetry::jsonl::{EventClock, JsonlLog};
use lillm_telemetry::parquet_export::{
    self, ExportProgress, ExportRequest, ExportSource, MANIFEST_FILE_NAME, PARQUET_FILE_NAME,
};
use lillm_train::worker::ChildContext;
use rustix::fs::{self, Dir, Mode, OFlags, RenameFlags};
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use super::{Gate, JobResult, Scratch, blocking, check_running, invalid, open_registry};

const FORMAT: &str = "parquet";
const MAX_ENTRIES: usize = 4096;
const MAX_STREAMS: usize = 256;

#[tracing::instrument(skip_all, fields(job_id = %context.job_id()), err)]
pub(crate) async fn export_metrics(context: ChildContext) -> JobResult {
    let JobSpec::ExportMetrics { export_id, run_ids } = &context.envelope().spec else {
        return Err(invalid("not a metrics export job").into());
    };
    if run_ids.iter().collect::<BTreeSet<_>>().len() != run_ids.len() {
        return Err(invalid("duplicate source runs").into());
    }
    let id = *export_id;
    let db = open_registry(&context).await?;
    let registry = db.registry();
    let request = serde_json::to_value(&context.envelope().spec)?;
    let record = match registry.get_export(id).await? {
        Some(record) => {
            if record.kind != ExportKind::Metrics
                || record.format != FORMAT
                || record.source_checkpoint_id.is_some()
                || &record.source_run_ids != run_ids
                || record.request_json != request
            {
                return Err(invalid("export ID is bound to another request").into());
            }
            record
        }
        None => {
            for run in run_ids {
                check_running(&context)?;
                if registry.get_run(*run).await?.is_none() {
                    return Err(invalid(format!("source run {run} does not exist")).into());
                }
            }
            let record = ExportRecord {
                id,
                kind: ExportKind::Metrics,
                format: FORMAT.into(),
                source_checkpoint_id: None,
                source_run_ids: run_ids.clone(),
                request_json: request,
                status: ExportStatus::Running,
                validation_json: None,
                file_path_digest: None,
                file_bytes: None,
                runtime_versions_json: json!({}),
                created_at: Timestamp::now(),
                finished_at: None,
                reason: None,
            };
            check_running(&context)?;
            registry
                .for_attempt(context.claim())
                .insert_export(&record)
                .await?;
            record
        }
    };
    let (context, (mut record, prepared)) = blocking(context, move |context| {
        let mut record = record;
        let prepared = prepare(context, &mut record);
        Ok((record, prepared))
    })
    .await?;
    let guarded = registry.for_attempt(context.claim());
    let build = match prepared {
        Ok(Some(build)) => build,
        Ok(None) => return Ok(()),
        Err(error) => {
            // Never discard an exact recovery receipt, and leave cancellation
            // to the job supervisor rather than claiming conversion failed.
            if record.file_path_digest.is_none() && check_running(&context).is_ok() {
                record.status = ExportStatus::Failed;
                record.finished_at = Some(Timestamp::now());
                record.reason = Some(error.to_string());
                if let Err(update_error) = guarded.update_export(&record).await {
                    tracing::warn!(export_id = %id, %update_error, "could not record metrics export failure");
                }
            }
            return Err(error);
        }
    };

    check_running(&context)?;
    record.status = ExportStatus::Running;
    record.finished_at = None;
    record.reason = None;
    if !guarded.update_export(&record).await? {
        return Err(invalid("pending export record disappeared").into());
    }
    record.status = ExportStatus::Validated;
    record.finished_at = Some(Timestamp::now());
    let destination = context.home().join("exports").join(&build.digest);
    // Do not change the stored receipt if this fails after rename. A current
    // claim can verify the exact files and retry the transaction.
    if !guarded
        .publish_export(&record, &destination, || {
            check_running(&context)?;
            build.install(id)
        })
        .await?
    {
        return Err(invalid("pending export or source runs changed before publication").into());
    }
    Ok(())
}

struct Build {
    // Scratch paths use /proc/self/fd for the lifetime of root.
    scratch: Option<Scratch>,
    root: File,
    digest: String,
}

impl Build {
    fn install(&self, id: Uuid) -> io::Result<()> {
        if let Some(scratch) = &self.scratch {
            let staged = open_directory(scratch.path())?;
            fs::renameat_with(
                &staged,
                id.to_string(),
                &self.root,
                &self.digest,
                RenameFlags::NOREPLACE,
            )?;
            staged.sync_all()?;
        }
        self.root.sync_all()
    }
}

#[derive(Serialize, Deserialize)]
struct Member {
    sha256: String,
    bytes: u64,
}

#[derive(Serialize, Deserialize)]
struct Receipt {
    rows: u64,
    files: BTreeMap<String, Member>,
}

impl Receipt {
    fn verify(
        &self,
        dir: &File,
        digest: &str,
        primary_bytes: Option<u64>,
        gate: &mut Gate<'_>,
    ) -> JobResult {
        if self.files.len() != 2 {
            return Err(invalid("invalid metrics export inventory").into());
        }
        for name in [MANIFEST_FILE_NAME, PARQUET_FILE_NAME] {
            let member = self
                .files
                .get(name)
                .ok_or_else(|| invalid("missing metrics export member"))?;
            if (name == MANIFEST_FILE_NAME && member.sha256 != digest)
                || (name == PARQUET_FILE_NAME && Some(member.bytes) != primary_bytes)
            {
                return Err(invalid("metrics export identity disagrees with its receipt").into());
            }
            let file = member_file(dir, name)?;
            if file.metadata()?.len() != member.bytes {
                return Err(invalid(format!("published {name} has a different size")).into());
            }
            let actual =
                parquet_export::hash_opened(file, Path::new(name), &mut || cancelled(gate))?;
            if actual != (member.sha256.clone(), member.bytes) {
                return Err(invalid(format!("published {name} has a different checksum")).into());
            }
        }
        Ok(())
    }
}

fn prepare(context: &mut ChildContext, record: &mut ExportRecord) -> JobResult<Option<Build>> {
    let home = context.home().to_path_buf();
    let attempt = context.attempt_id();
    let job = context.job_id();
    let mut gate = Gate::new(context);
    let result = build(&home, attempt, job, record, &mut gate);
    gate.finish()?;
    result
}

fn build(
    home: &Path,
    attempt: Uuid,
    job: Uuid,
    record: &mut ExportRecord,
    gate: &mut Gate<'_>,
) -> JobResult<Option<Build>> {
    let home_fd = open_directory(home)?;
    let root = ensure_subdir(&home_fd, "exports")?;
    if let Some(digest) = record.file_path_digest.as_deref() {
        if digest.len() != 64
            || !digest
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(invalid("invalid metrics manifest digest").into());
        }
        if let Some(dir) = optional(subdir(&root, digest))? {
            let proof = record
                .validation_json
                .as_ref()
                .ok_or_else(|| invalid("missing metrics export receipt"))?;
            let receipt = Receipt::deserialize(proof)?;
            receipt.verify(&dir, digest, record.file_bytes, gate)?;
            return if record.status == ExportStatus::Validated {
                Ok(None)
            } else {
                Ok(Some(Build {
                    digest: digest.to_owned(),
                    root,
                    scratch: None,
                }))
            };
        }
        if record.status == ExportStatus::Validated {
            return Err(
                invalid("validated metrics export is missing; reconcile before retrying").into(),
            );
        }
    }

    let mut progress = Progress::open(&home_fd, job, attempt)?;
    let sources = discover(&home_fd, &record.source_run_ids, || work_boundary(gate))?;
    let (descriptions, mut files): (Vec<_>, BTreeMap<_, _>) = sources
        .into_iter()
        .map(|(source, file)| {
            let key = (source.run_id, source.attempt_id, source.stream);
            (source, (key, file))
        })
        .unzip();
    let scratch = Scratch::new(&fd_path(&root), attempt)?;
    let mut request = ExportRequest::new(descriptions, scratch.path(), record.id);
    request.max_batch_rows = 1024;
    let outcome = parquet_export::export_opened(
        &request,
        |source| {
            files
                .remove(&(source.run_id, source.attempt_id, source.stream))
                .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))
        },
        &mut |event| progress.record(event),
        &mut || cancelled(gate),
    );
    progress.finish()?;
    let outcome = outcome?;
    let (digest, manifest_bytes) = parquet_export::hash_opened(
        File::open(&outcome.manifest_path)?,
        &outcome.manifest_path,
        &mut || cancelled(gate),
    )?;
    let manifest = outcome.manifest;
    let receipt = Receipt {
        rows: manifest.rows,
        files: BTreeMap::from([
            (
                MANIFEST_FILE_NAME.into(),
                Member {
                    sha256: digest.clone(),
                    bytes: manifest_bytes,
                },
            ),
            (
                PARQUET_FILE_NAME.into(),
                Member {
                    sha256: manifest.file_sha256,
                    bytes: manifest.file_bytes,
                },
            ),
        ]),
    };
    let scratch = match optional(subdir(&root, digest.as_str()))? {
        Some(dir) => {
            receipt.verify(&dir, &digest, Some(manifest.file_bytes), gate)?;
            None
        }
        None => Some(scratch),
    };
    record.file_bytes = Some(manifest.file_bytes);
    record.file_path_digest = Some(digest.clone());
    record.validation_json = Some(serde_json::to_value(receipt)?);
    record.runtime_versions_json = json!({"exporter_revision": manifest.exporter_revision, "schema_version": manifest.schema_version});
    Ok(Some(Build {
        scratch,
        root,
        digest,
    }))
}

fn discover(
    home: &File,
    runs: &[Uuid],
    mut boundary: impl FnMut() -> io::Result<()>,
) -> io::Result<Vec<(ExportSource, File)>> {
    let mut sources = Vec::new();
    let Some(root) = optional(subdir(home, "runs"))? else {
        return Ok(sources);
    };
    let mut inspected = 0;
    for &run in runs {
        boundary()?;
        let Some(run_dir) = optional(subdir(&root, run.to_string().as_str()))? else {
            continue;
        };
        let Some(attempts) = optional(subdir(&run_dir, "attempts"))? else {
            continue;
        };
        for entry in Dir::read_from(&attempts)? {
            boundary()?;
            inspected += 1;
            if inspected > MAX_ENTRIES {
                return Err(invalid(
                    "metrics export exceeds 4096 attempt directory entries",
                ));
            }
            let entry = entry?;
            let Ok(name) = entry.file_name().to_str() else {
                continue;
            };
            let Ok(attempt) = Uuid::parse_str(name) else {
                continue;
            };
            if attempt.to_string() != name {
                continue;
            }
            let directory = subdir(&attempts, name)?;
            for stream in StreamKind::ALL {
                let filename = stream.file_name();
                let Some(file) = optional(member_file(&directory, filename))? else {
                    continue;
                };
                if sources.len() == MAX_STREAMS {
                    return Err(invalid("metrics export exceeds 256 source streams"));
                }
                let label = format!("runs/{run}/attempts/{attempt}/{filename}");
                sources.push((
                    ExportSource::new(&label, run, attempt, stream, &label),
                    file,
                ));
            }
        }
    }
    Ok(sources)
}

fn optional<T>(result: io::Result<T>) -> io::Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

const OPEN: OFlags = OFlags::RDONLY
    .union(OFlags::CLOEXEC)
    .union(OFlags::NOFOLLOW);

fn subdir(parent: &File, name: impl AsRef<OsStr>) -> io::Result<File> {
    Ok(File::from(fs::openat(
        parent,
        name.as_ref(),
        OPEN | OFlags::DIRECTORY,
        Mode::empty(),
    )?))
}

fn ensure_subdir(parent: &File, name: &str) -> io::Result<File> {
    match fs::mkdirat(parent, name, Mode::from_bits_truncate(0o700)) {
        Ok(()) => parent.sync_all()?,
        Err(rustix::io::Errno::EXIST) => {}
        Err(error) => return Err(error.into()),
    }
    subdir(parent, name)
}

fn open_directory(path: &Path) -> io::Result<File> {
    Ok(File::from(fs::open(
        path,
        OPEN | OFlags::DIRECTORY,
        Mode::empty(),
    )?))
}

fn member_file(parent: &File, name: &str) -> io::Result<File> {
    let file = File::from(fs::openat(
        parent,
        name,
        OPEN | OFlags::NONBLOCK,
        Mode::empty(),
    )?);
    if !file.metadata()?.is_file() {
        return Err(invalid(format!("expected a regular file for {name}")));
    }
    Ok(file)
}

fn fd_path(file: &File) -> PathBuf {
    Path::new("/proc/self/fd").join(file.as_raw_fd().to_string())
}

fn work_boundary(gate: &mut Gate<'_>) -> io::Result<()> {
    gate.boundary(io::Error::from(io::ErrorKind::Interrupted))
}

fn cancelled(gate: &mut Gate<'_>) -> bool {
    work_boundary(gate).is_err()
}

struct Progress {
    log: JsonlLog,
    clock: EventClock,
    job: Uuid,
    phase: &'static str,
    last: Instant,
    streams: u64,
    error: Option<lillm_telemetry::jsonl::JsonlError>,
}

impl Progress {
    fn open(home: &File, job: Uuid, attempt: Uuid) -> JobResult<Self> {
        let jobs = ensure_subdir(home, "jobs")?;
        let job_dir = ensure_subdir(&jobs, &job.to_string())?;
        let attempts = ensure_subdir(&job_dir, "attempts")?;
        let name = attempt.to_string();
        fs::mkdirat(&attempts, name.as_str(), Mode::from_bits_truncate(0o700))
            .map_err(io::Error::from)?;
        attempts.sync_all()?;
        let dir = subdir(&attempts, name.as_str())?;
        let (log, _) = JsonlLog::open(
            &fd_path(&dir),
            &StreamId::new(job, attempt, StreamKind::Metrics),
        )?;
        dir.sync_all()?;
        let mut progress = Self {
            log,
            clock: EventClock::new(Timestamp::now()),
            job,
            phase: "",
            last: Instant::now(),
            streams: 0,
            error: None,
        };
        progress.write("scanning", Some(0));
        if let Some(error) = progress.error.take() {
            return Err(error.into());
        }
        Ok(progress)
    }

    fn record(&mut self, event: ExportProgress) {
        let (phase, units) = match event {
            ExportProgress::SourceScanned { .. } => {
                self.streams += 1;
                ("scanning", Some(self.streams))
            }
            ExportProgress::BatchWritten { total_rows, .. } => ("writing", Some(total_rows)),
            ExportProgress::Validating { rows, .. } => ("validating", Some(rows)),
            ExportProgress::Published { .. } => return, // Still private staging.
        };
        self.write(phase, units);
    }

    fn write(&mut self, phase: &'static str, units: Option<u64>) {
        if self.error.is_some()
            || (phase == self.phase && self.last.elapsed() < Duration::from_secs(1))
        {
            return;
        }
        self.phase = phase;
        self.last = Instant::now();
        self.error = self
            .log
            .append(
                EventKind::JobProgress,
                &JobProgressPayload {
                    job_id: self.job,
                    phase: phase.into(),
                    completed_units: units,
                    total_units: None,
                    message: None,
                },
                &self.clock,
            )
            .err();
    }

    fn finish(self) -> JobResult {
        if let Some(error) = self.error {
            return Err(error.into());
        }
        Ok(self.log.close()?)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn metrics_discovery_rejects_symlinked_streams_and_attempts() {
        let home = tempfile::tempdir().unwrap();
        let run = Uuid::from_u128(1);
        let attempt = Uuid::from_u128(2);
        let root = home
            .path()
            .join("runs")
            .join(run.to_string())
            .join("attempts");
        let path = root.join(attempt.to_string());
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("metrics.jsonl"), b"").unwrap();
        std::fs::write(path.join("private.jsonl"), b"").unwrap();
        let home_fd = open_directory(home.path()).unwrap();
        assert_eq!(discover(&home_fd, &[run], || Ok(())).unwrap().len(), 1);
        std::os::unix::fs::symlink("private.jsonl", path.join("hardware.jsonl")).unwrap();
        assert!(discover(&home_fd, &[run], || Ok(())).is_err());
        std::fs::rename(&path, root.join("hidden")).unwrap();
        std::os::unix::fs::symlink("hidden", &path).unwrap();
        assert!(discover(&home_fd, &[run], || Ok(())).is_err());
    }
}
