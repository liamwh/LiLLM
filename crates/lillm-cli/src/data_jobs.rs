//! Data and analytics operations invoked only by the authorised worker child.

mod corpus;
mod prepared;

use std::error::Error;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use lillm_registry::{Db, JobKind};
use lillm_train::worker::{ChildContext, WorkerError};
use uuid::Uuid;

pub(crate) use corpus::{
    download_dataset, load_registered_corpus, load_registered_tokenizer, train_tokenizer,
};
pub(crate) use prepared::{PreparedManifest, prepare_dataset};

pub(crate) const KINDS: &[JobKind] = &[
    JobKind::DownloadDataset,
    JobKind::PrepareDataset,
    JobKind::TrainTokenizer,
];

const MANIFEST: &str = "manifest.json";
type JobResult<T = ()> = Result<T, Box<dyn Error + Send + Sync>>;

// Keep this out of KINDS until the metrics exporter can yield bounded work
// units to the supervisor during source scanning, read-back and hashing.
pub(crate) async fn export_metrics(_context: ChildContext) -> JobResult {
    Err(invalid("metrics export is not wired yet").into())
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

async fn open_registry(context: &ChildContext) -> JobResult<Db> {
    Ok(Db::open(context.home().join("registry.sqlite3")).await?)
}

async fn blocking<T: Send + 'static>(
    mut context: ChildContext,
    work: impl FnOnce(&mut ChildContext) -> JobResult<T> + Send + 'static,
) -> JobResult<(ChildContext, T)> {
    let (context, result) = tokio::task::spawn_blocking(move || {
        let result = work(&mut context);
        (context, result)
    })
    .await?;
    Ok((context, result?))
}

// Check cancellation at every library work boundary but amortise the supervisor
// exchange over small units. In particular a document is not a metering tick.
struct Gate<'a> {
    context: &'a mut ChildContext,
    cancellation: tokio_util::sync::CancellationToken,
    measured_since: Instant,
    units: u16,
    failure: Option<WorkerError>,
}

impl<'a> Gate<'a> {
    fn new(context: &'a mut ChildContext) -> Self {
        Self {
            cancellation: context.cancellation_token(),
            context,
            measured_since: Instant::now(),
            units: 0,
            failure: None,
        }
    }

    fn boundary<E>(&mut self, cancelled: E) -> Result<(), E> {
        if self.failure.is_some() || self.cancellation.is_cancelled() {
            return Err(cancelled);
        }
        self.units += 1;
        if self.units < 4096 && self.measured_since.elapsed() < Duration::from_secs(1) {
            return Ok(());
        }
        if let Err(error) = self.context.authorize_step() {
            self.failure = Some(error);
            return Err(cancelled);
        }
        self.measured_since = Instant::now();
        self.units = 0;
        Ok(())
    }

    fn finish(self) -> JobResult {
        match self.failure {
            Some(error) => Err(error.into()),
            None if self.cancellation.is_cancelled() => Err(WorkerError::Stopped.into()),
            None => Ok(()),
        }
    }
}

fn present(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

fn require_dir(path: &Path) -> io::Result<()> {
    if !fs::symlink_metadata(path)?.is_dir() {
        return Err(invalid(format!(
            "expected a directory at {}",
            path.display()
        )));
    }
    Ok(())
}

fn require_file(path: &Path) -> io::Result<()> {
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(invalid(format!(
            "expected a regular file at {}",
            path.display()
        )));
    }
    Ok(())
}

/// The parent of a managed path. Every path this module builds sits inside
/// the project home, so a missing parent is an invalid-input defect.
fn parent_of(path: &Path) -> io::Result<&Path> {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} has no parent directory", path.display()),
            )
        })
}

// Only called with immediate, typed children of an already checked directory.
fn ensure_dir(path: &Path) -> io::Result<()> {
    match fs::create_dir(path) {
        Ok(()) => sync_dir(parent_of(path)?),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => require_dir(path),
        Err(error) => Err(error),
    }
}

fn sync_dir(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

// Serialised by Registry::publish_for_attempt. Do not overwrite or delete any
// published path: it can be open in a reader, including an mmap of a shard.
fn publish_dir(staged: &Path, target: &Path) -> io::Result<()> {
    if present(target)? {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "artefact already published",
        ));
    }
    fs::rename(staged, target)?;
    let target_parent = parent_of(target)?;
    sync_dir(target_parent)?;
    let staging_parent = parent_of(staged)?;
    if staging_parent != target_parent {
        sync_dir(staging_parent)?;
    }
    Ok(())
}

fn check_running(context: &ChildContext) -> io::Result<()> {
    if context.cancellation_token().is_cancelled() {
        return Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "worker was stopped",
        ));
    }
    Ok(())
}

fn hex_digest(digest: [u8; 32]) -> String {
    hex::encode(digest)
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(parent: &Path, attempt: Uuid) -> io::Result<Self> {
        let path = parent.join(format!(".stage-{attempt}"));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.0)
            && error.kind() != io::ErrorKind::NotFound
        {
            tracing::warn!(path = %self.0.display(), %error, "could not remove attempt staging directory");
        }
    }
}
