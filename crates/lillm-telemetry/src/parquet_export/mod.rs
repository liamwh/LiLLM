//! Derived Parquet analytics export (spec §2.3.1, ADR-006 rev 2, acceptance
//! row A22).
//!
//! JSONL is canonical; the Parquet file is a regenerable derived artefact
//! with the current typed schema `lillm.events.v4` ([`arrow_schema`]).
//! Nothing here writes to the source logs.
//!
//! # Behaviour
//!
//! 1. Capture the length of each open stream and scan just that prefix.
//!    Record its committed watermark, committed digest and excluded tail.
//! 2. Stream the same committed bytes into bounded batches, in
//!    `(run_id, attempt_id, stream, sequence)` order. Check that the digest
//!    still matches before trusting the output.
//! 3. Independently decode and validate the temporary Parquet file before
//!    renaming it and writing its companion manifest.
//! 4. `is_active_snapshot` is `true` when a source grew while the export ran
//!    (a writer is still appending): its manifest entry then carries only the
//!    prefix digest, which stays verifiable; an inactive source also records
//!    the full digest.
//!
//! Reproducible means identical logical rows and schema from identical
//! watermarks; byte identity of the Parquet file is not promised if the
//! writer's metadata changes.
//!
//! # Querying
//!
//! The file is a plain Arrow/Parquet table. Example with DuckDB (optional
//! for users, not needed at runtime):
//!
//! ```sql
//! SELECT optimizer_step, ce_nats
//! FROM read_parquet('metrics.parquet')
//! WHERE kind = 'train_step'
//! ORDER BY sequence;
//!
//! -- per-run energy and cost (exact integers, NULL = unavailable)
//! SELECT run_id, sum(energy_delta_j) AS joules, max(cost_micro_eur) AS cost_micro_eur
//! FROM read_parquet('metrics.parquet')
//! WHERE kind IN ('hardware', 'energy_reference')
//! GROUP BY run_id;
//!
//! -- fields that are not typed columns stay in the lossless payload
//! SELECT sequence, payload->'payload'->>'n_valid_tokens' AS n_valid_tokens
//! FROM read_parquet('metrics.parquet')
//! WHERE kind = 'validation';
//! ```

mod schema;

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use arrow::array::RecordBatch;
use arrow::datatypes::{Schema, SchemaRef};
use jiff::Timestamp;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::Compression;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::events::{EventKind, StreamId, StreamKind, row_count};
use crate::jsonl::{ExportSnapshot, JsonlError};

pub use schema::{Row, arrow_schema, arrow_schema_json, row_at};

/// Schema version of the export (manifest layout and Arrow schema).
pub const SCHEMA_VERSION: u32 = 4;

/// Revision of the exporter logic, recorded in the manifest and footer.
pub const EXPORTER_REVISION: &str = "5";

/// Batch/row-group bound used when a request leaves `max_batch_rows` at `0`.
pub const DEFAULT_MAX_BATCH_ROWS: usize = 8192;
const MAX_SOURCES: usize = 256;
const MAX_ROW_GROUPS: usize = 16_384;
const MAX_BATCH_PAYLOAD_BYTES: usize = 8 << 20;

/// Name of the published Parquet file inside the export directory.
pub const PARQUET_FILE_NAME: &str = "metrics.parquet";

/// Name of the published manifest inside the export directory.
pub const MANIFEST_FILE_NAME: &str = "manifest.json";

/// Errors raised by the export.
#[derive(Debug, thiserror::Error)]
pub enum ParquetError {
    /// A source log could not be scanned or read.
    #[error("source {label}: {source}")]
    Source {
        /// Label of the source from the request.
        label: String,
        /// Underlying log error (carries the sequence for corrupt records).
        #[source]
        source: JsonlError,
    },
    /// A source log does not exist.
    #[error("source {label}: {path} does not exist")]
    SourceMissing {
        /// Label of the source from the request.
        label: String,
        /// Path from the request.
        path: PathBuf,
    },
    /// The same stream is listed twice.
    #[error("source {label}: stream {run_id}/{attempt_id}/{stream} is listed more than once")]
    DuplicateSource {
        /// Label of the duplicated source.
        label: String,
        /// Run identifier.
        run_id: Uuid,
        /// Attempt identifier.
        attempt_id: Uuid,
        /// Stream kind.
        stream: StreamKind,
    },
    /// A payload field cannot be stored in its typed column.
    #[error("record {sequence} ({kind}): {source}")]
    Metric {
        /// Sequence of the offending record.
        sequence: u64,
        /// Kind of the record.
        kind: EventKind,
        /// Extraction error.
        #[source]
        source: crate::events::EventError,
    },
    /// The written file did not read back as expected.
    #[error("read-back validation failed for {path}: {reason}")]
    ReadBack {
        /// File concerned.
        path: PathBuf,
        /// What differed.
        reason: String,
    },
    /// A decoded batch does not have the expected layout.
    #[error("cannot decode row: {reason}")]
    Decode {
        /// What differed.
        reason: String,
    },
    /// The manifest could not be serialised.
    #[error("cannot serialise the manifest: {source}")]
    Manifest {
        /// Serde error.
        #[source]
        source: serde_json::Error,
    },
    /// Arrow failed to build or write a batch.
    #[error("arrow: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
    /// Parquet writer/reader failure.
    #[error("parquet: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    /// Filesystem error.
    #[error("i/o error on {path}: {source}")]
    Io {
        /// File concerned.
        path: PathBuf,
        /// I/O error.
        #[source]
        source: std::io::Error,
    },
    /// The export was cancelled through [`export_cancellable`].
    #[error("export cancelled")]
    Cancelled,
    /// An export exceeded a bounded work or memory limit.
    #[error("export limit exceeded: {0}")]
    Limit(&'static str),
}

impl ParquetError {
    /// Sequence of the record that caused the error, if any.
    pub fn sequence(&self) -> Option<u64> {
        match self {
            ParquetError::Source { source, .. } => source.sequence(),
            ParquetError::Metric { sequence, .. } => Some(*sequence),
            _ => None,
        }
    }
}

/// One source log of an export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportSource {
    /// Display label recorded in the manifest.
    pub label: String,
    /// Run the log must belong to.
    pub run_id: Uuid,
    /// Attempt the log must belong to.
    pub attempt_id: Uuid,
    /// Stream kind (also selects the record kind set).
    pub stream: StreamKind,
    /// Path of the JSONL file.
    pub path: PathBuf,
}

impl ExportSource {
    /// Builds a source entry.
    pub fn new(
        label: impl Into<String>,
        run_id: Uuid,
        attempt_id: Uuid,
        stream: StreamKind,
        path: impl Into<PathBuf>,
    ) -> Self {
        Self {
            label: label.into(),
            run_id,
            attempt_id,
            stream,
            path: path.into(),
        }
    }

    fn stream_id(&self) -> StreamId {
        StreamId::new(self.run_id, self.attempt_id, self.stream)
    }
}

/// What to export and where to publish it.
#[derive(Debug, Clone)]
pub struct ExportRequest {
    /// Source logs; at most one per `(run_id, attempt_id, stream)`.
    pub sources: Vec<ExportSource>,
    /// Directory under which `<export_id>/` is created.
    pub out_dir: PathBuf,
    /// Identifier of this export (directory name, recorded in the manifest).
    pub export_id: Uuid,
    /// Upper bound on records per record batch and row group; `0` selects
    /// [`DEFAULT_MAX_BATCH_ROWS`].
    pub max_batch_rows: usize,
}

impl ExportRequest {
    /// Request with the default batch bound.
    pub fn new(sources: Vec<ExportSource>, out_dir: impl Into<PathBuf>, export_id: Uuid) -> Self {
        Self {
            sources,
            out_dir: out_dir.into(),
            export_id,
            max_batch_rows: DEFAULT_MAX_BATCH_ROWS,
        }
    }

    /// Effective batch bound (never `0`).
    pub fn batch_rows(&self) -> usize {
        if self.max_batch_rows == 0 {
            DEFAULT_MAX_BATCH_ROWS
        } else {
            self.max_batch_rows
        }
    }
}

/// Bytes after the committed region of a source that were not exported.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExcludedRecord {
    /// Sequence of the excluded record (`None` for a torn line).
    pub sequence: Option<u64>,
    /// `incomplete_tail` or `duplicate_sequence`.
    pub reason: String,
    /// Length of the excluded bytes.
    pub bytes: u64,
}

/// Per-source entry of the manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceManifest {
    /// Run identifier.
    pub run_id: Uuid,
    /// Attempt identifier.
    pub attempt_id: Uuid,
    /// Stream kind.
    pub stream: StreamKind,
    /// Label from the request.
    pub path_label: String,
    /// Last exported sequence (inclusive).
    pub inclusive_watermark: u64,
    /// SHA-256 of the committed lines up to the watermark.
    pub source_prefix_digest: Option<String>,
    /// SHA-256 of every committed line, for sources that did not grow during
    /// the export.
    pub source_full_digest: Option<String>,
    /// Whether the source grew while the export ran.
    pub is_active_snapshot: bool,
    /// Number of records exported from this source.
    pub records: u64,
    /// Excluded tail bytes.
    pub excluded: Vec<ExcludedRecord>,
}

/// `manifest.json` published next to the Parquet file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportManifest {
    /// Manifest schema version.
    pub schema_version: u32,
    /// Exporter revision that wrote the file.
    pub exporter_revision: String,
    /// Export identifier.
    pub export_id: Uuid,
    /// When the export finished.
    pub generated_at: Timestamp,
    /// Sources in row order.
    pub sources: Vec<SourceManifest>,
    /// Total rows of the Parquet file.
    pub rows: u64,
    /// File name inside the export directory.
    pub file: String,
    /// SHA-256 of the Parquet file bytes.
    pub file_sha256: String,
    /// Size of the Parquet file in bytes.
    pub file_bytes: u64,
    /// Description of the Arrow schema ([`arrow_schema_json`]).
    pub arrow_schema_json: serde_json::Value,
}

/// Result of a successful export.
#[derive(Debug, Clone)]
pub struct ExportOutcome {
    /// The published manifest.
    pub manifest: ExportManifest,
    /// Path of the Parquet file.
    pub parquet_path: PathBuf,
    /// Path of the manifest.
    pub manifest_path: PathBuf,
}

/// Progress notifications passed to the callback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportProgress {
    /// A source was scanned; `excluded` counts its excluded tail records.
    SourceScanned {
        /// Source label.
        label: String,
        /// Inclusive watermark captured for the source.
        watermark: u64,
        /// Excluded tail records.
        excluded: u64,
    },
    /// A record batch was written.
    BatchWritten {
        /// Rows in the batch.
        rows: u64,
        /// Rows written so far.
        total_rows: u64,
    },
    /// All rows are written; the temporary file is being validated.
    Validating {
        /// Total rows written.
        rows: u64,
        /// Temporary file being validated.
        path: PathBuf,
    },
    /// The Parquet file and manifest are published.
    Published {
        /// Total rows.
        rows: u64,
        /// Published Parquet file.
        path: PathBuf,
        /// Published manifest.
        manifest_path: PathBuf,
    },
}

/// Result of [`read_back`].
#[derive(Debug, Clone)]
pub struct ReadBack {
    /// Rows in the file.
    pub rows: usize,
    /// Schema read from the file.
    pub schema: Schema,
    /// Whether the first and last decoded rows passed the spot check.
    pub first_rows_check: bool,
}

struct SourceSnapshot {
    source: ExportSource,
    snapshot: ExportSnapshot,
}

/// Exports the requested sources (see module docs).
pub fn export(
    req: &ExportRequest,
    progress: &mut dyn FnMut(ExportProgress),
) -> Result<ExportOutcome, ParquetError> {
    export_cancellable(req, progress, &|| false)
}

/// [`export`] with cancellation checked during scanning, writing, validation
/// and hashing. On cancellation no output files are published.
pub fn export_cancellable(
    req: &ExportRequest,
    progress: &mut dyn FnMut(ExportProgress),
    cancelled: &dyn Fn() -> bool,
) -> Result<ExportOutcome, ParquetError> {
    export_opened(
        req,
        |source| File::open(&source.path),
        progress,
        &mut || cancelled(),
    )
}

/// Exports from descriptors opened by the caller's managed-path policy. The
/// exporter never follows or reopens a source pathname after receiving its file.
pub fn export_opened(
    req: &ExportRequest,
    mut open: impl FnMut(&ExportSource) -> std::io::Result<File>,
    progress: &mut dyn FnMut(ExportProgress),
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<ExportOutcome, ParquetError> {
    if req.sources.len() > MAX_SOURCES {
        return Err(ParquetError::Limit("at most 256 source streams"));
    }
    let batch_rows = req.batch_rows().min(DEFAULT_MAX_BATCH_ROWS);
    let mut snapshots = scan_sources(req, &mut open, progress, cancelled)?;
    let dir = req.out_dir.join(req.export_id.to_string());
    std::fs::create_dir_all(&dir).map_err(|source| io(&dir, source))?;
    let parquet_path = dir.join(PARQUET_FILE_NAME);
    let manifest_path = dir.join(MANIFEST_FILE_NAME);
    let tmp_parquet = dir.join(format!("{PARQUET_FILE_NAME}.tmp"));
    let tmp_manifest = dir.join(format!("{MANIFEST_FILE_NAME}.tmp"));
    let outcome = write_and_publish(
        &mut snapshots,
        &dir,
        &parquet_path,
        &manifest_path,
        &tmp_parquet,
        &tmp_manifest,
        req.export_id,
        batch_rows,
        progress,
        cancelled,
    );
    if outcome.is_err() {
        let _ = std::fs::remove_file(&tmp_parquet);
        let _ = std::fs::remove_file(&tmp_manifest);
    }
    outcome
}

fn boundary(cancelled: &mut dyn FnMut() -> bool) -> Result<(), ParquetError> {
    if cancelled() {
        Err(ParquetError::Cancelled)
    } else {
        Ok(())
    }
}

fn scan_sources(
    req: &ExportRequest,
    open: &mut dyn FnMut(&ExportSource) -> std::io::Result<File>,
    progress: &mut dyn FnMut(ExportProgress),
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<Vec<SourceSnapshot>, ParquetError> {
    let key = |s: &ExportSource| (s.run_id, s.attempt_id, s.stream);
    let mut sources: Vec<_> = req.sources.iter().collect();
    sources.sort_unstable_by_key(|s| key(s));
    if let Some(pair) = sources.windows(2).find(|pair| key(pair[0]) == key(pair[1])) {
        let source = pair[1];
        return Err(ParquetError::DuplicateSource {
            label: source.label.clone(),
            run_id: source.run_id,
            attempt_id: source.attempt_id,
            stream: source.stream,
        });
    }
    let mut captured = Vec::with_capacity(sources.len());
    for source in sources {
        boundary(cancelled)?;
        let file = open(source).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                ParquetError::SourceMissing {
                    label: source.label.clone(),
                    path: source.path.clone(),
                }
            } else {
                io(&source.path, error)
            }
        })?;
        let meta = file.metadata().map_err(|error| io(&source.path, error))?;
        if !meta.is_file() {
            return Err(io(
                &source.path,
                std::io::Error::new(std::io::ErrorKind::InvalidData, "expected a regular file"),
            ));
        }
        captured.push((source, file, meta.len()));
    }
    let mut snapshots = Vec::with_capacity(captured.len());
    let mut total_exclusions = 0;
    for (source, file, len) in captured {
        boundary(cancelled)?;
        let snapshot =
            ExportSnapshot::capture(file, &source.path, source.stream_id(), len, cancelled)
                .map_err(|e| source_error(&source.label, e))?;
        total_exclusions += snapshot.scan.exclusions.len();
        if total_exclusions > 4096 {
            return Err(ParquetError::Limit("at most 4096 excluded tail records"));
        }
        progress(ExportProgress::SourceScanned {
            label: source.label.clone(),
            watermark: snapshot.scan.last_sequence,
            excluded: snapshot.scan.exclusions.len() as u64,
        });
        snapshots.push(SourceSnapshot {
            source: source.clone(),
            snapshot,
        });
    }
    Ok(snapshots)
}

struct WriteStats {
    total_rows: u64,
    first_row: Option<Row>,
    last_row: Option<Row>,
}

#[allow(clippy::too_many_arguments)]
fn write_and_publish(
    snapshots: &mut [SourceSnapshot],
    dir: &Path,
    parquet_path: &Path,
    manifest_path: &Path,
    tmp_parquet: &Path,
    tmp_manifest: &Path,
    export_id: Uuid,
    batch_rows: usize,
    progress: &mut dyn FnMut(ExportProgress),
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<ExportOutcome, ParquetError> {
    let stats = write_parquet(snapshots, tmp_parquet, batch_rows, progress, cancelled)?;
    let expected = stats.first_row.as_ref().zip(stats.last_row.as_ref());
    let check = read_back_with(
        tmp_parquet,
        expected,
        Some(stats.total_rows),
        batch_rows,
        cancelled,
    )?;
    if !check.first_rows_check {
        return Err(ParquetError::ReadBack {
            path: tmp_parquet.to_path_buf(),
            reason: "first/last rows differ from the rows that were written".to_owned(),
        });
    }
    let (file_sha256, file_bytes) = hash_opened(
        File::open(tmp_parquet).map_err(|e| io(tmp_parquet, e))?,
        tmp_parquet,
        cancelled,
    )?;

    let sources = snapshots
        .iter()
        .map(|s| {
            boundary(cancelled)?;
            let is_active_snapshot = s
                .snapshot
                .changed_length()
                .map_err(|e| source_error(&s.source.label, e))?;
            let prefix = s.snapshot.scan.prefix_digest.map(hex::encode);
            Ok(SourceManifest {
                run_id: s.source.run_id,
                attempt_id: s.source.attempt_id,
                stream: s.source.stream,
                path_label: s.source.label.clone(),
                inclusive_watermark: s.snapshot.scan.last_sequence,
                source_full_digest: if is_active_snapshot {
                    None
                } else {
                    prefix.clone()
                },
                source_prefix_digest: prefix,
                is_active_snapshot,
                records: s.snapshot.scan.records,
                excluded: s
                    .snapshot
                    .scan
                    .exclusions
                    .iter()
                    .map(|e| ExcludedRecord {
                        sequence: e.sequence,
                        reason: e.reason.as_str().to_owned(),
                        bytes: e.bytes,
                    })
                    .collect(),
            })
        })
        .collect::<Result<Vec<_>, ParquetError>>()?;
    let manifest = ExportManifest {
        schema_version: SCHEMA_VERSION,
        exporter_revision: EXPORTER_REVISION.to_owned(),
        export_id,
        generated_at: Timestamp::now(),
        sources,
        rows: stats.total_rows,
        file: PARQUET_FILE_NAME.to_owned(),
        file_sha256,
        file_bytes,
        arrow_schema_json: arrow_schema_json(),
    };
    write_manifest(&manifest, tmp_manifest)?;
    boundary(cancelled)?;
    std::fs::rename(tmp_parquet, parquet_path).map_err(|source| io(parquet_path, source))?;
    std::fs::rename(tmp_manifest, manifest_path).map_err(|source| io(manifest_path, source))?;
    sync_dir(dir)?;
    progress(ExportProgress::Published {
        rows: stats.total_rows,
        path: parquet_path.to_path_buf(),
        manifest_path: manifest_path.to_path_buf(),
    });
    Ok(ExportOutcome {
        manifest,
        parquet_path: parquet_path.to_path_buf(),
        manifest_path: manifest_path.to_path_buf(),
    })
}

/// Streams every committed record up to its watermark into `tmp_parquet`.
fn write_parquet(
    snapshots: &mut [SourceSnapshot],
    tmp_parquet: &Path,
    batch_rows: usize,
    progress: &mut dyn FnMut(ExportProgress),
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<WriteStats, ParquetError> {
    let schema: SchemaRef = arrow_schema();
    let file = File::create_new(tmp_parquet).map_err(|source| io(tmp_parquet, source))?;
    let mut writer = ArrowWriter::try_new(
        file,
        schema.clone(),
        Some(schema::writer_properties(batch_rows)?),
    )?;
    let mut buffer = schema::RowBuffer::default();
    let mut stats = WriteStats {
        total_rows: 0,
        first_row: None,
        last_row: None,
    };
    let mut groups = 0;
    let mut payload_bytes = 0;
    for SourceSnapshot { source, snapshot } in snapshots {
        let watermark = snapshot.scan.last_sequence;
        let mut records = snapshot.read();
        let mut last = None;
        loop {
            boundary(cancelled)?;
            let Some(event) = records.next().map_err(|e| source_error(&source.label, e))? else {
                break;
            };
            let rows = row_count(event.kind, &event.payload);
            let sequence = event.sequence;
            for index in 0..rows {
                boundary(cancelled)?;
                let row = Row::from_event(source.stream, &event, index)?;
                if stats.first_row.is_none() {
                    stats.first_row = Some(row.clone());
                }
                // Only retain the last row of the event that ends the snapshot.
                if index + 1 == rows && sequence == watermark {
                    last = Some(row.clone());
                }
                payload_bytes += row.payload_json.len();
                buffer.push(row);
                stats.total_rows += 1;
                if buffer.len() >= batch_rows || payload_bytes >= MAX_BATCH_PAYLOAD_BYTES {
                    write_batch(
                        &mut writer,
                        &mut buffer,
                        &schema,
                        stats.total_rows,
                        &mut groups,
                        progress,
                    )?;
                    payload_bytes = 0;
                }
            }
        }
        if last.is_some() {
            stats.last_row = last;
        }
    }
    boundary(cancelled)?;
    if !buffer.is_empty() {
        write_batch(
            &mut writer,
            &mut buffer,
            &schema,
            stats.total_rows,
            &mut groups,
            progress,
        )?;
    }
    boundary(cancelled)?;
    drop(writer.close()?);
    // Make the bytes durable before the rename publishes them.
    File::open(tmp_parquet)
        .and_then(|f| f.sync_all())
        .map_err(|source| io(tmp_parquet, source))?;
    progress(ExportProgress::Validating {
        rows: stats.total_rows,
        path: tmp_parquet.to_path_buf(),
    });
    Ok(stats)
}

fn write_batch(
    writer: &mut ArrowWriter<File>,
    buffer: &mut schema::RowBuffer,
    schema: &SchemaRef,
    total_rows: u64,
    groups: &mut usize,
    progress: &mut dyn FnMut(ExportProgress),
) -> Result<(), ParquetError> {
    if *groups == MAX_ROW_GROUPS {
        return Err(ParquetError::Limit("too many Parquet row groups"));
    }
    let batch = buffer.take_batch(schema.clone())?;
    let rows = batch.num_rows() as u64;
    writer.write(&batch)?;
    writer.flush()?;
    *groups += 1;
    progress(ExportProgress::BatchWritten { rows, total_rows });
    Ok(())
}

fn write_manifest(manifest: &ExportManifest, tmp: &Path) -> Result<(), ParquetError> {
    let file = File::create_new(tmp).map_err(|source| io(tmp, source))?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, manifest)
        .map_err(|source| ParquetError::Manifest { source })?;
    writer
        .write_all(b"\n")
        .and_then(|()| writer.flush())
        .and_then(|()| writer.get_ref().sync_all())
        .map_err(|source| io(tmp, source))?;
    Ok(())
}

fn sync_dir(dir: &Path) -> Result<(), ParquetError> {
    File::open(dir)
        .and_then(|d| d.sync_all())
        .map_err(|source| io(dir, source))
}

/// Lowercase hex SHA-256 and length of a file, streamed.
pub fn hash_file(path: &Path) -> Result<(String, u64), ParquetError> {
    hash_opened(
        File::open(path).map_err(|source| io(path, source))?,
        path,
        &mut || false,
    )
}

/// Lowercase hex SHA-256 and length of an already checked file. The descriptor
/// is consumed from its current position; cancellation is checked every 64 KiB.
pub fn hash_opened(
    mut file: File,
    path: &Path,
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<(String, u64), ParquetError> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    let mut bytes = 0u64;
    loop {
        boundary(cancelled)?;
        let n = file.read(&mut buf).map_err(|source| io(path, source))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        bytes += n as u64;
    }
    Ok((hex::encode(hasher.finalize()), bytes))
}

/// Reads a Parquet file back with the independent `parquet::arrow` reader
/// and validates it: a supported LiLLM event schema, every column chunk
/// Zstandard, decoded row count equal to the footer count, and the first and
/// last rows internally consistent ([`Row::is_consistent`]).
pub fn read_back(path: &Path) -> Result<ReadBack, ParquetError> {
    read_back_with(path, None, None, DEFAULT_MAX_BATCH_ROWS, &mut || false)
}

fn read_back_with(
    path: &Path,
    expected: Option<(&Row, &Row)>,
    expected_rows: Option<u64>,
    batch_size: usize,
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<ReadBack, ParquetError> {
    let fail = |reason: String| ParquetError::ReadBack {
        path: path.to_path_buf(),
        reason,
    };
    boundary(cancelled)?;
    let file = File::open(path).map_err(|source| io(path, source))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    // Arrow merges the Parquet footer key/value metadata into the Arrow
    // schema metadata, so whole-schema equality would reject our own files
    // (the footer also carries the exporter revision). Compare the fields
    // exactly and require the declared schema marker in both places.
    let schema: Schema = builder.schema().as_ref().clone();
    let marker = schema
        .metadata()
        .get("lillm.schema")
        .map(String::as_str)
        .ok_or_else(|| fail("Arrow schema does not declare a LiLLM event version".to_owned()))?;
    let declared = schema::schema_by_name(marker)
        .ok_or_else(|| fail(format!("unsupported LiLLM event schema {marker}")))?;
    if schema.fields() != declared.fields() || (expected.is_some() && marker != schema::SCHEMA_NAME)
    {
        return Err(fail(format!(
            "schema differs from declared LiLLM event schema {marker}"
        )));
    }
    let metadata = builder.metadata().clone();
    let footer_schema = builder
        .metadata()
        .file_metadata()
        .key_value_metadata()
        .and_then(|pairs| pairs.iter().find(|pair| pair.key == "lillm.schema"))
        .map(|pair| pair.value.as_deref());
    if footer_schema != Some(Some(marker)) {
        return Err(fail(
            "footer does not declare the LiLLM event schema".to_owned(),
        ));
    }
    for group in metadata.row_groups() {
        boundary(cancelled)?;
        for column in group.columns() {
            if !matches!(column.compression(), Compression::ZSTD(_)) {
                return Err(fail(format!(
                    "column {} is not Zstandard-compressed",
                    column.column_path().string()
                )));
            }
        }
    }
    let footer_rows = metadata.file_metadata().num_rows();
    let mut reader = builder.with_batch_size(batch_size.min(32)).build()?;
    let mut rows: u64 = 0;
    let mut first_batch: Option<RecordBatch> = None;
    let mut last_batch: Option<RecordBatch> = None;
    loop {
        boundary(cancelled)?;
        let Some(batch) = reader.next() else {
            break;
        };
        let batch = batch?;
        if batch.num_rows() == 0 {
            continue;
        }
        rows += batch.num_rows() as u64;
        if first_batch.is_none() {
            first_batch = Some(batch.clone());
        }
        last_batch = Some(batch);
    }
    if i64::try_from(rows).ok() != Some(footer_rows) {
        return Err(fail(format!(
            "decoded {rows} rows but the footer declares {footer_rows}"
        )));
    }
    if let Some(expected) = expected_rows
        && expected != rows
    {
        return Err(fail(format!("expected {expected} rows, decoded {rows}")));
    }
    let first_rows_check = match (&first_batch, &last_batch) {
        (None, _) => rows == 0,
        (Some(first), Some(last)) => {
            let first_row = row_at(first, 0)?;
            let last_row = row_at(last, last.num_rows() - 1)?;
            match expected {
                Some((expected_first, expected_last)) => {
                    &first_row == expected_first && &last_row == expected_last
                }
                None => first_row.is_consistent() && last_row.is_consistent(),
            }
        }
        _ => false,
    };
    Ok(ReadBack {
        rows: rows as usize,
        schema,
        first_rows_check,
    })
}

fn source_error(label: &str, source: JsonlError) -> ParquetError {
    if matches!(source, JsonlError::Cancelled { .. }) {
        return ParquetError::Cancelled;
    }
    ParquetError::Source {
        label: label.to_owned(),
        source,
    }
}

fn io(path: &Path, source: std::io::Error) -> ParquetError {
    ParquetError::Io {
        path: path.to_owned(),
        source,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use std::fs::OpenOptions;
    use std::thread;
    use std::time::Duration;

    use approx::{assert_relative_eq, relative_eq};
    use proptest::prelude::*;
    use serde_json::json;

    use super::*;
    use crate::events::{
        GroupValue, IterationDelta, LifecyclePayload, MetricValue, RawEvent,
        RecurrenceDiagnosticsPayload, TrainStepPayload, ValidationPayload, train_step_fixture,
    };
    use crate::jsonl::{EventReader, JsonlLog, ManualClock, test_support::*};

    fn train_step_strategy() -> impl Strategy<Value = TrainStepPayload> {
        (
            1_u64..100_000,
            0.0001_f64..20.0,
            proptest::option::of(0.0_f64..10.0),
            proptest::option::of(0_u64..1_000_000),
            proptest::option::of(0_u64..100_000_000),
        )
            .prop_map(|(step, ce, norm, cost, vram)| {
                let mut payload = train_step_fixture(step);
                payload.train_ce_nats = ce;
                payload.grad_norm_before_clip = norm;
                payload.micro_step = cost.map(|n| n % 32);
                payload.cost_micro_eur = cost;
                payload.peak_vram_bytes = vram;
                payload
            })
    }

    fn sha256_file(path: &Path) -> String {
        hash_file(path).unwrap().0
    }

    fn source(n: u128, kind: StreamKind, path: &Path) -> ExportSource {
        ExportSource::new(
            format!("run-{n}-{}", kind.as_str()),
            Uuid::from_u128(0xa000 + n),
            Uuid::from_u128(0xb000 + n),
            kind,
            path,
        )
    }

    fn export_all(
        sources: Vec<ExportSource>,
        out_dir: &Path,
        export_id: u128,
        batch_rows: usize,
    ) -> (ExportOutcome, Vec<ExportProgress>) {
        let mut req = ExportRequest::new(sources, out_dir, Uuid::from_u128(export_id));
        req.max_batch_rows = batch_rows;
        let mut progress = Vec::new();
        let outcome = export(&req, &mut |p| progress.push(p)).unwrap();
        (outcome, progress)
    }

    /// Reads every row back through the independent reader with tiny batches.
    fn read_rows(path: &Path) -> Vec<Row> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap();
        let reader = builder.with_batch_size(7).build().unwrap();
        let mut rows = Vec::new();
        for batch in reader {
            let batch = batch.unwrap();
            for i in 0..batch.num_rows() {
                rows.push(row_at(&batch, i).unwrap());
            }
        }
        rows
    }

    /// Writes `n` train steps; `evolved` adds the newer optional fields and
    /// per-group scalars.
    fn write_steps(dir: &Path, stream: &StreamId, n: u64, evolved: bool) -> PathBuf {
        let (mut log, _) = JsonlLog::open(dir, stream).unwrap();
        let clock = ManualClock::new(test_start());
        for step in 0..n {
            let mut payload = train_step_fixture(step);
            payload.lr = vec![
                GroupValue {
                    group: "matrices".into(),
                    value: 0.001 + 0.01 * (step % 3) as f64,
                },
                GroupValue {
                    group: "scalars".into(),
                    value: 0.0,
                },
            ];
            // Per-group weight decay is logged on every train step (spec §2.3).
            payload.weight_decay = vec![GroupValue {
                group: "matrices".into(),
                value: 0.0,
            }];
            if evolved {
                payload.micro_step = Some(step % 4);
                payload.cost_micro_eur = Some(1_234_567 + step);
                payload.wall_joules = Some(step * 7);
                payload.forward_backward_host_ms = Some(8 + step);
                payload.mfu_unavailable =
                    Some(crate::events::MfuUnavailableReason::UnqualifiedPeak);
            }
            log.append(EventKind::TrainStep, &payload, &clock).unwrap();
            clock.advance_ms(10);
        }
        log.close().unwrap();
        stream.path_in(dir)
    }

    fn line_texts(path: &Path) -> Vec<String> {
        split_lines(&read_bytes(path))
    }

    #[test]
    fn single_stream_round_trips_typed_rows() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let path = write_steps(dir.path(), &stream, 50, false);
        let before = sha256_file(&path);
        let out = dir.path().join("exports");

        let (outcome, progress) =
            export_all(vec![source(1, StreamKind::Metrics, &path)], &out, 0x11, 8);
        let manifest = &outcome.manifest;
        assert_eq!(
            outcome.parquet_path,
            out.join("00000000-0000-0000-0000-000000000011")
                .join("metrics.parquet")
        );
        assert_eq!(
            outcome.manifest_path,
            outcome.parquet_path.with_file_name("manifest.json")
        );
        assert_eq!(manifest.schema_version, SCHEMA_VERSION);
        assert_eq!(manifest.exporter_revision, EXPORTER_REVISION);
        assert_eq!(manifest.rows, 50);
        assert_eq!(manifest.file, "metrics.parquet");
        assert_eq!(manifest.file_sha256, sha256_file(&outcome.parquet_path));
        assert_eq!(
            manifest.file_bytes,
            std::fs::metadata(&outcome.parquet_path).unwrap().len()
        );
        assert_eq!(manifest.arrow_schema_json, arrow_schema_json());
        assert_eq!(manifest.arrow_schema_json["name"], "lillm.events.v4");
        let src = &manifest.sources[0];
        assert_eq!(
            (src.inclusive_watermark, src.records, src.is_active_snapshot),
            (50, 50, false)
        );
        assert!(src.excluded.is_empty());
        assert_eq!(src.source_prefix_digest.as_deref(), Some(before.as_str()));
        assert_eq!(src.source_full_digest.as_deref(), Some(before.as_str()));
        assert_eq!(sha256_file(&path), before, "source unchanged");
        assert!(!outcome.parquet_path.with_extension("parquet.tmp").exists());

        let rows = read_rows(&outcome.parquet_path);
        assert_eq!(rows.len(), 50);
        let lines = line_texts(&path);
        for (i, row) in rows.iter().enumerate() {
            let event: RawEvent = serde_json::from_str(&lines[i]).unwrap();
            let step = i as u64;
            assert_eq!(row.run_id, stream.run_id.to_string());
            assert_eq!(row.attempt_id, stream.attempt_id.to_string());
            assert_eq!(
                (row.stream.as_str(), row.sequence, row.kind.as_str()),
                ("metrics", step + 1, "train_step")
            );
            assert_eq!(
                row.timestamp,
                lines[i]
                    .split("\"timestamp\":\"")
                    .nth(1)
                    .unwrap()
                    .split('"')
                    .next()
                    .unwrap()
            );
            assert_eq!(row.timestamp, event.timestamp.to_string());
            assert_eq!(row.elapsed_ms, step * 10);
            assert_eq!(row.schema_version, crate::events::SCHEMA_VERSION);
            assert_eq!(
                row.metric("optimizer_step"),
                Some(&MetricValue::UInt64(step))
            );
            assert_eq!(row.metric("micro_step"), None);
            assert_eq!(
                row.metric("lr"),
                Some(&MetricValue::Float64(0.001 + 0.01 * (step % 3) as f64))
            );
            assert_eq!(row.metric("weight_decay"), Some(&MetricValue::Float64(0.0)));
            assert_eq!(row.metric("cost_micro_eur"), None, "null, not zero");
            assert_eq!(row.metric("tokens_per_s"), None);
            assert_eq!(row.metric("power_mw"), None);
            match row.metric("ce_nats") {
                Some(MetricValue::Float64(ce)) => {
                    assert_relative_eq!(*ce, event.payload["train_ce_nats"].as_f64().unwrap())
                }
                other => panic!("ce_nats: {other:?}"),
            }
            let tagged: serde_json::Value = serde_json::from_str(&row.payload_json).unwrap();
            assert_eq!(tagged["kind"], json!("train_step"));
            assert_eq!(tagged["payload"], event.payload);
            assert_eq!(
                tagged["payload"]["lr"].as_array().unwrap().len(),
                2,
                "full per-group array kept"
            );
            assert!(row.is_consistent());
        }

        let kinds: Vec<String> = progress
            .iter()
            .map(|p| match p {
                ExportProgress::SourceScanned { .. } => "scanned".into(),
                ExportProgress::BatchWritten { .. } => "batch".into(),
                ExportProgress::Validating { .. } => "validating".into(),
                ExportProgress::Published { .. } => "published".into(),
            })
            .collect();
        assert_eq!(kinds.first().map(String::as_str), Some("scanned"));
        assert_eq!(kinds.last().map(String::as_str), Some("published"));
        assert_eq!(kinds.iter().filter(|k| k.as_str() == "scanned").count(), 1);
        assert_eq!(
            kinds.iter().filter(|k| k.as_str() == "batch").count(),
            7,
            "50 rows in batches of 8"
        );
        assert_eq!(
            kinds.iter().filter(|k| k.as_str() == "validating").count(),
            1
        );
        let batches: Vec<u64> = progress
            .iter()
            .filter_map(|p| match p {
                ExportProgress::BatchWritten { rows, .. } => Some(*rows),
                _ => None,
            })
            .collect();
        assert_eq!(batches, vec![8, 8, 8, 8, 8, 8, 2]);

        let rb = read_back(&outcome.parquet_path).unwrap();
        assert_eq!(rb.rows, 50);
        assert!(rb.first_rows_check);
        // Arrow merges the footer key/value metadata into the read schema, so
        // compare the declared fields exactly and require the schema marker.
        let declared = arrow_schema();
        assert_eq!(rb.schema.fields(), declared.fields());
        assert_eq!(
            rb.schema.metadata().get("lillm.schema"),
            declared.metadata().get("lillm.schema")
        );
        let on_disk: ExportManifest =
            serde_json::from_str(&std::fs::read_to_string(&outcome.manifest_path).unwrap())
                .unwrap();
        assert_eq!(on_disk, *manifest);
        assert_eq!(
            std::fs::read_dir(outcome.parquet_path.parent().unwrap())
                .unwrap()
                .count(),
            2
        );
    }

    #[test]
    fn older_snapshots_remain_readable_without_new_columns() {
        use parquet::basic::ZstdLevel;
        use parquet::file::{metadata::KeyValue, properties::WriterProperties};

        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let log = write_steps(dir.path(), &stream, 1, true);
        let event = EventReader::open_stream(log, stream)
            .unwrap()
            .iter()
            .next()
            .unwrap()
            .unwrap();
        let mut rows = schema::RowBuffer::default();
        rows.push(Row::from_event(StreamKind::Metrics, &event, 0).unwrap());
        let batch = rows.take_batch(arrow_schema()).unwrap();

        for name in ["lillm.events.v1", "lillm.events.v2", "lillm.events.v3"] {
            let legacy = schema::schema_by_name(name).unwrap();
            let payload = batch.num_columns() - 1;
            let keep = legacy.fields().len() - 1;
            let columns = batch.columns()[..keep]
                .iter()
                .chain([batch.column(payload)])
                .cloned()
                .collect();
            let legacy_batch = RecordBatch::try_new(legacy.clone(), columns).unwrap();
            let parquet = dir.path().join(format!("{name}.parquet"));
            let properties = WriterProperties::builder()
                .set_compression(Compression::ZSTD(ZstdLevel::try_new(1).unwrap()))
                .set_key_value_metadata(Some(vec![KeyValue::new(
                    "lillm.schema".into(),
                    name.to_owned(),
                )]))
                .build();
            let mut writer =
                ArrowWriter::try_new(File::create(&parquet).unwrap(), legacy, Some(properties))
                    .unwrap();
            writer.write(&legacy_batch).unwrap();
            writer.close().unwrap();

            let report = read_back(&parquet).unwrap();
            assert_eq!(report.rows, 1, "{name} retains its single event");
            assert!(
                report.first_rows_check,
                "{name} retains identity and payload"
            );
            let decoded = read_rows(&parquet);
            assert_eq!(
                decoded[0].metric("cost_micro_eur"),
                Some(&MetricValue::UInt64(1_234_567)),
                "{name} preserves the original exact cost",
            );
            assert_eq!(
                decoded[0].metric("forward_backward_host_ms"),
                (name == "lillm.events.v3").then_some(&MetricValue::UInt64(8)),
                "{name} preserves timing only when its schema contains it"
            );
            assert_eq!(decoded[0].metric("stress_status"), None);
        }
    }

    #[test]
    fn multi_run_schema_evolution_nulls_and_stable_ordering() {
        let dir = tempfile::tempdir().unwrap();
        let run_a = test_stream(1, StreamKind::Metrics);
        let run_b = test_stream(2, StreamKind::Metrics);
        let run_b_hw = test_stream(2, StreamKind::Hardware);
        // Each run owns a directory, as under `runs/<run-id>/`; streams of
        // different runs never share a log file.
        let dir_a = dir.path().join("run-a");
        let dir_b = dir.path().join("run-b");
        let path_a = write_steps(&dir_a, &run_a, 5, true);
        let path_b = write_steps(&dir_b, &run_b, 6, false);
        // An empty hardware stream of run B exports zero rows.
        let (log, _) = JsonlLog::open(&dir_b, &run_b_hw).unwrap();
        log.close().unwrap();
        let path_b_hw = run_b_hw.path_in(&dir_b);
        let out = dir.path().join("exports");

        let (outcome, _) = export_all(
            vec![
                source(2, StreamKind::Hardware, &path_b_hw),
                source(2, StreamKind::Metrics, &path_b),
                source(1, StreamKind::Metrics, &path_a),
            ],
            &out,
            0x22,
            4,
        );
        let rows = read_rows(&outcome.parquet_path);
        assert_eq!(rows.len(), 11);
        assert_eq!(outcome.manifest.rows, 11);
        let keys: Vec<(String, String, String, u64)> = rows
            .iter()
            .map(|r| {
                (
                    r.run_id.clone(),
                    r.attempt_id.clone(),
                    r.stream.clone(),
                    r.sequence,
                )
            })
            .collect();
        assert!(
            keys.windows(2).all(|w| w[0] < w[1]),
            "sorted by (run, attempt, stream, sequence)"
        );
        assert_eq!(keys[0].0, run_a.run_id.to_string());
        assert_eq!(keys[5].0, run_b.run_id.to_string());
        assert_eq!(keys[10].3, 6);
        // Schema evolution: older records lack the newer optional fields.
        for (i, row) in rows[..5].iter().enumerate() {
            assert!(row.metric("micro_step").is_some());
            assert!(
                matches!(row.metric("cost_micro_eur"), Some(MetricValue::UInt64(v)) if *v >= 1_234_567)
            );
            assert!(row.metric("wall_joules").is_some());
            assert_eq!(
                row.metric("forward_backward_host_ms"),
                Some(&MetricValue::UInt64(8 + i as u64)),
                "host timing must round-trip as an integer, not kernel time"
            );
            assert_eq!(
                row.metric("mfu_unavailable"),
                Some(&MetricValue::Utf8("unqualified_peak".into())),
                "unqualified hardware must have an explicit reason"
            );
            assert_eq!(
                row.metric("estimated_mfu"),
                None,
                "no estimate without a peak"
            );
        }
        for row in &rows[5..] {
            assert_eq!(row.metric("micro_step"), None);
            assert_eq!(row.metric("cost_micro_eur"), None);
            assert_eq!(row.metric("wall_joules"), None);
            assert_eq!(
                row.metric("forward_backward_host_ms"),
                None,
                "legacy field is null"
            );
            assert_eq!(row.metric("mfu_unavailable"), None, "legacy reason is null");
            assert!(row.metric("optimizer_step").is_some());
        }
        let labels: Vec<&str> = outcome
            .manifest
            .sources
            .iter()
            .map(|s| s.path_label.as_str())
            .collect();
        assert_eq!(labels, ["run-1-metrics", "run-2-metrics", "run-2-hardware"]);
        assert_eq!(
            outcome
                .manifest
                .sources
                .iter()
                .map(|s| s.records)
                .collect::<Vec<_>>(),
            [5, 6, 0]
        );
        assert_eq!(outcome.manifest.sources[2].inclusive_watermark, 0);
        assert_eq!(
            outcome.manifest.sources[2].source_prefix_digest.as_deref(),
            Some(sha256_file(&path_b_hw).as_str())
        );

        // Nulls stay null and strings land in their columns.
        let stream = test_stream(3, StreamKind::Metrics);
        let path_c = {
            let (mut log, _) = JsonlLog::open(dir.path(), &stream).unwrap();
            let clock = ManualClock::new(test_start());
            log.append(
                EventKind::Validation,
                &ValidationPayload {
                    optimizer_step: 3,
                    split: "validation".into(),
                    ce_nats: 2.5,
                    perplexity: None,
                    bpb: Some(0.75),
                    n_valid_tokens: 99,
                    raw_bytes: None,
                    raw_coverage: Some(crate::events::RawEvaluationCoverage {
                        sha256: "a1".repeat(32),
                        policy: crate::events::ByteCoveragePolicy::ScoredNaturalTargetsV1,
                    }),
                    retention: Some(crate::events::RetentionEvidence {
                        phase: crate::events::RetentionPhase::Trained,
                        text_sum_nll: Some(12.5),
                        loop_count: Some(3),
                    }),
                    training_progress: Some(crate::events::EvaluationTrainingProgress {
                        valid_tokens: 9_007_199_254_740_993,
                        estimated_model_flops: 123.5,
                    }),
                    exposure: None,
                    documents: Some(4),
                    coverage_pct: None,
                    samples_per_second: None,
                },
                &clock,
            )
            .unwrap();
            log.append(
                EventKind::Lifecycle,
                &LifecyclePayload::new("completed"),
                &clock,
            )
            .unwrap();
            log.append(
                EventKind::Stress,
                &json!({
                    "attempted_step": 4, "status": "committed", "lr_multiplier": 1.5,
                    "loss_reference_samples": 3, "loss_spike": false, "loss_spikes": 0,
                    "gradient_samples": 4, "gradient_clipped": 0, "max_abs_logit": 7.5,
                    "gate_samples": 0, "gate_saturated": 0,
                }),
                &clock,
            )
            .unwrap();
            log.close().unwrap();
            stream.path_in(dir.path())
        };
        let (outcome, _) = export_all(
            vec![source(3, StreamKind::Metrics, &path_c)],
            &out,
            0x33,
            8192,
        );
        let rows = read_rows(&outcome.parquet_path);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].metric("ce_nats"), Some(&MetricValue::Float64(2.5)));
        assert_eq!(rows[0].metric("perplexity"), None);
        assert_eq!(rows[0].metric("bpb"), Some(&MetricValue::Float64(0.75)));
        assert_eq!(
            rows[0].metric("split"),
            Some(&MetricValue::Utf8("validation".into()))
        );
        assert_eq!(
            rows[1].metric("phase"),
            Some(&MetricValue::Utf8("completed".into()))
        );
        assert_eq!(rows[1].metric("split"), None);
        assert_eq!(
            rows[0].metric("raw_coverage_sha256"),
            Some(&MetricValue::Utf8("a1".repeat(32)))
        );
        assert_eq!(
            rows[0].metric("byte_coverage_policy"),
            Some(&MetricValue::Utf8("scored_natural_targets_v1".into()))
        );
        assert_eq!(
            rows[0].metric("cumulative_valid_tokens"),
            Some(&MetricValue::UInt64(9_007_199_254_740_993))
        );
        assert_eq!(
            rows[0].metric("cumulative_model_flops"),
            Some(&MetricValue::Float64(123.5))
        );
        assert_eq!(rows[1].metric("cumulative_model_flops"), None);
        assert_eq!(
            rows[0].metric("retention_phase"),
            Some(&MetricValue::Utf8("trained".into()))
        );
        assert_eq!(
            rows[0].metric("retention_text_sum_nll"),
            Some(&MetricValue::Float64(12.5))
        );
        assert_eq!(
            rows[0].metric("retention_loop_count"),
            Some(&MetricValue::UInt32(3))
        );
        assert_eq!(rows[1].metric("retention_phase"), None);
        assert_eq!(rows[0].metric("stress_loss_spike"), None);
        assert_eq!(
            rows[2].metric("stress_loss_spike"),
            Some(&MetricValue::Boolean(false))
        );
        assert_eq!(
            rows[2].metric("stress_max_abs_logit"),
            Some(&MetricValue::Float64(7.5))
        );
        assert_eq!(rows[2].metric("stress_max_abs_activation"), None);
        assert_eq!(
            rows[0].payload_json.parse::<serde_json::Value>().unwrap()["payload"]["n_valid_tokens"],
            json!(99)
        );
    }

    #[test]
    fn hardware_and_energy_columns_are_exact() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Hardware);
        let path = {
            let (mut log, _) = JsonlLog::open(dir.path(), &stream).unwrap();
            let clock = ManualClock::new(test_start());
            let hardware = json!({
                "ts": "2026-11-30T19:00:00.500Z", "elapsed_ms": 500, "gpu_index": 0, "gpu_uuid": "GPU-abc",
                "util_gpu_pct": 37.5, "util_mem_pct": 10.0, "vram_used_bytes": 12345678901u64,
                "vram_total_bytes": 25769803776u64, "temp_c": 61, "power_mw": 310000, "power_limit_mw": 350000,
                "sm_clock_mhz": 1700, "mem_clock_mhz": 9751, "pstate": 2, "throttle_reasons": [],
                "energy_counter_j": 1200, "energy_delta_j": 3, "competing_processes": null,
                "stale": false, "quality": "measured"
            });
            let energy = json!({
                "ts": "2026-11-30T19:00:01Z", "elapsed_ms": 1000, "source_kind": "wall_meter_feed",
                "interval_joules": 120, "interval_ms": 500, "cumulative_joules": 5000,
                "cost_micro_eur": 9_007_199_254_740_993u64, "is_estimate": false,
                "reservation_micro_eur": 5_000_000, "remaining_micro_eur": 4_999_000,
                "budget_remaining_micro_eur": 11_000_000, "quality": "estimated"
            });
            log.append(EventKind::Hardware, &hardware, &clock).unwrap();
            clock.advance_ms(500);
            log.append(EventKind::EnergyReference, &energy, &clock)
                .unwrap();
            log.close().unwrap();
            stream.path_in(dir.path())
        };
        let out = dir.path().join("exports");
        let (outcome, _) = export_all(
            vec![source(1, StreamKind::Hardware, &path)],
            &out,
            0x44,
            8192,
        );
        let rows = read_rows(&outcome.parquet_path);
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[0].metric("power_mw"),
            Some(&MetricValue::UInt32(310_000))
        );
        assert_eq!(
            rows[0].metric("energy_delta_j"),
            Some(&MetricValue::UInt64(3))
        );
        assert_eq!(
            rows[0].metric("util_gpu_pct"),
            Some(&MetricValue::Float32(37.5))
        );
        assert_eq!(
            rows[0].metric("vram_used_bytes"),
            Some(&MetricValue::UInt64(12_345_678_901))
        );
        assert_eq!(rows[0].metric("temp_c"), Some(&MetricValue::Float32(61.0)));
        assert_eq!(rows[0].metric("cost_micro_eur"), None);
        assert_eq!(
            rows[1].metric("cost_micro_eur"),
            Some(&MetricValue::UInt64(9_007_199_254_740_993))
        );
        assert_eq!(rows[1].metric("power_mw"), None);
        assert_eq!(rows[1].elapsed_ms, 500);
        let schema = arrow_schema();
        for name in [
            "cost_micro_eur",
            "energy_delta_j",
            "wall_joules",
            "gpu_joules",
            "vram_used_bytes",
        ] {
            assert_eq!(
                schema.field_with_name(name).unwrap().data_type(),
                &arrow::datatypes::DataType::UInt64,
                "{name}"
            );
        }
        assert_eq!(
            schema.field_with_name("power_mw").unwrap().data_type(),
            &arrow::datatypes::DataType::UInt32
        );
        assert_eq!(
            schema.field_with_name("util_gpu_pct").unwrap().data_type(),
            &arrow::datatypes::DataType::Float32
        );
        assert!(
            !schema.field_with_name("sequence").unwrap().is_nullable(),
            "sequence is a required column"
        );
        assert!(
            schema.field_with_name("ce_nats").unwrap().is_nullable(),
            "ce_nats is null when unavailable"
        );
    }

    #[test]
    fn recurrence_diagnostics_explode_one_row_per_iteration() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let path = {
            let (mut log, _) = JsonlLog::open(dir.path(), &stream).unwrap();
            let clock = ManualClock::new(test_start());
            let payload = RecurrenceDiagnosticsPayload {
                optimizer_step: 4,
                loop_count: 3,
                state: None,
                iterations: vec![
                    IterationDelta {
                        iteration: 1,
                        rel_l2_delta: 0.5,
                        cosine: 0.9,
                    },
                    IterationDelta {
                        iteration: 2,
                        rel_l2_delta: 0.2,
                        cosine: 0.95,
                    },
                    IterationDelta {
                        iteration: 3,
                        rel_l2_delta: 0.1,
                        cosine: 0.99,
                    },
                ],
            };
            log.append(EventKind::RecurrenceDiagnostics, &payload, &clock)
                .unwrap();
            log.close().unwrap();
            stream.path_in(dir.path())
        };
        let out = dir.path().join("exports");
        let (outcome, _) = export_all(
            vec![source(1, StreamKind::Metrics, &path)],
            &out,
            0x55,
            8192,
        );
        let rows = read_rows(&outcome.parquet_path);
        assert_eq!(rows.len(), 3);
        assert_eq!(outcome.manifest.rows, 3);
        assert_eq!(outcome.manifest.sources[0].records, 1);
        for (i, (delta, cosine)) in [(0.5, 0.9), (0.2, 0.95), (0.1, 0.99)]
            .into_iter()
            .enumerate()
        {
            assert_eq!(rows[i].sequence, 1);
            assert_eq!(
                rows[i].metric("iteration"),
                Some(&MetricValue::UInt32(i as u32 + 1))
            );
            assert_eq!(
                rows[i].metric("rel_l2_delta"),
                Some(&MetricValue::Float64(delta))
            );
            assert_eq!(
                rows[i].metric("cosine"),
                Some(&MetricValue::Float64(cosine))
            );
            assert_eq!(rows[i].metric("loop_count"), Some(&MetricValue::UInt32(3)));
            assert_eq!(
                rows[i].metric("optimizer_step"),
                Some(&MetricValue::UInt64(4))
            );
        }
    }

    #[test]
    fn corrupted_complete_line_fails_with_its_sequence() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let path = write_steps(dir.path(), &stream, 10, true);
        let out = dir.path().join("exports");
        let intact = read_bytes(&path);
        let lines = split_lines(&intact);

        let mut invalid: serde_json::Value = serde_json::from_str(&lines[3]).unwrap();
        invalid["payload"]
            .as_object_mut()
            .unwrap()
            .remove("optimizer_step");
        let mut broken = intact.clone();
        let old = format!("{}\n", lines[3]);
        let new = format!("{}\n", serde_json::to_string(&invalid).unwrap());
        let at = broken
            .windows(old.len())
            .position(|w| w == old.as_bytes())
            .unwrap();
        broken.splice(at..at + old.len(), new.bytes());
        std::fs::write(&path, &broken).unwrap();
        let req = ExportRequest::new(
            vec![source(1, StreamKind::Metrics, &path)],
            &out,
            Uuid::from_u128(0x66),
        );
        let err = export(&req, &mut |_| {}).unwrap_err();
        assert_eq!(err.sequence(), Some(4));
        assert!(
            err.to_string().contains("run-1-metrics") && err.to_string().contains("optimizer_step"),
            "{err}"
        );
        assert!(
            !out.join("00000000-0000-0000-0000-000000000066").exists(),
            "nothing published"
        );

        let mut garbage = intact.clone();
        let at = garbage
            .windows(old.len())
            .position(|w| w == old.as_bytes())
            .unwrap();
        garbage.splice(at..at + old.len(), "{not json".bytes());
        std::fs::write(&path, &garbage).unwrap();
        let err = export(&req, &mut |_| {}).unwrap_err();
        assert!(matches!(err, ParquetError::Source { .. }));
        assert_eq!(err.sequence(), None);
        assert_eq!(read_bytes(&path), garbage, "source never modified");
    }

    #[test]
    fn partial_tail_is_excluded_and_reported() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let path = write_steps(dir.path(), &stream, 10, true);
        let torn = b"{\"schema_version\":1,\"run_id\":\"aaaa";
        {
            use std::io::Write;
            OpenOptions::new()
                .append(true)
                .open(&path)
                .unwrap()
                .write_all(torn)
                .unwrap();
        }
        let source_bytes = read_bytes(&path);
        assert_eq!(
            source_bytes.len(),
            split_lines(&source_bytes)
                .iter()
                .map(|l| l.len() + 1)
                .sum::<usize>()
                - 1,
            "committed lines plus the unterminated tail"
        );
        let out = dir.path().join("exports");
        let (outcome, progress) = export_all(
            vec![source(1, StreamKind::Metrics, &path)],
            &out,
            0x77,
            8192,
        );
        let src = &outcome.manifest.sources[0];
        assert_eq!((src.inclusive_watermark, src.records), (10, 10));
        assert_eq!(
            src.excluded,
            vec![ExcludedRecord {
                sequence: None,
                reason: "incomplete_tail".into(),
                bytes: torn.len() as u64
            }]
        );
        assert_eq!(outcome.manifest.rows, 10);
        assert_eq!(read_rows(&outcome.parquet_path).len(), 10);
        assert_eq!(
            read_rows(&outcome.parquet_path)
                .last()
                .unwrap()
                .metric("micro_step"),
            Some(&MetricValue::UInt64(9 % 4))
        );
        assert!(progress.iter().any(|p| *p
            == ExportProgress::SourceScanned {
                label: "run-1-metrics".into(),
                watermark: 10,
                excluded: 1
            }));
        assert_eq!(
            read_bytes(&path),
            source_bytes,
            "source bytes are never mutated"
        );
    }

    #[test]
    fn read_back_rejects_broken_or_foreign_files() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let path = write_steps(dir.path(), &stream, 12, true);
        let out = dir.path().join("exports");
        let (outcome, _) = export_all(vec![source(1, StreamKind::Metrics, &path)], &out, 0x88, 5);

        let truncated = dir.path().join("truncated.parquet");
        let bytes = read_bytes(&outcome.parquet_path);
        std::fs::write(&truncated, &bytes[..bytes.len() - 40]).unwrap();
        assert!(read_back(&truncated).is_err());
        assert!(read_back(&dir.path().join("missing.parquet")).is_err());

        let foreign = dir.path().join("foreign.parquet");
        use arrow::datatypes::{DataType, Field, Schema as ArrowSchema};
        use std::sync::Arc;
        let simple_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "x",
            DataType::UInt64,
            false,
        )]));
        let mut writer =
            ArrowWriter::try_new(File::create(&foreign).unwrap(), simple_schema.clone(), None)
                .unwrap();
        let simple = RecordBatch::try_new(
            simple_schema,
            vec![Arc::new(arrow::array::UInt64Array::from(vec![Some(1u64)]))],
        )
        .unwrap();
        writer.write(&simple).unwrap();
        drop(writer.close().unwrap());
        let err = read_back(&foreign).unwrap_err();
        assert!(matches!(err, ParquetError::ReadBack { .. }), "{err}");
    }

    #[test]
    fn deterministic_rows_from_identical_watermarks() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let path = write_steps(dir.path(), &stream, 40, true);
        let out = dir.path().join("exports");
        let sources = vec![source(1, StreamKind::Metrics, &path)];
        let (first, _) = export_all(sources.clone(), &out, 0x99, 16);
        thread::sleep(Duration::from_millis(2));
        let (second, _) = export_all(sources, &out, 0x9a, 16);
        assert_eq!(
            read_rows(&first.parquet_path),
            read_rows(&second.parquet_path)
        );
        assert_eq!(first.manifest.rows, second.manifest.rows);
        assert_eq!(first.manifest.sources, second.manifest.sources);
        assert_eq!(
            first.manifest.file_sha256, second.manifest.file_sha256,
            "same bytes here, not promised"
        );
        assert_ne!(first.manifest.export_id, second.manifest.export_id);
        assert!(second.manifest.generated_at >= first.manifest.generated_at);
    }

    #[test]
    fn export_during_append_uses_the_captured_watermark() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let path = stream.path_in(dir.path());
        let out = dir.path().join("exports");
        let (grown_tx, grown_rx) = std::sync::mpsc::channel::<()>();
        let (grow_tx, grow_rx) = std::sync::mpsc::channel::<()>();
        let writer_dir = dir.path().to_path_buf();
        let writer_stream = stream;
        let writer = thread::spawn(move || {
            let (mut log, _) = JsonlLog::open(&writer_dir, &writer_stream).unwrap();
            let clock = ManualClock::new(test_start());
            for step in 0..30 {
                log.append(EventKind::TrainStep, &train_step_fixture(step), &clock)
                    .unwrap();
            }
            grown_tx.send(()).unwrap();
            grow_rx.recv().unwrap();
            for step in 30..80 {
                log.append(EventKind::TrainStep, &train_step_fixture(step), &clock)
                    .unwrap();
            }
            grown_tx.send(()).unwrap();
            log.close().unwrap();
        });
        grown_rx.recv().unwrap();
        let mut req = ExportRequest::new(
            vec![source(1, StreamKind::Metrics, &path)],
            &out,
            Uuid::from_u128(0xbb),
        );
        req.max_batch_rows = 8;
        let outcome = export(&req, &mut |p| {
            if matches!(p, ExportProgress::SourceScanned { .. }) {
                // The writer keeps appending after the watermark was captured.
                grow_tx.send(()).unwrap();
                grown_rx.recv().unwrap();
            }
        })
        .unwrap();
        writer.join().unwrap();
        let src = &outcome.manifest.sources[0];
        assert_eq!(src.inclusive_watermark, 30);
        assert_eq!(src.records, 30);
        assert!(src.is_active_snapshot, "source grew during the export");
        assert_eq!(src.source_full_digest, None);
        let prefix = src.source_prefix_digest.clone().unwrap();
        let rows = read_rows(&outcome.parquet_path);
        assert_eq!(rows.len(), 30);
        assert_eq!(rows.last().unwrap().sequence, 30);
        assert_eq!(outcome.manifest.rows, 30);
        // The prefix digest stays verifiable against the grown file.
        let reader = EventReader::open(&path).unwrap();
        assert_eq!(reader.last_sequence_result().unwrap(), 80);
        assert_eq!(reader.prefix_digest(30).unwrap(), prefix);
        let all_lines = line_texts(&path);
        let prefix_bytes: Vec<u8> = all_lines[..30]
            .iter()
            .flat_map(|l| [l.as_bytes(), b"\n"].concat())
            .collect();
        let digest = hex::encode(Sha256::digest(&prefix_bytes));
        assert_eq!(prefix, digest);
    }

    #[test]
    fn snapshot_rejects_a_valid_event_in_the_wrong_stream() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let path = write_steps(dir.path(), &stream, 1, true);
        let req = ExportRequest::new(
            vec![source(1, StreamKind::Samples, &path)],
            dir.path().join("exports"),
            Uuid::from_u128(0xcf),
        );
        let error = export(&req, &mut |_| {}).unwrap_err();
        assert_eq!(error.sequence(), Some(1));
        assert!(
            error
                .to_string()
                .contains("does not belong to the samples stream")
        );
        assert!(
            !req.out_dir
                .join(req.export_id.to_string())
                .join(PARQUET_FILE_NAME)
                .exists()
        );
    }

    #[test]
    fn cancellation_and_bad_requests_publish_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let path = write_steps(dir.path(), &stream, 20, true);
        let out = dir.path().join("exports");
        let req = ExportRequest::new(
            vec![source(1, StreamKind::Metrics, &path)],
            &out,
            Uuid::from_u128(0xc1),
        );
        let err = export_cancellable(&req, &mut |_| {}, &|| true).unwrap_err();
        assert!(matches!(err, ParquetError::Cancelled));
        let output = out.join(req.export_id.to_string());
        assert!(
            !output.exists(),
            "cancellation before scanning creates nothing"
        );
        let writing = std::cell::Cell::new(false);
        let err = export_cancellable(
            &req,
            &mut |event| {
                if matches!(event, ExportProgress::Validating { .. }) {
                    writing.set(true);
                }
            },
            &|| writing.get(),
        )
        .unwrap_err();
        assert!(
            matches!(err, ParquetError::Cancelled),
            "cancel after writing the temporary file"
        );
        assert_eq!(
            std::fs::read_dir(output).unwrap().count(),
            0,
            "cancellation before validation publishes no files and removes staging"
        );

        let missing = ExportRequest::new(
            vec![source(
                1,
                StreamKind::Metrics,
                &dir.path().join("nope.jsonl"),
            )],
            &out,
            Uuid::from_u128(0xc2),
        );
        assert!(matches!(
            export(&missing, &mut |_| {}).unwrap_err(),
            ParquetError::SourceMissing { .. }
        ));
        let dup = ExportRequest::new(
            vec![
                source(1, StreamKind::Metrics, &path),
                source(1, StreamKind::Metrics, &path),
            ],
            &out,
            Uuid::from_u128(0xc3),
        );
        assert!(matches!(
            export(&dup, &mut |_| {}).unwrap_err(),
            ParquetError::DuplicateSource { .. }
        ));
        // A record of another attempt under the declared identity is rejected.
        let other = ExportSource::new(
            "wrong",
            stream.run_id,
            Uuid::from_u128(0xdead),
            StreamKind::Metrics,
            &path,
        );
        let err = export(
            &ExportRequest::new(vec![other], &out, Uuid::from_u128(0xc4)),
            &mut |_| {},
        )
        .unwrap_err();
        assert!(matches!(
            err,
            ParquetError::Source {
                source: JsonlError::IdentityMismatch { .. },
                ..
            }
        ));
        let empty = export(
            &ExportRequest::new(vec![], &out, Uuid::from_u128(0xc5)),
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(empty.manifest.rows, 0);
        assert_eq!(read_back(&empty.parquet_path).unwrap().rows, 0);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        /// Typed columns follow the generated payloads exactly: nulls stay
        /// null, integers stay integers, floats round-trip.
        #[test]
        fn typed_columns_follow_the_payload(payloads in proptest::collection::vec(train_step_strategy(), 0..60)) {
            let dir = tempfile::tempdir().unwrap();
            let stream = test_stream(1, StreamKind::Metrics);
            let path = {
                let (mut log, _) = JsonlLog::open(dir.path(), &stream).unwrap();
                let clock = ManualClock::new(test_start());
                for payload in &payloads {
                    log.append(EventKind::TrainStep, payload, &clock).unwrap();
                }
                log.close().unwrap();
                stream.path_in(dir.path())
            };
            let out = dir.path().join("exports");
            let mut req = ExportRequest::new(vec![source(1, StreamKind::Metrics, &path)], &out, Uuid::from_u128(0xd1));
            req.max_batch_rows = 5;
            let outcome = export(&req, &mut |_| {}).unwrap();
            prop_assert_eq!(outcome.manifest.rows, payloads.len() as u64);
            let rows = read_rows(&outcome.parquet_path);
            prop_assert_eq!(rows.len(), payloads.len());
            for (row, payload) in rows.iter().zip(&payloads) {
                prop_assert_eq!(row.metric("optimizer_step"), Some(&MetricValue::UInt64(payload.optimizer_step)));
                prop_assert_eq!(row.metric("micro_step").cloned(), payload.micro_step.map(MetricValue::UInt64));
                prop_assert_eq!(row.metric("cost_micro_eur").cloned(), payload.cost_micro_eur.map(MetricValue::UInt64));
                prop_assert_eq!(row.metric("peak_vram_bytes").cloned(), payload.peak_vram_bytes.map(MetricValue::UInt64));
                prop_assert_eq!(row.metric("valid_tokens"), Some(&MetricValue::UInt64(payload.valid_tokens)));
                match (row.metric("ce_nats"), payload.train_ce_nats) {
                    (Some(MetricValue::Float64(ce)), expected) => prop_assert!(relative_eq!(*ce, expected, max_relative = 1e-12)),
                    (other, _) => prop_assert!(false, "ce_nats: {other:?}"),
                }
                match (row.metric("grad_norm_before_clip"), payload.grad_norm_before_clip) {
                    (None, None) => {}
                    (Some(MetricValue::Float64(v)), Some(expected)) => prop_assert!(relative_eq!(*v, expected, max_relative = 1e-12)),
                    (other, expected) => prop_assert!(false, "grad_norm: {other:?} vs {expected:?}"),
                }
                let first = |values: &[GroupValue]| values.first().map(|g| MetricValue::Float64(g.value));
                prop_assert_eq!(row.metric("lr").cloned(), first(&payload.lr));
                prop_assert_eq!(row.metric("weight_decay").cloned(), first(&payload.weight_decay));
                prop_assert!(row.is_consistent());
            }
        }
    }
}
