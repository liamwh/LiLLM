//! Append-only JSONL event logs with crash recovery, plus the independent
//! read-only reader used for replay, pagination and exports (spec §2.3,
//! ADR-006 rev 2, acceptance rows A04/A22).
//!
//! # Files and identity
//!
//! [`JsonlLog::open`] creates `dir/<stream>.jsonl` ([`StreamId::path_in`]).
//! Every complete line is one [`RawEvent`]; all records of a file share the
//! run and attempt of the [`StreamId`] it was opened with.
//!
//! # Single writer and ordering
//!
//! Each log file has exactly one writer at a time; the worker that owns the
//! stream is responsible for that (there is no OS lock). [`JsonlLog::append`]
//! always assigns `sequence = last + 1`, so the sequence is strictly
//! increasing across restarts and the writer itself cannot produce
//! duplicates.
//!
//! # Recovery on open
//!
//! Opening an existing file scans it first:
//!
//! * every complete line must parse and validate as a record of the stream;
//!   sequences must strictly increase — otherwise the open fails and the
//!   file is left untouched ([`JsonlError::CorruptRecord`],
//!   [`JsonlError::SequenceNotIncreasing`]);
//! * an incomplete last line (no trailing newline, the torn tail of a crash)
//!   is truncated away and reported as `truncated_tail_bytes`;
//! * a *trailing* run of duplicate records (a stale writer appended after a
//!   newer writer) is truncated away and counted in
//!   `duplicate_sequences_dropped`. Duplicates followed by any record that
//!   does increase the sequence are corruption and fail the open.
//!
//! Historical records are never rewritten.
//!
//! # Durability
//!
//! Lines go through a bounded [`BufWriter`]. [`FlushPolicy`] decides when
//! the buffer is written to the operating system *and* `fsync`ed:
//! per write (default), every *n* writes, or when the clock has advanced by
//! *ms* milliseconds. [`JsonlLog::watermark`] is the last sequence that
//! reached this durable point; exports read no further.
//!
//! # Digests
//!
//! [`JsonlLog::prefix_digest`] / [`EventReader::prefix_digest`] are the
//! lowercase hex SHA-256 over the bytes of the complete lines with
//! `sequence <= upto` (newlines included). For a growing stream this is the
//! only stable digest; the full digest of a closed stream is the prefix
//! digest at its last sequence.
//!
//! # Reading
//!
//! [`EventReader`] never modifies the file and never blocks the writer. It
//! keeps an offset index of committed lines and re-scans only the new tail
//! on every fallible call, so pagination of an active log sees records as
//! soon as they are flushed. Bytes after the committed region are reported,
//! not consumed.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Take, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use jiff::Timestamp;
use serde::Serialize;
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::events::{
    EventEnvelope, EventKind, MetricType, RawEvent, StreamId, StreamKind, extract_metric,
    metric_column, validate_payload,
};

mod scan;

pub use scan::{TailExclusion, TailReason};

/// Capacity of the write/read buffers (bytes).
pub const BUFFER_BYTES: usize = 64 * 1024;

/// Errors raised by the JSONL writer and reader.
#[derive(Debug, thiserror::Error)]
pub enum JsonlError {
    /// Underlying filesystem error.
    #[error("i/o error on {path}: {source}")]
    Io {
        /// File concerned.
        path: PathBuf,
        /// I/O error.
        #[source]
        source: std::io::Error,
    },
    /// A complete line is not a valid record of this schema.
    #[error(
        "{path}: record at line {line} (offset {offset}, sequence {sequence:?}) is corrupt: {reason}"
    )]
    CorruptRecord {
        /// File concerned.
        path: PathBuf,
        /// 1-based line number.
        line: u64,
        /// Byte offset of the line.
        offset: u64,
        /// Sequence when the line was parseable enough to read it.
        sequence: Option<u64>,
        /// Why the record was rejected.
        reason: String,
    },
    /// A record belongs to another run or attempt.
    #[error(
        "{path}: record at line {line} belongs to run/attempt {found:?} but the stream is {expected:?}"
    )]
    IdentityMismatch {
        /// File concerned.
        path: PathBuf,
        /// 1-based line number.
        line: u64,
        /// `(run_id, attempt_id)` of the stream.
        expected: (Uuid, Uuid),
        /// `(run_id, attempt_id)` of the record.
        found: (Uuid, Uuid),
    },
    /// A sequence does not increase and is not part of a trailing duplicate
    /// run.
    #[error(
        "{path}: record at line {line} has sequence {sequence} but the committed log already reached {previous}"
    )]
    SequenceNotIncreasing {
        /// File concerned.
        path: PathBuf,
        /// 1-based line number.
        line: u64,
        /// Offending sequence.
        sequence: u64,
        /// Last committed sequence before it.
        previous: u64,
    },
    /// A requested sequence is beyond the committed watermark.
    #[error("{path}: sequence {requested} is beyond the watermark {watermark}")]
    SequenceBeyondWatermark {
        /// File concerned.
        path: PathBuf,
        /// Requested sequence.
        requested: u64,
        /// Last committed sequence.
        watermark: u64,
    },
    /// The sequence space (u64) is exhausted.
    #[error("{path}: sequence space exhausted")]
    SequenceExhausted {
        /// File concerned.
        path: PathBuf,
    },
    /// A previous write or flush failed; the file may end in a torn line and
    /// must be re-opened (which recovers the tail) before writing again.
    #[error("{path}: an earlier write failed, re-open the log to recover")]
    Poisoned {
        /// File concerned.
        path: PathBuf,
    },
    /// The file shrank below the region a reader had already committed.
    #[error("{path}: file shrank below the {committed} committed bytes")]
    SourceShrank {
        /// File concerned.
        path: PathBuf,
        /// Committed byte length.
        committed: u64,
    },
    /// A scan stopped because its caller asked to cancel.
    #[error("{path}: scan cancelled")]
    Cancelled {
        /// File concerned.
        path: PathBuf,
    },
    /// A value could not be serialised into a record.
    #[error("cannot serialise a record for {path}: {source}")]
    Serialize {
        /// File concerned.
        path: PathBuf,
        /// Serde error.
        #[source]
        source: serde_json::Error,
    },
    /// The field is not a numeric metric column.
    #[error("{field:?} is not a numeric metric column")]
    NotNumericField {
        /// Column name passed to [`EventReader::downsample`].
        field: String,
    },
    /// `max_points` below two cannot hold a minimum and a maximum.
    #[error("max_points must be at least 2, got {0}")]
    InvalidMaxPoints(
        /// Offending value.
        usize,
    ),
    /// Another thread panicked while holding the reader's index.
    #[error("{path}: reader lock poisoned")]
    ReaderPoisoned {
        /// File concerned.
        path: PathBuf,
    },
    /// The payload violates the event schema.
    #[error(transparent)]
    Event(#[from] crate::events::EventError),
}

impl JsonlError {
    /// Sequence of the offending record when the error is about one.
    pub fn sequence(&self) -> Option<u64> {
        match self {
            JsonlError::CorruptRecord { sequence, .. } => *sequence,
            JsonlError::SequenceNotIncreasing { sequence, .. } => Some(*sequence),
            JsonlError::SequenceBeyondWatermark { requested, .. } => Some(*requested),
            _ => None,
        }
    }

    fn io(path: &Path, source: std::io::Error) -> Self {
        JsonlError::Io {
            path: path.to_path_buf(),
            source,
        }
    }
}

/// Clock used by [`JsonlLog::append`] to stamp records.
pub trait Clock: Sync {
    /// Wall-clock start of the attempt.
    fn started_at(&self) -> Timestamp;
    /// Current `(timestamp, elapsed_ms)`: `timestamp = started_at +
    /// elapsed`, `elapsed_ms` monotonic.
    fn now(&self) -> (Timestamp, u64);
}

/// Wall-clock + monotonic clock of a running attempt.
#[derive(Debug, Clone, Copy)]
pub struct EventClock {
    started_at: Timestamp,
    origin: Instant,
}

impl EventClock {
    /// Starts the clock at `started_at` (the attempt's wall-clock start).
    pub fn new(started_at: Timestamp) -> Self {
        Self {
            started_at,
            origin: Instant::now(),
        }
    }

    /// Monotonic milliseconds since the clock started.
    pub fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

impl Clock for EventClock {
    fn started_at(&self) -> Timestamp {
        self.started_at
    }

    fn now(&self) -> (Timestamp, u64) {
        let ms = self.elapsed_ms();
        (add_ms(self.started_at, ms), ms)
    }
}

/// Deterministic clock that only advances when told to (tests, replays).
#[derive(Debug)]
pub struct ManualClock {
    started_at: Timestamp,
    elapsed_ms: AtomicU64,
}

impl ManualClock {
    /// Starts the clock at `started_at` with zero elapsed time.
    pub fn new(started_at: Timestamp) -> Self {
        Self {
            started_at,
            elapsed_ms: AtomicU64::new(0),
        }
    }

    /// Advances the clock by `ms` milliseconds and returns the new elapsed
    /// time.
    pub fn advance_ms(&self, ms: u64) -> u64 {
        self.elapsed_ms.fetch_add(ms, Ordering::Relaxed) + ms
    }
}

impl Clock for ManualClock {
    fn started_at(&self) -> Timestamp {
        self.started_at
    }

    fn now(&self) -> (Timestamp, u64) {
        let ms = self.elapsed_ms.load(Ordering::Relaxed);
        (add_ms(self.started_at, ms), ms)
    }
}

/// `ts + ms`, saturating at the representable timestamp range.
fn add_ms(ts: Timestamp, ms: u64) -> Timestamp {
    let ms = i64::try_from(ms).unwrap_or(i64::MAX);
    let target = ts.as_millisecond().saturating_add(ms);
    let (min, max) = (
        Timestamp::MIN.as_millisecond(),
        Timestamp::MAX.as_millisecond(),
    );
    // The clamped value is inside the representable range by construction.
    match Timestamp::from_millisecond(target.clamp(min, max)) {
        Ok(ts) => ts,
        Err(_) if target > 0 => Timestamp::MAX,
        Err(_) => Timestamp::MIN,
    }
}

/// When buffered lines are written to the operating system and `fsync`ed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlushPolicy {
    /// After every appended record (durable per event).
    #[default]
    EveryWrite,
    /// After every `n` records (`n >= 1`).
    EveryN(u64),
    /// When the clock advanced by at least `ms` milliseconds since the last
    /// flush (checked on append).
    EveryMs(u64),
}

/// What opening an existing log recovered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Recovery {
    /// Bytes of the incomplete last line that were truncated away.
    pub truncated_tail_bytes: u64,
    /// Complete committed records present after recovery.
    pub recovered_records: u64,
    /// Sequence of the last committed record after recovery (`0` if none).
    pub last_sequence: u64,
    /// Trailing duplicate records that were truncated away.
    pub duplicate_sequences_dropped: u64,
}

/// State of the bytes after the last committed record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TailState {
    /// The file ends exactly on a committed record boundary.
    Clean,
    /// Bytes after the last committed record that a writer discards on its
    /// next open: a torn last line and/or trailing duplicate records.
    IncompleteTail {
        /// Number of such bytes.
        bytes: u64,
    },
}

/// Inclusive sequence range for [`EventReader::read`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeqRange {
    /// First sequence to return.
    pub from: u64,
    /// Last sequence to return (`None` = unbounded).
    pub to: Option<u64>,
}

impl SeqRange {
    /// Unbounded range starting at `from`.
    pub const fn from(from: u64) -> Self {
        Self { from, to: None }
    }

    /// Bounded range `from..=to`.
    pub const fn upto(from: u64, to: u64) -> Self {
        Self { from, to: Some(to) }
    }
}

/// The single writer of one stream's log file.
pub struct JsonlLog {
    path: PathBuf,
    stream: StreamId,
    writer: BufWriter<File>,
    policy: FlushPolicy,
    last_sequence: u64,
    watermark: u64,
    unflushed: u64,
    last_flush_elapsed_ms: Option<u64>,
    poisoned: bool,
    recovery: Recovery,
}

impl std::fmt::Debug for JsonlLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JsonlLog")
            .field("path", &self.path)
            .field("stream", &self.stream)
            .field("policy", &self.policy)
            .field("last_sequence", &self.last_sequence)
            .field("watermark", &self.watermark)
            .finish_non_exhaustive()
    }
}

impl JsonlLog {
    /// Opens (creating `dir` and the file if needed) the log of `stream`.
    ///
    /// An existing file is scanned as described in the module docs; a torn
    /// tail and trailing duplicates are truncated before the first append.
    /// The returned [`Recovery`] describes what was found. The caller must
    /// be the only writer of this file until the log is dropped.
    pub fn open(dir: &Path, stream: &StreamId) -> Result<(JsonlLog, Recovery), JsonlError> {
        std::fs::create_dir_all(dir).map_err(|source| JsonlError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = stream.path_in(dir);
        let file = OpenOptions::new()
            .read(true)
            .append(true)
            .create(true)
            .open(&path)
            .map_err(|source| JsonlError::io(&path, source))?;
        let file_len = file
            .metadata()
            .map_err(|source| JsonlError::io(&path, source))?
            .len();
        let scan = scan::scan_file(
            &file,
            file_len,
            scan::Scanner::new(&path, Some(*stream)).without_index(),
            &|| false,
        )?
        .ok_or_else(|| JsonlError::Cancelled {
            path: path.to_path_buf(),
        })?;
        // Nothing is modified before the scan has accepted the whole file.
        if scan.committed_len < file_len {
            file.set_len(scan.committed_len)
                .map_err(|source| JsonlError::io(&path, source))?;
            file.sync_data()
                .map_err(|source| JsonlError::io(&path, source))?;
        }
        let recovery = Recovery {
            truncated_tail_bytes: scan
                .exclusions
                .iter()
                .filter(|e| e.reason == TailReason::IncompleteTail)
                .map(|e| e.bytes)
                .sum(),
            recovered_records: scan.records,
            last_sequence: scan.last_sequence,
            duplicate_sequences_dropped: scan
                .exclusions
                .iter()
                .filter(|e| e.reason == TailReason::DuplicateSequence)
                .count() as u64,
        };
        let log = JsonlLog {
            path,
            stream: *stream,
            writer: BufWriter::with_capacity(BUFFER_BYTES, file),
            policy: FlushPolicy::default(),
            last_sequence: scan.last_sequence,
            watermark: scan.last_sequence,
            unflushed: 0,
            last_flush_elapsed_ms: None,
            poisoned: false,
            recovery,
        };
        Ok((log, recovery))
    }

    /// Appends one record: serialises and validates `payload` for `kind`,
    /// stamps it from `clock`, assigns `sequence = last + 1`, writes one
    /// line and flushes according to the policy. Nothing is written when
    /// validation fails. Returns the record as it was written.
    pub fn append(
        &mut self,
        kind: EventKind,
        payload: &impl Serialize,
        clock: &impl Clock,
    ) -> Result<EventEnvelope<serde_json::Value>, JsonlError> {
        self.append_line(kind, payload, clock, false, |_| ())
            .map(|(event, ())| event)
    }

    /// Append and sync an event regardless of flush policy. The digest covers
    /// the exact canonical line including its newline, without reserialising it.
    pub fn append_durable_with_digest(
        &mut self,
        kind: EventKind,
        payload: &impl Serialize,
        clock: &impl Clock,
    ) -> Result<(RawEvent, [u8; 32]), JsonlError> {
        self.append_line(kind, payload, clock, true, |line| {
            Sha256::digest(line).into()
        })
    }

    fn append_line<T>(
        &mut self,
        kind: EventKind,
        payload: &impl Serialize,
        clock: &impl Clock,
        sync: bool,
        proof: impl FnOnce(&[u8]) -> T,
    ) -> Result<(RawEvent, T), JsonlError> {
        if self.poisoned {
            return Err(JsonlError::Poisoned {
                path: self.path.clone(),
            });
        }
        let payload = serde_json::to_value(payload).map_err(|source| JsonlError::Serialize {
            path: self.path.clone(),
            source,
        })?;
        validate_payload(kind, &payload)?;
        let sequence =
            self.last_sequence
                .checked_add(1)
                .ok_or_else(|| JsonlError::SequenceExhausted {
                    path: self.path.clone(),
                })?;
        let (timestamp, elapsed_ms) = clock.now();
        let envelope =
            EventEnvelope::new(self.stream, sequence, timestamp, elapsed_ms, kind, payload);
        let mut line = serde_json::to_vec(&envelope).map_err(|source| JsonlError::Serialize {
            path: self.path.clone(),
            source,
        })?;
        line.push(b'\n');
        if let Err(source) = self.writer.write_all(&line) {
            self.poisoned = true;
            return Err(JsonlError::Io {
                path: self.path.clone(),
                source,
            });
        }
        self.last_sequence = sequence;
        self.unflushed += 1;
        let due = sync
            || match self.policy {
                FlushPolicy::EveryWrite => true,
                FlushPolicy::EveryN(n) => self.unflushed >= n.max(1),
                FlushPolicy::EveryMs(ms) => match self.last_flush_elapsed_ms {
                    None => {
                        self.last_flush_elapsed_ms = Some(elapsed_ms);
                        false
                    }
                    Some(last) => elapsed_ms.saturating_sub(last) >= ms,
                },
            };
        if due {
            self.flush_at(Some(elapsed_ms))?;
        }
        Ok((envelope, proof(&line)))
    }

    /// Replaces the flush policy (applies from the next append).
    pub fn set_flush_policy(&mut self, policy: FlushPolicy) {
        self.policy = policy;
        self.unflushed = 0;
        self.last_flush_elapsed_ms = None;
    }

    /// Writes buffered lines to the operating system and `fsync`s them:
    /// everything appended so far becomes durable and [`Self::watermark`]
    /// reaches [`Self::last_sequence`].
    pub fn flush(&mut self) -> Result<(), JsonlError> {
        if self.poisoned {
            return Err(JsonlError::Poisoned {
                path: self.path.clone(),
            });
        }
        self.flush_at(None)
    }

    fn flush_at(&mut self, elapsed_ms: Option<u64>) -> Result<(), JsonlError> {
        let synced = self
            .writer
            .flush()
            .and_then(|()| self.writer.get_ref().sync_data());
        if let Err(source) = synced {
            self.poisoned = true;
            return Err(JsonlError::Io {
                path: self.path.clone(),
                source,
            });
        }
        self.watermark = self.last_sequence;
        self.unflushed = 0;
        if elapsed_ms.is_some() {
            self.last_flush_elapsed_ms = elapsed_ms;
        }
        Ok(())
    }

    /// Flushes and `fsync`s everything appended so far.
    pub fn close(mut self) -> Result<(), JsonlError> {
        self.flush()
    }

    /// Last sequence that has been flushed and `fsync`ed. Reads and exports
    /// only see records up to here.
    pub fn watermark(&self) -> u64 {
        self.watermark
    }

    /// Last assigned sequence (may be ahead of the watermark).
    pub fn last_sequence(&self) -> u64 {
        self.last_sequence
    }

    /// What the open recovered.
    pub fn recovery(&self) -> &Recovery {
        &self.recovery
    }

    /// Stream this log belongs to.
    pub fn stream_id(&self) -> StreamId {
        self.stream
    }

    /// Path of the log file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Lowercase hex SHA-256 over the complete lines with
    /// `sequence <= upto_sequence` (see module docs). `upto_sequence` must
    /// not exceed the watermark.
    pub fn prefix_digest(&self, upto_sequence: u64) -> Result<String, JsonlError> {
        if upto_sequence > self.watermark {
            return Err(JsonlError::SequenceBeyondWatermark {
                path: self.path.clone(),
                requested: upto_sequence,
                watermark: self.watermark,
            });
        }
        let mut file = self.writer.get_ref();
        file.seek(SeekFrom::Start(0))
            .map_err(|source| JsonlError::io(&self.path, source))?;
        let mut reader = BufReader::with_capacity(BUFFER_BYTES, file);
        scan::digest_prefix(&mut reader, &self.path, upto_sequence, u64::MAX)
    }

    /// Digest of every record up to the current watermark.
    pub fn full_digest(&self) -> Result<String, JsonlError> {
        self.prefix_digest(self.watermark)
    }
}

/// An export reads one captured, committed prefix from an already opened
/// descriptor. Unlike the live reader it never refreshes or reopens the path.
pub(crate) struct ExportSnapshot {
    file: File,
    path: PathBuf,
    captured_len: u64,
    pub(crate) scan: scan::Scan,
}

impl ExportSnapshot {
    pub(crate) fn capture(
        mut file: File,
        path: &Path,
        stream: StreamId,
        captured_len: u64,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Self, JsonlError> {
        let scan = scan::scan_file(
            &file,
            captured_len,
            scan::Scanner::for_snapshot(path, stream),
            cancelled,
        )?
        .ok_or_else(|| JsonlError::Cancelled {
            path: path.to_path_buf(),
        })?;
        file.rewind()
            .map_err(|source| JsonlError::io(path, source))?;
        Ok(Self {
            file,
            path: path.to_path_buf(),
            captured_len,
            scan,
        })
    }

    pub(crate) fn read(&mut self) -> SnapshotRecords<'_> {
        SnapshotRecords {
            reader: BufReader::with_capacity(
                BUFFER_BYTES,
                (&mut self.file).take(self.scan.committed_len),
            ),
            path: &self.path,
            scan: &self.scan,
            buf: Vec::new(),
            digest: Sha256::new(),
            line: 0,
            offset: 0,
        }
    }

    pub(crate) fn changed_length(&self) -> Result<bool, JsonlError> {
        let len = self
            .file
            .metadata()
            .map_err(|source| JsonlError::io(&self.path, source))?
            .len();
        if len < self.scan.committed_len {
            return Err(JsonlError::SourceShrank {
                path: self.path.clone(),
                committed: self.scan.committed_len,
            });
        }
        Ok(len != self.captured_len)
    }
}

pub(crate) struct SnapshotRecords<'a> {
    reader: BufReader<Take<&'a mut File>>,
    path: &'a Path,
    scan: &'a scan::Scan,
    buf: Vec<u8>,
    digest: Sha256,
    line: u64,
    offset: u64,
}

impl SnapshotRecords<'_> {
    pub(crate) fn next(&mut self) -> Result<Option<RawEvent>, JsonlError> {
        if self.offset == self.scan.committed_len {
            let actual: [u8; 32] = std::mem::take(&mut self.digest).finalize().into();
            if self.scan.prefix_digest != Some(actual) {
                return Err(JsonlError::io(
                    self.path,
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "committed JSONL prefix changed",
                    ),
                ));
            }
            return Ok(None);
        }
        self.buf.clear();
        let size = scan::read_line(
            &mut self.reader,
            &mut self.buf,
            self.path,
            Some(scan::MAX_SNAPSHOT_LINE_BYTES),
        )?;
        if self.buf.last() != Some(&b'\n') {
            return Err(JsonlError::SourceShrank {
                path: self.path.to_path_buf(),
                committed: self.scan.committed_len,
            });
        }
        self.line += 1;
        let event = scan::parse_record(&self.buf, self.path, self.line, self.offset)?;
        self.digest.update(&self.buf);
        self.offset += size as u64;
        Ok(Some(event))
    }
}

/// Visit a checkpoint's committed stream prefix from an already opened descriptor.
///
/// Capture the file length and enforce the caller's byte cap before calling.
/// The returned SHA-256 covers only the requested prefix, including newlines.
/// A caller must discard results collected by `visit` if validation fails.
pub fn visit_checkpoint_prefix(
    file: File,
    path: &Path,
    stream: StreamId,
    watermark: u64,
    captured_len: u64,
    mut visit: impl FnMut(RawEvent),
) -> Result<[u8; 32], JsonlError> {
    visit_checkpoint_prefix_hashed(file, path, stream, watermark, captured_len, |event, _| {
        visit(event)
    })
}

/// Like [`visit_checkpoint_prefix`], with the exact source line including its
/// newline delivered to the visitor. The bytes are borrowed for this call only.
pub fn visit_checkpoint_prefix_hashed(
    file: File,
    path: &Path,
    stream: StreamId,
    watermark: u64,
    captured_len: u64,
    mut visit: impl FnMut(RawEvent, &[u8]),
) -> Result<[u8; 32], JsonlError> {
    let mut snapshot = ExportSnapshot::capture(file, path, stream, captured_len, &mut || false)?;
    if watermark > snapshot.scan.last_sequence {
        return Err(JsonlError::SequenceBeyondWatermark {
            path: path.to_path_buf(),
            requested: watermark,
            watermark: snapshot.scan.last_sequence,
        });
    }
    let mut prefix = (watermark == 0).then(|| Sha256::digest([]).into());
    let mut records = snapshot.read();
    while let Some(event) = records.next()? {
        if event.sequence == watermark {
            prefix = Some(records.digest.clone().finalize().into());
        }
        if event.sequence <= watermark {
            visit(event, &records.buf);
        }
    }
    prefix.ok_or_else(|| {
        JsonlError::io(
            path,
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "checkpoint watermark is absent from the committed stream",
            ),
        )
    })
}

struct ReaderState {
    file: File,
    expected: Option<StreamId>,
    identity: Option<(Uuid, Uuid)>,
    index: Vec<scan::LineIndex>,
    committed_len: u64,
    last_sequence: u64,
    exclusions: Vec<TailExclusion>,
}

/// Read-only view of a log file, independent of any writer.
pub struct EventReader {
    path: PathBuf,
    state: Mutex<ReaderState>,
}

impl EventReader {
    /// Opens `path` read-only and scans it. Every complete line must be a
    /// valid record of one run/attempt with strictly increasing sequences;
    /// otherwise the open fails.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, JsonlError> {
        Self::open_expected(path.into(), None)
    }

    /// Like [`Self::open`] but additionally checks that every record belongs
    /// to `stream`'s run and attempt.
    pub fn open_stream(path: impl Into<PathBuf>, stream: StreamId) -> Result<Self, JsonlError> {
        Self::open_expected(path.into(), Some(stream))
    }

    fn open_expected(path: PathBuf, expected: Option<StreamId>) -> Result<Self, JsonlError> {
        let file = File::open(&path).map_err(|source| JsonlError::io(&path, source))?;
        let file_len = file
            .metadata()
            .map_err(|source| JsonlError::io(&path, source))?
            .len();
        let scan = scan::scan_file(
            &file,
            file_len,
            scan::Scanner::new(&path, expected),
            &|| false,
        )?
        .ok_or_else(|| JsonlError::Cancelled {
            path: path.to_path_buf(),
        })?;
        let state = ReaderState {
            file,
            expected,
            identity: scan.identity,
            index: scan.index,
            committed_len: scan.committed_len,
            last_sequence: scan.last_sequence,
            exclusions: scan.exclusions,
        };
        Ok(Self {
            path,
            state: Mutex::new(state),
        })
    }

    fn lock(&self) -> Result<MutexGuard<'_, ReaderState>, JsonlError> {
        self.state.lock().map_err(|_| JsonlError::ReaderPoisoned {
            path: self.path.clone(),
        })
    }

    /// Path of the log file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// `(run_id, attempt_id)` of the records (`None` for an empty file),
    /// after refreshing the tail.
    pub fn identity(&self) -> Result<Option<(Uuid, Uuid)>, JsonlError> {
        let mut state = self.lock()?;
        refresh(&self.path, &mut state)?;
        Ok(state.identity)
    }

    /// Last committed sequence known to the reader (`0` for an empty file).
    ///
    /// This is the value as of the last refresh (the open or any fallible
    /// call such as [`Self::read`]); it does not rescan the file, so it
    /// never fails and never hides corruption that appeared since.
    pub fn last_sequence(&self) -> u64 {
        self.lock().map_or(0, |state| state.last_sequence)
    }

    /// [`Self::last_sequence`] after refreshing the tail; fails when the
    /// newly appended bytes are corrupt.
    pub fn last_sequence_result(&self) -> Result<u64, JsonlError> {
        let mut state = self.lock()?;
        refresh(&self.path, &mut state)?;
        Ok(state.last_sequence)
    }

    /// [`Self::tail_state_result`] as of the last refresh.
    pub fn tail_state(&self) -> TailState {
        self.lock()
            .map_or(TailState::Clean, |state| tail_state_of(&state))
    }

    /// State of the bytes after the last committed record, after
    /// refreshing the tail.
    pub fn tail_state_result(&self) -> Result<TailState, JsonlError> {
        let mut state = self.lock()?;
        refresh(&self.path, &mut state)?;
        Ok(tail_state_of(&state))
    }

    /// Excluded tail records in file order, after refreshing the tail.
    pub fn tail_exclusions(&self) -> Result<Vec<TailExclusion>, JsonlError> {
        let mut state = self.lock()?;
        refresh(&self.path, &mut state)?;
        Ok(state.exclusions.clone())
    }

    /// Byte length of the committed region, after refreshing the tail.
    pub fn committed_len(&self) -> Result<u64, JsonlError> {
        let mut state = self.lock()?;
        refresh(&self.path, &mut state)?;
        Ok(state.committed_len)
    }

    /// Reads up to `limit` committed records with `from <= sequence <= to`,
    /// in sequence order, after refreshing the tail.
    pub fn read(&self, range: SeqRange, limit: usize) -> Result<Vec<RawEvent>, JsonlError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let lines: Vec<scan::LineIndex> = {
            let mut state = self.lock()?;
            refresh(&self.path, &mut state)?;
            let start = state.index.partition_point(|l| l.sequence < range.from);
            let end = match range.to {
                Some(to) => start + state.index[start..].partition_point(|l| l.sequence <= to),
                None => state.index.len(),
            };
            state.index[start..end]
                .iter()
                .take(limit)
                .copied()
                .collect()
        };
        self.read_lines(&lines)
    }

    /// Reads up to `limit` committed records with `sequence > sequence`.
    pub fn read_after(&self, sequence: u64, limit: usize) -> Result<Vec<RawEvent>, JsonlError> {
        match sequence.checked_add(1) {
            Some(from) => self.read(SeqRange::from(from), limit),
            None => Ok(Vec::new()),
        }
    }

    /// Iterates over all committed records present when the iterator is
    /// created, streaming with bounded memory. The first error ends the
    /// iteration.
    pub fn iter(&self) -> EventIter {
        let setup = self
            .snapshot()
            .map(|(file, remaining)| (BufReader::with_capacity(BUFFER_BYTES, file), remaining));
        let (reader, remaining, pending_error) = match setup {
            Ok((reader, remaining)) => (Some(reader), remaining, None),
            Err(e) => (None, 0, Some(e)),
        };
        EventIter {
            reader,
            pending_error,
            buf: Vec::new(),
            path: self.path.clone(),
            line_no: 0,
            offset: 0,
            remaining,
            finished: false,
        }
    }

    /// Min-max preserving downsampling of a numeric metric column over the
    /// `train_step` records, returning the selected records in sequence
    /// order.
    ///
    /// `field` is a metric column name ([`crate::events::METRIC_COLUMNS`]).
    /// Records with no value for the field are gaps. With at most
    /// `max_points` records every record is kept; otherwise the records are
    /// split into `max_points / 2` near-equal buckets and each bucket
    /// contributes the record with the smallest and the one with the largest
    /// value (first minimum, last maximum, one record if both coincide), so
    /// the result never exceeds `max_points` records and contains the global
    /// minimum and maximum. A bucket whose records all lack the value
    /// contributes its first record, whose field is `null`/absent: the gap
    /// is kept as a `None` point instead of being bridged.
    pub fn downsample(&self, field: &str, max_points: usize) -> Result<Vec<RawEvent>, JsonlError> {
        let Some(spec) = metric_column(field) else {
            return Err(crate::events::EventError::UnknownColumn(field.to_owned()).into());
        };
        if spec.ty == MetricType::Utf8 {
            return Err(JsonlError::NotNumericField {
                field: field.to_owned(),
            });
        }
        if max_points < 2 {
            return Err(JsonlError::InvalidMaxPoints(max_points));
        }
        let (mut file, committed_len) = self.snapshot()?;
        let mut reader = BufReader::with_capacity(BUFFER_BYTES, &mut file);
        let mut candidates: Vec<(scan::LineIndex, Option<f64>)> = Vec::new();
        let mut buf = Vec::new();
        let mut offset = 0u64;
        let mut ordinal = 0u64;
        while offset < committed_len {
            buf.clear();
            let n = reader
                .read_until(b'\n', &mut buf)
                .map_err(|source| JsonlError::io(&self.path, source))?;
            if n == 0 || buf.last() != Some(&b'\n') {
                break;
            }
            ordinal += 1;
            let event = scan::parse_record(&buf, &self.path, ordinal, offset)?;
            if event.kind == EventKind::TrainStep {
                let value = extract_metric(EventKind::TrainStep, &event.payload, field)?
                    .and_then(|v| v.as_f64());
                candidates.push((
                    scan::LineIndex {
                        offset,
                        len: n as u64,
                        sequence: event.sequence,
                        ordinal,
                    },
                    value,
                ));
            }
            offset += n as u64;
        }
        let selected = select_min_max(&candidates, max_points);
        self.read_lines(&selected)
    }

    /// Lowercase hex SHA-256 over the committed lines with
    /// `sequence <= upto_sequence` (see module docs), after refreshing the
    /// tail.
    pub fn prefix_digest(&self, upto_sequence: u64) -> Result<String, JsonlError> {
        let mut state = self.lock()?;
        refresh(&self.path, &mut state)?;
        if upto_sequence > state.last_sequence {
            return Err(JsonlError::SequenceBeyondWatermark {
                path: self.path.clone(),
                requested: upto_sequence,
                watermark: state.last_sequence,
            });
        }
        let end = state.committed_len;
        drop(state);
        self.digest_with(end, upto_sequence)
    }

    /// Digest of every committed record in the file.
    pub fn full_digest(&self) -> Result<String, JsonlError> {
        let mut state = self.lock()?;
        refresh(&self.path, &mut state)?;
        let (end, upto) = (state.committed_len, state.last_sequence);
        drop(state);
        self.digest_with(end, upto)
    }

    /// Refreshes the tail, then opens an independent read handle together
    /// with the committed length of the refreshed snapshot.
    fn snapshot(&self) -> Result<(File, u64), JsonlError> {
        let committed_len = {
            let mut state = self.lock()?;
            refresh(&self.path, &mut state)?;
            state.committed_len
        };
        let file = File::open(&self.path).map_err(|source| JsonlError::io(&self.path, source))?;
        Ok((file, committed_len))
    }

    fn digest_with(&self, end: u64, upto: u64) -> Result<String, JsonlError> {
        let mut file =
            File::open(&self.path).map_err(|source| JsonlError::io(&self.path, source))?;
        let mut reader = BufReader::with_capacity(BUFFER_BYTES, &mut file);
        scan::digest_prefix(&mut reader, &self.path, upto, end)
    }

    fn read_lines(&self, lines: &[scan::LineIndex]) -> Result<Vec<RawEvent>, JsonlError> {
        if lines.is_empty() {
            return Ok(Vec::new());
        }
        let first_ordinal = lines[0].ordinal;
        let mut file =
            File::open(&self.path).map_err(|source| JsonlError::io(&self.path, source))?;
        let mut buf = Vec::new();
        let mut out = Vec::with_capacity(lines.len());
        for (i, line) in lines.iter().enumerate() {
            scan::read_at(&mut file, line.offset, line.len, &mut buf, &self.path)?;
            out.push(scan::parse_record(
                &buf,
                &self.path,
                first_ordinal + i as u64,
                line.offset,
            )?);
        }
        Ok(out)
    }
}

impl StreamKind {
    /// Stream kind for a log file name (`metrics.jsonl`, …).
    pub fn from_file_name(name: &str) -> Option<StreamKind> {
        StreamKind::ALL.into_iter().find(|k| k.file_name() == name)
    }
}

/// Min-max preserving bucket selection; see [`EventReader::downsample`].
fn select_min_max(
    candidates: &[(scan::LineIndex, Option<f64>)],
    max_points: usize,
) -> Vec<scan::LineIndex> {
    let n = candidates.len();
    if n <= max_points {
        return candidates.iter().map(|(l, _)| *l).collect();
    }
    let buckets = max_points / 2;
    let mut selected: Vec<scan::LineIndex> = Vec::with_capacity(max_points);
    for b in 0..buckets {
        // Near-equal bucket sizes; a non-empty bucket has at least one record.
        let bucket = &candidates[b * n / buckets..(b + 1) * n / buckets];
        let mut min: Option<(usize, f64)> = None;
        let mut max: Option<(usize, f64)> = None;
        for (i, (_, value)) in bucket.iter().enumerate() {
            let Some(v) = value else { continue };
            if min.is_none_or(|(_, m)| *v < m) {
                min = Some((i, *v));
            }
            if max.is_none_or(|(_, m)| *v >= m) {
                max = Some((i, *v));
            }
        }
        let mut picks: Vec<usize> = match (min, max) {
            (Some(min), Some(max)) => vec![min.0, max.0],
            // Every record lacks the value: keep the gap as a null point.
            _ => vec![0],
        };
        picks.sort_unstable();
        picks.dedup();
        let mut previous: Option<u64> = selected.last().map(|l| l.sequence);
        for i in picks {
            let line = bucket[i].0;
            if previous != Some(line.sequence) {
                selected.push(line);
                previous = Some(line.sequence);
            }
        }
    }
    selected
}

fn tail_state_of(state: &ReaderState) -> TailState {
    let bytes: u64 = state.exclusions.iter().map(|e| e.bytes).sum();
    if bytes == 0 {
        TailState::Clean
    } else {
        TailState::IncompleteTail { bytes }
    }
}

/// Re-scans the bytes appended since the last call.
fn refresh(path: &Path, state: &mut ReaderState) -> Result<(), JsonlError> {
    let len = state
        .file
        .metadata()
        .map_err(|source| JsonlError::io(path, source))?
        .len();
    if len < state.committed_len {
        return Err(JsonlError::SourceShrank {
            path: path.to_path_buf(),
            committed: state.committed_len,
        });
    }
    if len == state.committed_len {
        return Ok(());
    }
    state
        .file
        .seek(SeekFrom::Start(state.committed_len))
        .map_err(|source| JsonlError::io(path, source))?;
    let scanner = scan::Scanner::resume(
        path,
        state.expected,
        state.identity,
        state.committed_len,
        state.last_sequence,
        state.index.len() as u64,
    );
    let scan = scan::scan_file(&state.file, len, scanner, &|| false)?.ok_or_else(|| {
        JsonlError::Cancelled {
            path: path.to_path_buf(),
        }
    })?;
    // The scanner returns only the lines scanned since the last call; the
    // committed prefix keeps its existing index entries.
    state.index.extend(scan.index);
    state.committed_len = scan.committed_len;
    state.last_sequence = scan.last_sequence;
    state.identity = scan.identity;
    state.exclusions = scan.exclusions;
    Ok(())
}

/// Streaming iterator over the committed records of a file snapshot.
pub struct EventIter {
    reader: Option<BufReader<File>>,
    pending_error: Option<JsonlError>,
    buf: Vec<u8>,
    path: PathBuf,
    line_no: u64,
    offset: u64,
    remaining: u64,
    finished: bool,
}

impl EventIter {
    /// Path being iterated.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Iterator for EventIter {
    type Item = Result<RawEvent, JsonlError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        if let Some(e) = self.pending_error.take() {
            self.finished = true;
            return Some(Err(e));
        }
        let Some(reader) = self.reader.as_mut() else {
            self.finished = true;
            return None;
        };
        if self.offset >= self.remaining {
            self.finished = true;
            return None;
        }
        self.buf.clear();
        let n = match reader.read_until(b'\n', &mut self.buf) {
            Ok(n) => n,
            Err(source) => {
                self.finished = true;
                return Some(Err(JsonlError::io(&self.path, source)));
            }
        };
        if n == 0 || self.buf.last() != Some(&b'\n') || self.offset + n as u64 > self.remaining {
            self.finished = true;
            return None;
        }
        self.line_no += 1;
        let parsed = scan::parse_record(&self.buf, &self.path, self.line_no, self.offset);
        self.offset += n as u64;
        match parsed {
            Ok(event) => Some(Ok(event)),
            Err(e) => {
                self.finished = true;
                Some(Err(e))
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    #![allow(clippy::unwrap_used, clippy::expect_used, missing_docs)]

    use super::*;
    use crate::events::train_step_fixture;

    /// Stream identifier for tests (`n` distinguishes streams).
    pub(crate) fn test_stream(n: u128, stream: StreamKind) -> StreamId {
        StreamId::new(
            Uuid::from_u128(0xa000 + n),
            Uuid::from_u128(0xb000 + n),
            stream,
        )
    }

    /// Wall-clock start used by the test clocks.
    pub(crate) fn test_start() -> Timestamp {
        "2026-11-30T19:00:00Z".parse().unwrap()
    }

    /// Appends `n` deterministic `train_step` records with a manual clock and
    /// returns the log's last sequence (its watermark, well defined for `n = 0`).
    pub(crate) fn append_train_steps(log: &mut JsonlLog, clock: &ManualClock, n: u64) -> u64 {
        for step in 0..n {
            let mut payload = train_step_fixture(step);
            payload.grad_norm_before_clip = Some(1.0 + (step % 17) as f64 / 10.0);
            payload.tokens_per_s = Some(1000.0 + (step % 5) as f64);
            log.append(EventKind::TrainStep, &payload, clock).unwrap();
            clock.advance_ms(100);
        }
        log.last_sequence()
    }

    /// Reads a file's bytes.
    pub(crate) fn read_bytes(path: &Path) -> Vec<u8> {
        std::fs::read(path).unwrap()
    }

    /// Splits file bytes into lines (without newlines); a trailing incomplete
    /// line is kept as the last element.
    pub(crate) fn split_lines(bytes: &[u8]) -> Vec<String> {
        bytes
            .split(|b| *b == b'\n')
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8(s.to_vec()).unwrap())
            .collect()
    }

    /// Lowers the result of `JsonlLog::open` for tests.
    pub(crate) fn open_log(dir: &Path, stream: &StreamId) -> (JsonlLog, Recovery) {
        JsonlLog::open(dir, stream).unwrap()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use std::thread;
    use std::time::Duration;

    use proptest::prelude::*;
    use sha2::{Digest, Sha256};

    use super::test_support::*;
    use super::*;
    use crate::events::{LifecyclePayload, train_step_fixture};

    fn sha256(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    fn sequences(events: &[RawEvent]) -> Vec<u64> {
        events.iter().map(|e| e.sequence).collect()
    }

    #[test]
    fn append_assigns_sequences_and_stamps_from_the_clock() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let (mut log, recovery) = open_log(dir.path(), &stream);
        assert_eq!(recovery, Recovery::default());
        assert_eq!(log.path(), stream.path_in(dir.path()).as_path());
        assert_eq!(log.stream_id(), stream);
        let clock = ManualClock::new(test_start());

        let first = log
            .append(
                EventKind::Lifecycle,
                &LifecyclePayload::new("started"),
                &clock,
            )
            .unwrap();
        assert_eq!(first.sequence, 1);
        assert_eq!(first.elapsed_ms, 0);
        assert_eq!(first.timestamp, test_start());
        clock.advance_ms(1500);
        let second = log
            .append(EventKind::TrainStep, &train_step_fixture(0), &clock)
            .unwrap();
        assert_eq!(second.sequence, 2);
        assert_eq!(second.elapsed_ms, 1500);
        assert_eq!(
            second.timestamp.as_millisecond(),
            test_start().as_millisecond() + 1500,
            "UTC and elapsed time advance together"
        );
        assert_eq!(second.run_id, stream.run_id);
        assert_eq!(log.last_sequence(), 2);
        assert_eq!(log.watermark(), 2);

        let lines = split_lines(&read_bytes(log.path()));
        assert_eq!(lines.len(), 2);
        let parsed: Vec<RawEvent> = lines
            .iter()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(sequences(&parsed), vec![1, 2]);
        assert_eq!(parsed[1].payload, second.payload);
        assert!(lines[0].contains("\"kind\":\"lifecycle\""));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn durable_line_digest_matches_checkpoint_visitor_under_buffered_policy() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let (mut log, _) = open_log(dir.path(), &stream);
        let clock = ManualClock::new(test_start());
        log.set_flush_policy(FlushPolicy::EveryN(100));
        let (event, expected) = log
            .append_durable_with_digest(EventKind::TrainStep, &train_step_fixture(9), &clock)
            .unwrap();
        assert_eq!(
            log.watermark(),
            event.sequence,
            "receipt event must be durable before its ACK"
        );
        let prefix_bytes = read_bytes(log.path());
        assert_eq!(
            expected,
            <[u8; 32]>::from(Sha256::digest(&prefix_bytes)),
            "hash exact bytes including the newline"
        );
        log.append(EventKind::TrainStep, &train_step_fixture(10), &clock)
            .unwrap();
        log.flush().unwrap();
        let file = File::open(log.path()).unwrap();
        let len = file.metadata().unwrap().len();
        let mut visited = Vec::new();
        let actual = visit_checkpoint_prefix_hashed(
            file,
            log.path(),
            stream,
            event.sequence,
            len,
            |event, line| {
                visited.push((event.sequence, <[u8; 32]>::from(Sha256::digest(line))));
            },
        )
        .unwrap();
        assert_eq!(
            actual, expected,
            "later appended records must not change a pinned digest"
        );
        assert_eq!(
            visited,
            [(event.sequence, expected)],
            "no unpinned line may enter the receipt join"
        );
    }

    #[test]
    fn invalid_payload_is_not_written() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let (mut log, _) = open_log(dir.path(), &stream);
        let clock = ManualClock::new(test_start());
        let bad = serde_json::json!({"valid_tokens": 4, "train_ce_nats": 1.0});
        let err = log.append(EventKind::TrainStep, &bad, &clock).unwrap_err();
        assert!(matches!(
            err,
            JsonlError::Event(crate::events::EventError::InvalidPayload { .. })
        ));
        assert!(
            log.append(EventKind::TrainStep, &serde_json::json!("NaN"), &clock)
                .is_err()
        );
        assert!(read_bytes(log.path()).is_empty());
        assert_eq!(log.last_sequence(), 0);
        let next = log
            .append(EventKind::TrainStep, &train_step_fixture(0), &clock)
            .unwrap();
        assert_eq!(next.sequence, 1);
    }

    #[test]
    fn reopen_recovers_a_truncated_tail() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let path = stream.path_in(dir.path());
        let clock = ManualClock::new(test_start());
        {
            let (mut log, _) = open_log(dir.path(), &stream);
            append_train_steps(&mut log, &clock, 5);
            log.close().unwrap();
        }
        let intact = read_bytes(&path);
        let torn = b"{\"schema_version\":1,\"run_id\":\"aaaa";
        {
            use std::io::Write;
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            f.write_all(torn).unwrap();
        }
        let (mut log, recovery) = open_log(dir.path(), &stream);
        assert_eq!(
            recovery,
            Recovery {
                truncated_tail_bytes: torn.len() as u64,
                recovered_records: 5,
                last_sequence: 5,
                duplicate_sequences_dropped: 0,
            }
        );
        assert_eq!(log.recovery(), &recovery);
        assert_eq!(read_bytes(&path), intact);
        assert_eq!(log.watermark(), 5);
        let next = log
            .append(EventKind::TrainStep, &train_step_fixture(5), &clock)
            .unwrap();
        assert_eq!(next.sequence, 6);
        assert_eq!(split_lines(&read_bytes(&path)).len(), 6);
    }

    #[test]
    fn middle_corruption_is_rejected_without_modification() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let path = stream.path_in(dir.path());
        let clock = ManualClock::new(test_start());
        {
            let (mut log, _) = open_log(dir.path(), &stream);
            append_train_steps(&mut log, &clock, 5);
        }
        let mut bytes = read_bytes(&path);
        let lines = split_lines(&bytes);
        // Replace the third line with malformed JSON of the same length.
        let third = lines[2].clone();
        let garbage = format!("{{\"broken\":{}", " ".repeat(third.len() - 10));
        let start = bytes
            .windows(third.len())
            .position(|w| w == third.as_bytes())
            .unwrap();
        bytes.splice(start..start + third.len(), garbage.bytes());
        std::fs::write(&path, &bytes).unwrap();

        let err = JsonlLog::open(dir.path(), &stream).unwrap_err();
        match err {
            JsonlError::CorruptRecord { line, reason, .. } => {
                assert_eq!(line, 3);
                // Serde's wording for truncated JSON is not part of the
                // contract; the file line number and untouched bytes are.
                assert!(!reason.is_empty(), "corruption reason must be reported");
            }
            other => panic!("unexpected error: {other}"),
        }
        assert_eq!(read_bytes(&path), bytes, "file must be left untouched");

        // A complete line that parses but fails validation names its sequence.
        let mut value: serde_json::Value = serde_json::from_str(&lines[2]).unwrap();
        value["payload"]
            .as_object_mut()
            .unwrap()
            .remove("optimizer_step");
        let mut replaced = serde_json::to_string(&value).unwrap();
        replaced.push('\n');
        let mut bytes2 = read_bytes(&path);
        let garbage_line = garbage + "\n";
        let pos = bytes2
            .windows(garbage_line.len())
            .position(|w| w == garbage_line.as_bytes())
            .unwrap();
        bytes2.splice(pos..pos + garbage_line.len(), replaced.bytes());
        std::fs::write(&path, &bytes2).unwrap();
        let err = JsonlLog::open(dir.path(), &stream).unwrap_err();
        assert_eq!(err.sequence(), Some(3));
        assert!(err.to_string().contains("optimizer_step"), "{err}");
        assert!(matches!(
            EventReader::open(&path),
            Err(JsonlError::CorruptRecord {
                sequence: Some(3),
                ..
            })
        ));
    }

    #[test]
    fn trailing_duplicates_are_dropped_but_middle_duplicates_fail() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let path = stream.path_in(dir.path());
        let clock = ManualClock::new(test_start());
        {
            let (mut log, _) = open_log(dir.path(), &stream);
            append_train_steps(&mut log, &clock, 5);
        }
        let lines = split_lines(&read_bytes(&path));
        let committed = read_bytes(&path);

        // 1..5 followed by stale copies of 3 and 4: trailing duplicates.
        let mut stale = committed.clone();
        stale.extend_from_slice(lines[2].as_bytes());
        stale.push(b'\n');
        stale.extend_from_slice(lines[3].as_bytes());
        stale.push(b'\n');
        let torn_tail = b"{\"schema_version\":1,\"run";
        stale.extend_from_slice(torn_tail); // and a torn tail after them
        std::fs::write(&path, &stale).unwrap();
        let (mut log, recovery) = open_log(dir.path(), &stream);
        assert_eq!(
            recovery,
            Recovery {
                truncated_tail_bytes: torn_tail.len() as u64,
                recovered_records: 5,
                last_sequence: 5,
                duplicate_sequences_dropped: 2,
            }
        );
        assert_eq!(read_bytes(&path), committed);
        assert_eq!(
            log.append(EventKind::TrainStep, &train_step_fixture(5), &clock)
                .unwrap()
                .sequence,
            6
        );
        drop(log);

        // 1..5, a duplicate 3, then a record that increases: corruption.
        let mut middle = committed.clone();
        middle.extend_from_slice(lines[2].as_bytes());
        middle.push(b'\n');
        let mut six: serde_json::Value = serde_json::from_str(&lines[4]).unwrap();
        six["sequence"] = serde_json::json!(6);
        six["payload"]["optimizer_step"] = serde_json::json!(5);
        middle.extend_from_slice(serde_json::to_string(&six).unwrap().as_bytes());
        middle.push(b'\n');
        std::fs::write(&path, &middle).unwrap();
        let err = JsonlLog::open(dir.path(), &stream).unwrap_err();
        assert!(
            matches!(
                err,
                JsonlError::SequenceNotIncreasing {
                    sequence: 6,
                    previous: 5,
                    ..
                }
            ),
            "{err}"
        );
        assert_eq!(read_bytes(&path), middle, "file must be left untouched");
        assert!(EventReader::open(&path).is_err());

        // A reader reports trailing duplicates without consuming them.
        std::fs::write(&path, &stale).unwrap();
        let reader = EventReader::open(&path).unwrap();
        assert_eq!(reader.last_sequence_result().unwrap(), 5);
        assert_eq!(
            reader.tail_state_result().unwrap(),
            TailState::IncompleteTail {
                bytes: lines[2].len() as u64
                    + 1
                    + lines[3].len() as u64
                    + 1
                    + torn_tail.len() as u64
            }
        );
        let exclusions = reader.tail_exclusions().unwrap();
        assert_eq!(exclusions.len(), 3);
        assert_eq!(
            (exclusions[0].sequence, exclusions[0].reason),
            (Some(3), TailReason::DuplicateSequence)
        );
        assert_eq!(
            (exclusions[1].sequence, exclusions[1].reason),
            (Some(4), TailReason::DuplicateSequence)
        );
        assert_eq!(
            (exclusions[2].sequence, exclusions[2].reason),
            (None, TailReason::IncompleteTail)
        );
        assert_eq!(read_bytes(&path), stale);
        assert_eq!(
            sequences(&reader.read(SeqRange::from(1), 100).unwrap()),
            vec![1, 2, 3, 4, 5]
        );
    }

    #[test]
    fn prefix_digest_is_the_sha256_of_the_prefix_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let clock = ManualClock::new(test_start());
        let (mut log, _) = open_log(dir.path(), &stream);
        append_train_steps(&mut log, &clock, 5);
        let bytes = read_bytes(log.path());
        let lines = split_lines(&bytes);
        let prefix3: Vec<u8> = lines[..3]
            .iter()
            .flat_map(|l| [l.as_bytes(), b"\n"].concat())
            .collect();
        let full: Vec<u8> = lines
            .iter()
            .flat_map(|l| [l.as_bytes(), b"\n"].concat())
            .collect();
        assert_eq!(log.prefix_digest(3).unwrap(), sha256(&prefix3));
        assert_eq!(log.prefix_digest(5).unwrap(), sha256(&full));
        assert_eq!(log.full_digest().unwrap(), sha256(&full));
        assert!(matches!(
            log.prefix_digest(6).unwrap_err(),
            JsonlError::SequenceBeyondWatermark {
                requested: 6,
                watermark: 5,
                ..
            }
        ));

        let reader = EventReader::open(log.path()).unwrap();
        assert_eq!(reader.prefix_digest(3).unwrap(), sha256(&prefix3));
        assert_eq!(reader.full_digest().unwrap(), sha256(&full));
        assert!(matches!(
            reader.prefix_digest(6).unwrap_err(),
            JsonlError::SequenceBeyondWatermark {
                requested: 6,
                watermark: 5,
                ..
            }
        ));
    }

    #[test]
    fn flush_policies_bound_the_watermark() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let (mut log, _) = open_log(dir.path(), &stream);
        let clock = ManualClock::new(test_start());
        log.set_flush_policy(FlushPolicy::EveryN(3));
        append_train_steps(&mut log, &clock, 2);
        assert_eq!(log.watermark(), 0);
        assert_eq!(log.last_sequence(), 2);
        append_train_steps(&mut log, &clock, 1);
        assert_eq!(log.watermark(), 3);
        assert!(matches!(
            log.prefix_digest(4),
            Err(JsonlError::SequenceBeyondWatermark { .. })
        ));

        log.set_flush_policy(FlushPolicy::EveryMs(1000));
        append_train_steps(&mut log, &clock, 1);
        assert_eq!(log.watermark(), 3, "first append anchors the interval");
        clock.advance_ms(500);
        append_train_steps(&mut log, &clock, 1);
        assert_eq!(log.watermark(), 3);
        clock.advance_ms(600);
        append_train_steps(&mut log, &clock, 1);
        assert_eq!(log.watermark(), 6, "1100 ms since the anchor");
        log.set_flush_policy(FlushPolicy::EveryN(0));
        append_train_steps(&mut log, &clock, 1);
        assert_eq!(log.watermark(), 7, "EveryN(0) behaves like every write");
        log.flush().unwrap();
        assert_eq!(log.watermark(), log.last_sequence());
        assert_eq!(split_lines(&read_bytes(log.path())).len(), 7);
    }

    #[test]
    fn reader_pages_and_iterates_a_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let clock = ManualClock::new(test_start());
        let path = stream.path_in(dir.path());
        {
            let (mut log, _) = open_log(dir.path(), &stream);
            append_train_steps(&mut log, &clock, 10);
        }
        let reader = EventReader::open(&path).unwrap();
        assert_eq!(reader.path(), path.as_path());
        assert_eq!(
            reader.identity().unwrap(),
            Some((stream.run_id, stream.attempt_id))
        );
        assert_eq!(reader.tail_state(), TailState::Clean);
        assert_eq!(reader.last_sequence(), 10);
        assert_eq!(
            sequences(&reader.read(SeqRange::upto(3, 5), 2).unwrap()),
            vec![3, 4]
        );
        assert_eq!(
            sequences(&reader.read(SeqRange::upto(3, 5), 10).unwrap()),
            vec![3, 4, 5]
        );
        assert_eq!(
            sequences(&reader.read(SeqRange::from(8), 100).unwrap()),
            vec![8, 9, 10]
        );
        assert_eq!(
            sequences(&reader.read(SeqRange::from(0), 100).unwrap()),
            (1..=10).collect::<Vec<_>>()
        );
        assert_eq!(sequences(&reader.read_after(9, 10).unwrap()), vec![10]);
        assert!(reader.read_after(10, 10).unwrap().is_empty());
        assert!(reader.read(SeqRange::from(1), 0).unwrap().is_empty());
        assert!(reader.read_after(u64::MAX, 10).unwrap().is_empty());
        let all: Vec<Result<RawEvent, JsonlError>> = reader.iter().collect();
        assert_eq!(all.len(), 10);
        assert!(all.iter().all(Result::is_ok));
        assert_eq!(reader.iter().path(), path.as_path());
        assert_eq!(
            reader.committed_len().unwrap(),
            std::fs::metadata(&path).unwrap().len()
        );
    }

    #[test]
    fn reader_reports_an_incomplete_tail_without_touching_it() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Samples);
        let path = stream.path_in(dir.path());
        let clock = ManualClock::new(test_start());
        {
            let (mut log, _) = open_log(dir.path(), &stream);
            append_train_steps(&mut log, &clock, 3);
        }
        let mut bytes = read_bytes(&path);
        let torn_tail = b"{\"schema_version\":1,\"sequence\":4,\"pay";
        bytes.extend_from_slice(torn_tail);
        std::fs::write(&path, &bytes).unwrap();
        let reader = EventReader::open(&path).unwrap();
        assert_eq!(
            reader.tail_state(),
            TailState::IncompleteTail {
                bytes: torn_tail.len() as u64
            }
        );
        assert_eq!(reader.last_sequence(), 3);
        assert_eq!(sequences(&reader.read_after(2, 10).unwrap()), vec![3]);
        assert_eq!(reader.iter().count(), 3);
        assert_eq!(read_bytes(&path), bytes);

        // A record of another attempt is rejected by `open_stream`.
        let other = StreamId::new(stream.run_id, Uuid::from_u128(0xff), StreamKind::Samples);
        assert!(matches!(
            EventReader::open_stream(&path, other),
            Err(JsonlError::IdentityMismatch { .. })
        ));
        let empty = dir.path().join("empty.jsonl");
        std::fs::write(&empty, b"").unwrap();
        let reader = EventReader::open(&empty).unwrap();
        assert_eq!(reader.identity().unwrap(), None);
        assert_eq!(reader.last_sequence(), 0);
        assert_eq!(reader.tail_state(), TailState::Clean);
        assert!(matches!(
            EventReader::open(dir.path().join("missing.jsonl")),
            Err(JsonlError::Io { .. })
        ));
    }

    #[test]
    fn downsample_preserves_extremes_and_gaps() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let clock = ManualClock::new(test_start());
        let (mut log, _) = open_log(dir.path(), &stream);
        for step in 0..1000u64 {
            let mut payload = train_step_fixture(step);
            payload.grad_norm_before_clip = match step {
                250 => Some(0.01),
                750 => Some(100.0),
                300..=400 => None,
                s => Some(1.0 + (s % 17) as f64 / 10.0),
            };
            log.append(EventKind::TrainStep, &payload, &clock).unwrap();
        }
        log.flush().unwrap();
        let reader = EventReader::open(log.path()).unwrap();
        let picked = reader.downsample("grad_norm_before_clip", 100).unwrap();
        assert!(picked.len() <= 100);
        let seqs = sequences(&picked);
        assert!(seqs.windows(2).all(|w| w[0] < w[1]), "sorted, distinct");
        let value = |e: &RawEvent| e.payload["grad_norm_before_clip"].as_f64();
        assert!(
            picked
                .iter()
                .any(|e| e.sequence == 251 && value(e) == Some(0.01)),
            "global min kept"
        );
        assert!(
            picked
                .iter()
                .any(|e| e.sequence == 751 && value(e) == Some(100.0)),
            "global max kept"
        );
        let gap_points = picked.iter().filter(|e| value(e).is_none()).count();
        assert!(gap_points >= 1, "all-gap bucket keeps a None point");
        assert!(picked.iter().all(|e| e.kind == EventKind::TrainStep));
        assert_eq!(reader.downsample("ce_nats", 2000).unwrap().len(), 1000);
        let lr = reader.downsample("lr", 50).unwrap();
        assert!(
            lr.iter()
                .all(|e| e.payload["lr"].as_array().unwrap().is_empty())
        );

        assert!(matches!(
            reader.downsample("nope", 10).unwrap_err(),
            JsonlError::Event(crate::events::EventError::UnknownColumn(_))
        ));
        assert!(matches!(
            reader.downsample("split", 10).unwrap_err(),
            JsonlError::NotNumericField { .. }
        ));
        assert!(matches!(
            reader.downsample("ce_nats", 1).unwrap_err(),
            JsonlError::InvalidMaxPoints(1)
        ));
    }

    #[test]
    fn reader_pages_while_a_writer_appends() {
        let dir = tempfile::tempdir().unwrap();
        let stream = test_stream(1, StreamKind::Metrics);
        let path = stream.path_in(dir.path());
        let total = 2000u64;
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
        let writer_dir = dir.path().to_path_buf();
        let writer = thread::spawn(move || {
            let (mut log, _) = JsonlLog::open(&writer_dir, &stream).unwrap();
            log.set_flush_policy(FlushPolicy::EveryN(7));
            let clock = ManualClock::new(test_start());
            for step in 0..total {
                log.append(EventKind::TrainStep, &train_step_fixture(step), &clock)
                    .unwrap();
                if step == 0 {
                    ready_tx.send(()).unwrap();
                }
            }
            log.close().unwrap();
        });
        ready_rx.recv().unwrap();
        let reader_path = path.clone();
        let seen = thread::spawn(move || {
            let reader = EventReader::open(&reader_path).unwrap();
            let mut last = 0u64;
            let mut count = 0u64;
            let mut pages = 0u64;
            while last < total {
                let page = reader.read_after(last, 16).unwrap();
                pages += 1;
                if page.is_empty() {
                    thread::sleep(Duration::from_millis(1));
                    continue;
                }
                for event in page {
                    assert_eq!(
                        event.sequence,
                        last + 1,
                        "strictly increasing, no gaps or dups"
                    );
                    assert_eq!(event.payload["optimizer_step"].as_u64(), Some(last));
                    last = event.sequence;
                    count += 1;
                }
                // While the writer is mid-append a batched flush can leave a
                // torn line; the reader reports it instead of reading it, so
                // the tail is only guaranteed clean once the writer closes.
            }
            (count, last, reader.last_sequence_result().unwrap(), pages)
        })
        .join()
        .unwrap();
        writer.join().unwrap();
        assert_eq!(
            EventReader::open(&path).unwrap().tail_state(),
            TailState::Clean,
            "closed log ends on a record boundary"
        );
        assert_eq!(seen, (total, total, total, seen.3));
        // A page holds at most the requested 16 records, so reading all of
        // them needs at least total/16 pages. How many *more* depends on how
        // fast the writer thread runs on this machine, so it is not asserted.
        assert!(seen.3 >= total / 16, "{}", seen.3);
    }

    #[test]
    fn event_clock_is_monotonic() {
        let started = test_start();
        let clock = EventClock::new(started);
        assert_eq!(clock.started_at(), started);
        let (t0, ms0) = clock.now();
        assert_eq!(t0, started);
        assert_eq!(ms0, 0);
        thread::sleep(Duration::from_millis(5));
        let (t1, ms1) = clock.now();
        assert!(ms1 >= 5);
        assert_eq!(t1.as_millisecond() - started.as_millisecond(), ms1 as i64);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        /// Sequences stay 1..=n and strictly increasing over any number of
        /// reopen/append rounds.
        #[test]
        fn sequence_monotonic_across_reopen(rounds in 1u64..6, per_round in proptest::collection::vec(0u64..5, 1..6)) {
            let dir = tempfile::tempdir().unwrap();
            let stream = test_stream(1, StreamKind::Metrics);
            let mut expected = 0u64;
            for count in per_round.iter().take(rounds as usize) {
                let (mut log, recovery) = JsonlLog::open(dir.path(), &stream).unwrap();
                prop_assert_eq!(recovery.last_sequence, expected);
                prop_assert_eq!(recovery.truncated_tail_bytes, 0);
                prop_assert_eq!(recovery.duplicate_sequences_dropped, 0);
                let clock = ManualClock::new(test_start());
                let last = append_train_steps(&mut log, &clock, *count);
                expected += count;
                prop_assert_eq!(last, expected);
                log.close().unwrap();
            }
            let reader = EventReader::open(stream.path_in(dir.path())).unwrap();
            let all = reader.read(SeqRange::from(1), usize::MAX).unwrap();
            prop_assert_eq!(sequences(&all), (1..=expected).collect::<Vec<_>>());
        }

        /// Downsampling keeps the global extremes, bounds the output and
        /// keeps gaps of all-gap buckets as null points.
        #[test]
        fn downsample_invariants(
            values in proptest::collection::vec(proptest::option::of(0i64..1000), 0..3000),
            max_points in 2usize..200,
        ) {
            let dir = tempfile::tempdir().unwrap();
            let stream = test_stream(1, StreamKind::Metrics);
            let (mut log, _) = JsonlLog::open(dir.path(), &stream).unwrap();
            let clock = ManualClock::new(test_start());
            for (step, value) in values.iter().enumerate() {
                let mut payload = train_step_fixture(step as u64);
                payload.grad_norm_before_clip = value.map(|v| v as f64);
                log.append(EventKind::TrainStep, &payload, &clock).unwrap();
            }
            log.close().unwrap();
            let reader = EventReader::open(stream.path_in(dir.path())).unwrap();
            let picked = reader.downsample("grad_norm_before_clip", max_points).unwrap();
            let seqs = sequences(&picked);
            prop_assert!(seqs.windows(2).all(|w| w[0] < w[1]));
            prop_assert!(picked.len() <= max_points);
            let picked_values: Vec<Option<f64>> = picked.iter().map(|e| e.payload["grad_norm_before_clip"].as_f64()).collect();
            let valued: Vec<f64> = values.iter().filter_map(|v| v.map(|v| v as f64)).collect();
            if let Some(min) = valued.iter().cloned().reduce(f64::min) {
                prop_assert!(picked_values.contains(&Some(min)), "global min kept");
            }
            if let Some(max) = valued.iter().cloned().reduce(f64::max) {
                prop_assert!(picked_values.contains(&Some(max)), "global max kept");
            }
            let n = values.len();
            if n <= max_points {
                prop_assert_eq!(seqs, (1..=n as u64).collect::<Vec<_>>());
                prop_assert_eq!(picked_values.len(), n);
            } else {
                let buckets = max_points / 2;
                let all_gap_bucket = (0..buckets).any(|b| values[b * n / buckets..(b + 1) * n / buckets].iter().all(Option::is_none));
                if all_gap_bucket {
                    prop_assert!(picked_values.iter().any(Option::is_none), "gap kept as a null point");
                }
            }
        }
    }
}
