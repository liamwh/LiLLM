//! Line-level scanning, parsing and digesting shared by the writer
//! ([`super::JsonlLog`]) and the reader ([`super::EventReader`]).
//!
//! A log file is a sequence of lines, each one JSON record. The *committed*
//! region is the longest prefix of complete, valid, strictly increasing
//! records. Bytes after it are *excluded*: an incomplete last line (a torn
//! write after a crash) and/or a trailing run of duplicate records written by
//! a stale writer. Only the writer may discard them; a reader just reports
//! them. Any other defect — a malformed complete line anywhere, a record of
//! another run/attempt, or a non-increasing sequence that is not a trailing
//! duplicate run — is corruption and fails the scan.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::{BUFFER_BYTES, JsonlError};
use crate::events::{EventKind, RawEvent, SCHEMA_VERSION, StreamId, StreamKind, validate_payload};

pub(crate) const MAX_SNAPSHOT_LINE_BYTES: usize = 1 << 20;
const MAX_SNAPSHOT_DUPLICATES: usize = 1024;

/// Offset, length, sequence and ordinal of one committed line (length
/// includes the trailing newline).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LineIndex {
    pub(crate) offset: u64,
    pub(crate) len: u64,
    pub(crate) sequence: u64,
    /// 1-based position among committed lines.
    pub(crate) ordinal: u64,
}

/// Why bytes at the end of a file are not part of the committed log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TailReason {
    /// The last line has no trailing newline (torn write).
    IncompleteTail,
    /// A complete record whose sequence does not increase on the committed
    /// log (stale writer).
    DuplicateSequence,
}

impl TailReason {
    /// Stable machine-readable reason text used in export manifests.
    pub const fn as_str(self) -> &'static str {
        match self {
            TailReason::IncompleteTail => "incomplete_tail",
            TailReason::DuplicateSequence => "duplicate_sequence",
        }
    }
}

/// One excluded tail record (or the incomplete tail as a whole).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TailExclusion {
    /// Sequence of the excluded record, when the bytes form a record.
    pub sequence: Option<u64>,
    /// Why it is excluded.
    pub reason: TailReason,
    /// Length of the excluded bytes.
    pub bytes: u64,
}

/// Result of scanning a file, or the part of a file scanned since the last
/// call.
#[derive(Debug, Default)]
pub(crate) struct Scan {
    /// Committed lines in file order.
    pub(crate) index: Vec<LineIndex>,
    /// Byte length of the committed region.
    pub(crate) committed_len: u64,
    /// Sequence of the last committed record (`0` when empty).
    pub(crate) last_sequence: u64,
    /// Number of committed records, even when not building a line index.
    pub(crate) records: u64,
    /// Run/attempt of the records (`None` for an empty file).
    pub(crate) identity: Option<(uuid::Uuid, uuid::Uuid)>,
    /// Excluded bytes found in this pass, in file order.
    pub(crate) exclusions: Vec<TailExclusion>,
    /// Digest of the committed prefix, when capturing an export snapshot.
    pub(crate) prefix_digest: Option<[u8; 32]>,
}

/// Incremental scanner: feed it complete lines, then finish with the size of
/// the trailing incomplete line.
pub(crate) struct Scanner {
    path: PathBuf,
    expected: Option<StreamId>,
    identity: Option<(uuid::Uuid, uuid::Uuid)>,
    index: Option<Vec<LineIndex>>,
    snapshot_digest: Option<Sha256>,
    duplicates: Vec<(LineIndex, [u8; 32])>,
    line_no: u64,
    offset: u64,
    committed_len: u64,
    last_sequence: u64,
    records: u64,
}

impl Scanner {
    /// Scanner for a file that must belong to `expected` (when given).
    pub(crate) fn new(path: &Path, expected: Option<StreamId>) -> Self {
        Self::resume(path, expected, None, 0, 0, 0)
    }

    /// Starts scanning at the end of the last known committed prefix.
    pub(crate) fn resume(
        path: &Path,
        expected: Option<StreamId>,
        identity: Option<(uuid::Uuid, uuid::Uuid)>,
        offset: u64,
        last_sequence: u64,
        records: u64,
    ) -> Self {
        Self {
            path: path.to_path_buf(),
            expected,
            identity,
            line_no: records,
            index: Some(Vec::new()),
            snapshot_digest: None,
            duplicates: Vec::new(),
            offset,
            committed_len: offset,
            last_sequence,
            records,
        }
    }

    /// A writer needs only recovery counts and offsets, not a read index.
    pub(crate) fn without_index(mut self) -> Self {
        self.index = None;
        self
    }

    pub(crate) fn for_snapshot(path: &Path, expected: StreamId) -> Self {
        let mut scanner = Self::new(path, Some(expected)).without_index();
        scanner.snapshot_digest = Some(Sha256::new());
        scanner
    }

    fn line_limit(&self) -> Option<usize> {
        self.snapshot_digest
            .as_ref()
            .map(|_| MAX_SNAPSHOT_LINE_BYTES)
    }

    /// Feeds one complete line (with its trailing newline) located at the
    /// scanner's current offset.
    pub(crate) fn feed(&mut self, line: &[u8]) -> Result<(), JsonlError> {
        let offset = self.offset;
        self.line_no += 1;
        self.offset += line.len() as u64;
        let event = parse_record(line, &self.path, self.line_no, offset)?;
        self.check_identity(&event)?;
        if let Some(expected) = self.expected.filter(|_| self.snapshot_digest.is_some()) {
            let belongs = match expected.stream {
                StreamKind::Metrics => {
                    !matches!(event.kind, EventKind::Hardware | EventKind::Sample)
                }
                StreamKind::Hardware => {
                    matches!(event.kind, EventKind::Hardware | EventKind::EnergyReference)
                }
                StreamKind::Samples => event.kind == EventKind::Sample,
            };
            if !belongs {
                return Err(JsonlError::CorruptRecord {
                    path: self.path.clone(),
                    line: self.line_no,
                    offset,
                    sequence: Some(event.sequence),
                    reason: format!(
                        "{} event does not belong to the {} stream",
                        event.kind, expected.stream
                    ),
                });
            }
        }
        let entry = LineIndex {
            offset,
            len: line.len() as u64,
            sequence: event.sequence,
            ordinal: self.line_no,
        };
        if event.sequence <= self.last_sequence {
            if self.snapshot_digest.is_some() && self.duplicates.len() == MAX_SNAPSHOT_DUPLICATES {
                return Err(JsonlError::io(
                    &self.path,
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "too many duplicate tail records",
                    ),
                ));
            }
            self.duplicates.push((entry, Sha256::digest(line).into()));
            return Ok(());
        }
        if !self.duplicates.is_empty() {
            return Err(self.sequence_error(entry));
        }
        self.committed_len = self.offset;
        self.last_sequence = event.sequence;
        self.records += 1;
        if let Some(digest) = &mut self.snapshot_digest {
            digest.update(line);
        }
        if let Some(index) = &mut self.index {
            index.push(entry);
        }
        Ok(())
    }

    /// Closes the scan. `incomplete_tail_bytes` is the length of the
    /// trailing bytes without a newline (`0` when the file ends on a line
    /// boundary).
    pub(crate) fn finish(self, incomplete_tail_bytes: u64) -> Scan {
        let mut exclusions: Vec<_> = self
            .duplicates
            .iter()
            .map(|(line, _)| TailExclusion {
                sequence: Some(line.sequence),
                reason: TailReason::DuplicateSequence,
                bytes: line.len,
            })
            .collect();
        if incomplete_tail_bytes > 0 {
            exclusions.push(TailExclusion {
                sequence: None,
                reason: TailReason::IncompleteTail,
                bytes: incomplete_tail_bytes,
            });
        }
        Scan {
            last_sequence: self.last_sequence,
            records: self.records,
            index: self.index.unwrap_or_default(),
            committed_len: self.committed_len,
            identity: self.identity,
            exclusions,
            prefix_digest: self.snapshot_digest.map(|digest| digest.finalize().into()),
        }
    }

    fn sequence_error(&self, line: LineIndex) -> JsonlError {
        JsonlError::SequenceNotIncreasing {
            path: self.path.clone(),
            line: line.ordinal,
            sequence: line.sequence,
            previous: self.last_sequence,
        }
    }

    /// A non-increasing suffix is recoverable only if it replays committed
    /// records byte for byte. Scan the prefix at most once, even when the
    /// stale writer replayed records in a different order.
    fn verify_duplicates(
        &mut self,
        file: &mut &File,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<bool, JsonlError> {
        if self.duplicates.is_empty() {
            return Ok(true);
        }
        self.duplicates
            .sort_unstable_by_key(|(line, _)| line.sequence);
        file.seek(SeekFrom::Start(0))
            .map_err(|err| JsonlError::io(&self.path, err))?;
        let mut reader = BufReader::with_capacity(BUFFER_BYTES, file.take(self.committed_len));
        let mut buf = Vec::new();
        let mut unmatched = self.duplicates.iter().peekable();
        while let Some((duplicate, expected)) = unmatched.peek().copied() {
            if cancelled() {
                return Ok(false);
            }
            buf.clear();
            if read_line(&mut reader, &mut buf, &self.path, self.line_limit())? == 0 {
                return Err(self.sequence_error(*duplicate));
            }
            #[derive(Deserialize)]
            struct Sequence {
                sequence: u64,
            }
            let record: Sequence =
                serde_json::from_slice(&buf).map_err(|_| self.sequence_error(*duplicate))?;
            if record.sequence < duplicate.sequence {
                continue;
            }
            let actual: [u8; 32] = Sha256::digest(&buf).into();
            if record.sequence != duplicate.sequence || &actual != expected {
                return Err(self.sequence_error(*duplicate));
            }
            // More than one suffix record can replay the same sequence.
            while let Some((line, hash)) = unmatched.peek().copied() {
                if line.sequence != record.sequence {
                    break;
                }
                if *hash != actual {
                    return Err(self.sequence_error(*line));
                }
                unmatched.next();
            }
        }
        self.duplicates
            .sort_unstable_by_key(|(line, _)| line.ordinal);
        Ok(true)
    }

    fn check_identity(&mut self, event: &RawEvent) -> Result<(), JsonlError> {
        let found = (event.run_id, event.attempt_id);
        let expected = match (self.identity, self.expected) {
            (_, Some(expected)) => (expected.run_id, expected.attempt_id),
            (Some(identity), None) => identity,
            (None, None) => {
                self.identity = Some(found);
                return Ok(());
            }
        };
        if expected != found {
            return Err(JsonlError::IdentityMismatch {
                path: self.path.clone(),
                line: self.line_no,
                expected,
                found,
            });
        }
        self.identity = Some(found);
        Ok(())
    }
}

/// Scans no further than the file length captured by the caller.
/// `None` means cancellation, never a partial scan.
pub(crate) fn scan_file(
    mut file: &File,
    end: u64,
    mut scanner: Scanner,
    mut cancelled: impl FnMut() -> bool,
) -> Result<Option<Scan>, JsonlError> {
    file.seek(SeekFrom::Start(scanner.offset))
        .map_err(|err| JsonlError::io(&scanner.path, err))?;
    let tail_bytes = {
        let mut reader = BufReader::with_capacity(BUFFER_BYTES, file.take(end - scanner.offset));
        let mut buf = Vec::new();
        loop {
            if cancelled() {
                return Ok(None);
            }
            buf.clear();
            let n = read_line(&mut reader, &mut buf, &scanner.path, scanner.line_limit())?;
            if buf.last() != Some(&b'\n') {
                break n as u64;
            }
            scanner.feed(&buf)?;
        }
    };
    if scanner.offset + tail_bytes != end {
        return Err(JsonlError::SourceShrank {
            path: scanner.path,
            committed: end,
        });
    }
    if !scanner.verify_duplicates(&mut file, &mut cancelled)? {
        return Ok(None);
    }
    Ok(Some(scanner.finish(tail_bytes)))
}

pub(crate) fn read_line(
    reader: &mut impl BufRead,
    buf: &mut Vec<u8>,
    path: &Path,
    max_bytes: Option<usize>,
) -> Result<usize, JsonlError> {
    let read = match max_bytes {
        Some(limit) => reader.take(limit as u64 + 1).read_until(b'\n', buf),
        None => reader.read_until(b'\n', buf),
    };
    let bytes = read.map_err(|err| JsonlError::io(path, err))?;
    if max_bytes.is_some_and(|limit| bytes > limit) {
        return Err(JsonlError::io(
            path,
            io::Error::new(
                io::ErrorKind::InvalidData,
                "JSONL line exceeds the snapshot size limit",
            ),
        ));
    }
    Ok(bytes)
}

/// Parses and validates one complete line.
pub(crate) fn parse_record(
    line: &[u8],
    path: &Path,
    line_no: u64,
    offset: u64,
) -> Result<RawEvent, JsonlError> {
    let corrupt = |sequence: Option<u64>, reason: String| JsonlError::CorruptRecord {
        path: path.to_path_buf(),
        line: line_no,
        offset,
        sequence,
        reason,
    };
    let event: RawEvent = serde_json::from_slice(line).map_err(|error| {
        let sequence = serde_json::from_slice::<serde_json::Value>(line)
            .ok()
            .and_then(|value| value.get("sequence").and_then(serde_json::Value::as_u64));
        corrupt(sequence, error.to_string())
    })?;
    if event.sequence == 0 {
        return Err(corrupt(
            Some(0),
            "event sequence must be positive".to_owned(),
        ));
    }
    if event.schema_version == 0 || event.schema_version > SCHEMA_VERSION {
        return Err(corrupt(
            Some(event.sequence),
            format!(
                "schema_version {} is not supported by this build (expected 1..={SCHEMA_VERSION})",
                event.schema_version
            ),
        ));
    }
    validate_payload(event.kind, &event.payload)
        .map_err(|e| corrupt(Some(event.sequence), e.to_string()))?;
    Ok(event)
}

/// Lowercase hex SHA-256 over the bytes of the complete lines whose sequence
/// is `<= upto`, in file order, including their trailing newlines.
///
/// Scanning stops at the first line with a larger sequence (sequences are
/// strictly increasing in the committed region) and never reads past `end`.
/// An incomplete last line is not part of the digest.
pub(crate) fn digest_prefix(
    reader: &mut impl BufRead,
    path: &Path,
    upto: u64,
    end: u64,
) -> Result<String, JsonlError> {
    #[derive(Deserialize)]
    struct SequenceOnly {
        sequence: u64,
    }
    let mut hasher = Sha256::new();
    let mut buf = Vec::new();
    let mut offset = 0u64;
    let mut line_no = 0u64;
    while offset < end {
        buf.clear();
        let n = reader
            .read_until(b'\n', &mut buf)
            .map_err(|source| JsonlError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        if n == 0 || buf.last() != Some(&b'\n') {
            break;
        }
        line_no += 1;
        let parsed: SequenceOnly =
            serde_json::from_slice(&buf).map_err(|e| JsonlError::CorruptRecord {
                path: path.to_path_buf(),
                line: line_no,
                offset,
                sequence: None,
                reason: e.to_string(),
            })?;
        if parsed.sequence > upto {
            break;
        }
        hasher.update(&buf);
        offset += n as u64;
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Reads exactly `len` bytes at `offset` of `reader` (which must also seek).
pub(crate) fn read_at(
    reader: &mut (impl Read + io::Seek),
    offset: u64,
    len: u64,
    buf: &mut Vec<u8>,
    path: &Path,
) -> Result<(), JsonlError> {
    reader
        .seek(io::SeekFrom::Start(offset))
        .map_err(|source| JsonlError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    buf.clear();
    buf.resize(len as usize, 0);
    reader.read_exact(buf).map_err(|source| JsonlError::Io {
        path: path.to_path_buf(),
        source,
    })
}
