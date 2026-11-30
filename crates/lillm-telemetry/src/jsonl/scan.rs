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

use std::io::{self, BufRead, Read};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::JsonlError;
use crate::events::{validate_payload, RawEvent, SCHEMA_VERSION, StreamId};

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
    /// Run/attempt of the records (`None` for an empty file).
    pub(crate) identity: Option<(uuid::Uuid, uuid::Uuid)>,
    /// Excluded bytes found in this pass, in file order.
    pub(crate) exclusions: Vec<TailExclusion>,
}

/// Incremental scanner: feed it complete lines, then finish with the size of
/// the trailing incomplete line.
pub(crate) struct Scanner {
    path: PathBuf,
    expected: Option<StreamId>,
    identity: Option<(uuid::Uuid, uuid::Uuid)>,
    index: Vec<LineIndex>,
    dup_start: Option<usize>,
    line_no: u64,
    offset: u64,
}

impl Scanner {
    /// Scanner for a file that must belong to `expected` (when given).
    pub(crate) fn new(path: &Path, expected: Option<StreamId>) -> Self {
        Self {
            path: path.to_path_buf(),
            expected,
            identity: None,
            index: Vec::new(),
            dup_start: None,
            line_no: 0,
            offset: 0,
        }
    }

    /// Scanner that continues after a previous scan: `index` already holds
    /// the committed lines ending at byte `offset` with `identity`.
    pub(crate) fn resume(
        path: &Path,
        expected: Option<StreamId>,
        identity: Option<(uuid::Uuid, uuid::Uuid)>,
        index: Vec<LineIndex>,
        offset: u64,
    ) -> Self {
        Self {
            path: path.to_path_buf(),
            expected,
            identity,
            line_no: index.len() as u64,
            index,
            dup_start: None,
            offset,
        }
    }

    /// Feeds one complete line (with its trailing newline) located at the
    /// scanner's current offset.
    pub(crate) fn feed(&mut self, line: &[u8]) -> Result<(), JsonlError> {
        let offset = self.offset;
        self.line_no += 1;
        self.offset += line.len() as u64;
        let event = parse_record(line, &self.path, self.line_no, offset)?;
        self.check_identity(&event)?;
        match self.index.last() {
            Some(last) if event.sequence <= last.sequence => {
                // Candidate trailing duplicate: keep it in the index until
                // `finish` decides whether the whole suffix is duplicate.
                if self.dup_start.is_none() {
                    self.dup_start = Some(self.index.len());
                }
            }
            Some(_) if self.dup_start.is_some() => {
                return Err(JsonlError::SequenceNotIncreasing {
                    path: self.path.clone(),
                    line: self.line_no,
                    sequence: event.sequence,
                    previous: self.last_committed_sequence(),
                });
            }
            _ => {}
        }
        self.index.push(LineIndex {
            offset,
            len: line.len() as u64,
            sequence: event.sequence,
            ordinal: (self.index.len() + 1) as u64,
        });
        Ok(())
    }

    /// Closes the scan. `incomplete_tail_bytes` is the length of the
    /// trailing bytes without a newline (`0` when the file ends on a line
    /// boundary).
    pub(crate) fn finish(self, incomplete_tail_bytes: u64) -> Scan {
        let mut index = self.index;
        let mut exclusions = Vec::new();
        let committed_len = match self.dup_start {
            Some(start) => {
                let suffix = index.split_off(start);
                let len = suffix.first().map_or(self.offset, |l| l.offset);
                exclusions.extend(suffix.iter().map(|l| TailExclusion {
                    sequence: Some(l.sequence),
                    reason: TailReason::DuplicateSequence,
                    bytes: l.len,
                }));
                len
            }
            None => self.offset,
        };
        if incomplete_tail_bytes > 0 {
            exclusions.push(TailExclusion {
                sequence: None,
                reason: TailReason::IncompleteTail,
                bytes: incomplete_tail_bytes,
            });
        }
        Scan {
            last_sequence: index.last().map_or(0, |l| l.sequence),
            index,
            committed_len,
            identity: self.identity,
            exclusions,
        }
    }

    fn last_committed_sequence(&self) -> u64 {
        match self.dup_start {
            Some(start) => start.checked_sub(1).and_then(|i| self.index.get(i)).map_or(0, |l| l.sequence),
            None => self.index.last().map_or(0, |l| l.sequence),
        }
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

/// Scans `reader` to its end, starting from the scanner's state.
pub(crate) fn scan_reader(
    reader: &mut impl BufRead,
    mut scanner: Scanner,
) -> Result<Scan, JsonlError> {
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let n = reader
            .read_until(b'\n', &mut buf)
            .map_err(|source| JsonlError::Io { path: scanner.path.clone(), source })?;
        if n == 0 {
            return Ok(scanner.finish(0));
        }
        if buf.last() == Some(&b'\n') {
            scanner.feed(&buf)?;
        } else {
            return Ok(scanner.finish(n as u64));
        }
    }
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
    let value: serde_json::Value =
        serde_json::from_slice(line).map_err(|e| corrupt(None, e.to_string()))?;
    let sequence = value.get("sequence").and_then(serde_json::Value::as_u64);
    let event = RawEvent::deserialize(&value).map_err(|e| corrupt(sequence, e.to_string()))?;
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
            .map_err(|source| JsonlError::Io { path: path.to_path_buf(), source })?;
        if n == 0 || buf.last() != Some(&b'\n') {
            break;
        }
        line_no += 1;
        let parsed: SequenceOnly = serde_json::from_slice(&buf).map_err(|e| {
            JsonlError::CorruptRecord {
                path: path.to_path_buf(),
                line: line_no,
                offset,
                sequence: None,
                reason: e.to_string(),
            }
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
        .map_err(|source| JsonlError::Io { path: path.to_path_buf(), source })?;
    buf.clear();
    buf.resize(len as usize, 0);
    reader.read_exact(buf).map_err(|source| JsonlError::Io { path: path.to_path_buf(), source })
}
