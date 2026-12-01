//! `LDX1`: the document index of one cleaned split.
//!
//! The index maps stable document ids to byte ranges of the immutable raw file
//! and records each document's normalised-text SHA-256. Documents are never
//! copied: the raw file stays the single source of truth.
//!
//! ```text
//! offset  size  field
//!      0     4  magic "LDX1"
//!      4     2  format_version u16 = 1
//!      6     2  flags u16 = 0
//!      8     1  raw_format u8 (1 = JSONL, 2 = `<|endoftext|>` delimited text)
//!      9     1  split u8 (0 train, 1 validation, 2 test)
//!     10     6  reserved, zero
//!     16     8  document_count u64
//!     24    32  documents_digest (chain hash, see [`IndexWriter::push`])
//!     56    40  reserved, zero
//!     96   56·n  records
//!            +0  u64  offset of the document in the raw file
//!            +8  u32  byte length of the document range
//!           +12  u32  byte offset of the id in the string table
//!           +16  u16  byte length of the id
//!           +18  [u8; 6] reserved, zero
//!           +24  [u8; 32] normalised-text SHA-256
//! 96+56·n       string table (concatenated UTF-8 ids)
//! ```
//!
//! Everything is little-endian and 8-byte aligned.

use std::{
    fs::File,
    io::{self, BufWriter, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use sha2::{Digest, Sha256};

use super::{
    DatasetError, Split,
    clean::RawFormat,
    download::Permit,
    fsutil::{self, TmpGuard},
};

const MAGIC: [u8; 4] = *b"LDX1";
const FORMAT_VERSION: u16 = 1;
const HEADER_BYTES: usize = 96;
const RECORD_BYTES: usize = 56;
const DIGEST_OFFSET: usize = 24;
const COUNT_OFFSET: usize = 16;

/// One indexed document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IndexRecord<'a> {
    /// Byte offset of the document range in the raw file.
    pub offset: u64,
    /// Byte length of the document range.
    pub length: u32,
    /// Stable document id.
    pub id: &'a str,
    /// SHA-256 of the normalised document text.
    pub hash: [u8; 32],
}

/// What a finished index says about itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IndexSummary {
    /// Number of records.
    pub document_count: u64,
    /// Chain digest over `(id, hash)` of all records in order.
    pub documents_digest: [u8; 32],
}

/// Streaming writer with an atomic publish.
pub(crate) struct IndexWriter {
    writer: BufWriter<File>,
    guard: TmpGuard,
    path: PathBuf,
    count: u64,
    ids: Vec<u8>,
    chain: Option<[u8; 32]>,
}

impl IndexWriter {
    /// Starts a new index at `path` (published atomically by [`Self::finish`]).
    pub fn create(path: &Path, raw_format: RawFormat, split: Split) -> Result<Self, DatasetError> {
        let (guard, file) = fsutil::create_tmp(path).map_err(|e| DatasetError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        let mut writer = BufWriter::with_capacity(fsutil::STREAM_BUFFER_BYTES, file);
        let mut header = [0u8; HEADER_BYTES];
        header[0..4].copy_from_slice(&MAGIC);
        header[4..6].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        header[8] = raw_format as u8;
        header[9] = split.code();
        writer.write_all(&header).map_err(|e| DatasetError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        Ok(Self {
            writer,
            guard,
            path: path.to_path_buf(),
            count: 0,
            ids: Vec::new(),
            chain: None,
        })
    }

    /// Appends a record.
    ///
    /// The chain digest is `h_0 = SHA-256("LDX1" ‖ id_0 ‖ hash_0)` and
    /// `h_i = SHA-256(h_{i-1} ‖ id_i ‖ hash_i)`; it commits to the exact
    /// sequence of `(id, hash)` pairs, so two splits with the same documents in
    /// a different order (or with one document removed) never share a digest.
    pub fn push(&mut self, record: IndexRecord<'_>) -> Result<(), DatasetError> {
        let id_bytes = record.id.as_bytes();
        let id_len = u16::try_from(id_bytes.len()).map_err(|_| {
            DatasetError::UnexpectedFormat(format!(
                "document id longer than 65535 bytes: {}",
                record.id
            ))
        })?;
        let id_offset = u32::try_from(self.ids.len()).map_err(|_| {
            DatasetError::UnexpectedFormat("index string table exceeds 4 GiB".to_string())
        })?;
        let mut buf = [0u8; RECORD_BYTES];
        buf[0..8].copy_from_slice(&record.offset.to_le_bytes());
        buf[8..12].copy_from_slice(&record.length.to_le_bytes());
        buf[12..16].copy_from_slice(&id_offset.to_le_bytes());
        buf[16..18].copy_from_slice(&id_len.to_le_bytes());
        buf[24..56].copy_from_slice(&record.hash);
        self.writer.write_all(&buf).map_err(|e| DatasetError::Io {
            path: self.path.clone(),
            source: e,
        })?;
        self.ids.extend_from_slice(id_bytes);
        let mut hasher = Sha256::new();
        match self.chain {
            None => hasher.update(b"LDX1"),
            Some(prev) => hasher.update(prev),
        }
        hasher.update(id_bytes);
        hasher.update(record.hash);
        self.chain = Some(hasher.finalize().into());
        self.count += 1;
        // Keep the final fsync bounded by limiting dirty index data. A failed
        // sync leaves the index private and the caller stops scanning.
        if self.count.is_multiple_of(131_072) {
            self.sync_data()?;
        }
        Ok(())
    }

    fn sync_data(&mut self) -> Result<(), DatasetError> {
        self.writer.flush().map_err(super::io_error(&self.path))?;
        self.writer
            .get_ref()
            .sync_data()
            .map_err(super::io_error(&self.path))
    }

    /// Writes the string table and header, fsyncs and renames the index into place.
    pub fn finish(mut self, permit: &mut Permit<'_>) -> Result<IndexSummary, DatasetError> {
        for bytes in self.ids.chunks(8 * fsutil::STREAM_BUFFER_BYTES) {
            permit()?;
            self.writer
                .write_all(bytes)
                .map_err(super::io_error(&self.path))?;
            self.writer.flush().map_err(super::io_error(&self.path))?;
            self.writer
                .get_ref()
                .sync_data()
                .map_err(super::io_error(&self.path))?;
        }
        permit()?;
        let mut file = self.writer.into_inner().map_err(|e| DatasetError::Io {
            path: self.path.clone(),
            source: e.into_error(),
        })?;
        let digest = self.chain.unwrap_or_else(|| Sha256::digest(b"LDX1").into());
        let mut footer = [0u8; 40];
        footer[..8].copy_from_slice(&self.count.to_le_bytes());
        footer[8..40].copy_from_slice(&digest);
        file.seek(SeekFrom::Start(COUNT_OFFSET as u64))
            .map_err(|e| DatasetError::Io {
                path: self.path.clone(),
                source: e,
            })?;
        file.write_all(&footer).map_err(|e| DatasetError::Io {
            path: self.path.clone(),
            source: e,
        })?;
        permit()?;
        fsutil::commit_tmp(self.guard, &self.path, file).map_err(|e| DatasetError::Io {
            path: self.path.clone(),
            source: e,
        })?;
        Ok(IndexSummary {
            document_count: self.count,
            documents_digest: digest,
        })
    }
}

/// Validated header of an opened index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IndexHeader {
    /// Format of the raw file the ranges point into.
    pub raw_format: RawFormat,
    /// Split the index belongs to.
    pub split: Split,
    /// Number of records.
    pub document_count: u64,
    /// Chain digest recorded by the writer.
    pub documents_digest: [u8; 32],
}

/// One record read back from an index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IndexEntry {
    /// Byte offset of the document range in the raw file.
    pub offset: u64,
    /// Byte length of the document range.
    pub length: u32,
    /// Stable document id.
    pub id: String,
    /// SHA-256 of the normalised document text.
    pub hash: [u8; 32],
}

/// Positional index reader. User-controlled raw and index paths are never mapped.
pub(crate) struct IndexReader {
    file: File,
    header: IndexHeader,
    table_start: u64,
    length: u64,
    path: PathBuf,
}

impl IndexReader {
    /// Opens and validates an index.
    pub fn open(path: &Path, expected: &super::FileRecord) -> Result<Self, DatasetError> {
        Self::open_with_permit(path, expected, &mut super::download::unrestricted)
    }

    pub fn open_with_permit(
        path: &Path,
        expected: &super::FileRecord,
        permit: &mut Permit<'_>,
    ) -> Result<Self, DatasetError> {
        permit()?;
        let file = fsutil::open_regular(path).map_err(super::io_error(path))?;
        Self::from_file_with_permit(file, path, expected, permit)
    }

    pub fn from_file(
        file: File,
        path: &Path,
        expected: &super::FileRecord,
    ) -> Result<Self, DatasetError> {
        Self::from_file_with_permit(file, path, expected, &mut super::download::unrestricted)
    }

    fn from_file_with_permit(
        file: File,
        path: &Path,
        expected: &super::FileRecord,
        permit: &mut Permit<'_>,
    ) -> Result<Self, DatasetError> {
        let io_err = |e: io::Error| DatasetError::Io {
            path: path.to_path_buf(),
            source: e,
        };
        let len = file.metadata().map_err(io_err)?.len();
        if !file.metadata().map_err(io_err)?.is_file() || len != expected.bytes {
            return Err(DatasetError::SizeMismatch {
                path: expected.path.clone(),
                expected: expected.bytes,
                found: len,
            });
        }
        let mut h = Sha256::new();
        let mut offset = 0;
        let mut buf = vec![0; len.min(fsutil::STREAM_BUFFER_BYTES as u64) as usize];
        while offset < len {
            permit()?;
            let take = (len - offset).min(buf.len() as u64) as usize;
            fsutil::read_exact_at(&file, offset, &mut buf[..take]).map_err(io_err)?;
            h.update(&buf[..take]);
            offset += take as u64;
        }
        let computed = hex::encode(h.finalize());
        if computed != expected.sha256 {
            return Err(DatasetError::ChecksumMismatch {
                path: expected.path.clone(),
                expected: expected.sha256.clone(),
                computed,
            });
        }
        if len < HEADER_BYTES as u64 {
            return Err(DatasetError::IndexIncompatible {
                path: path.to_path_buf(),
                reason: "file shorter than the LDX1 header".to_string(),
            });
        }
        let mut header_bytes = [0u8; HEADER_BYTES];
        fsutil::read_exact_at(&file, 0, &mut header_bytes).map_err(io_err)?;
        if header_bytes[0..4] != MAGIC {
            return Err(DatasetError::IndexIncompatible {
                path: path.to_path_buf(),
                reason: "missing LDX1 magic".to_string(),
            });
        }
        let version = u16::from_le_bytes([header_bytes[4], header_bytes[5]]);
        if version != FORMAT_VERSION {
            return Err(DatasetError::IndexIncompatible {
                path: path.to_path_buf(),
                reason: format!("unsupported format version {version}"),
            });
        }
        if header_bytes[6..8] != [0, 0]
            || header_bytes[10..16] != [0; 6]
            || header_bytes[56..96] != [0; 40]
        {
            return Err(DatasetError::IndexIncompatible {
                path: path.to_path_buf(),
                reason: "non-zero reserved bytes".to_string(),
            });
        }
        let raw_format = RawFormat::from_code(header_bytes[8]).ok_or_else(|| {
            DatasetError::IndexIncompatible {
                path: path.to_path_buf(),
                reason: format!("unknown raw format {}", header_bytes[8]),
            }
        })?;
        let split =
            Split::from_code(header_bytes[9]).ok_or_else(|| DatasetError::IndexIncompatible {
                path: path.to_path_buf(),
                reason: format!("unknown split code {}", header_bytes[9]),
            })?;
        let document_count = u64::from_le_bytes(
            header_bytes[16..24]
                .try_into()
                .map_err(|_| io_err(io::ErrorKind::InvalidData.into()))?,
        );
        let mut documents_digest = [0u8; 32];
        documents_digest.copy_from_slice(&header_bytes[DIGEST_OFFSET..DIGEST_OFFSET + 32]);
        let table_start = HEADER_BYTES as u128 + document_count as u128 * RECORD_BYTES as u128;
        if table_start > len as u128 {
            return Err(DatasetError::IndexIncompatible {
                path: path.to_path_buf(),
                reason: format!("document_count {document_count} exceeds the file size"),
            });
        }
        Ok(Self {
            file,
            table_start: table_start as u64,
            length: len,
            path: path.to_path_buf(),
            header: IndexHeader {
                raw_format,
                split,
                document_count,
                documents_digest,
            },
        })
    }

    /// The validated header.
    pub fn header(&self) -> &IndexHeader {
        &self.header
    }

    /// Number of records.
    pub fn len(&self) -> u64 {
        self.header.document_count
    }

    /// Loads one bounded index entry, propagating corruption and read errors.
    pub fn entry(&self, index: u64) -> Result<IndexEntry, DatasetError> {
        let invalid = || DatasetError::IndexIncompatible {
            path: self.path.clone(),
            reason: format!("invalid record {index}"),
        };
        let io_err = |source| DatasetError::Io {
            path: self.path.clone(),
            source,
        };
        if index >= self.header.document_count {
            return Err(invalid());
        }
        let start = HEADER_BYTES as u64 + index * RECORD_BYTES as u64;
        let mut record = [0; RECORD_BYTES];
        fsutil::read_exact_at(&self.file, start, &mut record).map_err(io_err)?;
        let offset = u64::from_le_bytes(record[0..8].try_into().map_err(|_| invalid())?);
        let length = u32::from_le_bytes(record[8..12].try_into().map_err(|_| invalid())?);
        let id_offset = u32::from_le_bytes(record[12..16].try_into().map_err(|_| invalid())?);
        let id_len = u16::from_le_bytes(record[16..18].try_into().map_err(|_| invalid())?);
        let id_start = self
            .table_start
            .checked_add(u64::from(id_offset))
            .ok_or_else(invalid)?;
        let id_end = id_start
            .checked_add(u64::from(id_len))
            .ok_or_else(invalid)?;
        if record[18..24] != [0; 6] || id_len == 0 || id_end > self.length {
            return Err(invalid());
        }
        let mut id = vec![0; usize::from(id_len)];
        fsutil::read_exact_at(&self.file, id_start, &mut id).map_err(io_err)?;
        Ok(IndexEntry {
            offset,
            length,
            id: String::from_utf8(id).map_err(|_| invalid())?,
            hash: record[24..56].try_into().map_err(|_| invalid())?,
        })
    }
}
