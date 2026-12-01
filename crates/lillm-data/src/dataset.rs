//! Pinned corpus acquisition, exact split isolation, and indexed document reads.

mod clean;
pub mod download;
pub(crate) mod fsutil;
pub mod hub;
mod index;
mod prepare;
pub mod source;

use std::{
    fs::File,
    io,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub use clean::{FixtureLine, RawFormat};
use index::IndexReader;
pub use prepare::{import_fixture, import_tinystories, import_tinystories_pinned};
pub use source::PinnedFile as FileRecord;

/// Version of the prepared corpus manifest and normalisation policy.
pub const CORPUS_FORMAT: &str = "lillm.corpus.v1";
/// Boundary trimming for delimited text, exact JSONL text, no Unicode folding.
pub const PREPROCESSING: &str = "exact-text-v1";

/// A corpus split, in durable format-code order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Split {
    /// Learns tokenizer merges and model parameters.
    Train = 0,
    /// Development evaluation and tuning.
    Validation = 1,
    /// Frozen final evaluation only.
    Test = 2,
}

impl Split {
    /// All splits in manifest order.
    pub const ALL: [Self; 3] = [Self::Train, Self::Validation, Self::Test];

    pub(crate) const fn code(self) -> u8 {
        self as u8
    }

    pub(crate) fn from_code(code: u8) -> Option<Self> {
        Self::ALL.get(usize::from(code)).copied()
    }

    /// Filename stem used by prepared split indexes.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "valid",
            Self::Test => "test",
        }
    }
}

/// Frozen test membership rule, written before tuning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Holdout {
    /// The original fixture ships separate validation and test files.
    Committed,
    /// Select the lowest SHA-256 ranks from the deduplicated upstream holdout.
    Ranked {
        /// Explicit selection seed, encoded little-endian in the rank digest.
        seed: u64,
        /// Exact number of test documents selected.
        test_documents: u64,
    },
}

/// Attribution and revision associated with raw source bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    /// Source repository or original fixture identifier.
    pub source: String,
    /// Human-readable origin.
    pub url: String,
    /// Full commit oid or committed fixture manifest digest.
    pub revision: String,
    /// Identifier from the dataset licence declaration.
    pub licence: String,
    /// Licence resource.
    pub licence_url: String,
    /// UTC retrieval time, absent for committed fixtures.
    pub retrieved_at: Option<jiff::Timestamp>,
}

/// Exclusions and output statistics from one source scan.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanStats {
    /// Invalid UTF-8 slots.
    pub invalid_utf8: u64,
    /// Malformed JSON or invalid document identity.
    pub malformed: u64,
    /// Empty or whitespace-only story slots.
    pub empty: u64,
    /// Repeated exact text within the same upstream split.
    pub duplicates: u64,
    /// Exact text already present in higher-priority held-out data.
    pub leakage: u64,
}

/// Identity, size, and text length statistics of an indexed split.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitManifest {
    /// Split represented by this index.
    pub split: Split,
    /// The indexed source file (validation and test may share the same one).
    pub raw: FileRecord,
    /// Raw record layout.
    pub raw_format: RawFormat,
    /// Size and hash of the relative index file.
    pub index: FileRecord,
    /// Number of usable documents.
    pub documents: u64,
    /// Ordered digest over document IDs and normalised text hashes.
    pub documents_sha256: String,
    /// Total UTF-8 story bytes.
    pub text_bytes: u64,
    /// Document counts with UTF-8 byte lengths in `1..=16`, `17..=32`, …, `> 8192`.
    pub text_length_bins: [u64; 11],
    /// Source scan exclusions (for ranked test, recorded on validation only).
    pub excluded: ScanStats,
}

/// Reproducible corpus metadata. Ranked test membership is fixed by its index digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusManifest {
    /// Versioned manifest format.
    pub format: String,
    /// On-disk dataset identifier.
    pub dataset_id: String,
    /// Raw input origin and licensing.
    pub provenance: Provenance,
    /// Normalisation and filter version.
    pub preprocessing: String,
    /// Frozen holdout rule.
    pub holdout: Holdout,
    /// Train, validation, and final test manifests in that order.
    pub splits: [SplitManifest; 3],
}

/// Acquisition, validation and dataset I/O errors.
#[derive(Debug, thiserror::Error)]
pub enum DatasetError {
    /// Filesystem failure with its path.
    #[error("{path}: {source}")]
    Io {
        /// Affected path.
        path: PathBuf,
        /// Filesystem error.
        #[source]
        source: io::Error,
    },
    /// Invalid importer configuration.
    #[error("invalid dataset argument: {0}")]
    InvalidArgument(String),
    /// Raw data, manifest or response incompatible with the expected format.
    #[error("unexpected dataset format: {0}")]
    UnexpectedFormat(String),
    /// Invalid persisted index.
    #[error("invalid document index {path}: {reason}")]
    IndexIncompatible {
        /// Index file.
        path: PathBuf,
        /// Rejection reason.
        reason: String,
    },
    /// Raw or index digest differed from the pinned digest.
    #[error("checksum mismatch for {path}: expected {expected}, computed {computed}")]
    ChecksumMismatch {
        /// Affected file.
        path: String,
        /// Pinned digest.
        expected: String,
        /// Observed digest.
        computed: String,
    },
    /// A reported or actual file size differed from the pin.
    #[error("size mismatch for {path}: expected {expected} bytes, found {found}")]
    SizeMismatch {
        /// Affected file.
        path: String,
        /// Pinned size in bytes.
        expected: u64,
        /// Actual size in bytes.
        found: u64,
    },
    /// A file exceeds the download policy.
    #[error("{path} needs {bytes} bytes, exceeds limit {max_bytes}")]
    Oversize {
        /// Affected file.
        path: String,
        /// File size in bytes.
        bytes: u64,
        /// Limit in bytes.
        max_bytes: u64,
    },
    /// The retry allowance was exhausted.
    #[error("could not download {file} after {attempts} attempts: {last}")]
    RetriesExhausted {
        /// Affected file.
        file: String,
        /// Number of attempts.
        attempts: u32,
        /// Last error.
        last: String,
    },
    /// Hub transport or response error.
    #[error(transparent)]
    Hub(#[from] hub::HubError),
    /// JSON encoding or decoding error.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// Tokenizer training or provenance error.
    #[error(transparent)]
    Tokenizer(#[from] crate::tokenizer::TokenizerError),
}

pub(crate) fn io_error(path: &Path) -> impl FnOnce(io::Error) -> DatasetError + '_ {
    |source| DatasetError::Io {
        path: path.to_path_buf(),
        source,
    }
}

pub(crate) fn simple_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// A prepared on-disk corpus; opens indexed split readers on demand.
#[derive(Debug)]
pub struct Corpus {
    root: PathBuf,
    manifest: CorpusManifest,
}

impl Corpus {
    /// Opens a prepared corpus and validates its manifest.
    pub fn open(root: &Path) -> Result<Self, DatasetError> {
        let path = root.join("manifest.json");
        let file = fsutil::read_manifest(&path).map_err(io_error(&path))?;
        let manifest: CorpusManifest = serde_json::from_slice(&file)?;
        if manifest.format != CORPUS_FORMAT
            || manifest.preprocessing != PREPROCESSING
            || !simple_name(&manifest.dataset_id)
            || manifest
                .splits
                .iter()
                .zip(Split::ALL)
                .any(|(entry, split)| {
                    entry.split != split
                        || entry.documents == 0
                        || !simple_name(&entry.raw.path)
                        || entry.index.path != format!("{}.ldx", split.name())
                        || [
                            &entry.raw.sha256,
                            &entry.index.sha256,
                            &entry.documents_sha256,
                        ]
                        .iter()
                        .any(|digest| fsutil::parse_digest32(digest).is_none())
                })
        {
            return Err(DatasetError::UnexpectedFormat(format!(
                "invalid corpus manifest {}",
                path.display()
            )));
        }
        Ok(Self {
            root: root.to_path_buf(),
            manifest,
        })
    }

    /// Prepared corpus provenance and split counts.
    pub fn manifest(&self) -> &CorpusManifest {
        &self.manifest
    }

    /// Opens the split's validated index and streams its documents. Only one
    /// document is decoded at a time; the raw file is not mapped.
    pub fn documents(&self, split: Split) -> Result<Documents, DatasetError> {
        let entry = &self.manifest.splits[usize::from(split.code())];
        let raw_path = self.root.join("raw").join(&entry.raw.path);
        let index_path = self.root.join(&entry.index.path);
        let index = IndexReader::open(&index_path, &entry.index)?;
        let raw = fsutil::open_regular(&raw_path).map_err(io_error(&raw_path))?;
        Documents::new(raw, raw_path, index, entry)
    }

    /// Fits a tokenizer exclusively from the indexed training split.
    pub fn train_tokenizer(
        &self,
        vocab_size: usize,
        profile: crate::tokenizer::PretokenizerProfile,
    ) -> Result<crate::tokenizer::BpeTokenizer, DatasetError> {
        let mut failure = None;
        let text = self.documents(Split::Train)?.map_while(|item| match item {
            Ok(doc) => Some(doc.text),
            Err(error) => {
                failure = Some(error);
                None
            }
        });
        let result = crate::tokenizer::BpeTokenizer::train_from_docs(text, vocab_size, profile);
        if let Some(error) = failure {
            return Err(error);
        }
        Ok(result?.with_source_dataset(
            self.manifest.dataset_id.clone(),
            self.manifest.splits[0].documents_sha256.clone(),
        ))
    }
}

/// Returns up to 20 indexed samples from already-open, trusted corpus
/// descriptors. No manifest field is opened as a path. Callers must verify the
/// registered manifest and prevent in-place writes to its corpus directory.
pub fn sample_split(
    raw: &File,
    index: &File,
    split: &SplitManifest,
    limit: u16,
) -> Result<Vec<Document>, DatasetError> {
    if limit > 20 {
        return Err(DatasetError::InvalidArgument(
            "sample limit must not exceed 20".into(),
        ));
    }
    let raw_path = PathBuf::from(&split.raw.path);
    let index_path = Path::new(&split.index.path);
    let index = IndexReader::from_file(
        index.try_clone().map_err(io_error(index_path))?,
        index_path,
        &split.index,
    )?;
    Documents::new(
        raw.try_clone().map_err(io_error(&raw_path))?,
        raw_path,
        index,
        split,
    )?
    .take(usize::from(limit))
    .collect()
}

/// One verified document with its immutable identity and optional story metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Document {
    /// Stable source ID.
    pub id: String,
    /// Corpus split.
    pub split: Split,
    /// Original text after documented record-boundary processing.
    pub text: String,
    /// SHA-256 of [`Self::text`].
    pub sha256: [u8; 32],
    /// Optional fixture title.
    pub title: Option<String>,
    /// Optional original fixture characters.
    pub characters: Option<Vec<String>>,
    /// Optional original fixture setting.
    pub setting: Option<String>,
}

/// Indexed documents in source order. The iterator stops after an integrity error.
pub struct Documents {
    raw: File,
    raw_path: PathBuf,
    raw_bytes: u64,
    index: IndexReader,
    split: Split,
    next: u64,
}

impl Documents {
    fn new(
        raw: File,
        raw_path: PathBuf,
        index: IndexReader,
        entry: &SplitManifest,
    ) -> Result<Self, DatasetError> {
        let header = index.header();
        if header.split != entry.split
            || header.raw_format != entry.raw_format
            || header.document_count != entry.documents
            || hex::encode(header.documents_digest) != entry.documents_sha256
        {
            return Err(DatasetError::UnexpectedFormat(format!(
                "index {} disagrees with manifest",
                entry.index.path
            )));
        }
        let metadata = raw.metadata().map_err(io_error(&raw_path))?;
        if !metadata.is_file() || metadata.len() != entry.raw.bytes {
            return Err(DatasetError::UnexpectedFormat(format!(
                "raw file {} disagrees with manifest",
                raw_path.display()
            )));
        }
        Ok(Self {
            raw,
            raw_path,
            raw_bytes: entry.raw.bytes,
            index,
            split: entry.split,
            next: 0,
        })
    }

    fn read(&self, ordinal: u64) -> Result<Document, DatasetError> {
        let entry = self.index.entry(ordinal)?;
        let invalid =
            || DatasetError::UnexpectedFormat(format!("invalid indexed document {}", entry.id));
        if entry.length == 0
            || entry.length as usize > clean::MAX_DOCUMENT_BYTES
            || entry
                .offset
                .checked_add(u64::from(entry.length))
                .is_none_or(|end| end > self.raw_bytes)
        {
            return Err(invalid());
        }
        let mut bytes = vec![0; entry.length as usize];
        fsutil::read_exact_at(&self.raw, entry.offset, &mut bytes)
            .map_err(io_error(&self.raw_path))?;
        let FixtureLine {
            id,
            text,
            title,
            characters,
            setting,
        } = match self.index.header().raw_format {
            RawFormat::Jsonl => serde_json::from_slice(&bytes)?,
            RawFormat::EndoftextDelimited => FixtureLine {
                id: entry.id.clone(),
                text: String::from_utf8(bytes).map_err(|_| invalid())?,
                title: None,
                characters: None,
                setting: None,
            },
        };
        let sha256 = Sha256::digest(text.as_bytes()).into();
        if id != entry.id || entry.hash != sha256 {
            return Err(invalid());
        }
        Ok(Document {
            id,
            split: self.split,
            text,
            sha256,
            title,
            characters,
            setting,
        })
    }
}

impl Iterator for Documents {
    type Item = Result<Document, DatasetError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.index.len() {
            return None;
        }
        let result = self.read(self.next);
        self.next = if result.is_ok() {
            self.next + 1
        } else {
            self.index.len()
        };
        Some(result)
    }
}

#[cfg(test)]
mod tests;
