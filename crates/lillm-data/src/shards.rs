//! Versioned little-endian `u16` token shards and their immutable manifests.

mod format;

use std::{
    fs::{self, OpenOptions},
    io,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    dataset::{Corpus, DatasetError, FileRecord, Provenance, Split, fsutil},
    tokenizer::{BpeTokenizer, MAX_VOCAB_SIZE, MIN_VOCAB_SIZE, SpecialToken, TokenizerError},
    units::{CountError, TokenCount},
};

pub(crate) use format::ShardIndex;
pub use format::{AccessMode, ShardReader};

/// Upper bound for an individual shard's whole encoded footprint.
pub const MAX_SHARD_BYTES: usize = 32 << 20;
/// Manifest version, separate from the on-disk magic `LTS1`.
pub const SHARD_MANIFEST_FORMAT: &str = "lillm.token-shards.v1";

/// Shard construction and bounded subset policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildOptions {
    /// Full file size limit, including index table and header.
    pub max_shard_bytes: usize,
    /// If set, retain a prefix of whole training documents within this budget.
    /// The first document that cannot fit ends the prefix; held-out data never
    /// accepts a training token limit.
    pub train_token_limit: Option<TokenCount>,
    /// Optional maximum number of whole training documents, in source order.
    pub max_documents: Option<u64>,
    /// Reject a document exceeding this count, including BOS and EOS.
    /// Applies to every split without truncating or dropping held-out data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_document_tokens: Option<u32>,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            max_shard_bytes: MAX_SHARD_BYTES,
            train_token_limit: None,
            max_documents: None,
            max_document_tokens: None,
        }
    }
}

/// One published LTS1 shard in source order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardRecord {
    /// File metadata; the name is the SHA-256 followed by `.lts`.
    pub file: FileRecord,
    /// Number of complete documents.
    pub documents: u64,
    /// Number of stored tokens, including document BOS and EOS.
    pub tokens: TokenCount,
}

/// Exact identity, tokenizer, source and file inventory of one tokenised split.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardManifest {
    /// Manifest format discriminator.
    pub format: String,
    /// Token integer representation (always `u16` in v1).
    pub dtype: String,
    /// Token byte order (always `little` in v1).
    pub endian: String,
    /// Corpus dataset identifier.
    pub dataset_id: String,
    /// Corpus data origin.
    pub provenance: Provenance,
    /// Corpus split.
    pub split: Split,
    /// Digest of the source document index (before any training prefix limit).
    pub source_documents_sha256: String,
    /// Canonical tokenizer JSON SHA-256.
    #[serde(with = "fsutil::digest32_serde")]
    pub tokenizer_sha256: [u8; 32],
    /// Vocabulary size inclusive of all control tokens.
    pub vocab_size: usize,
    /// Reproducible shard and subset choices.
    pub build: BuildOptions,
    /// Whole document count after any training prefix limit.
    pub documents: u64,
    /// Stored token count after any training prefix limit.
    pub tokens: TokenCount,
    /// UTF-8 bytes of the included source texts, excluding controls.
    pub text_bytes: u64,
    /// Shards ordered by source traversal.
    pub shards: Vec<ShardRecord>,
}

/// Shard format, validation, preparation, or I/O was unsuccessful.
#[derive(Debug, thiserror::Error)]
pub enum ShardError {
    /// Filesystem failure with the affected path.
    #[error("{path}: {source}")]
    Io {
        /// Affected path.
        path: PathBuf,
        /// Filesystem error.
        #[source]
        source: io::Error,
    },
    /// Invalid or conflicting build configuration.
    #[error("invalid shard configuration: {0}")]
    Config(String),
    /// The caller withheld permission to start the next unit of work.
    #[error("shard preparation cancelled")]
    Cancelled,
    /// Malformed data or a hash that fails verification.
    #[error("invalid token shard: {0}")]
    Invalid(String),
    /// Checked token arithmetic failure.
    #[error(transparent)]
    Count(#[from] CountError),
    /// Source corpus failure.
    #[error(transparent)]
    Dataset(#[from] DatasetError),
    /// Tokenizer metadata failure.
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
    /// Manifest JSON failure.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

fn io_error(path: &Path) -> impl FnOnce(io::Error) -> ShardError + '_ {
    |source| ShardError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// An opened split manifest. Individual shards are opened and verified on demand.
#[derive(Debug)]
pub struct ShardSet {
    root: PathBuf,
    manifest: ShardManifest,
    digest: [u8; 32],
}

impl ShardManifest {
    /// Raw next-target positions in one full pass: every stored token except
    /// one BOS and one EOS per document. Validation requires at least three
    /// stored tokens per document, so the difference is never negative.
    pub fn eligible_raw_targets(&self) -> TokenCount {
        TokenCount::new(self.tokens.get() - 2 * self.documents)
    }
}

/// Validates one already read split manifest document, such as one opened
/// through a symlink-free descriptor, without loading any token shard. The
/// caller addresses the listed shards itself.
pub fn validate_manifest(bytes: &[u8]) -> Result<ShardManifest, ShardError> {
    let manifest: ShardManifest = serde_json::from_slice(bytes)?;
    validate_build(manifest.split, manifest.vocab_size, manifest.build)?;
    if manifest.format != SHARD_MANIFEST_FORMAT
        || manifest.dtype != "u16"
        || manifest.endian != "little"
        || fsutil::parse_digest32(&manifest.source_documents_sha256).is_none()
        || manifest.shards.is_empty()
        || manifest.text_bytes == 0
    {
        return Err(ShardError::Invalid(
            "invalid shard manifest metadata".into(),
        ));
    }
    let mut tokens = TokenCount::ZERO;
    let mut documents = 0u64;
    for shard in &manifest.shards {
        if fsutil::parse_digest32(&shard.file.sha256).is_none()
            || shard.file.path != format!("{}.lts", shard.file.sha256)
            || shard.documents == 0
            || shard.tokens.get() / 3 < shard.documents
            || shard.file.bytes > manifest.build.max_shard_bytes as u64
            || format::encoded_len(shard.documents, shard.tokens.get()) != Some(shard.file.bytes)
        {
            return Err(ShardError::Invalid(format!(
                "invalid shard manifest entry {}",
                shard.file.path
            )));
        }
        tokens = tokens.checked_add(shard.tokens)?;
        documents = documents
            .checked_add(shard.documents)
            .ok_or_else(|| ShardError::Invalid("document count overflow".into()))?;
    }
    if tokens != manifest.tokens
        || documents != manifest.documents
        || manifest
            .build
            .train_token_limit
            .is_some_and(|limit| tokens > limit)
        || manifest
            .build
            .max_documents
            .is_some_and(|limit| documents > limit)
    {
        return Err(ShardError::Invalid("invalid shard manifest totals".into()));
    }
    Ok(manifest)
}

impl ShardSet {
    /// Opens and validates a manifest without loading any token shard.
    pub fn open(root: &Path) -> Result<Self, ShardError> {
        let path = root.join("manifest.json");
        let bytes = fsutil::read_manifest(&path).map_err(io_error(&path))?;
        let manifest = validate_manifest(&bytes)?;
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        Ok(Self {
            root: root.to_path_buf(),
            manifest,
            digest,
        })
    }

    /// Validated inventory and provenance.
    pub fn manifest(&self) -> &ShardManifest {
        &self.manifest
    }

    /// Exact manifest file digest, suitable for cursor binding.
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Loads one bounded, validated shard.
    pub fn open_shard(&self, index: usize) -> Result<ShardReader, ShardError> {
        let record = self
            .manifest
            .shards
            .get(index)
            .ok_or_else(|| ShardError::Invalid(format!("unknown shard {index}")))?;
        ShardReader::open(
            &self.root.join(&record.file.path),
            record,
            self.manifest.split,
            self.manifest.vocab_size,
            self.manifest.tokenizer_sha256,
        )
    }

    pub(crate) fn index_shard(&self, index: usize) -> Result<ShardIndex, ShardError> {
        let record = &self.manifest.shards[index];
        ShardIndex::open(
            &self.root.join(&record.file.path),
            record,
            self.manifest.split,
            self.manifest.vocab_size,
            self.manifest.tokenizer_sha256,
        )
    }
}

/// Prepares all shards for a split (or a whole-document training prefix).
/// Completed shards are reused by digest; the manifest is published last.
pub fn build_shards(
    root: &Path,
    corpus: &Corpus,
    tokenizer: &BpeTokenizer,
    split: Split,
    options: BuildOptions,
) -> Result<ShardSet, ShardError> {
    build_shards_with_permit(root, corpus, tokenizer, split, options, &mut || Ok(()))
}

/// Builds shards while checking permission before reading each document,
/// verifying or publishing each shard, and publishing the final manifest.
pub fn build_shards_with_permit(
    root: &Path,
    corpus: &Corpus,
    tokenizer: &BpeTokenizer,
    split: Split,
    options: BuildOptions,
    permit: &mut dyn FnMut() -> Result<(), ShardError>,
) -> Result<ShardSet, ShardError> {
    permit()?;
    let vocab_size = tokenizer.vocab_size();
    validate_build(split, vocab_size, options)?;
    let corpus_manifest = corpus.manifest();
    let source = &corpus_manifest.splits[split.code() as usize];
    let tokenizer_sha256 = tokenizer.digest()?;
    fs::create_dir_all(root).map_err(io_error(root))?;
    let lock_path = root.join(".shards.lock");
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(io_error(&lock_path))?;
    lock.try_lock()
        .map_err(|error| io_error(&lock_path)(error.into()))?;
    match ShardSet::open(root) {
        Ok(current) => {
            let m = &current.manifest;
            if m.split != split
                || m.dataset_id != corpus_manifest.dataset_id
                || m.provenance != corpus_manifest.provenance
                || m.source_documents_sha256 != source.documents_sha256
                || m.tokenizer_sha256 != tokenizer_sha256
                || m.vocab_size != vocab_size
                || m.build != options
            {
                return Err(ShardError::Config(
                    "output already has a different shard set".into(),
                ));
            }
            for index in 0..m.shards.len() {
                permit()?;
                current.open_shard(index)?;
            }
            return Ok(current);
        }
        Err(ShardError::Io { source, .. }) if source.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let mut manifest = ShardManifest {
        format: SHARD_MANIFEST_FORMAT.into(),
        dtype: "u16".into(),
        endian: "little".into(),
        dataset_id: corpus_manifest.dataset_id.clone(),
        provenance: corpus_manifest.provenance.clone(),
        split,
        source_documents_sha256: source.documents_sha256.clone(),
        tokenizer_sha256,
        vocab_size,
        build: options,
        documents: 0,
        tokens: TokenCount::ZERO,
        text_bytes: 0,
        shards: Vec::new(),
    };
    let mut pending = format::PendingShard::default();
    let mut documents = corpus.documents(split)?;
    while options
        .max_documents
        .is_none_or(|limit| manifest.documents < limit)
    {
        permit()?;
        let Some(doc) = documents.next() else {
            break;
        };
        let doc = doc?;
        let ids = tokenizer.encode(&doc.text);
        let count = TokenCount::new(ids.len() as u64).checked_add(TokenCount::new(2))?;
        if options
            .max_document_tokens
            .is_some_and(|max| count.get() > u64::from(max))
        {
            return Err(ShardError::Config(format!(
                "document {} has {} tokens including BOS and EOS, exceeding max_document_tokens",
                doc.id,
                count.get(),
            )));
        }
        let projected = manifest.tokens.checked_add(count)?;
        if options
            .train_token_limit
            .is_some_and(|limit| projected > limit)
        {
            break;
        }
        if format::encoded_len(1, count.get())
            .is_none_or(|bytes| bytes > options.max_shard_bytes as u64)
        {
            return Err(ShardError::Config(format!(
                "document {} cannot fit in a shard",
                doc.id
            )));
        }
        if !pending.fits(count, options.max_shard_bytes) {
            permit()?;
            manifest
                .shards
                .push(pending.publish(root, split, vocab_size, tokenizer_sha256)?);
            pending.clear();
        }
        pending.push(&ids)?;
        manifest.documents = manifest
            .documents
            .checked_add(1)
            .ok_or_else(|| ShardError::Invalid("document count overflow".into()))?;
        manifest.tokens = projected;
        manifest.text_bytes = manifest
            .text_bytes
            .checked_add(doc.text.len() as u64)
            .ok_or_else(|| ShardError::Invalid("text byte count overflow".into()))?;
    }
    if manifest.documents == 0 {
        return Err(ShardError::Config(
            "no whole document fits the training token limit".into(),
        ));
    }
    if !pending.is_empty() {
        permit()?;
        manifest
            .shards
            .push(pending.publish(root, split, vocab_size, tokenizer_sha256)?);
    }
    permit()?;
    let path = root.join("manifest.json");
    fsutil::write_atomic(&path, &serde_json::to_vec_pretty(&manifest)?).map_err(io_error(&path))?;
    ShardSet::open(root)
}

fn validate_build(split: Split, vocab_size: usize, build: BuildOptions) -> Result<(), ShardError> {
    if !(MIN_VOCAB_SIZE..=MAX_VOCAB_SIZE).contains(&vocab_size)
        || build.max_shard_bytes > MAX_SHARD_BYTES
        || format::encoded_len(1, 3).is_none_or(|len| len > build.max_shard_bytes as u64)
        || build
            .train_token_limit
            .is_some_and(|limit| limit == TokenCount::ZERO || split != Split::Train)
        || build
            .max_documents
            .is_some_and(|limit| limit == 0 || split != Split::Train)
        || build.max_document_tokens.is_some_and(|limit| limit < 3)
    {
        return Err(ShardError::Config(
            "invalid vocabulary, shard size, document bound or training-only token limit".into(),
        ));
    }
    Ok(())
}
