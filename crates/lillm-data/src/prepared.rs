//! Immutable link between one prepared collection and its source corpus,
//! tokenizer, and shard manifests. Callers own descriptor-relative file access.

use serde::{Deserialize, Serialize};

use crate::dataset::{CorpusManifest, Split};
use crate::shards::ShardManifest;

const FORMAT: &str = "lillm.prepared-dataset.v1";

/// A prepared collection or split does not match its frozen identity.
#[derive(Debug, thiserror::Error)]
pub enum PreparedError {
    /// Collection version or registry identity is invalid.
    #[error("prepared dataset manifest identity mismatch")]
    Identity,
    /// Preparation bounds violate the shard format contract.
    #[error("invalid sequence length, document token bound or zero training document limit")]
    Options,
    /// A shard manifest disagrees with the immutable preparation.
    #[error("prepared {} shard manifest does not match the collection", .0.name())]
    Shards(Split),
    /// The split does not belong to the registered source and tokenizer.
    #[error("prepared {} shards do not bind the exact corpus and tokenizer", .0.name())]
    Source(Split),
}

/// Manifest for a dataset/tokenizer preparation published by the worker.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedManifest {
    format: String,
    dataset_id: String,
    tokenizer_id: String,
    source_documents: SplitDigests,
    tokenizer_json_sha256: String,
    seq_len: u32,
    max_doc_tokens: u32,
    max_documents: Option<u64>,
    splits: SplitDigests,
}

#[derive(Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SplitDigests {
    train: String,
    valid: String,
    test: String,
}

impl SplitDigests {
    fn slot(&self, split: Split) -> &str {
        match split {
            Split::Train => &self.train,
            Split::Validation => &self.valid,
            Split::Test => &self.test,
        }
    }

    fn set(&mut self, split: Split, digest: String) {
        *match split {
            Split::Train => &mut self.train,
            Split::Validation => &mut self.valid,
            Split::Test => &mut self.test,
        } = digest;
    }
}

/// Validate preparation bounds before creating a staging directory.
pub fn validate_options(
    seq_len: u32,
    max_doc_tokens: u32,
    max_documents: Option<u64>,
) -> Result<(), PreparedError> {
    if !(1..=4096).contains(&seq_len)
        || !(seq_len.max(3)..=32_768).contains(&max_doc_tokens)
        || max_documents == Some(0)
    {
        return Err(PreparedError::Options);
    }
    Ok(())
}

/// The optional document limit applies to train only, never held-out splits.
pub fn document_limit(split: Split, limit: Option<u64>) -> Option<u64> {
    if split == Split::Train { limit } else { None }
}

impl PreparedManifest {
    /// Start a valid manifest. Record the three verified shard digests before publishing it.
    pub fn new(
        dataset_id: String,
        tokenizer_id: String,
        corpus: &CorpusManifest,
        tokenizer_sha256: [u8; 32],
        seq_len: u32,
        max_doc_tokens: u32,
        max_documents: Option<u64>,
    ) -> Result<Self, PreparedError> {
        validate_options(seq_len, max_doc_tokens, max_documents)?;
        let mut source_documents = SplitDigests::default();
        for entry in &corpus.splits {
            source_documents.set(entry.split, entry.documents_sha256.clone());
        }
        Ok(Self {
            format: FORMAT.into(),
            dataset_id,
            tokenizer_id,
            source_documents,
            tokenizer_json_sha256: hex::encode(tokenizer_sha256),
            seq_len,
            max_doc_tokens,
            max_documents,
            splits: SplitDigests::default(),
        })
    }

    /// Check the version, exact registry IDs and frozen preparation bounds after deserializing.
    pub fn validate_identity(
        &self,
        dataset_id: &str,
        tokenizer_id: &str,
    ) -> Result<(), PreparedError> {
        if self.format != FORMAT
            || self.dataset_id != dataset_id
            || self.tokenizer_id != tokenizer_id
        {
            return Err(PreparedError::Identity);
        }
        validate_options(self.seq_len, self.max_doc_tokens, self.max_documents)
    }

    /// Configured packing sequence length.
    pub fn sequence_len(&self) -> u32 {
        self.seq_len
    }

    /// Include the digest of a newly built split.
    pub fn record_shards(&mut self, split: Split, digest: [u8; 32]) {
        self.splits.set(split, hex::encode(digest));
    }

    /// Whether a prepare retry requests exactly the same collection inputs.
    pub fn same_preparation(&self, other: &Self) -> bool {
        self.dataset_id == other.dataset_id
            && self.tokenizer_id == other.tokenizer_id
            && self.seq_len == other.seq_len
            && self.max_doc_tokens == other.max_doc_tokens
            && self.max_documents == other.max_documents
            && self.tokenizer_json_sha256 == other.tokenizer_json_sha256
            && self.source_documents == other.source_documents
    }

    /// Validate one manifest against its immutable entry in the published collection.
    pub fn verify_shards(
        &self,
        split: Split,
        shards: &ShardManifest,
        digest: [u8; 32],
    ) -> Result<(), PreparedError> {
        if shards.split != split
            || shards.source_documents_sha256 != self.source_documents.slot(split)
            || hex::encode(shards.tokenizer_sha256) != self.tokenizer_json_sha256
            || shards.build.max_documents != document_limit(split, self.max_documents)
            || shards.build.max_document_tokens != Some(self.max_doc_tokens)
            || hex::encode(digest) != self.splits.slot(split)
        {
            return Err(PreparedError::Shards(split));
        }
        Ok(())
    }
}

/// Check that a validated shard manifest uses the exact registered corpus
/// split and tokenizer. `verify_shards` additionally verifies publication.
pub fn verify_source(
    split: Split,
    shards: &ShardManifest,
    corpus: &CorpusManifest,
    tokenizer_sha256: [u8; 32],
    vocab_size: usize,
) -> Result<(), PreparedError> {
    let source = &corpus.splits[split as usize];
    if source.split != split
        || shards.split != split
        || shards.dataset_id != corpus.dataset_id
        || shards.provenance != corpus.provenance
        || shards.source_documents_sha256 != source.documents_sha256
        || shards.documents > source.documents
        || shards.tokenizer_sha256 != tokenizer_sha256
        || shards.vocab_size != vocab_size
    {
        return Err(PreparedError::Source(split));
    }
    Ok(())
}
