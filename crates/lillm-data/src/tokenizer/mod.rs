//! Byte-level byte-pair-encoding (BPE) tokenizer implemented from scratch
//! (spec §3.2, ADR-016, acceptance row A09). Independent reference: Hugging
//! Face `tokenizers` [R24]; algorithm: Sennrich et al. and the GPT-2 report
//! [R31].
//!
//! # Vocabulary layout
//!
//! | ids | meaning |
//! |---|---|
//! | `0..=255` | the 256 byte symbols, **id = byte value** (identity byte mapping; no GPT-2 unicode remapping inside LiLLM) |
//! | `256..=262` | reserved control tokens: PAD, BOS, EOS, USER, ASSISTANT, SEP (end of turn), SYSTEM |
//! | `263..vocab_size` | learned merges, `id = 263 + rank` |
//!
//! A vocabulary size counts byte symbols, control tokens and learned merges;
//! it must satisfy `263 <= vocab_size <= 65 535` so every id fits in `u16`
//! (`vocab_size >= 65 536` is rejected). The Micro fixture uses 512.
//!
//! # Pre-tokenisation
//!
//! A [`PretokenizerProfile`] is a deterministic regex segmentation applied to
//! the UTF-8 text before bytes are turned into symbols ([`pretokenize`]). Both
//! patterns are leftmost-first alternations covering every character:
//!
//! * `LillmDefault`: the GPT-2 pattern
//!   `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
//! * `Qwen2`: the Qwen2/Qwen3 pattern
//!   `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
//!
//! Merges never cross a pre-token boundary and no merge ever contains a
//! control token. The regex engine is `fancy-regex` (needed for the `(?!\S)`
//! look-ahead); Hugging Face `tokenizers` compiles the same string with
//! Oniguruma, and parity between the two is asserted on a tricky-string corpus.
//!
//! # Training
//!
//! See [`trainer`] for the equations. In short: count adjacent symbol pairs
//! over all pre-tokens weighted by occurrence, merge the pair with the highest
//! count (ties: lowest `(left id, right id)`) everywhere non-overlapping left
//! to right, assign the next id, stop at `vocab_size` or when no pair has
//! count `>= 2`. Two implementations exist, a transparent reference trainer
//! that recounts every step ([`BpeTokenizer::train_reference`]) and the
//! incremental trainer used by [`BpeTokenizer::train`]; they produce identical
//! merge lists. Training has no randomness and is independent of document
//! order, so a corpus always yields the same merges.
//!
//! # Encoding
//!
//! Encoding replays the merges on each pre-token in rank order (lowest rank
//! first), never by greedy longest match; see [`encoding`]. `encode` never
//! emits a control id: `encode("<|bos|>")` yields the literal bytes. Control
//! ids enter a sequence only programmatically or through
//! [`BpeTokenizer::encode_with_specials`] with an explicit
//! [`SpecialTokenPolicy`].
//!
//! # Decoding
//!
//! `decode_bytes` is a lossless byte round trip for any id sequence;
//! [`BpeTokenizer::decode`] validates ids and UTF-8 and renders control ids
//! only with `allow_special`. [`Utf8StreamDecoder`] decodes incrementally and
//! never emits U+FFFD because of a chunk boundary.
//!
//! # Persistence
//!
//! [`BpeTokenizer::save`] writes an HF-compatible `tokenizer.json` plus a
//! `lillm.tokenizer.v1` `manifest.json` (hash, sizes, profile, spellings,
//! provenance, merge list with counts, trainer configuration) atomically;
//! [`BpeTokenizer::load`] validates both strictly. See [`hf`] for the exact
//! compatibility decision.

pub mod bpe;
pub mod chat;
pub mod encoding;
pub mod hf;
pub mod pretokenize;
pub mod specials;
pub mod trainer;

#[cfg(test)]
mod tests;

use std::path::PathBuf;

pub use bpe::{BpeTokenizer, SourceDataset};
pub use chat::{ChatMessage, ChatRole, ChatTemplate, Span};
pub use encoding::{DecodeError, InvalidBytePolicy, Utf8StreamDecoder};
pub use hf::{MANIFEST_FORMAT, MANIFEST_JSON_FILE, TOKENIZER_JSON_FILE, TokenizerManifest};
pub use pretokenize::{LILLM_DEFAULT_PATTERN, PretokenizerProfile, QWEN2_PATTERN};
pub use specials::{SpecialToken, SpecialTokenPolicy, SpecialTokens};
pub use trainer::{
    CorpusStats, MIN_PAIR_COUNT, MergeRecord, OverlapPolicy, StopReason, TieBreak, TrainAlgorithm,
    TrainReport, TrainerConfig,
};

/// Number of byte symbols; byte `b` has id `b`.
pub const BYTE_TOKEN_COUNT: usize = 256;
/// First reserved control id (PAD).
pub const FIRST_SPECIAL_ID: u16 = 256;
/// Last reserved control id (SYSTEM).
pub const LAST_SPECIAL_ID: u16 = 262;
/// First id of a learned merge.
pub const FIRST_LEARNED_ID: u16 = 263;
/// Smallest valid vocabulary size (256 bytes + 7 control tokens).
pub const MIN_VOCAB_SIZE: usize = 263;
/// Largest valid vocabulary size (ids must stay below 65 536).
pub const MAX_VOCAB_SIZE: usize = u16::MAX as usize;

/// Failures of training, pre-tokenisation and persistence.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TokenizerError {
    /// `vocab_size < 263`.
    #[error("requested vocab_size {requested} is below the minimum {min} (256 byte symbols + 7 control tokens)", min = MIN_VOCAB_SIZE)]
    VocabSizeTooSmall {
        /// The rejected size.
        requested: usize,
    },
    /// `vocab_size > 65 535`.
    #[error("requested vocab_size {requested} exceeds the u16 id bound of {max}", max = MAX_VOCAB_SIZE)]
    VocabSizeTooLarge {
        /// The rejected size.
        requested: usize,
    },
    /// The pre-tokenisation regex failed at run time.
    #[error("pre-tokenisation regex failure: {0}")]
    Regex(String),
    /// A pair count does not fit in `u32`.
    #[error("pair {pair:?} has count {count}, which does not fit in u32")]
    CountOverflow {
        /// The pair.
        pair: (u16, u16),
        /// Its count.
        count: u64,
    },
    /// A learned token spells a control token.
    #[error("learned token {id} spells the reserved control token {token} (`{spelling}`)")]
    SpecialTokenCollision {
        /// Learned id.
        id: u16,
        /// The control token it collides with.
        token: SpecialToken,
        /// The spelling.
        spelling: String,
    },
    /// File system failure on `path`.
    #[error("cannot access {path}: {source}")]
    Io {
        /// The file or directory.
        path: PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },
    /// The manifest is not a valid `lillm.tokenizer.v1` manifest.
    #[error("{path} is not a valid {format} manifest: {reason}", format = MANIFEST_FORMAT)]
    InvalidManifest {
        /// The manifest path.
        path: PathBuf,
        /// What is wrong.
        reason: String,
    },
    /// `tokenizer.json` is not the structure LiLLM writes.
    #[error("{path} is not a valid LiLLM tokenizer.json: {reason}")]
    InvalidTokenizerJson {
        /// The file path.
        path: PathBuf,
        /// What is wrong.
        reason: String,
    },
    /// `tokenizer.json` does not hash to the value in the manifest.
    #[error(
        "sha256 mismatch for {path}: manifest records {expected} but the file hashes to {actual}"
    )]
    HashMismatch {
        /// The file path.
        path: PathBuf,
        /// Hash from the manifest.
        expected: String,
        /// Actual hash.
        actual: String,
    },
    /// Serialisation to JSON failed.
    #[error("cannot serialise {path}: {reason}")]
    Serialization {
        /// The intended file.
        path: PathBuf,
        /// The underlying error.
        reason: String,
    },
}
