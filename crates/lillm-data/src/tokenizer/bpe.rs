//! [`BpeTokenizer`]: the trained vocabulary (byte symbols, control tokens and
//! learned merges) with encoding and decoding.
//!
//! # Encoding and special tokens
//!
//! [`encode`](BpeTokenizer::encode) is the safe default for any text,
//! including untrusted text: it treats every byte as literal and can never
//! emit a control id. The string `"<|bos|>"` encodes to the bytes of its
//! characters. Control ids enter a sequence only in two ways:
//!
//! * programmatically, e.g. [`ChatTemplate::render`](super::ChatTemplate::render)
//!   or `BOS ++ encode(doc) ++ EOS` built by the caller;
//! * through [`encode_with_specials`](BpeTokenizer::encode_with_specials),
//!   which the caller must pass an explicit [`SpecialTokenPolicy`] naming the
//!   control tokens whose exact spellings may be recognised in the text
//!   (leftmost match, longest spelling at a position wins). Every other
//!   spelling stays literal. This mirrors Hugging Face `tokenizers` and
//!   llama.cpp's `parse_special` switch, but opt-in per token.
//!
//! # Decoding
//!
//! [`decode_bytes`](BpeTokenizer::decode_bytes) concatenates token bytes and is
//! lossless for any id sequence (control and unknown ids contribute nothing).
//! [`decode`](BpeTokenizer::decode) additionally validates ids, requires
//! `allow_special = true` for control ids and enforces UTF-8.

use std::cmp::Reverse;
use std::collections::HashMap;

use jiff::Timestamp;

use super::encoding::{DecodeError, MergeTable, WordEncoder};
use super::pretokenize::PretokenizerProfile;
use super::specials::{SpecialToken, SpecialTokenPolicy, SpecialTokens};
use super::trainer::{
    Corpus, MIN_PAIR_COUNT, MergeRecord, OverlapPolicy, TieBreak, TrainAlgorithm, TrainReport,
    TrainerConfig, prepare_corpus, train_incremental, train_reference, validate_vocab_size,
};
use super::{FIRST_LEARNED_ID, MAX_VOCAB_SIZE, MIN_VOCAB_SIZE, TokenizerError};

/// Dataset the tokenizer was trained from, as recorded by the caller.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SourceDataset {
    /// Stable dataset identifier (name plus pinned revision, typically).
    pub id: String,
    /// Content hash of the dataset revision.
    pub hash: String,
}

/// Byte-level BPE tokenizer (module documentation for the rules).
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    /// Bytes of every id; empty for the seven control ids.
    pub(super) vocab: Vec<Vec<u8>>,
    /// Bytes of every text id to its id.
    bytes_to_id: HashMap<Vec<u8>, u16>,
    /// Merge rules by rank.
    table: MergeTable,
    pub(super) profile: PretokenizerProfile,
    pub(super) specials: SpecialTokens,
    pub(super) report: TrainReport,
    pub(super) trained_at: Option<Timestamp>,
    pub(super) source_dataset: Option<SourceDataset>,
}

impl BpeTokenizer {
    /// Control id: padding.
    pub const PAD_ID: u16 = SpecialToken::Pad.id();
    /// Control id: beginning of sequence.
    pub const BOS_ID: u16 = SpecialToken::Bos.id();
    /// Control id: end of sequence.
    pub const EOS_ID: u16 = SpecialToken::Eos.id();
    /// Control id: user turn.
    pub const USER_ID: u16 = SpecialToken::User.id();
    /// Control id: assistant turn.
    pub const ASSISTANT_ID: u16 = SpecialToken::Assistant.id();
    /// Control id: end of turn.
    pub const SEP_ID: u16 = SpecialToken::Sep.id();
    /// Control id: system turn.
    pub const SYSTEM_ID: u16 = SpecialToken::System.id();
    /// First id of a learned merge.
    pub const FIRST_LEARNED_ID: u16 = FIRST_LEARNED_ID;
    /// Smallest valid vocabulary size (256 bytes + 7 control tokens).
    pub const MIN_VOCAB_SIZE: usize = MIN_VOCAB_SIZE;
    /// Largest valid vocabulary size (ids must stay below 65 536).
    pub const MAX_VOCAB_SIZE: usize = MAX_VOCAB_SIZE;

    /// Trains with the incremental trainer.
    ///
    /// `vocab_size` counts byte symbols, control tokens and merges and must be
    /// in `263..=65 535`. Errors: [`TokenizerError::VocabSizeTooSmall`],
    /// [`TokenizerError::VocabSizeTooLarge`], regex or counting failures.
    pub fn train(
        texts: &[&str],
        vocab_size: usize,
        profile: PretokenizerProfile,
    ) -> Result<Self, TokenizerError> {
        Self::run_training(
            texts.iter().copied(),
            vocab_size,
            profile,
            TrainAlgorithm::IncrementalPairCount,
        )
    }

    /// Like [`train`](Self::train) with the transparent reference trainer that
    /// recounts every pair after every merge. Both trainers produce the same
    /// merge list; this one exists for inspection and verification.
    pub fn train_reference(
        texts: &[&str],
        vocab_size: usize,
        profile: PretokenizerProfile,
    ) -> Result<Self, TokenizerError> {
        Self::run_training(
            texts.iter().copied(),
            vocab_size,
            profile,
            TrainAlgorithm::ReferenceRecount,
        )
    }

    /// Like [`train`](Self::train) over an iterator of documents, consumed one
    /// at a time (the corpus is never held in memory as a whole).
    pub fn train_from_docs<I, S>(
        docs: I,
        vocab_size: usize,
        profile: PretokenizerProfile,
    ) -> Result<Self, TokenizerError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self::run_training(
            docs,
            vocab_size,
            profile,
            TrainAlgorithm::IncrementalPairCount,
        )
    }

    fn run_training<I, S>(
        docs: I,
        vocab_size: usize,
        profile: PretokenizerProfile,
        algorithm: TrainAlgorithm,
    ) -> Result<Self, TokenizerError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        validate_vocab_size(vocab_size)?;
        let mut corpus: Corpus = prepare_corpus(docs, profile)?;
        let run = match algorithm {
            TrainAlgorithm::ReferenceRecount => train_reference(&mut corpus.words, vocab_size)?,
            TrainAlgorithm::IncrementalPairCount => {
                train_incremental(&mut corpus.words, vocab_size)?
            }
        };
        let report = TrainReport {
            requested_vocab_size: vocab_size,
            vocab_size: MIN_VOCAB_SIZE + run.merges.len(),
            merges: run.merges,
            stop_reason: run.stop_reason,
            tie_steps: run.tie_steps,
            pre_token_occurrences: corpus.pre_token_occurrences,
            unique_pre_tokens: corpus.words.len(),
            corpus: corpus.stats,
            trainer: TrainerConfig {
                algorithm,
                requested_vocab_size: vocab_size,
                min_pair_count: MIN_PAIR_COUNT,
                tie_break: TieBreak::LowestLeftIdThenRightId,
                overlap_policy: OverlapPolicy::NonOverlappingLeftToRight,
            },
        };
        Self::build(
            run.vocab_bytes,
            report,
            profile,
            Some(Timestamp::now()),
            None,
        )
    }

    /// Assembles the tokenizer from validated parts. `report.merges` must be
    /// in rank order with `new_id = 263 + rank`; the vocabulary must hold the
    /// 256 byte symbols, seven empty control slots and one entry per merge.
    pub(crate) fn build(
        vocab_bytes: Vec<Vec<u8>>,
        report: TrainReport,
        profile: PretokenizerProfile,
        trained_at: Option<Timestamp>,
        source_dataset: Option<SourceDataset>,
    ) -> Result<Self, TokenizerError> {
        let specials = profile.special_tokens();
        let mut table = MergeTable::new();
        let mut bytes_to_id = HashMap::with_capacity(vocab_bytes.len());
        for (id, bytes) in vocab_bytes.iter().enumerate() {
            let id = u16::try_from(id).map_err(|_| TokenizerError::VocabSizeTooLarge {
                requested: vocab_bytes.len(),
            })?;
            if bytes.is_empty() {
                continue;
            }
            if id >= FIRST_LEARNED_ID {
                let collision = SpecialToken::ALL
                    .into_iter()
                    .find(|token| token.spelling(&specials).as_bytes() == bytes.as_slice());
                if let Some(token) = collision {
                    return Err(TokenizerError::SpecialTokenCollision {
                        id,
                        token,
                        spelling: token.spelling(&specials).to_owned(),
                    });
                }
            }
            bytes_to_id.insert(bytes.clone(), id);
        }
        for merge in &report.merges {
            table.push(merge.left, merge.right, merge.new_id);
        }
        Ok(Self {
            vocab: vocab_bytes,
            bytes_to_id,
            table,
            profile,
            specials,
            report,
            trained_at,
            source_dataset,
        })
    }

    /// Records the dataset the tokenizer was trained from.
    pub fn with_source_dataset(mut self, id: impl Into<String>, hash: impl Into<String>) -> Self {
        self.source_dataset = Some(SourceDataset {
            id: id.into(),
            hash: hash.into(),
        });
        self
    }

    /// Overrides the training timestamp (for reproducible manifests).
    pub fn with_trained_at(mut self, trained_at: Timestamp) -> Self {
        self.trained_at = Some(trained_at);
        self
    }

    /// The recorded source dataset, if any.
    pub fn source_dataset(&self) -> Option<&SourceDataset> {
        self.source_dataset.as_ref()
    }

    /// When the tokenizer was trained, if known.
    pub fn trained_at(&self) -> Option<Timestamp> {
        self.trained_at
    }

    /// Pre-tokenisation profile.
    pub fn profile(&self) -> PretokenizerProfile {
        self.profile
    }

    /// Control-token spelling table.
    pub fn specials(&self) -> SpecialTokens {
        self.specials
    }

    /// Actual vocabulary size: `263 + merges().len()`.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Control id of `token`.
    pub fn special_id(&self, token: SpecialToken) -> u16 {
        token.id()
    }

    /// Whether `id` is one of the seven control ids.
    pub fn is_special_id(&self, id: u16) -> bool {
        SpecialToken::from_id(id).is_some()
    }

    /// Control id: padding.
    pub fn pad_id(&self) -> u16 {
        Self::PAD_ID
    }

    /// Control id: beginning of sequence.
    pub fn bos_id(&self) -> u16 {
        Self::BOS_ID
    }

    /// Control id: end of sequence.
    pub fn eos_id(&self) -> u16 {
        Self::EOS_ID
    }

    /// Control id: user turn.
    pub fn user_id(&self) -> u16 {
        Self::USER_ID
    }

    /// Control id: assistant turn.
    pub fn assistant_id(&self) -> u16 {
        Self::ASSISTANT_ID
    }

    /// Control id: end of turn.
    pub fn sep_id(&self) -> u16 {
        Self::SEP_ID
    }

    /// Control id: system turn.
    pub fn system_id(&self) -> u16 {
        Self::SYSTEM_ID
    }

    /// Learned merges in rank order.
    pub fn merges(&self) -> &[MergeRecord] {
        &self.report.merges
    }

    /// Training report (actual size, stop reason, ties, corpus fingerprint).
    pub fn report(&self) -> &TrainReport {
        &self.report
    }

    /// Pre-tokens of `text` under this tokenizer's profile.
    pub fn pre_tokenize<'a>(&self, text: &'a str) -> Result<Vec<&'a str>, TokenizerError> {
        self.profile.pre_tokenize(text)
    }

    /// [`encode`](Self::encode) with errors propagated instead of degraded.
    pub fn try_encode(&self, text: &str) -> Result<Vec<u16>, TokenizerError> {
        let mut ids = Vec::new();
        self.encode_into(text, &mut ids)?;
        Ok(ids)
    }

    fn encode_into(&self, text: &str, out: &mut Vec<u16>) -> Result<(), TokenizerError> {
        let mut encoder = WordEncoder::new();
        for pre_token in self.profile.pre_tokenize(text)? {
            encoder.encode(pre_token.as_bytes(), &self.table, out);
        }
        Ok(())
    }

    /// Encodes `text` literally: merges are applied by rank inside each
    /// pre-token and no control id is ever emitted.
    ///
    /// Should the regex engine fail (it cannot for in-memory inputs, see the
    /// profile documentation), the text is encoded as raw bytes, which keeps
    /// the byte round trip intact; the failure is logged with `tracing`.
    pub fn encode(&self, text: &str) -> Vec<u16> {
        match self.try_encode(text) {
            Ok(ids) => ids,
            Err(error) => {
                tracing::error!(
                    %error,
                    profile = ?self.profile,
                    "pre-tokenisation failed; encoding raw bytes without merges"
                );
                text.bytes().map(u16::from).collect()
            }
        }
    }

    /// [`encode_with_specials`](Self::encode_with_specials) with errors
    /// propagated instead of degraded.
    pub fn try_encode_with_specials(
        &self,
        text: &str,
        allowed: SpecialTokenPolicy,
    ) -> Result<Vec<u16>, TokenizerError> {
        let mut spellings: Vec<(SpecialToken, &str)> = self
            .specials
            .iter()
            .filter(|(token, _)| allowed.permits(*token))
            .collect();
        // Longest first: the first spelling found at a position is the longest.
        spellings.sort_by_key(|spelling| Reverse(spelling.1.len()));
        let bytes = text.as_bytes();
        let mut ids = Vec::new();
        let mut cursor = 0;
        let mut literal_start = 0;
        while cursor < bytes.len() {
            let hit = spellings
                .iter()
                .find(|(_, spelling)| bytes[cursor..].starts_with(spelling.as_bytes()));
            if let Some(&(token, spelling)) = hit {
                if literal_start < cursor {
                    self.encode_into(&text[literal_start..cursor], &mut ids)?;
                }
                ids.push(token.id());
                cursor += spelling.len();
                literal_start = cursor;
            } else {
                cursor += 1;
            }
        }
        if literal_start < bytes.len() {
            self.encode_into(&text[literal_start..], &mut ids)?;
        }
        Ok(ids)
    }

    /// Encodes `text`, recognising the exact spellings of the control tokens
    /// that `allowed` permits and inserting their ids; everything else is
    /// literal as in [`encode`](Self::encode).
    pub fn encode_with_specials(&self, text: &str, allowed: SpecialTokenPolicy) -> Vec<u16> {
        match self.try_encode_with_specials(text, allowed) {
            Ok(ids) => ids,
            Err(error) => {
                tracing::error!(
                    %error,
                    profile = ?self.profile,
                    "pre-tokenisation failed; encoding raw bytes without merges"
                );
                text.bytes().map(u16::from).collect()
            }
        }
    }

    /// Raw bytes of the text tokens in `ids`, concatenated; lossless for any
    /// id sequence. Control ids and unknown ids contribute nothing.
    pub fn decode_bytes(&self, ids: &[u16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            if let Some(token_bytes) = self.token_bytes(id) {
                bytes.extend_from_slice(token_bytes);
            }
        }
        bytes
    }

    /// Decodes `ids` to text. Unknown ids are an error; control ids are an
    /// error unless `allow_special` is `true`, in which case they decode to
    /// their spellings; the concatenated bytes must be valid UTF-8.
    pub fn decode(&self, ids: &[u16], allow_special: bool) -> Result<String, DecodeError> {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            if let Some(token) = SpecialToken::from_id(id) {
                if !allow_special {
                    return Err(DecodeError::SpecialTokenNotAllowed {
                        id,
                        spelling: self.specials.get(token).to_owned(),
                    });
                }
                bytes.extend_from_slice(self.specials.get(token).as_bytes());
            } else if let Some(token_bytes) = self.token_bytes(id) {
                bytes.extend_from_slice(token_bytes);
            } else {
                return Err(DecodeError::UnknownTokenId {
                    id,
                    vocab_size: self.vocab_size(),
                });
            }
        }
        String::from_utf8(bytes).map_err(|error| {
            let utf8 = error.utf8_error();
            DecodeError::InvalidUtf8 {
                valid_up_to: utf8.valid_up_to(),
                error_len: utf8.error_len(),
            }
        })
    }

    /// Bytes of the text token `id`: `None` for control ids and unknown ids.
    pub fn token_bytes(&self, id: u16) -> Option<&[u8]> {
        self.vocab
            .get(usize::from(id))
            .filter(|bytes| !bytes.is_empty())
            .map(Vec::as_slice)
    }

    /// Id of the text token whose bytes are exactly `bytes`.
    pub fn id_for_bytes(&self, bytes: &[u8]) -> Option<u16> {
        self.bytes_to_id.get(bytes).copied()
    }

    /// Every text token as `(id, bytes)` in ascending id order: the 256 byte
    /// symbols and the learned merges. Control ids are listed by
    /// [`specials`](Self::specials) instead.
    pub fn vocab(&self) -> impl Iterator<Item = (u16, &[u8])> {
        self.vocab
            .iter()
            .enumerate()
            .filter(|(_, bytes)| !bytes.is_empty())
            .map(|(id, bytes)| (id as u16, bytes.as_slice()))
    }

    /// Number of tokens `text` encodes to.
    pub fn token_count(&self, text: &str) -> usize {
        self.encode(text).len()
    }

    /// Compression of `text` in bytes per token: `len(text) / token_count(text)`.
    /// Empty text has no ratio and yields `1.0`.
    pub fn compression(&self, text: &str) -> f64 {
        let tokens = self.token_count(text);
        if tokens == 0 {
            1.0
        } else {
            text.len() as f64 / tokens as f64
        }
    }
}
