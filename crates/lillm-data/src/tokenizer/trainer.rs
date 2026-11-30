//! Training: corpus preparation, the transparent reference trainer (recounts
//! every pair after every merge) and the incremental pair-count trainer that
//! produces the identical merge list.
//!
//! # Algorithm
//!
//! Input is the multiset of pre-tokens of the training documents, where a
//! pre-token `w` has weight `c(w)` equal to its number of occurrences. A
//! pre-token is a sequence of symbols that starts as its bytes
//! `(b_0, ..., b_{L-1})`, `b_i` being the byte's id. For the current symbol
//! sequences the weighted count of an adjacent pair is
//!
//! ```text
//! count(a, b) = Σ_w  c(w) · |{ i : w_i = a ∧ w_{i+1} = b }|
//! ```
//!
//! (overlapping occurrences are all counted, so `aaa` contributes `2` to
//! `count(a, a)`). One training step selects
//!
//! ```text
//! (a*, b*) = argmax_{(a,b)} ( count(a,b),  -(a, b) )   -- lexicographic
//! ```
//!
//! i.e. the highest count, ties broken by the *lowest* `(left id, right id)`.
//! The selected pair is merged in every pre-token: scanning left to right, each
//! occurrence whose two symbols are still unmerged is replaced by a new symbol
//! with the next free id (`263 + rank`), so `aaa` becomes `aa` + `a`. Training
//! stops when the vocabulary reaches the requested size or when the best count
//! is below [`MIN_PAIR_COUNT`] (`2`); the actual vocabulary size is reported.
//!
//! No step depends on the document order or on randomness, so the same corpus
//! always yields the same merge list (spec §3.2 "deterministic merges", [R24],
//! [R31]).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::encoding::Pair;
use super::pretokenize::PretokenizerProfile;
use super::{TokenizerError, FIRST_LEARNED_ID, MAX_VOCAB_SIZE, MIN_VOCAB_SIZE};

/// A pair must occur at least this often (weighted) to be merged.
pub const MIN_PAIR_COUNT: u32 = 2;

/// One learned merge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeRecord {
    /// Id of the left symbol.
    pub left: u16,
    /// Id of the right symbol.
    pub right: u16,
    /// Id of the merged token: `263 + rank`.
    pub new_id: u16,
    /// Bytes of the merged token: `token_bytes(left) ++ token_bytes(right)`.
    pub pair_bytes: Vec<u8>,
    /// Weighted occurrence count of the pair at the moment it was merged.
    pub count_at_merge: u32,
}

/// Why training stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The requested vocabulary size was reached.
    VocabSizeReached,
    /// No pair occurred often enough (see [`MIN_PAIR_COUNT`]) any more.
    NoPairWithCountAtLeastTwo,
}

/// Which trainer implementation produced a tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainAlgorithm {
    /// Reference implementation that recounts every pair after every merge.
    ReferenceRecount,
    /// Incremental pair-count maintenance with a lazy max-heap.
    IncrementalPairCount,
}

/// Tie-breaking rule for equally frequent pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TieBreak {
    /// Lowest left id, then lowest right id.
    LowestLeftIdThenRightId,
}

/// How overlapping occurrences of the selected pair are merged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlapPolicy {
    /// Non-overlapping occurrences, left to right (`aaa` becomes `aa` + `a`).
    NonOverlappingLeftToRight,
}

/// The (fixed) trainer configuration recorded in the manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainerConfig {
    /// Trainer implementation.
    pub algorithm: TrainAlgorithm,
    /// Requested total vocabulary size (bytes + control tokens + merges).
    pub requested_vocab_size: usize,
    /// Minimum weighted pair count to merge (always [`MIN_PAIR_COUNT`]).
    pub min_pair_count: u32,
    /// Tie-breaking rule.
    pub tie_break: TieBreak,
    /// Overlap policy.
    pub overlap_policy: OverlapPolicy,
}

/// Fingerprint of the training corpus.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusStats {
    /// Lower-case hex SHA-256 of `le64(len(doc_0)) ‖ doc_0 ‖ le64(len(doc_1)) ‖ doc_1 ‖ ...`
    /// over the UTF-8 documents in the order they were supplied.
    pub sha256: String,
    /// Number of documents.
    pub documents: u64,
    /// Total UTF-8 bytes.
    pub bytes: u64,
}

/// Everything training observed, kept with the tokenizer and stored in the
/// manifest (spec §3.2: report actual vocabulary size and the merge list).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainReport {
    /// Requested total vocabulary size.
    pub requested_vocab_size: usize,
    /// Actual total vocabulary size (`263 + merges.len()`).
    pub vocab_size: usize,
    /// Learned merges in rank order.
    pub merges: Vec<MergeRecord>,
    /// Why training stopped.
    pub stop_reason: StopReason,
    /// Number of merges for which another pair had the same count.
    pub tie_steps: usize,
    /// Total number of pre-tokens in the corpus.
    pub pre_token_occurrences: u64,
    /// Number of distinct pre-tokens of at least two bytes.
    pub unique_pre_tokens: usize,
    /// Corpus fingerprint.
    pub corpus: CorpusStats,
    /// Trainer configuration.
    pub trainer: TrainerConfig,
}

/// A unique pre-token with its occurrence count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TrainingWord {
    /// Current symbol sequence (initially the bytes).
    pub symbols: Vec<u16>,
    /// Occurrences in the corpus.
    pub count: u64,
}

/// The pre-tokenised corpus.
#[derive(Debug)]
pub(crate) struct Corpus {
    /// Distinct pre-tokens of at least two bytes, sorted by bytes.
    pub words: Vec<TrainingWord>,
    /// Document fingerprint.
    pub stats: CorpusStats,
    /// Total pre-token occurrences (including single bytes).
    pub pre_token_occurrences: u64,
}

/// Rejects vocabulary sizes outside `263..=65 535`.
pub(crate) fn validate_vocab_size(vocab_size: usize) -> Result<(), TokenizerError> {
    if vocab_size < MIN_VOCAB_SIZE {
        return Err(TokenizerError::VocabSizeTooSmall {
            requested: vocab_size,
        });
    }
    if vocab_size > MAX_VOCAB_SIZE {
        return Err(TokenizerError::VocabSizeTooLarge {
            requested: vocab_size,
        });
    }
    Ok(())
}

/// Pre-tokenises the documents and aggregates equal pre-tokens.
pub(crate) fn prepare_corpus<I, S>(
    docs: I,
    profile: PretokenizerProfile,
) -> Result<Corpus, TokenizerError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut hasher = Sha256::new();
    let mut counts: HashMap<Vec<u8>, u64> = HashMap::new();
    let mut documents = 0u64;
    let mut bytes = 0u64;
    let mut pre_token_occurrences = 0u64;
    for doc in docs {
        let text = doc.as_ref();
        hasher.update((text.len() as u64).to_le_bytes());
        hasher.update(text.as_bytes());
        documents += 1;
        bytes += text.len() as u64;
        for pre_token in profile.pre_tokenize(text)? {
            pre_token_occurrences += 1;
            if pre_token.len() >= 2 {
                *counts.entry(pre_token.as_bytes().to_vec()).or_default() += 1;
            }
        }
    }
    let mut words: Vec<TrainingWord> = counts
        .into_iter()
        .map(|(bytes, count)| TrainingWord {
            symbols: bytes.iter().map(|&byte| u16::from(byte)).collect(),
            count,
        })
        .collect();
    words.sort_by(|a, b| a.symbols.cmp(&b.symbols));
    Ok(Corpus {
        words,
        stats: CorpusStats {
            sha256: hex::encode(hasher.finalize()),
            documents,
            bytes,
        },
        pre_token_occurrences,
    })
}

/// Merges every non-overlapping occurrence of `(left, right)` in `symbols`,
/// scanning left to right. `None` when the pair does not occur.
pub(crate) fn merge_word(symbols: &[u16], left: u16, right: u16, new_id: u16) -> Option<Vec<u16>> {
    let first = symbols
        .windows(2)
        .position(|window| window[0] == left && window[1] == right)?;
    let mut merged = Vec::with_capacity(symbols.len() - 1);
    merged.extend_from_slice(&symbols[..first]);
    let mut i = first;
    while i < symbols.len() {
        if i + 1 < symbols.len() && symbols[i] == left && symbols[i + 1] == right {
            merged.push(new_id);
            i += 2;
        } else {
            merged.push(symbols[i]);
            i += 1;
        }
    }
    Some(merged)
}

/// State accumulated by both trainers while they merge.
#[derive(Debug)]
pub(crate) struct TrainRun {
    /// Merge list in rank order.
    pub merges: Vec<MergeRecord>,
    /// Bytes of every text id: `0..=255` byte symbols, then merged tokens.
    pub vocab_bytes: Vec<Vec<u8>>,
    /// Why the loop ended.
    pub stop_reason: StopReason,
    /// Number of merges decided by the tie-break rule.
    pub tie_steps: usize,
}

impl TrainRun {
    fn new() -> Self {
        Self {
            merges: Vec::new(),
            vocab_bytes: (0..256).map(|byte| vec![byte as u8]).collect(),
            stop_reason: StopReason::VocabSizeReached,
            tie_steps: 0,
        }
    }

    fn new_id(&self) -> u16 {
        FIRST_LEARNED_ID + self.merges.len() as u16
    }

    fn record(&mut self, pair: Pair, count: u64) -> Result<(), TokenizerError> {
        let mut bytes = self.vocab_bytes[usize::from(pair.0)].clone();
        bytes.extend_from_slice(&self.vocab_bytes[usize::from(pair.1)]);
        self.vocab_bytes.push(bytes.clone());
        self.merges.push(MergeRecord {
            left: pair.0,
            right: pair.1,
            new_id: self.new_id(),
            pair_bytes: bytes,
            count_at_merge: u32::try_from(count).map_err(|_| TokenizerError::CountOverflow {
                pair,
                count,
            })?,
        });
        Ok(())
    }

    fn finish(self) -> Self {
        self
    }
}

/// Reference trainer: recounts every pair after every merge.
pub(crate) fn train_reference(
    words: &mut [TrainingWord],
    vocab_size: usize,
) -> Result<TrainRun, TokenizerError> {
    let mut run = TrainRun::new();
    while MIN_VOCAB_SIZE + run.merges.len() < vocab_size {
        let mut counts: HashMap<Pair, u64> = HashMap::new();
        for word in words.iter() {
            for window in word.symbols.windows(2) {
                *counts.entry((window[0], window[1])).or_default() += word.count;
            }
        }
        let best = counts
            .iter()
            .max_by_key(|&(pair, &count)| (count, Reverse(pair)));
        let Some((&pair, &count)) = best else {
            run.stop_reason = StopReason::NoPairWithCountAtLeastTwo;
            break;
        };
        if count < u64::from(MIN_PAIR_COUNT) {
            run.stop_reason = StopReason::NoPairWithCountAtLeastTwo;
            break;
        }
        if counts.values().filter(|&&other| other == count).count() > 1 {
            run.tie_steps += 1;
        }
        let new_id = run.new_id();
        for word in words.iter_mut() {
            if let Some(merged) = merge_word(&word.symbols, pair.0, pair.1, new_id) {
                word.symbols = merged;
            }
        }
        run.record(pair, count)?;
    }
    Ok(run.finish())
}

/// Heap entry of the incremental trainer. `Ord` is count ascending, then pair
/// descending, so the max-heap yields the highest count with the lowest pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Candidate {
    count: u64,
    pair: Reverse<Pair>,
}

struct Incremental<'a> {
    words: &'a mut [TrainingWord],
    counts: HashMap<Pair, u64>,
    /// Pair to the indices of the words that currently contain it.
    index: HashMap<Pair, HashSet<usize>>,
    heap: BinaryHeap<Candidate>,
}

impl<'a> Incremental<'a> {
    fn new(words: &'a mut [TrainingWord]) -> Self {
        let mut counts: HashMap<Pair, u64> = HashMap::new();
        let mut index: HashMap<Pair, HashSet<usize>> = HashMap::new();
        for (word_index, word) in words.iter().enumerate() {
            for window in word.symbols.windows(2) {
                let pair = (window[0], window[1]);
                *counts.entry(pair).or_default() += word.count;
                index.entry(pair).or_default().insert(word_index);
            }
        }
        let heap = counts
            .iter()
            .map(|(&pair, &count)| Candidate {
                count,
                pair: Reverse(pair),
            })
            .collect();
        Self {
            words,
            counts,
            index,
            heap,
        }
    }

    /// A heap entry is current when it carries the pair's present count.
    fn is_current(&self, candidate: Candidate) -> bool {
        candidate.count > 0 && self.counts.get(&candidate.pair.0) == Some(&candidate.count)
    }

    fn pop_best(&mut self) -> Option<Candidate> {
        while let Some(candidate) = self.heap.pop() {
            if self.is_current(candidate) {
                return Some(candidate);
            }
        }
        None
    }

    /// Count of the second-best pair (after discarding stale entries).
    fn runner_up_count(&mut self) -> Option<u64> {
        while let Some(&top) = self.heap.peek() {
            if self.is_current(top) {
                return Some(top.count);
            }
            self.heap.pop();
        }
        None
    }

    /// Merges `pair` in every word that contains it and updates the counts,
    /// the index and the heap for the affected words only.
    fn apply(&mut self, pair: Pair, new_id: u16) {
        let affected: Vec<usize> = self
            .index
            .remove(&pair)
            .map(|set| set.into_iter().collect())
            .unwrap_or_default();
        let mut touched: Vec<Pair> = Vec::new();
        for &word_index in &affected {
            let count = self.words[word_index].count;
            for window in self.words[word_index].symbols.windows(2) {
                let old = (window[0], window[1]);
                if let Some(current) = self.counts.get_mut(&old) {
                    *current -= count;
                }
                if let Some(set) = self.index.get_mut(&old) {
                    set.remove(&word_index);
                }
                touched.push(old);
            }
            if let Some(merged) = merge_word(&self.words[word_index].symbols, pair.0, pair.1, new_id)
            {
                self.words[word_index].symbols = merged;
                for window in self.words[word_index].symbols.windows(2) {
                    let new = (window[0], window[1]);
                    *self.counts.entry(new).or_default() += count;
                    self.index.entry(new).or_default().insert(word_index);
                    touched.push(new);
                }
            }
        }
        touched.sort_unstable();
        touched.dedup();
        for pair in touched {
            if let Some(&count) = self.counts.get(&pair) {
                if count > 0 {
                    self.heap.push(Candidate {
                        count,
                        pair: Reverse(pair),
                    });
                }
            }
        }
    }
}

/// Incremental trainer: pair counts, an index of the words containing each
/// pair and a lazy max-heap are maintained across merges, so each step only
/// revisits the words that contain the merged pair.
pub(crate) fn train_incremental(
    words: &mut [TrainingWord],
    vocab_size: usize,
) -> Result<TrainRun, TokenizerError> {
    let mut run = TrainRun::new();
    let mut state = Incremental::new(words);
    while MIN_VOCAB_SIZE + run.merges.len() < vocab_size {
        let Some(best) = state.pop_best() else {
            run.stop_reason = StopReason::NoPairWithCountAtLeastTwo;
            break;
        };
        if best.count < u64::from(MIN_PAIR_COUNT) {
            run.stop_reason = StopReason::NoPairWithCountAtLeastTwo;
            break;
        }
        if state.runner_up_count() == Some(best.count) {
            run.tie_steps += 1;
        }
        let pair = best.pair.0;
        state.apply(pair, run.new_id());
        run.record(pair, best.count)?;
    }
    Ok(run.finish())
}
