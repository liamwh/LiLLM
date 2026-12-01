//! Versioned causal n-gram hashing and bounded training-sample diagnostics.

use std::collections::{BTreeMap, HashSet};

use serde::Serialize;
use thiserror::Error;

use crate::config::{HashedNgramConfig, ModelConfig, NgramHash};

// Native tokenizer v1 uses fixed IDs independently of special-token spellings.
const PAD: u32 = 256;
const BOS: u32 = 257;
const SAMPLE_LIMIT: usize = 4096;

/// FNV-1a v1 over `seed:u64 LE || order:u8 || token_ids:[u32 LE; order]`.
/// Each byte is XORed before multiplying modulo 2^64. The offset basis and
/// prime are the standard FNV-1a 64 constants. Row zero is never a hash result.
/// Returns `None` for an unsupported order or zero usable buckets.
#[must_use]
pub fn fnv1a64_bucket(seed: u64, token_ids: &[u32], buckets: u32) -> Option<u32> {
    if !(2..=3).contains(&token_ids.len()) || buckets == 0 {
        return None;
    }
    Some(bucket(seed, token_ids, buckets))
}

fn bucket(seed: u64, token_ids: &[u32], buckets: u32) -> u32 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;
    let hash = seed
        .to_le_bytes()
        .into_iter()
        .chain([token_ids.len() as u8])
        .chain(token_ids.iter().flat_map(|id| id.to_le_bytes()))
        .fold(OFFSET, |h, byte| (h ^ u64::from(byte)).wrapping_mul(PRIME));
    1 + (hash % u64::from(buckets)) as u32
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub(crate) struct Key([u32; 3]);

impl Key {
    pub(crate) fn bucket(self, cfg: &HashedNgramConfig, order: u8, buckets: u32) -> u32 {
        match cfg.hash_algorithm {
            NgramHash::Fnv1a64 => bucket(cfg.seed, &self.0[3 - usize::from(order)..], buckets),
        }
    }
}

/// Only the last `max_order - 1` valid input tokens, not labels or KV state.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct History {
    last_position: i64,
    last: [u32; 2],
    len: usize,
}

impl History {
    /// A valid BOS can be the first token of a later lookup but never sees
    /// earlier history. Masked queries and PAD both break the chain. Position
    /// discontinuities start a new chain, even if the attention mask permits
    /// earlier keys. The caller supplies same-segment access at each lag.
    pub(crate) fn consume(
        &mut self,
        token: u32,
        position: i64,
        allowed: &[bool],
    ) -> [Option<Key>; 2] {
        if token == PAD || !allowed[0] {
            self.len = 0;
            return [None, None];
        }
        if token == BOS || self.last_position.checked_add(1) != Some(position) {
            self.len = 0;
        }
        let bigram = self.len >= 1 && allowed[1];
        let trigram = self.len >= 2 && bigram && allowed[2];
        let keys = [
            bigram.then_some(Key([0, self.last[1], token])),
            trigram.then_some(Key([self.last[0], self.last[1], token])),
        ];
        if allowed.len() == 3 {
            self.last[0] = self.last[1];
        }
        self.last[1] = token;
        self.last_position = position;
        self.len = (self.len + 1).min(allowed.len() - 1);
        keys
    }
}

/// Invalid host metadata for a packed training sample.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum NgramDiagnosticsError {
    /// Every input slice must have the declared `[rows, slots]` shape.
    #[error("n-gram diagnostics require matching nonempty packed input slices")]
    Shape,
    /// Token IDs must be in vocabulary, positions nonnegative and padding segment IDs `-1`.
    #[error("n-gram diagnostics received invalid token, position or segment IDs")]
    Index,
}

/// Actual lookup frequencies and distinct-key collisions for one order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct NgramOrderReport {
    /// N-gram order, matching the configuration's concatenation order.
    pub order: u8,
    /// Number of usable buckets, excluding reserved row zero.
    pub buckets: u32,
    /// Valid lookup occurrences, including repeats of the same key.
    pub valid_hits: u64,
    /// Slots mapped to row zero, including padded queries and missing history.
    pub masked_hits: u64,
    /// Exact count of distinct token sequences among the valid lookups.
    pub distinct_ngrams: u64,
    /// Number of nonzero buckets hit at least once.
    pub occupied_buckets: u64,
    /// Distinct keys minus occupied buckets. Repeated keys are not collisions.
    pub collision_keys: u64,
    /// Sparse `(nonzero bucket, occurrences)` pairs sorted by bucket number.
    pub bucket_hits: Vec<(u32, u64)>,
}

/// Aggregate collision and access statistics without any token sequences.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct NgramReport {
    /// Hash algorithm used in all reported tables.
    pub hash_algorithm: NgramHash,
    /// Version of the byte framing and bucket mapping.
    pub hash_version: u32,
    /// Fixed seed used for the bucket mapping.
    pub seed: u64,
    /// Number of elements stored in each table row.
    pub width: usize,
    /// Maximum sampled input slots over the observer's lifetime.
    pub sample_limit: usize,
    /// Sampled input slots, including padding, common to all orders.
    pub sampled_positions: usize,
    /// Statistics in configuration order.
    pub orders: Vec<NgramOrderReport>,
}

#[derive(Default)]
struct TableSample {
    distinct: HashSet<Key>,
    bucket_hits: BTreeMap<u32, u64>,
    valid_hits: u64,
}

/// Exact bounded accumulator for the first 4096 row-major input slots observed
/// in a deterministic training sample. It uses neither target IDs nor a
/// vocabulary learned from data. No keys are retained in the finished report.
pub struct NgramDiagnostics {
    cfg: HashedNgramConfig,
    vocab_size: usize,
    sampled_positions: usize,
    samples: [TableSample; 2],
}

impl NgramDiagnostics {
    /// Return an accumulator only for a model with hashed memory enabled.
    pub fn new(cfg: &ModelConfig) -> Option<Self> {
        Some(Self {
            cfg: cfg.ngram_memory()?.clone(),
            vocab_size: cfg.shape().vocab_size,
            sampled_positions: 0,
            samples: std::array::from_fn(|_| TableSample::default()),
        })
    }

    /// Observe independent packed training windows, as used by model forward.
    /// History never carries across rows or calls. `-1` is the padding
    /// segment; a changed segment starts fresh even at a consecutive position.
    /// Once the fixed sample is full, remaining slots are not inspected.
    pub fn observe(
        &mut self,
        token_ids: &[i32],
        position_ids: &[i32],
        segment_ids: &[i32],
        [rows, slots]: [usize; 2],
    ) -> Result<(), NgramDiagnosticsError> {
        let size = rows
            .checked_mul(slots)
            .filter(|&n| n > 0)
            .ok_or(NgramDiagnosticsError::Shape)?;
        if [token_ids.len(), position_ids.len(), segment_ids.len()] != [size; 3] {
            return Err(NgramDiagnosticsError::Shape);
        }
        let take = size.min(SAMPLE_LIMIT - self.sampled_positions);
        // Validate the observed prefix before changing counters on a rejected call.
        if token_ids[..take]
            .iter()
            .any(|&id| id < 0 || id as usize >= self.vocab_size)
            || position_ids[..take].iter().any(|&position| position < 0)
            || segment_ids[..take].iter().any(|&segment| segment < -1)
        {
            return Err(NgramDiagnosticsError::Index);
        }
        let max_order = self.cfg.max_order();
        for row in (0..take).step_by(slots) {
            let mut history = History::default();
            let mut previous_segment = -1;
            for i in row..take.min(row + slots) {
                let segment = segment_ids[i];
                if segment != previous_segment {
                    history = History::default();
                }
                previous_segment = segment;
                let allowed = [segment >= 0; 3];
                let keys = history.consume(
                    token_ids[i] as u32,
                    i64::from(position_ids[i]),
                    &allowed[..max_order],
                );
                for (order, buckets) in self.cfg.tables() {
                    let index = usize::from(order - 2);
                    if let Some(key) = keys[index] {
                        let sample = &mut self.samples[index];
                        sample.valid_hits += 1;
                        sample.distinct.insert(key);
                        *sample
                            .bucket_hits
                            .entry(key.bucket(&self.cfg, order, buckets))
                            .or_default() += 1;
                    }
                }
            }
        }
        self.sampled_positions += take;
        Ok(())
    }

    /// Finish the sample and release its distinct-key sets.
    pub fn finish(self) -> NgramReport {
        let mut samples = self.samples;
        NgramReport {
            hash_algorithm: self.cfg.hash_algorithm,
            hash_version: self.cfg.hash_version,
            seed: self.cfg.seed,
            width: self.cfg.width,
            sample_limit: SAMPLE_LIMIT,
            sampled_positions: self.sampled_positions,
            orders: self
                .cfg
                .tables()
                .map(|(order, buckets)| {
                    let sample = std::mem::take(&mut samples[usize::from(order - 2)]);
                    let distinct_ngrams = sample.distinct.len() as u64;
                    let occupied_buckets = sample.bucket_hits.len() as u64;
                    NgramOrderReport {
                        order,
                        buckets,
                        valid_hits: sample.valid_hits,
                        masked_hits: self.sampled_positions as u64 - sample.valid_hits,
                        distinct_ngrams,
                        occupied_buckets,
                        collision_keys: distinct_ngrams - occupied_buckets,
                        bucket_hits: sample.bucket_hits.into_iter().collect(),
                    }
                })
                .collect(),
        }
    }
}
