use std::{fs::File, num::NonZeroU64};

use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    curriculum::DifficultyScores,
    shards::{ShardIndex, ShardSet},
};

use super::BatchingError;

pub(super) const VERSION: &[u8] = b"lillm-curriculum-raw-target-warmup-v1";

/// First-epoch curriculum with an immutable, training-only difficulty fit.
#[derive(Debug)]
pub struct CurriculumPlan {
    scores: DifficultyScores,
    warmup_raw_targets: NonZeroU64,
}

impl CurriculumPlan {
    /// A target budget for choosing new documents, not a document truncation
    /// threshold. A document selected during warmup finishes normally even if
    /// its last target falls after the budget. Later epochs use the ordinary
    /// shard-local shuffled plan.
    pub fn new(scores: DifficultyScores, warmup_raw_targets: NonZeroU64) -> Self {
        Self {
            scores,
            warmup_raw_targets,
        }
    }

    /// The immutable train-only fit used by the strategy.
    pub fn scores(&self) -> &DifficultyScores {
        &self.scores
    }

    /// Number of already-consumed raw target positions after which new
    /// documents come from the uniform permutation of the remainder.
    pub fn warmup_raw_targets(&self) -> NonZeroU64 {
        self.warmup_raw_targets
    }
}

/// State for the next document selection or its in-flight continuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurriculumProgress {
    /// Number of opened buckets, including empty buckets.
    pub open_buckets: u8,
    /// All remaining eligible documents are in the uniform phase.
    pub uniform: bool,
}

pub(super) struct EpochOrder {
    scores: DifficultyScores,
    order: Vec<usize>,
    /// First selection rank at which each bucket was opened.
    opened_at: Vec<usize>,
    uniform_at: usize,
    shard_starts: Vec<usize>,
    indices: Vec<ShardIndex>,
    file: Option<(usize, File)>,
    document: Option<(usize, Vec<u16>)>,
}

impl EpochOrder {
    pub(super) fn new(
        shards: &ShardSet,
        plan: CurriculumPlan,
        seed: u64,
    ) -> Result<Self, BatchingError> {
        if !plan.scores.matches(shards.manifest()) {
            return Err(BatchingError::CurriculumSource);
        }
        let manifest = shards.manifest();
        let mut shard_starts = Vec::with_capacity(manifest.shards.len());
        let mut indices = Vec::with_capacity(manifest.shards.len());
        let mut lengths = Vec::new();
        let mut buckets: Vec<Vec<usize>> = (0..plan.scores.metadata().bucket_counts.len())
            .map(|_| Vec::new())
            .collect();
        for shard in 0..manifest.shards.len() {
            shard_starts.push(lengths.len());
            let index = shards.index_shard(shard)?;
            for len in index.document_lengths() {
                let ordinal = lengths.len();
                let score = plan
                    .scores
                    .score(ordinal)
                    .ok_or(BatchingError::CurriculumSource)?;
                buckets[usize::from(score.bucket)].push(ordinal);
                lengths.push(len - 2);
            }
            indices.push(index);
        }
        let mut h = Sha256::new();
        h.update(VERSION);
        h.update(seed.to_le_bytes());
        let mut rng = ChaCha20Rng::from_seed(h.finalize().into());
        let (order, opened_at, uniform_at) =
            order_documents(buckets, &lengths, plan.warmup_raw_targets, &mut rng);
        Ok(Self {
            scores: plan.scores,
            order,
            opened_at,
            uniform_at,
            shard_starts,
            indices,
            file: None,
            document: None,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.order.len()
    }

    pub(super) fn progress(&self, epoch: usize, rank: usize) -> CurriculumProgress {
        let uniform = epoch > 0 || rank >= self.uniform_at;
        let n = if uniform {
            self.opened_at.len()
        } else {
            self.opened_at.partition_point(|&opened| opened <= rank)
        };
        CurriculumProgress {
            open_buckets: n as u8,
            uniform,
        }
    }

    pub(super) fn bucket_count(&self) -> usize {
        self.opened_at.len()
    }

    pub(super) fn bucket(&self, shard: usize, document: usize) -> Option<u8> {
        self.scores
            .score(self.shard_starts[shard] + document)
            .map(|score| score.bucket)
    }

    pub(super) fn coordinate(&self, rank: usize) -> (usize, usize) {
        let ordinal = self.order[rank];
        let shard = self.shard_starts.partition_point(|&start| start <= ordinal) - 1;
        (shard, ordinal - self.shard_starts[shard])
    }

    pub(super) fn document_len(&self, rank: usize) -> usize {
        let (shard, document) = self.coordinate(rank);
        self.indices[shard].document_len(document)
    }

    pub(super) fn release(&mut self) {
        self.document = None;
        self.file = None;
    }

    pub(super) fn document(&mut self, rank: usize) -> Result<&[u16], BatchingError> {
        if self
            .document
            .as_ref()
            .is_none_or(|(active, _)| *active != rank)
        {
            let (shard, document) = self.coordinate(rank);
            if self
                .file
                .as_ref()
                .is_none_or(|(active, _)| *active != shard)
            {
                self.file = Some((shard, self.indices[shard].open_file()?));
            }
            let (_, file) = self.file.as_ref().ok_or(BatchingError::Cursor)?;
            self.document = Some((rank, self.indices[shard].document(file, document)?));
        }
        self.document
            .as_ref()
            .map(|(_, ids)| ids.as_slice())
            .ok_or(BatchingError::Cursor)
    }
}

// Draw uniformly in the current open pool. At a selection with r raw targets
// already consumed, open bucket 0 plus floor(r * buckets / budget). If the
// pool is empty, skip empty/exhausted buckets until it has another document.
// Once the budget is met, append a Fisher-Yates permutation of the exact
// global remainder. The pool, bucket lists and permutation hold document
// ordinals only, never token data. Each ordinal enters and leaves once.
fn order_documents(
    mut buckets: Vec<Vec<usize>>,
    raw_lengths: &[usize],
    horizon: NonZeroU64,
    rng: &mut ChaCha20Rng,
) -> (Vec<usize>, Vec<usize>, usize) {
    let mut order = Vec::with_capacity(raw_lengths.len());
    let mut pool = Vec::new();
    let mut opened_at = vec![usize::MAX; buckets.len()];
    let mut opened = 0;
    let mut raw = 0u128;
    let horizon = u128::from(horizon.get());
    while order.len() < raw_lengths.len() && raw < horizon {
        let scheduled = 1 + (raw * buckets.len() as u128 / horizon) as usize;
        while opened < scheduled || (opened < buckets.len() && pool.is_empty()) {
            opened_at[opened] = order.len();
            pool.append(&mut buckets[opened]);
            opened += 1;
        }
        let picked = pool.swap_remove(rng.random_range(0..pool.len()));
        raw += raw_lengths[picked] as u128;
        order.push(picked);
    }
    let uniform_at = order.len();
    for bucket in &mut buckets[opened..] {
        pool.append(bucket);
    }
    pool.shuffle(rng);
    order.extend(pool);
    (order, opened_at, uniform_at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curriculum_selection_skips_empty_buckets_and_keeps_remainder() {
        let (order, opened, uniform) = order_documents(
            vec![vec![], vec![0], vec![], vec![1, 2, 3]],
            &[3, 5, 5, 5],
            NonZeroU64::MIN,
            &mut ChaCha20Rng::from_seed([42; 32]),
        );
        assert_eq!(
            opened[..2],
            [0, 0],
            "empty easiest bucket opens the next bucket at the same rank"
        );
        assert_eq!(
            order[0], 0,
            "first eligible document comes from the only nonempty open bucket"
        );
        assert_eq!(uniform, 1, "one document crossed the raw-target budget");
        let mut remaining = order[1..].to_vec();
        remaining.sort_unstable();
        assert_eq!(
            remaining,
            [1, 2, 3],
            "uniform phase receives the full remainder exactly once"
        );
    }
}
