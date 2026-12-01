//! Reproducible, segment-local next-token batches over a tokenised split.

use std::{borrow::Cow, num::NonZeroUsize, sync::mpsc, thread};

use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    shards::{ShardError, ShardReader, ShardSet},
    tokenizer::SpecialToken,
    units::TokenCount,
};

const PLAN_VERSION: &[u8] = b"lillm-packed-v1";

/// Shape and reproducible traversal of a split.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchConfig {
    /// Number of windows per batch (the last batch of an epoch may have fewer).
    pub rows: NonZeroUsize,
    /// Input/target slots per window.
    pub sequence_len: NonZeroUsize,
    /// ChaCha20 seed used for independent shard and document permutations.
    pub seed: u64,
    /// Number of times to visit the split.
    pub epochs: NonZeroUsize,
}

/// Durable next-unconsumed position, bound to the exact manifest and batch plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchCursor {
    plan: [u8; 32],
    epoch: usize,
    shard: usize,
    document: usize,
    offset: usize,
}

impl BatchCursor {
    /// Zero-based epoch containing the next item, or the epoch count at exhaustion.
    pub fn epoch(&self) -> usize {
        self.epoch
    }
}

/// Token-work counters for a batch. Counts refer to query slots, not to
/// separately allocated tensors or overlapping look-ahead reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchTokenCounts {
    /// Input slots processed by the model, including padding.
    pub processed: TokenCount,
    /// Number of supervised next-token labels.
    pub valid: TokenCount,
    /// Padding slots that do not participate in loss or attention.
    pub padded: TokenCount,
    /// Non-padding slots revisited in the second and later epochs.
    pub repeated: TokenCount,
}

/// A batch of independent, fixed-length windows, all fields row-major.
///
/// Query `q` can attend to key `k` iff `k <= q` in the same row and
/// `segment_ids[q] == segment_ids[k] >= 0`. Padding queries have no eligible
/// keys. The model must define their masked attention output as zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedBatch {
    /// Actual number of windows in this batch.
    pub rows: usize,
    /// Slots per window.
    pub sequence_len: usize,
    /// Model input token IDs.
    pub input_ids: Vec<i32>,
    /// Position relative to this window's segment start (padding uses zero).
    pub position_ids: Vec<i32>,
    /// Shifted targets; inactive slots contain PAD, always a valid vocabulary ID.
    pub target_ids: Vec<i32>,
    /// Whether each target contributes to the objective.
    pub loss_mask: Vec<bool>,
    /// Segment identity per row, or `-1` for padding.
    pub segment_ids: Vec<i32>,
    /// Input and loss counters.
    pub counts: BatchTokenCounts,
}

/// Packing or cursor validation failed.
#[derive(Debug, thiserror::Error)]
pub enum BatchingError {
    /// Batch shape cannot be represented.
    #[error("batch shape exceeds supported dimensions")]
    Shape,
    /// Cursor belongs to another plan or is not a valid position.
    #[error("invalid packed batch cursor")]
    Cursor,
    /// Shard verification or reading failed.
    #[error(transparent)]
    Shard(#[from] ShardError),
    /// Prefetch worker could not be started.
    #[error("cannot start batch prefetch: {0}")]
    Prefetch(#[source] std::io::Error),
    /// Prefetch did not reach a terminal result.
    #[error("batch prefetch worker exited unexpectedly")]
    PrefetchExited,
}

/// Packs documents from one shard at a time. Shard and document permutations
/// are Fisher-Yates shuffles with independent ChaCha20 streams, keyed by
/// `SHA-256(version || domain || seed || epoch || shard_index)` (integers LE).
///
/// From document tokens `t[0..n]`, emit pairs `(t[i], t[i+1])` for `0 <= i < n-1`.
/// The final EOS is a label, never a document-crossing input query. A long
/// document may use the first token of its next window as its last label;
/// that token is not visible to attention in the current window. Continuations
/// restart local positions at zero and cannot attend to previous windows.
pub struct Batcher {
    shards: ShardSet,
    config: BatchConfig,
    plan: [u8; 32],
    state: Option<Epoch>,
}

struct Epoch {
    index: usize,
    order: Vec<usize>,
    active: Option<ActiveShard>,
}

struct ActiveShard {
    order_index: usize,
    reader: ShardReader,
    docs: Vec<usize>,
    owned: Option<(usize, Vec<u16>)>,
}

impl ActiveShard {
    fn document(&mut self, index: usize) -> Result<&[u16], ShardError> {
        let document = self.docs[index];
        // Retain a positional document while processing its continuations.
        // Mapped documents borrow directly from the sealed shard.
        if self.owned.as_ref().is_some_and(|(id, _)| *id == document) {
            return self
                .owned
                .as_ref()
                .map(|(_, ids)| ids.as_slice())
                .ok_or_else(|| ShardError::Invalid("missing decoded document".into()));
        }
        match self.reader.document(document)? {
            Cow::Borrowed(ids) => Ok(ids),
            Cow::Owned(ids) => Ok(&self.owned.insert((document, ids)).1),
        }
    }
}

impl Batcher {
    /// Creates a batch plan without loading any shards.
    pub fn new(shards: ShardSet, config: BatchConfig) -> Result<Self, BatchingError> {
        if config.sequence_len.get() > i32::MAX as usize
            || config
                .rows
                .get()
                .checked_mul(config.sequence_len.get())
                .is_none_or(|n| n > (i32::MAX as usize))
        {
            return Err(BatchingError::Shape);
        }
        let mut h = Sha256::new();
        h.update(PLAN_VERSION);
        h.update(shards.digest());
        h.update(config.seed.to_le_bytes());
        h.update((config.rows.get() as u64).to_le_bytes());
        h.update((config.sequence_len.get() as u64).to_le_bytes());
        h.update((config.epochs.get() as u64).to_le_bytes());
        Ok(Self {
            shards,
            config,
            plan: h.finalize().into(),
            state: None,
        })
    }

    /// The cursor to use before the first batch.
    pub fn start(&self) -> BatchCursor {
        BatchCursor {
            plan: self.plan,
            epoch: 0,
            shard: 0,
            document: 0,
            offset: 0,
        }
    }

    /// Rejects cursors from another batch plan and offsets outside document bounds.
    pub fn validate_cursor(&self, cursor: &BatchCursor) -> Result<(), BatchingError> {
        if self.check_cursor(cursor)? || cursor.offset == 0 {
            return Ok(());
        }
        if let Some(active) = self
            .state
            .as_ref()
            .filter(|e| e.index == cursor.epoch)
            .and_then(|e| e.active.as_ref())
            .filter(|shard| shard.order_index == cursor.shard)
        {
            return validate_offset(active, cursor);
        }
        let order = self.shard_order(cursor.epoch);
        let active = self.open(cursor, order[cursor.shard])?;
        validate_offset(&active, cursor)
    }

    fn check_cursor(&self, cursor: &BatchCursor) -> Result<bool, BatchingError> {
        let epochs = self.config.epochs.get();
        if cursor.plan != self.plan || cursor.epoch > epochs {
            return Err(BatchingError::Cursor);
        }
        if cursor.epoch == epochs {
            if cursor.shard != 0 || cursor.document != 0 || cursor.offset != 0 {
                return Err(BatchingError::Cursor);
            }
            return Ok(true);
        }
        let index = if let Some(state) = self.state.as_ref().filter(|s| s.index == cursor.epoch) {
            state.order.get(cursor.shard).copied()
        } else {
            self.shard_order(cursor.epoch).get(cursor.shard).copied()
        }
        .ok_or(BatchingError::Cursor)?;
        if cursor.document as u64 >= self.shards.manifest().shards[index].documents {
            return Err(BatchingError::Cursor);
        }
        Ok(false)
    }

    /// Returns the next batch and the next cursor without advancing the caller's
    /// committed position. Passing the same cursor again replays the same batch.
    pub fn next(
        &mut self,
        cursor: &BatchCursor,
    ) -> Result<Option<(PackedBatch, BatchCursor)>, BatchingError> {
        if self.check_cursor(cursor)? {
            return Ok(None);
        }
        let mut next = cursor.clone();
        let sequence_len = self.config.sequence_len.get();
        let max_rows = self.config.rows.get();
        let shard_count = self.shards.manifest().shards.len();
        let max_slots = sequence_len * max_rows;
        let pad = i32::from(SpecialToken::Pad.id());
        let mut batch = PackedBatch {
            rows: 0,
            sequence_len,
            input_ids: Vec::with_capacity(max_slots),
            target_ids: Vec::with_capacity(max_slots),
            position_ids: Vec::with_capacity(max_slots),
            segment_ids: Vec::with_capacity(max_slots),
            loss_mask: Vec::with_capacity(max_slots),
            counts: BatchTokenCounts {
                processed: TokenCount::ZERO,
                valid: TokenCount::ZERO,
                padded: TokenCount::ZERO,
                repeated: TokenCount::ZERO,
            },
        };
        let mut valid = 0;
        while batch.rows < max_rows && next.epoch == cursor.epoch {
            let mut segment = 0i32;
            let row_end = batch.input_ids.len() + sequence_len;
            while batch.input_ids.len() < row_end && next.epoch == cursor.epoch {
                let active = self.active(&next)?;
                validate_offset(active, &next)?;
                let doc_count = active.docs.len();
                let doc = active.document(next.document)?;
                let remaining = doc.len() - 1 - next.offset;
                let length = remaining.min(row_end - batch.input_ids.len());
                let end = next.offset + length;
                for (p, pair) in doc[next.offset..=end].windows(2).enumerate() {
                    batch.input_ids.push(i32::from(pair[0]));
                    batch.target_ids.push(i32::from(pair[1]));
                    batch.position_ids.push(p as i32);
                    batch.segment_ids.push(segment);
                    batch.loss_mask.push(true);
                }
                valid += length;
                segment += 1;
                next.offset = end;
                if length == remaining {
                    next.offset = 0;
                    next.document += 1;
                    if next.document == doc_count {
                        next.document = 0;
                        next.shard += 1;
                        if next.shard == shard_count {
                            next.shard = 0;
                            next.epoch += 1;
                        }
                    }
                }
            }
            batch.input_ids.resize(row_end, pad);
            batch.target_ids.resize(row_end, pad);
            batch.position_ids.resize(row_end, 0);
            batch.segment_ids.resize(row_end, -1);
            batch.loss_mask.resize(row_end, false);
            batch.rows += 1;
        }
        let processed = batch.input_ids.len();
        batch.counts = BatchTokenCounts {
            processed: TokenCount::new(processed as u64),
            valid: TokenCount::new(valid as u64),
            padded: TokenCount::new((processed - valid) as u64),
            repeated: TokenCount::new(if cursor.epoch > 0 { valid as u64 } else { 0 }),
        };
        Ok(Some((batch, next)))
    }

    fn shard_order(&self, epoch: usize) -> Vec<usize> {
        shuffled(
            self.shards.manifest().shards.len(),
            self.config.seed,
            epoch,
            0,
            b"shards",
        )
    }

    fn open(&self, cursor: &BatchCursor, index: usize) -> Result<ActiveShard, BatchingError> {
        let reader = self.shards.open_shard(index)?;
        let docs = shuffled(
            reader.document_count(),
            self.config.seed,
            cursor.epoch,
            index,
            b"documents",
        );
        Ok(ActiveShard {
            order_index: cursor.shard,
            reader,
            docs,
            owned: None,
        })
    }

    fn active(&mut self, cursor: &BatchCursor) -> Result<&mut ActiveShard, BatchingError> {
        let mut state = match self.state.take() {
            Some(state) if state.index == cursor.epoch => state,
            _ => Epoch {
                index: cursor.epoch,
                order: self.shard_order(cursor.epoch),
                active: None,
            },
        };
        if state
            .active
            .as_ref()
            .is_none_or(|active| active.order_index != cursor.shard)
        {
            // Drop this snapshot before opening the next one.
            drop(state.active.take());
            state.active = Some(self.open(cursor, state.order[cursor.shard])?);
        }
        self.state
            .insert(state)
            .active
            .as_mut()
            .ok_or(BatchingError::Cursor)
    }

    /// Consumes the batcher and produces the same stream on a worker thread.
    /// At most `capacity` completed batches can be queued, plus one in flight.
    pub fn prefetch(
        mut self,
        cursor: BatchCursor,
        capacity: NonZeroUsize,
    ) -> Result<Prefetch, BatchingError> {
        self.validate_cursor(&cursor)?;
        let (sender, receiver) = mpsc::sync_channel(capacity.get());
        let worker = thread::Builder::new()
            .name("lillm-data-prefetch".into())
            .spawn(move || {
                let mut cursor = cursor;
                loop {
                    let result = self.next(&cursor);
                    let terminal = match &result {
                        Ok(Some((_, next))) => {
                            cursor = next.clone();
                            false
                        }
                        _ => true,
                    };
                    if sender.send(result).is_err() || terminal {
                        return;
                    }
                }
            })
            .map_err(BatchingError::Prefetch)?;
        Ok(Prefetch {
            receiver: Some(receiver),
            worker: Some(worker),
        })
    }
}

fn validate_offset(active: &ActiveShard, cursor: &BatchCursor) -> Result<(), BatchingError> {
    if active
        .docs
        .get(cursor.document)
        .and_then(|&document| active.reader.document_len(document))
        .is_none_or(|len| cursor.offset >= len - 1)
    {
        return Err(BatchingError::Cursor);
    }
    Ok(())
}

fn shuffled(size: usize, seed: u64, epoch: usize, shard: usize, domain: &[u8]) -> Vec<usize> {
    let mut h = Sha256::new();
    h.update(PLAN_VERSION);
    h.update(domain);
    h.update(seed.to_le_bytes());
    h.update((epoch as u64).to_le_bytes());
    h.update((shard as u64).to_le_bytes());
    let mut rng = ChaCha20Rng::from_seed(h.finalize().into());
    let mut order: Vec<_> = (0..size).collect();
    order.shuffle(&mut rng);
    order
}

type PrefetchedBatch = Result<Option<(PackedBatch, BatchCursor)>, BatchingError>;

/// Bounded, ordered stream of packed batches. Dropping it stops prefetch and
/// leaves the caller's last committed cursor usable by a fresh batcher.
pub struct Prefetch {
    receiver: Option<mpsc::Receiver<PrefetchedBatch>>,
    worker: Option<thread::JoinHandle<()>>,
}

impl Iterator for Prefetch {
    type Item = Result<(PackedBatch, BatchCursor), BatchingError>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.receiver.as_ref()?.recv() {
            Ok(Ok(Some(batch))) => Some(Ok(batch)),
            Ok(Ok(None)) => {
                self.close();
                None
            }
            Ok(Err(error)) => {
                self.close();
                Some(Err(error))
            }
            Err(_) => {
                self.close();
                Some(Err(BatchingError::PrefetchExited))
            }
        }
    }
}

impl Prefetch {
    fn close(&mut self) {
        drop(self.receiver.take());
        if let Some(worker) = self.worker.take()
            && worker.join().is_err()
        {
            tracing::error!("batch prefetch worker panicked");
        }
    }
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests;
