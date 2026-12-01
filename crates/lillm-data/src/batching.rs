//! Reproducible, segment-local next-token batches over a tokenised split.

mod curriculum;
mod exposure;

use std::{borrow::Cow, num::NonZeroUsize, sync::mpsc, thread};

use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    shards::{ShardError, ShardReader, ShardSet},
    tokenizer::{BpeTokenizer, SpecialToken, TokenizerError},
    units::{CountError, TokenCount},
};

pub use curriculum::{CurriculumPlan, CurriculumProgress};
pub use exposure::{BatchExposure, BucketExposure, Exposure, SourceDocument, SourceSpan};

use curriculum::EpochOrder;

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    exposure: Option<Exposure>,
}

impl BatchCursor {
    /// Zero-based epoch containing the next item, or the epoch count at exhaustion.
    pub fn epoch(&self) -> usize {
        self.epoch
    }

    /// Committed exposure carried by tokenizer-aware cursors. Use
    /// [`Batcher::exposure_at`] to reconstruct exposure for a legacy cursor.
    pub fn exposure(&self) -> Option<&Exposure> {
        self.exposure.as_ref()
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
    /// Source counts for this attempted batch, separate from valid-loss counts.
    pub exposure: BatchExposure,
    /// Raw target positions for each emitted segment, scoped to this plan's
    /// immutable source manifest. Padding never has a span.
    pub source_spans: Vec<SourceSpan>,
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
    /// Curriculum scores belong to a different source or to held-out data.
    #[error("curriculum scores do not match the eligible training split")]
    CurriculumSource,
    /// The tokenizer cannot be used to count raw bytes in this split.
    #[error("exposure tokenizer digest does not match the token shard manifest")]
    ExposureTokenizer,
    /// Exposure bytes or document counts exceed their integer representation.
    #[error("exposure count overflow")]
    ExposureOverflow,
    /// A complete epoch disagreed with its pinned source totals.
    #[error("completed epoch does not match immutable source exposure totals")]
    ExposureMismatch,
    /// Checked exposure arithmetic failed.
    #[error(transparent)]
    Count(#[from] CountError),
    /// Tokenizer metadata could not be verified.
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
}

/// Packs a split without replacement until each epoch is exhausted. Ordinary
/// epochs shuffle shard order, then documents within each shard, using independent
/// ChaCha20 Fisher-Yates streams keyed by SHA-256 of the version, domain, seed,
/// epoch and source shard index (integers little-endian). Optional first-epoch
/// curriculum orders documents globally while keeping token reads bounded.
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
    curriculum: Option<EpochOrder>,
    token_widths: Option<Vec<usize>>,
    fixed_windows: bool,
}

struct Epoch {
    index: usize,
    order: Vec<usize>,
    active: Option<ActiveShard>,
}

struct ActiveShard {
    order_index: usize,
    source_index: usize,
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
        Self::build(shards, config, None, None, false)
    }

    /// Creates a source-aware plan with exact byte exposure and optional
    /// first-epoch curriculum. A shuffled plan retains the legacy plan digest.
    pub fn with_sampling(
        shards: ShardSet,
        config: BatchConfig,
        tokenizer: &BpeTokenizer,
        curriculum: Option<CurriculumPlan>,
    ) -> Result<Self, BatchingError> {
        Self::build(shards, config, Some(tokenizer), curriculum, false)
    }

    /// Creates an order-only control. Each document is split into its own fixed
    /// windows with local padding. Pair with the same shape, source and epoch
    /// count and complete both plans to compare the same exact window multiset.
    pub fn with_fixed_windows(
        shards: ShardSet,
        config: BatchConfig,
        tokenizer: &BpeTokenizer,
        curriculum: Option<CurriculumPlan>,
    ) -> Result<Self, BatchingError> {
        Self::build(shards, config, Some(tokenizer), curriculum, true)
    }

    fn build(
        shards: ShardSet,
        config: BatchConfig,
        tokenizer: Option<&BpeTokenizer>,
        curriculum: Option<CurriculumPlan>,
        fixed_windows: bool,
    ) -> Result<Self, BatchingError> {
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
        if fixed_windows {
            h.update(b"fixed-document-windows-v1");
        }
        let token_widths = if let Some(tokenizer) = tokenizer {
            if tokenizer.digest()? != shards.manifest().tokenizer_sha256
                || tokenizer.vocab_size() != shards.manifest().vocab_size
            {
                return Err(BatchingError::ExposureTokenizer);
            }
            Some(
                (0..tokenizer.vocab_size())
                    .map(|id| tokenizer.token_bytes(id as u16).map_or(0, <[u8]>::len))
                    .collect(),
            )
        } else {
            None
        };
        let curriculum = if let Some(curriculum) = curriculum {
            h.update(curriculum::VERSION);
            h.update(curriculum.scores().digest());
            h.update(curriculum.warmup_raw_targets().get().to_le_bytes());
            Some(EpochOrder::new(&shards, curriculum, config.seed)?)
        } else {
            None
        };
        Ok(Self {
            shards,
            config,
            plan: h.finalize().into(),
            state: None,
            curriculum,
            token_widths,
            fixed_windows,
        })
    }

    /// The cursor to use before the first batch.
    pub fn start(&self) -> BatchCursor {
        let mut cursor = BatchCursor {
            plan: self.plan,
            epoch: 0,
            shard: 0,
            document: 0,
            offset: 0,
            exposure: None,
        };
        if self.token_widths.is_some() {
            let mut exposure = self.empty_exposure();
            exposure.curriculum = self.curriculum_progress(&cursor);
            cursor.exposure = Some(exposure);
        }
        cursor
    }

    /// Rejects cursors from another batch plan and offsets outside document bounds.
    pub fn validate_cursor(&self, cursor: &BatchCursor) -> Result<(), BatchingError> {
        let terminal = self.check_cursor(cursor)?;
        if cursor
            .exposure
            .as_ref()
            .is_some_and(|exposure| !exposure.histogram_matches())
        {
            return Err(BatchingError::Cursor);
        }
        if terminal || cursor.offset == 0 {
            return Ok(());
        }
        if let Some(curriculum) = self.curriculum.as_ref().filter(|_| cursor.epoch == 0) {
            return (cursor.offset < curriculum.document_len(cursor.document) - 1)
                .then_some(())
                .ok_or(BatchingError::Cursor);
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
        if self.curriculum.is_some() && cursor.exposure.is_none()
            || cursor.exposure.as_ref().is_some_and(|exposure| {
                let m = self.shards.manifest();
                exposure.epoch != cursor.epoch
                    || exposure.split != m.split
                    || exposure.shards_sha256 != self.shards.digest()
                    || exposure.eligible_documents != m.documents
                    || exposure.eligible_raw_targets.get() != m.tokens.get() - 2 * m.documents
                    || exposure.eligible_raw_bytes != m.text_bytes
                    || exposure.buckets.len() != self.bucket_count()
                    || exposure.curriculum != self.curriculum_progress(cursor)
                    || !exposure.describes_position(
                        (cursor.shard, cursor.document, cursor.offset) == (0, 0, 0),
                        cursor.offset > 0,
                    )
            })
        {
            return Err(BatchingError::Cursor);
        }
        if cursor.epoch == epochs {
            if cursor.shard != 0 || cursor.document != 0 || cursor.offset != 0 {
                return Err(BatchingError::Cursor);
            }
            return Ok(true);
        }
        if let Some(curriculum) = self.curriculum.as_ref().filter(|_| cursor.epoch == 0) {
            if cursor.shard != 0 || cursor.document >= curriculum.len() {
                return Err(BatchingError::Cursor);
            }
            return Ok(false);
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
        if self.token_widths.is_some() && next.exposure.is_none() {
            next.exposure = Some(self.legacy_exposure(cursor, false)?);
        } else if self.token_widths.is_none() {
            next.exposure = None;
        }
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
            exposure: BatchExposure::new(
                cursor.epoch,
                self.token_widths.is_some(),
                self.bucket_count(),
            ),
            source_spans: Vec::new(),
        };
        let mut valid = 0;
        while batch.rows < max_rows && next.epoch == cursor.epoch {
            let mut segment = 0i32;
            let row_end = batch.input_ids.len() + sequence_len;
            while batch.input_ids.len() < row_end && next.epoch == cursor.epoch {
                let (doc, source) = self.document(&next)?;
                if next.offset >= doc.len() - 1 {
                    return Err(BatchingError::Cursor);
                }
                let remaining = doc.len() - 1 - next.offset;
                let length = remaining.min(row_end - batch.input_ids.len());
                let end = next.offset + length;
                let raw_end = end.min(doc.len() - 2);
                let start = batch.target_ids.len();
                for (p, pair) in doc[next.offset..=end].windows(2).enumerate() {
                    batch.input_ids.push(i32::from(pair[0]));
                    batch.target_ids.push(i32::from(pair[1]));
                    batch.position_ids.push(p as i32);
                    batch.segment_ids.push(segment);
                    batch.loss_mask.push(true);
                }
                let includes_eos = length == remaining;
                let span = SourceSpan {
                    source,
                    batch_offset: start,
                    raw_targets: next.offset..raw_end,
                    includes_eos,
                    bucket: self
                        .curriculum
                        .as_ref()
                        .and_then(|order| order.bucket(source.shard, source.document)),
                };
                let bytes = self.token_widths.as_ref().map(|widths| {
                    batch.target_ids[start..start + span.raw_targets.len()]
                        .iter()
                        .map(|&id| widths[id as usize] as u64)
                        .sum()
                });
                batch.exposure.record(&span, bytes);
                batch.source_spans.push(span);
                valid += length;
                segment += 1;
                next.offset = end;
                if includes_eos {
                    next.offset = 0;
                    next.document += 1;
                    if let Some(curriculum) = self.curriculum.as_mut().filter(|_| next.epoch == 0) {
                        if next.document == curriculum.len() {
                            next.document = 0;
                            next.epoch += 1;
                            curriculum.release();
                        }
                    } else if next.document as u64
                        == self.shards.manifest().shards[source.shard].documents
                    {
                        next.document = 0;
                        next.shard += 1;
                        if next.shard == shard_count {
                            next.shard = 0;
                            next.epoch += 1;
                        }
                    }
                }
                if self.fixed_windows {
                    break;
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
        let progress = self.curriculum_progress(&next);
        if let Some(exposure) = &mut next.exposure {
            exposure.record(&batch.exposure, batch.counts.valid)?;
            if next.epoch != cursor.epoch {
                if exposure.epoch_documents != exposure.eligible_documents
                    || exposure.epoch_raw_targets != exposure.eligible_raw_targets
                    || exposure.raw_byte_exposures.is_some_and(|bytes| {
                        exposure.eligible_raw_bytes.checked_mul(next.epoch as u64) != Some(bytes)
                    })
                {
                    return Err(BatchingError::ExposureMismatch);
                }
                exposure.epoch = next.epoch;
                exposure.epoch_raw_targets = TokenCount::ZERO;
                exposure.epoch_documents = 0;
            }
            exposure.curriculum = progress;
        }
        Ok(Some((batch, next)))
    }

    /// Reads exact committed exposure. Old shuffled cursors lack byte counters,
    /// so only their current-epoch consumed prefix is read to reconstruct them.
    /// Later reads of new cursors use their cumulative facts directly.
    pub fn exposure_at(&self, cursor: &BatchCursor) -> Result<Exposure, BatchingError> {
        self.validate_cursor(cursor)?;
        if let Some(exposure) = cursor.exposure.as_ref() {
            return Ok(exposure.clone());
        }
        self.legacy_exposure(cursor, cursor.epoch == self.config.epochs.get())
    }

    /// Validates a resumed cursor and fills missing exposure for a legacy
    /// shuffled plan when the exact tokenizer is available. Keep the updated
    /// cursor to avoid reading the consumed prefix again.
    pub fn hydrate_cursor(&self, cursor: &mut BatchCursor) -> Result<(), BatchingError> {
        if self.token_widths.is_some() && cursor.exposure.is_none() {
            cursor.exposure = Some(self.exposure_at(cursor)?);
            return Ok(());
        }
        self.validate_cursor(cursor)
    }

    /// Raw byte width by token ID, with zero for synthetic controls. Available
    /// only when constructed with the exact source tokenizer.
    pub fn token_byte_lengths(&self) -> Option<&[usize]> {
        self.token_widths.as_deref()
    }

    fn legacy_exposure(
        &self,
        cursor: &BatchCursor,
        terminal: bool,
    ) -> Result<Exposure, BatchingError> {
        let mut exposure = self.empty_exposure();
        exposure.complete_epochs(cursor.epoch)?;
        if terminal || (cursor.shard, cursor.document, cursor.offset) == (0, 0, 0) {
            return Ok(exposure);
        }
        let mut batch = BatchExposure::new(cursor.epoch, self.token_widths.is_some(), 0);
        let mut valid = 0u64;
        for (rank, shard) in self
            .shard_order(cursor.epoch)
            .into_iter()
            .take(cursor.shard + 1)
            .enumerate()
        {
            let past = rank < cursor.shard;
            let mut active = self.open(cursor, shard)?;
            let count = if past {
                active.docs.len()
            } else {
                cursor.document + usize::from(cursor.offset > 0)
            };
            for position in 0..count {
                let length = active
                    .reader
                    .document_len(active.docs[position])
                    .ok_or(BatchingError::Cursor)?;
                let complete = past || position < cursor.document;
                let end = if complete { length - 1 } else { cursor.offset };
                if !complete && end >= length - 1 {
                    return Err(BatchingError::Cursor);
                }
                let raw_end = end.min(length - 2);
                let bytes = if let Some(widths) = &self.token_widths {
                    Some(
                        active.document(position)?[1..raw_end + 1]
                            .iter()
                            .map(|&id| widths[usize::from(id)] as u64)
                            .sum(),
                    )
                } else {
                    None
                };
                batch.record(
                    &SourceSpan {
                        source: SourceDocument {
                            shard,
                            document: active.docs[position],
                        },
                        batch_offset: 0,
                        raw_targets: 0..raw_end,
                        includes_eos: complete,
                        bucket: None,
                    },
                    bytes,
                );
                valid += end as u64;
            }
        }
        exposure.record(&batch, TokenCount::new(valid))?;
        Ok(exposure)
    }

    fn empty_exposure(&self) -> Exposure {
        Exposure::new(
            self.shards.manifest(),
            self.shards.digest(),
            self.token_widths.is_some(),
            self.bucket_count(),
        )
    }

    fn bucket_count(&self) -> usize {
        self.curriculum.as_ref().map_or(0, EpochOrder::bucket_count)
    }

    fn curriculum_progress(&self, cursor: &BatchCursor) -> Option<CurriculumProgress> {
        self.curriculum
            .as_ref()
            .map(|order| order.progress(cursor.epoch, cursor.document))
    }

    fn document(
        &mut self,
        cursor: &BatchCursor,
    ) -> Result<(&[u16], SourceDocument), BatchingError> {
        if self.curriculum.is_some() && cursor.epoch == 0 {
            let order = self.curriculum.as_mut().ok_or(BatchingError::Cursor)?;
            let (shard, document) = order.coordinate(cursor.document);
            return Ok((
                order.document(cursor.document)?,
                SourceDocument { shard, document },
            ));
        }
        let active = self.active(cursor)?;
        let source = SourceDocument {
            shard: active.source_index,
            document: active.docs[cursor.document],
        };
        Ok((active.document(cursor.document)?, source))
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
            source_index: index,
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
mod acceptance;

#[cfg(test)]
mod tests;
