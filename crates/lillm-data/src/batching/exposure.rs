use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::{dataset::Split, shards::ShardManifest, units::TokenCount};

use super::{BatchingError, CurriculumProgress};

/// Document coordinates in the immutable shard manifest, independent of order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SourceDocument {
    /// Zero-based index of the source shard, not the shuffled shard rank.
    pub shard: usize,
    /// Zero-based document index in that shard, not the shuffled document rank.
    pub document: usize,
}

/// One contiguous packed segment, also used for a continuation of a document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceSpan {
    /// Stable source document coordinate within this batch's shard split.
    pub source: SourceDocument,
    /// First batch slot of this segment, in row-major order.
    pub batch_offset: usize,
    /// Zero-based next-target positions within the raw text's token sequence.
    /// The range omits EOS; it may be empty for an EOS-only continuation.
    pub raw_targets: Range<usize>,
    /// Whether this segment also emits the synthetic EOS target.
    pub includes_eos: bool,
    /// Frozen difficulty bucket when the plan has a difficulty fit.
    pub bucket: Option<u8>,
}

/// Observed coverage in one frozen difficulty bucket.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BucketExposure {
    /// Document starts, including the first target of partially visited documents.
    pub documents_started: u64,
    /// Raw-content next-token targets, including repeat epochs.
    pub raw_targets: TokenCount,
}

/// Exposure from this batch alone. Replaying a batch returns the same delta;
/// the caller decides which attempts to record as committed training progress.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchExposure {
    /// Zero-based epoch that produced this batch. Batches do not cross epochs.
    pub epoch: usize,
    /// Raw-content targets, excluding EOS and padding.
    pub raw_targets: TokenCount,
    /// Original UTF-8 bytes represented by those targets, if a matching
    /// tokenizer was supplied. Bytes spanning multiple tokens count by slice.
    pub raw_bytes: Option<u64>,
    /// Documents whose first target is present, even if not yet completed.
    pub documents_started: u64,
    /// Observed counts in bucket order, or empty for a plan without difficulty scores.
    pub buckets: Vec<BucketExposure>,
}

impl BatchExposure {
    pub(super) fn new(epoch: usize, bytes: bool, buckets: usize) -> Self {
        Self {
            epoch,
            raw_targets: TokenCount::ZERO,
            raw_bytes: bytes.then_some(0),
            documents_started: 0,
            buckets: vec![BucketExposure::default(); buckets],
        }
    }

    pub(super) fn record(&mut self, span: &SourceSpan, bytes: Option<u64>) {
        let targets = TokenCount::new(span.raw_targets.len() as u64);
        let document = u64::from(span.raw_targets.start == 0);
        self.raw_targets = TokenCount::new(self.raw_targets.get() + targets.get());
        self.documents_started += document;
        self.raw_bytes = self.raw_bytes.zip(bytes).map(|(a, b)| a + b);
        if let Some(bucket) = span.bucket {
            let observed = &mut self.buckets[usize::from(bucket)];
            observed.raw_targets = TokenCount::new(observed.raw_targets.get() + targets.get());
            observed.documents_started += document;
        }
    }
}

/// Exact cumulative exposure at a next-unconsumed cursor. The cursor moves
/// only when its caller commits it, so prefetched/discarded attempts do not
/// change these facts. All raw positions are unique in the first epoch; later
/// epochs repeat them. No per-token history set is needed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Exposure {
    /// Original source split. Training and evaluation exposures are distinct.
    pub split: Split,
    /// Digest of the exact eligible split manifest, including explicit subsets.
    pub shards_sha256: [u8; 32],
    /// All valid loss targets, including EOS and excluding padding.
    pub valid_targets: TokenCount,
    /// Number of eligible documents, irrespective of the run's token horizon.
    pub eligible_documents: u64,
    /// Number of eligible raw next-target positions, excluding BOS and EOS.
    pub eligible_raw_targets: TokenCount,
    /// Original UTF-8 bytes of all eligible documents, excluding controls.
    pub eligible_raw_bytes: u64,
    /// Raw next-token targets consumed across all epochs.
    pub raw_target_exposures: TokenCount,
    /// UTF-8 bytes of raw targets consumed across all epochs, when known.
    pub raw_byte_exposures: Option<u64>,
    /// Distinct source documents encountered, including partial documents.
    pub distinct_documents: u64,
    /// Distinct raw target offsets consumed in the first epoch.
    pub unique_raw_targets: TokenCount,
    /// Exact UTF-8 bytes of distinct raw target offsets, when known. A byte's
    /// identity is its offset in its source document, not its character value.
    pub unique_raw_bytes: Option<u64>,
    /// Raw targets consumed in second and later epochs.
    pub repeated_raw_targets: TokenCount,
    /// Zero-based next epoch; equals configured epochs at exhaustion.
    pub epoch: usize,
    /// Raw targets consumed in the next cursor's epoch (zero at a boundary).
    pub epoch_raw_targets: TokenCount,
    /// Document starts in the next cursor's epoch (zero at a boundary).
    pub epoch_documents: u64,
    /// Cumulative observed histogram, empty without a difficulty fit.
    pub buckets: Vec<BucketExposure>,
    /// Next selection's curriculum phase, including in-flight continuations.
    pub curriculum: Option<CurriculumProgress>,
}

impl Exposure {
    pub(super) fn new(m: &ShardManifest, digest: [u8; 32], bytes: bool, buckets: usize) -> Self {
        Self {
            split: m.split,
            shards_sha256: digest,
            valid_targets: TokenCount::ZERO,
            eligible_documents: m.documents,
            eligible_raw_targets: TokenCount::new(m.tokens.get() - 2 * m.documents),
            eligible_raw_bytes: m.text_bytes,
            raw_target_exposures: TokenCount::ZERO,
            raw_byte_exposures: bytes.then_some(0),
            distinct_documents: 0,
            unique_raw_targets: TokenCount::ZERO,
            unique_raw_bytes: bytes.then_some(0),
            repeated_raw_targets: TokenCount::ZERO,
            epoch: 0,
            epoch_raw_targets: TokenCount::ZERO,
            epoch_documents: 0,
            buckets: vec![BucketExposure::default(); buckets],
            curriculum: None,
        }
    }

    /// Effective raw token epochs, including the fractional current epoch.
    pub fn effective_token_epochs(&self) -> f64 {
        self.raw_target_exposures.ratio(self.eligible_raw_targets)
    }

    pub(super) fn describes_position(&self, at_epoch_start: bool, partial_document: bool) -> bool {
        let epoch = self.epoch as u128;
        let docs = u128::from(self.eligible_documents);
        let raw = u128::from(self.eligible_raw_targets.get());
        let epoch_docs = u128::from(self.epoch_documents);
        let epoch_raw = u128::from(self.epoch_raw_targets.get());
        let starts = epoch * docs + epoch_docs;
        let targets = epoch * raw + epoch_raw;
        let (distinct, unique) = if epoch == 0 {
            (epoch_docs, epoch_raw)
        } else {
            (docs, raw)
        };
        let partial = u128::from(partial_document);
        let valid = u128::from(self.valid_targets.get());
        if at_epoch_start != (epoch_docs == 0 && epoch_raw == 0)
            || epoch_docs > docs
            || epoch_raw > raw
            || epoch_docs > epoch_raw
            || epoch_docs < partial
            || u128::from(self.distinct_documents) != distinct
            || u128::from(self.unique_raw_targets.get()) != unique
            || u128::from(self.raw_target_exposures.get()) != targets
            || u128::from(self.repeated_raw_targets.get()) != targets - unique
            || valid.checked_sub(targets) != Some(starts - partial)
        {
            return false;
        }
        let Some(bytes) = self.raw_byte_exposures.map(u128::from) else {
            return false;
        };
        let all_bytes = u128::from(self.eligible_raw_bytes);
        bytes >= targets
            && bytes >= epoch * all_bytes
            && bytes <= (epoch + 1) * all_bytes
            && (!at_epoch_start || bytes == epoch * all_bytes)
            && self.unique_raw_bytes.map(u128::from)
                == Some(if epoch == 0 { bytes } else { all_bytes })
    }

    pub(super) fn histogram_matches(&self) -> bool {
        self.buckets.is_empty()
            || (self
                .buckets
                .iter()
                .map(|b| u128::from(b.raw_targets.get()))
                .sum::<u128>()
                == u128::from(self.raw_target_exposures.get())
                && self
                    .buckets
                    .iter()
                    .map(|b| u128::from(b.documents_started))
                    .sum::<u128>()
                    == self.epoch as u128 * u128::from(self.eligible_documents)
                        + u128::from(self.epoch_documents))
    }

    pub(super) fn record(
        &mut self,
        batch: &BatchExposure,
        valid: TokenCount,
    ) -> Result<(), BatchingError> {
        self.valid_targets = self.valid_targets.checked_add(valid)?;
        self.raw_target_exposures = self.raw_target_exposures.checked_add(batch.raw_targets)?;
        self.raw_byte_exposures = add_bytes(self.raw_byte_exposures, batch.raw_bytes)?;
        self.epoch_raw_targets = self.epoch_raw_targets.checked_add(batch.raw_targets)?;
        self.epoch_documents += batch.documents_started;
        if batch.epoch == 0 {
            self.distinct_documents += batch.documents_started;
            self.unique_raw_targets = self.unique_raw_targets.checked_add(batch.raw_targets)?;
            self.unique_raw_bytes = add_bytes(self.unique_raw_bytes, batch.raw_bytes)?;
        } else {
            self.repeated_raw_targets = self.repeated_raw_targets.checked_add(batch.raw_targets)?;
        }
        for (total, delta) in self.buckets.iter_mut().zip(&batch.buckets) {
            total.documents_started = total
                .documents_started
                .checked_add(delta.documents_started)
                .ok_or(BatchingError::ExposureOverflow)?;
            total.raw_targets = total.raw_targets.checked_add(delta.raw_targets)?;
        }
        Ok(())
    }

    pub(super) fn complete_epochs(&mut self, epoch: usize) -> Result<(), BatchingError> {
        if epoch > 0 {
            self.epoch = epoch;
            self.distinct_documents = self.eligible_documents;
            self.unique_raw_targets = self.eligible_raw_targets;
            self.unique_raw_bytes = self.unique_raw_bytes.map(|_| self.eligible_raw_bytes);
            self.raw_target_exposures = self.eligible_raw_targets.checked_mul(epoch as u64)?;
            self.raw_byte_exposures = self
                .raw_byte_exposures
                .map(|_| {
                    self.eligible_raw_bytes
                        .checked_mul(epoch as u64)
                        .ok_or(BatchingError::ExposureOverflow)
                })
                .transpose()?;
            self.repeated_raw_targets = self
                .raw_target_exposures
                .checked_sub(self.unique_raw_targets)?;
            let eos = TokenCount::new(self.eligible_documents).checked_mul(epoch as u64)?;
            self.valid_targets = self.raw_target_exposures.checked_add(eos)?;
        }
        Ok(())
    }
}

fn add_bytes(a: Option<u64>, b: Option<u64>) -> Result<Option<u64>, BatchingError> {
    a.zip(b)
        .map(|(a, b)| a.checked_add(b).ok_or(BatchingError::ExposureOverflow))
        .transpose()
}
