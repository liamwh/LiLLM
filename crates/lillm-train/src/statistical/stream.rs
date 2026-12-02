//! Batch validation, event extraction and held-out coverage hashing shared by
//! fitting and evaluation.
//!
//! The validation rules are those of `pretrain::Batch::validate` and the
//! coverage digest is that of `evaluation::evaluate`; both are private to
//! their modules, so the policy is restated here verbatim and must not drift.

use std::num::NonZeroU64;

use lillm_data::batching::Exposure;
use lillm_data::tokenizer::BpeTokenizer;
use lillm_data::units::TokenCount;
use sha2::{Digest, Sha256};

use super::table::{HISTORY_START, SLOTS};
use super::{Order, Sha256Digest, StatisticalError};
use crate::pretrain::{Batch, BatchSource};

/// Domain separator of the neural evaluator's natural target coverage digest.
const COVERAGE_DOMAIN: &[u8] = b"lillm-natural-target-coverage-v1";

/// Checked totals of one validated micro-batch.
pub(super) struct BatchTotals {
    /// Loss-masked targets.
    pub valid: TokenCount,
    /// All slots, including padding.
    pub processed: TokenCount,
    /// Sum of per-target byte lengths when the batch carries provenance.
    pub raw_bytes: Option<u64>,
}

/// Reject a batch that violates the packed-batch contract against the fitted
/// vocabulary: equal field lengths, in-range ids, selected targets inside a
/// real segment and zero bytes on unselected slots.
pub(super) fn validate(
    batch: &Batch,
    vocab: u32,
    max_rows: NonZeroU64,
) -> Result<BatchTotals, StatisticalError> {
    let n = batch
        .rows
        .checked_mul(batch.sequence_len)
        .ok_or(StatisticalError::Overflow("batch slots"))?;
    if n == 0
        || n > i32::MAX as usize
        || batch.rows as u64 > max_rows.get()
        || [
            batch.input_ids.len(),
            batch.position_ids.len(),
            batch.target_ids.len(),
            batch.loss_mask.len(),
            batch.segment_ids.len(),
        ]
        .into_iter()
        .any(|len| len != n)
        || batch.byte_lengths.as_ref().is_some_and(|v| v.len() != n)
    {
        return Err(StatisticalError::Batch("invalid packed batch dimensions"));
    }
    let vocab = vocab as usize;
    let mut valid = 0u64;
    let mut raw = 0u64;
    for (slot, &selected) in batch.loss_mask.iter().enumerate() {
        let segment = batch.segment_ids[slot];
        let bytes = batch.byte_lengths.as_ref().map_or(0, |v| v[slot]);
        let valid_id = |id: i32| id >= 0 && (id as usize) < vocab;
        if segment < -1
            || !valid_id(batch.input_ids[slot])
            || batch.position_ids[slot] < 0
            || (selected && (segment < 0 || !valid_id(batch.target_ids[slot])))
            || (!selected && bytes != 0)
        {
            return Err(StatisticalError::Batch(
                "invalid packed token, position, segment, target or byte length",
            ));
        }
        valid += u64::from(selected);
        raw = raw
            .checked_add(u64::from(bytes))
            .ok_or(StatisticalError::Overflow("raw bytes"))?;
    }
    if valid == 0 {
        return Err(StatisticalError::Batch(
            "micro-batch selects no valid targets",
        ));
    }
    Ok(BatchTotals {
        valid: TokenCount::new(valid),
        processed: TokenCount::new(n as u64),
        raw_bytes: batch.byte_lengths.as_ref().map(|_| raw),
    })
}

/// One next-token event of the fitted or scored stream.
pub(super) struct Event {
    /// History slots, oldest first, start marker in unused leading slots.
    pub history: [u16; SLOTS],
    /// Loss-masked target.
    pub target: u16,
    /// Natural byte length of the target; zero for controls and without provenance.
    pub bytes: u32,
}

/// Every event of a validated batch in row-major order. The history of the
/// target at slot `p` is the input at `p` and the preceding inputs of the
/// same segment, newest last; the first slot of a segment or row resets the
/// remaining slots to the start marker. Ids were checked to lie below
/// `V ≤ 65 535`, so the narrowing is lossless.
pub(super) fn events(batch: &Batch, order: Order) -> impl Iterator<Item = Event> + '_ {
    let width = order.history_len();
    let len = batch.sequence_len;
    (0..batch.rows).flat_map(move |row| {
        let base = row * len;
        (0..len).filter_map(move |position| {
            let slot = base + position;
            if !batch.loss_mask[slot] {
                return None;
            }
            let segment = batch.segment_ids[slot];
            let mut history = [HISTORY_START; SLOTS];
            for back in 0..width {
                match position.checked_sub(back) {
                    Some(previous) if batch.segment_ids[base + previous] == segment => {
                        history[SLOTS - 1 - back] = batch.input_ids[base + previous] as u16;
                    }
                    _ => break,
                }
            }
            Some(Event {
                history,
                target: batch.target_ids[slot] as u16,
                bytes: batch.byte_lengths.as_ref().map_or(0, |v| v[slot]),
            })
        })
    })
}

/// Start the coverage digest of one raw held-out split.
pub(super) fn coverage(raw_split: &Sha256Digest) -> Sha256 {
    let mut hash = Sha256::new();
    hash.update(COVERAGE_DOMAIN);
    hash.update(raw_split.as_bytes());
    hash
}

/// Fold one natural target into the coverage digest. Control targets carry
/// zero bytes and contribute nothing.
pub(super) fn hash_target(
    hash: &mut Sha256,
    tokenizer: &BpeTokenizer,
    target: u16,
    bytes: u32,
) -> Result<(), StatisticalError> {
    if bytes == 0 {
        return Ok(());
    }
    let piece = tokenizer
        .token_bytes(target)
        .ok_or(StatisticalError::Invalid(
            "natural target has no reversible bytes",
        ))?;
    if piece.len() != bytes as usize {
        return Err(StatisticalError::Invalid(
            "natural target byte count disagrees with tokenizer",
        ));
    }
    hash.update(piece);
    Ok(())
}

/// Exposure the source attests for `cursor`, bound to its declared dataset.
pub(super) fn attested_exposure<S: BatchSource>(
    source: &S,
    cursor: &S::Cursor,
) -> Result<Exposure, StatisticalError> {
    let exposure = source.exposure(cursor).ok_or(StatisticalError::Provenance(
        "source does not attest its split exposure",
    ))?;
    if exposure.shards_sha256 != *source.identity().dataset.as_bytes() {
        return Err(StatisticalError::Provenance(
            "source exposure is not bound to its declared dataset identity",
        ));
    }
    Ok(exposure.clone())
}
