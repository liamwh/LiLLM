//! Frozen held-out scoring with separate token and raw-text denominators.

use std::num::NonZeroU64;

use burn::module::Module;
use burn::prelude::{Bool, Device, Tensor};
use burn::tensor::{DType, TensorData, activation::log_softmax};
use lillm_core::model::Model;
use lillm_data::tokenizer::BpeTokenizer;
use lillm_data::units::TokenCount;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::{Sha256Digest, check_depth};
use crate::pretrain::{Batch, BatchSource, Control, StopReason, TrainError};

/// Evaluation never changes the training iterator, optimiser or RNG stream.
#[derive(Clone, Copy, Debug)]
pub struct EvaluationOptions {
    /// Number of sequential held-out batches to score, at most.
    pub max_batches: NonZeroU64,
    /// Maximum number of rows allowed in a batch.
    pub max_rows: NonZeroU64,
    /// Explicit depth for Loop, `None` for dense families.
    pub loop_count: Option<u32>,
}

/// Validated metrics for one frozen split, with the exact denominators.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EvaluationReport {
    /// Sum over all valid target NLLs in nats, including predicted control tokens.
    pub sum_nll: f64,
    /// Number of targets selected by the loss mask.
    pub valid_tokens: TokenCount,
    /// All input positions, including padding.
    pub processed_tokens: TokenCount,
    /// Number of correctly predicted selected targets, including predicted controls.
    pub correct_tokens: TokenCount,
    /// Mean NLL over selected targets.
    pub cross_entropy: f64,
    /// `exp(cross_entropy)`, absent if the exponential cannot fit in f64.
    pub perplexity: Option<f64>,
    /// NLL in nats over selected natural-text tokens only.
    pub text_sum_nll: Option<f64>,
    /// Raw bytes represented by those same target tokens, never input-only bytes.
    pub raw_bytes: Option<u64>,
    /// `text_sum_nll / (ln(2) * raw_bytes)`, absent without raw-byte provenance.
    pub bits_per_byte: Option<f64>,
    /// Ordered scored natural target bytes bound to their immutable source
    /// split and byte policy. Legacy and unproven coverage is absent.
    pub raw_coverage: Option<Sha256Digest>,
    /// Number of micro-batches scored.
    pub batches: u64,
    /// Source returned end-of-stream before the batch cap, so coverage is complete.
    pub exhausted: bool,
    /// Fixed evaluated depth for Loop only.
    pub loop_count: Option<u32>,
}

/// Results from a complete bounded evaluation or an interruption that yields no metric.
#[derive(Clone, Copy, Debug)]
pub enum EvaluationOutcome {
    /// Source or batch cap reached without interruption.
    Complete(EvaluationReport),
    /// The caller stopped evaluation. Partial metrics are discarded.
    Stopped(StopReason),
}

/// Score a separate held-out source from a caller-selected cursor. A byte
/// annotation of zero excludes synthetic controls from BPB but not from CE.
/// Natural first-token bytes are counted only when that token is predicted
/// (for example via a preceding BOS). Mixed annotated/unannotated evaluation
/// is rejected, rather than reporting BPB from a silently narrowed subset.
#[tracing::instrument(level = "debug", skip_all, err)]
pub fn evaluate<S: BatchSource>(
    model: &Model,
    device: &Device,
    source: &mut S,
    start: &S::Cursor,
    options: EvaluationOptions,
    mut authorize: impl FnMut() -> Result<Control, TrainError>,
) -> Result<EvaluationOutcome, TrainError> {
    check_depth(model.config(), options.loop_count)?;
    if let Control::Stop(reason) = authorize()? {
        return Ok(EvaluationOutcome::Stopped(reason));
    }
    source.validate_cursor(start).map_err(TrainError::Source)?;
    let device = device.clone().without_autodiff();
    let model = model.valid();
    let mut cursor = start.clone();
    let mut totals = Totals::default();
    let mut exhausted = false;
    let mut coverage = source.scored_text().map(|(raw_split, _)| {
        let mut hash = Sha256::new();
        hash.update(b"lillm-natural-target-coverage-v1");
        hash.update(raw_split.as_bytes());
        hash
    });
    for _ in 0..options.max_batches.get() {
        if let Control::Stop(reason) = authorize()? {
            return Ok(EvaluationOutcome::Stopped(reason));
        }
        let Some((batch, next)) = source.next(&cursor).map_err(TrainError::Source)? else {
            exhausted = true;
            break;
        };
        crate::pretrain::check_transition(&cursor, &next)?;
        let counts = batch.validate(model.config(), options.max_rows)?;
        let annotated = batch.byte_lengths.is_some();
        if totals.annotated.is_some_and(|was| was != annotated) {
            return Err(TrainError::Batch(
                "evaluation mixed batches with and without raw-byte provenance",
            ));
        }
        if let Some(hash) = &mut coverage {
            let (_, tokenizer) = source.scored_text().ok_or(TrainError::Provenance(
                "scored text provenance changed during evaluation",
            ))?;
            hash_scored_bytes(hash, tokenizer, &batch)?;
        }
        let [rows, positions] = [batch.rows, batch.sequence_len];
        let natural = batch.byte_lengths.as_ref().map(|bytes| {
            Tensor::<2, Bool>::from_data(
                TensorData::new(bytes.iter().map(|&n| n != 0).collect(), [rows, positions]),
                &device,
            )
        });
        let tensors = batch.into_tensors(&device, options.loop_count);
        let output = model.forward(tensors.input)?;
        let nll = score(output.logits, tensors.targets, tensors.mask, natural)?;
        totals.sum_nll += nll.sum;
        totals.valid = totals.valid.checked_add(counts.valid)?;
        totals.processed = totals.processed.checked_add(counts.processed)?;
        totals.correct = totals.correct.checked_add(TokenCount::new(nll.correct))?;
        totals.annotated = Some(annotated);
        if let Some(raw) = counts.raw_bytes {
            totals.bytes = totals
                .bytes
                .checked_add(raw)
                .ok_or(TrainError::CounterOverflow)?;
            totals.text_sum_nll += nll.text;
        }
        totals.batches += 1;
        cursor = next;
    }
    let raw_coverage = coverage
        .filter(|_| totals.bytes != 0)
        .map(|hash| Sha256Digest::from(<[u8; 32]>::from(hash.finalize())));
    totals
        .report(exhausted, options.loop_count, raw_coverage)
        .map(EvaluationOutcome::Complete)
}

// Concatenate natural piece bytes, not token IDs or per-token hashes:
// different tokenisations of the same ordered labelled bytes compare equally.
fn hash_scored_bytes(
    hash: &mut Sha256,
    tokenizer: &BpeTokenizer,
    batch: &Batch,
) -> Result<(), TrainError> {
    let lengths = batch.byte_lengths.as_deref().ok_or(TrainError::Provenance(
        "scored text provenance requires per-target byte lengths",
    ))?;
    for (&token, &len) in batch.target_ids.iter().zip(lengths) {
        if len == 0 {
            continue;
        }
        let Some(piece) = u16::try_from(token)
            .ok()
            .and_then(|id| tokenizer.token_bytes(id))
        else {
            return Err(TrainError::Provenance(
                "natural target has no reversible bytes",
            ));
        };
        if piece.len() != len as usize {
            return Err(TrainError::Provenance(
                "natural target byte count disagrees with tokenizer",
            ));
        }
        hash.update(piece);
    }
    Ok(())
}

#[derive(Default)]
struct Totals {
    sum_nll: f64,
    valid: TokenCount,
    processed: TokenCount,
    correct: TokenCount,
    text_sum_nll: f64,
    annotated: Option<bool>,
    bytes: u64,
    batches: u64,
}

impl Totals {
    fn report(
        self,
        exhausted: bool,
        loop_count: Option<u32>,
        raw_coverage: Option<Sha256Digest>,
    ) -> Result<EvaluationReport, TrainError> {
        if self.valid == TokenCount::ZERO {
            return Err(TrainError::Batch("evaluation selected no targets"));
        }
        if !self.sum_nll.is_finite() || !self.text_sum_nll.is_finite() {
            return Err(TrainError::Nonfinite("evaluation totals"));
        }
        let ce = self.sum_nll / self.valid.get() as f64;
        let ppl = ce.exp();
        let has_raw = self.annotated == Some(true);
        Ok(EvaluationReport {
            sum_nll: self.sum_nll,
            valid_tokens: self.valid,
            processed_tokens: self.processed,
            correct_tokens: self.correct,
            cross_entropy: ce,
            perplexity: ppl.is_finite().then_some(ppl),
            text_sum_nll: has_raw.then_some(self.text_sum_nll),
            raw_bytes: has_raw.then_some(self.bytes),
            bits_per_byte: (self.bytes != 0)
                .then(|| self.text_sum_nll / (std::f64::consts::LN_2 * self.bytes as f64)),
            raw_coverage,
            batches: self.batches,
            exhausted,
            loop_count,
        })
    }
}

struct ScoredBatch {
    sum: f64,
    text: f64,
    correct: u64,
}

/// Stable FP32 log-softmax and per-target selection. Report the two disjoint
/// policies from the same logits and transfer only scalar reductions.
fn score(
    logits: Tensor<3>,
    targets: Tensor<2, burn::prelude::Int>,
    valid: Tensor<2, Bool>,
    natural: Option<Tensor<2, Bool>>,
) -> Result<ScoredBatch, TrainError> {
    let logits = logits.cast(DType::F32);
    let targets = targets.mask_fill(valid.clone().bool_not(), 0);
    let correct = logits
        .clone()
        .argmax(2)
        .squeeze_dim::<2>(2)
        .equal(targets.clone())
        .bool_and(valid.clone())
        .int()
        .sum();
    let finite = logits.clone().is_finite().all().float();
    let selected = -log_softmax(logits, 2)
        .gather(2, targets.unsqueeze_dim::<3>(2))
        .squeeze_dim::<2>(2);
    let text = natural.map(|mask| selected.clone().mask_fill(mask.bool_not(), 0.0).sum());
    let sum = selected.mask_fill(valid.bool_not(), 0.0).sum();
    let mut metrics = vec![sum, finite];
    if let Some(text) = text {
        metrics.push(text);
    }
    let metrics = Tensor::cat(metrics, 0).into_data();
    let metrics = metrics
        .as_slice::<f32>()
        .map_err(|_| TrainError::Nonfinite("evaluation score dtype"))?;
    let [sum, finite, text @ ..] = metrics else {
        return Err(TrainError::Batch("invalid evaluation score shape"));
    };
    let text = text.first().copied().unwrap_or_default();
    if !sum.is_finite() || !text.is_finite() || *finite != 1.0 {
        return Err(TrainError::Nonfinite("evaluation logits or loss"));
    }
    Ok(ScoredBatch {
        sum: f64::from(*sum),
        text: f64::from(text),
        correct: correct.into_scalar::<i64>() as u64,
    })
}

#[cfg(test)]
mod tests;
