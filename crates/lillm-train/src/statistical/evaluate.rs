//! Held-out scoring of a fitted model under the neural evaluation policy.
//!
//! Every loss-masked target of the held-out stream contributes
//! `−ln p(w | h)`; targets with natural bytes also contribute to the BPB
//! numerator and denominator, exactly as in [`crate::evaluation`]. The
//! analytic uniform reference over the same support is reported alongside, so
//! a fitted model can be judged against `ln V` without sampling. A uniform
//! reference is not a randomly initialised neural model, whose logits are
//! only approximately uniform.

use std::time::{Duration, Instant};

use lillm_data::dataset::Split;
use lillm_data::units::TokenCount;
use serde::{Deserialize, Serialize};
use sha2::Digest;

use super::stream;
use super::table::pack_history;
use super::{NgramCounts, Sha256Digest, StatisticalError};
use crate::evaluation::{EvaluationOptions, EvaluationReport};
use crate::pretrain::{BatchSource, CallbackError, Control, StopReason};

/// Relationship of the scored stream to the fitted training data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationRole {
    /// Source attests a non-training split with a different dataset identity.
    HeldOut,
    /// Source is training data: the fitted split or any attested training split.
    TrainingSplit,
    /// Source attests no split and is not the fitted dataset; not evidence of held-out quality.
    Unattested,
}

/// Analytic prediction `p(w) = 1/V` for every target, computed without data.
///
/// `cross_entropy = ln V`, `perplexity = V` and the expected accuracy of a
/// uniform guess is `1/V`. BPB uses the same natural-target numerator policy
/// as the evaluator: only targets with natural bytes enter.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UniformReference {
    /// Full prediction support.
    pub vocab_size: u32,
    /// `ln V` nats per target.
    pub cross_entropy: f64,
    /// `V`.
    pub perplexity: f64,
    /// `n_text · ln V / (ln 2 · raw_bytes)` when natural coverage is known.
    pub bits_per_byte: Option<f64>,
    /// Expected fraction of exact uniform hits, `1 / V`.
    pub expected_accuracy: f64,
}

impl UniformReference {
    /// Reference for support `vocab` over an evaluation that scored
    /// `natural_targets` natural targets carrying `raw_bytes` bytes.
    #[must_use]
    pub fn new(vocab: u32, natural_targets: Option<u64>, raw_bytes: Option<u64>) -> Self {
        let support = f64::from(vocab);
        let ln_v = support.ln();
        Self {
            vocab_size: vocab,
            cross_entropy: ln_v,
            perplexity: support,
            bits_per_byte: natural_targets
                .zip(raw_bytes)
                .filter(|(_, bytes)| *bytes != 0)
                .map(|(targets, bytes)| {
                    targets as f64 * ln_v / (std::f64::consts::LN_2 * bytes as f64)
                }),
            expected_accuracy: 1.0 / support,
        }
    }
}

/// Complete bounded evaluation of a fitted model.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Scored {
    /// Metrics under the shared neural policy.
    pub report: EvaluationReport,
    /// How the scored stream relates to the fitted training data.
    pub role: EvaluationRole,
    /// Natural-text targets scored, when every batch carried byte provenance.
    pub natural_targets: Option<u64>,
    /// Analytic uniform reference over the identical support and coverage.
    pub uniform: UniformReference,
    /// Wall time of scoring, excluding source construction.
    pub elapsed: Duration,
}

/// Result of a complete bounded evaluation or an interruption without a metric.
// The complete payload is the common case and is moved once per evaluation.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Serialize)]
pub enum ScoredOutcome {
    /// Source or batch cap reached without interruption.
    Complete(Scored),
    /// The caller stopped evaluation. Partial metrics are discarded.
    Stopped(StopReason),
}

/// Score a held-out source from a caller-selected cursor with the same batch
/// bounds, target selection, raw-byte policy and coverage digest as
/// [`crate::evaluation::evaluate`]. `options.loop_count` must be absent:
/// statistical models have no depth.
#[tracing::instrument(level = "debug", skip_all, err)]
pub fn evaluate<S: BatchSource>(
    counts: &NgramCounts,
    source: &mut S,
    start: &S::Cursor,
    options: EvaluationOptions,
    mut authorize: impl FnMut() -> Result<Control, CallbackError>,
) -> Result<ScoredOutcome, StatisticalError> {
    if options.loop_count.is_some() {
        return Err(StatisticalError::Config(
            "statistical models have no recurrence depth",
        ));
    }
    let identity = source.identity();
    if identity.tokenizer != counts.facts().data.tokenizer {
        return Err(StatisticalError::Provenance(
            "held-out split must use the fitted tokenizer",
        ));
    }
    let vocab = counts.vocab_size();
    if let Some((_, tokenizer)) = source.scored_text()
        && tokenizer.vocab_size() != vocab as usize
    {
        return Err(StatisticalError::Provenance(
            "held-out tokenizer vocabulary differs from the fitted support",
        ));
    }
    source
        .validate_cursor(start)
        .map_err(StatisticalError::Source)?;
    let role = role_of(source, start, counts)?;
    let started = Instant::now();
    let mut cursor = start.clone();
    let mut totals = Totals::default();
    let mut exhausted = false;
    let mut coverage = source
        .scored_text()
        .map(|(raw_split, _)| stream::coverage(&raw_split));
    for _ in 0..options.max_batches.get() {
        if let Control::Stop(reason) = authorize()? {
            return Ok(ScoredOutcome::Stopped(reason));
        }
        let Some((batch, next)) = source.next(&cursor).map_err(StatisticalError::Source)? else {
            exhausted = true;
            break;
        };
        if next == cursor {
            return Err(StatisticalError::Batch(
                "batch source returned the same cursor",
            ));
        }
        let batch_totals = stream::validate(&batch, vocab, options.max_rows)?;
        let annotated = batch.byte_lengths.is_some();
        if totals.annotated.is_some_and(|was| was != annotated) {
            return Err(StatisticalError::Batch(
                "evaluation mixed batches with and without raw-byte provenance",
            ));
        }
        if let Some(hash) = &mut coverage {
            let (_, tokenizer) = source.scored_text().ok_or(StatisticalError::Provenance(
                "scored text provenance changed during evaluation",
            ))?;
            for event in stream::events(&batch, counts.order()) {
                stream::hash_target(hash, tokenizer, event.target, event.bytes)?;
            }
        }
        for event in stream::events(&batch, counts.order()) {
            let packed = pack_history(counts.order(), event.history);
            let (count, total, predicted) =
                counts.table.context(packed).map_or((0, 0, 0), |context| {
                    (
                        counts.table.count(context, event.target),
                        context.total,
                        counts.table.argmax(context),
                    )
                });
            let nll = -counts.density(count, total).ln();
            totals.sum_nll += nll;
            if event.bytes != 0 {
                totals.text_sum_nll += nll;
                totals.natural += 1;
            }
            if predicted == event.target {
                totals.correct += 1;
            }
        }
        totals.valid = totals.valid.checked_add(batch_totals.valid)?;
        totals.processed = totals.processed.checked_add(batch_totals.processed)?;
        if let Some(raw) = batch_totals.raw_bytes {
            totals.bytes = totals
                .bytes
                .checked_add(raw)
                .ok_or(StatisticalError::Overflow("raw bytes"))?;
        }
        totals.annotated = Some(annotated);
        totals.batches += 1;
        cursor = next;
    }
    let raw_coverage = coverage
        .filter(|_| totals.bytes != 0)
        .map(|hash| Sha256Digest::from(<[u8; 32]>::from(hash.finalize())));
    let natural = (totals.annotated == Some(true)).then_some(totals.natural);
    let report = totals.report(exhausted, raw_coverage)?;
    Ok(ScoredOutcome::Complete(Scored {
        uniform: UniformReference::new(vocab, natural, report.raw_bytes),
        report,
        role,
        natural_targets: natural,
        elapsed: started.elapsed(),
    }))
}

fn role_of<S: BatchSource>(
    source: &S,
    cursor: &S::Cursor,
    counts: &NgramCounts,
) -> Result<EvaluationRole, StatisticalError> {
    let fitted = source.identity().dataset == counts.facts().data.dataset;
    Ok(match source.exposure(cursor) {
        Some(exposure) => {
            if exposure.shards_sha256 != *source.identity().dataset.as_bytes() {
                return Err(StatisticalError::Provenance(
                    "source exposure is not bound to its declared dataset identity",
                ));
            }
            if fitted || exposure.split == Split::Train {
                EvaluationRole::TrainingSplit
            } else {
                EvaluationRole::HeldOut
            }
        }
        None if fitted => EvaluationRole::TrainingSplit,
        None => EvaluationRole::Unattested,
    })
}

#[derive(Default)]
struct Totals {
    sum_nll: f64,
    text_sum_nll: f64,
    natural: u64,
    valid: TokenCount,
    processed: TokenCount,
    correct: u64,
    bytes: u64,
    batches: u64,
    annotated: Option<bool>,
}

impl Totals {
    /// Same derivation as `evaluation::Totals::report`.
    fn report(
        self,
        exhausted: bool,
        raw_coverage: Option<Sha256Digest>,
    ) -> Result<EvaluationReport, StatisticalError> {
        if self.valid == TokenCount::ZERO {
            return Err(StatisticalError::Batch("evaluation selected no targets"));
        }
        if !self.sum_nll.is_finite() || !self.text_sum_nll.is_finite() {
            return Err(StatisticalError::Invalid("nonfinite evaluation totals"));
        }
        let ce = self.sum_nll / self.valid.get() as f64;
        let ppl = ce.exp();
        let has_raw = self.annotated == Some(true);
        Ok(EvaluationReport {
            sum_nll: self.sum_nll,
            valid_tokens: self.valid,
            processed_tokens: self.processed,
            correct_tokens: TokenCount::new(self.correct),
            cross_entropy: ce,
            perplexity: ppl.is_finite().then_some(ppl),
            text_sum_nll: has_raw.then_some(self.text_sum_nll),
            raw_bytes: has_raw.then_some(self.bytes),
            bits_per_byte: (self.bytes != 0)
                .then(|| self.text_sum_nll / (std::f64::consts::LN_2 * self.bytes as f64)),
            raw_coverage,
            batches: self.batches,
            exhausted,
            loop_count: None,
        })
    }
}
