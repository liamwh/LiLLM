//! Fixed training exposure and validation-only candidate screening (spec §8.2.3).

use std::collections::BTreeSet;
use std::num::NonZeroU64;

use lillm_core::config::ModelConfig;
use lillm_core::registry::{count_trainable_parameters, logical_depth};
use lillm_core::units::{OptimizerStep, ParamCount};
use lillm_data::units::TokenCount;
use lillm_telemetry::units::MicroEuros;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::config::Sha256Digest;
use crate::pretrain::Progress;

/// Which unique FP32 masters participate in the target denominator.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ParameterBasis {
    /// All unique trainable parameters are active on each forward. Tied and
    /// recurrent weights count once. Unqualified sparse activity is refused.
    UniqueActive,
    /// Explicitly normalise by the total, without making an activity claim.
    TotalTrainable,
}

/// Rational tokens per parameter to avoid rounding large integer token caps in f64.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TppPlan {
    /// Positive numerator of the requested ratio.
    pub numerator: NonZeroU64,
    /// Positive denominator of the requested ratio.
    pub denominator: NonZeroU64,
    /// Declared unique-parameter convention.
    pub basis: ParameterBasis,
}

/// Exact per-recipe target, computed before budget admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct TppTarget {
    /// Count of unique trainable scalar weights, independent of logical depth.
    pub unique_trainable: ParamCount,
    /// Declared denominator, or no activity claim for a total-only plan.
    pub unique_active: Option<ParamCount>,
    /// Minimum token count that meets the rational target: `ceil(N × p/q)`.
    pub target_valid_tokens: TokenCount,
    /// Distinct stored transformer blocks.
    pub physical_layers: u32,
    /// Fixed or maximum training-depth transformer applications per token.
    pub maximum_logical_depth: u32,
}

/// Realised exposure against the declared target. Early stops stay unmatched.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct TppObservation {
    /// Committed valid loss targets; not padded positions or replayed work.
    pub valid_tokens: TokenCount,
    /// Actually achieved ratio under the plan's parameter convention.
    pub tokens_per_parameter: f64,
    /// True only at the exact declared integer target.
    pub matched: bool,
}

impl TppPlan {
    /// `ceil(N × p/q)`, with exact intermediate u128 arithmetic. The worker
    /// still commits whole batches; running out of budget or stopping before
    /// an indivisible batch exceeds the cap does not count as a match.
    pub fn project(self, model: &ModelConfig) -> Result<TppTarget, PlanError> {
        let count = count_trainable_parameters(model)?;
        let active = if model.ngram_memory().is_none() {
            Some(count)
        } else {
            None
        };
        if count == ParamCount::ZERO
            || (self.basis == ParameterBasis::UniqueActive && active.is_none())
        {
            return Err(PlanError::Activity);
        }
        let exact = u128::from(count.get()) * u128::from(self.numerator.get());
        let target = u64::try_from(exact.div_ceil(u128::from(self.denominator.get())))
            .map_err(|_| PlanError::Overflow)?;
        Ok(TppTarget {
            unique_trainable: count,
            unique_active: active,
            target_valid_tokens: TokenCount::new(target),
            physical_layers: model.shape().n_layers,
            maximum_logical_depth: logical_depth(model),
        })
    }
}

impl TppTarget {
    /// Compare committed training work with the exact projection.
    pub fn observe(self, actual: TokenCount) -> TppObservation {
        TppObservation {
            valid_tokens: actual,
            tokens_per_parameter: actual.get() as f64 / self.unique_trainable.get() as f64,
            matched: actual == self.target_valid_tokens,
        }
    }
}

/// Cumulative training work captured at a checkpoint boundary.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CommittedTraining {
    /// Valid loss targets, not padded positions or rolled-back work.
    pub valid_tokens: TokenCount,
    /// Estimated model forward and backward FLOPs for committed batches.
    pub estimated_model_flops: f64,
    /// Arithmetic mean of sampled recurrent passes per committed update.
    /// Absent before any recurrent update or for a dense model.
    pub mean_loop_count: Option<f64>,
}

impl From<&Progress> for CommittedTraining {
    fn from(progress: &Progress) -> Self {
        Self {
            valid_tokens: progress.valid_tokens,
            estimated_model_flops: progress.estimated_flops,
            mean_loop_count: (!progress.loop_histogram.is_empty()).then(|| {
                let passes: u128 = progress
                    .loop_histogram
                    .iter()
                    .map(|(&loops, steps)| u128::from(loops) * u128::from(steps.get()))
                    .sum();
                passes as f64 / progress.step.get() as f64
            }),
        }
    }
}

/// Predeclared matching axis for screening, not an instruction to spend.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ScreeningAxis {
    /// Cumulative whole-system joules under one explicitly matched policy.
    WallJoules,
    /// Cumulative committed valid targets with an identical tokenizer.
    ValidTokens,
}

/// Predeclared validation-only comparison. Validation uses raw BPB on proven
/// equivalent natural bytes. Confirmation is a separate, owner-approved run.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ScreeningPlan {
    /// Resource axis selected before any candidates run.
    pub axis: ScreeningAxis,
    /// Common positive screening coordinate.
    pub target: NonZeroU64,
    /// Absolute tolerance on each side of the common resource coordinate.
    pub tolerance: u64,
    /// Minimum completed warmup updates.
    pub warmup_steps: u64,
    /// Minimum additional stable updates before ranking.
    pub stable_steps: NonZeroU64,
    /// Exact validation byte/provenance fingerprint.
    pub validation_sha256: Sha256Digest,
    /// Resource fingerprint binding origin, axis and source or tokenizer.
    pub resource_sha256: Sha256Digest,
    /// Desired number of survivors, before uncertainty keeps additional candidates.
    pub survivors: NonZeroU64,
    /// Do not eliminate within this absolute BPB margin of the cut.
    pub tie_margin_bpb: f64,
    /// Upper bound per experiment candidate. This is not an approval.
    pub candidate_cap: MicroEuros,
    /// Reserved plan allowance for a second seed or larger model confirmation.
    pub confirmation_budget: MicroEuros,
}

/// One candidate's exact observation at a predeclared comparable coordinate.
#[derive(Clone, Copy, Debug)]
pub struct ScreeningObservation {
    /// Registered run.
    pub run_id: Uuid,
    /// Completed optimiser updates at this observation.
    pub step: OptimizerStep,
    /// Resource on the declared axis, missing when not independently attested.
    pub resource: Option<u64>,
    /// BPB on validation only, absent when invalid or unevaluated.
    pub validation_bpb: Option<f64>,
    /// Actual validation byte/provenance identity.
    pub validation_sha256: Sha256Digest,
    /// Actual matching resource policy and origin.
    pub resource_sha256: Sha256Digest,
}

/// Auditable disposition; every candidate remains in the output order.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Disposition {
    /// At or inside the BPB uncertainty margin of the cutoff.
    Retain {
        /// Validation BPB at the selected coordinate.
        observed_bpb: f64,
    },
    /// Valid score strictly beyond both the cutoff and uncertainty margin.
    Eliminate {
        /// Validation BPB at the selected coordinate.
        observed_bpb: f64,
        /// Score of the last candidate inside the desired survivor count.
        cutoff_bpb: f64,
        /// Declared absolute uncertainty margin.
        margin_bpb: f64,
    },
    /// Invalid or incomplete evidence cannot eliminate a candidate.
    Inconclusive {
        /// Which predeclared prerequisite failed.
        reason: Inconclusive,
    },
}

/// A missing, incomparable or too-early observation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Inconclusive {
    /// Observation occurred before the minimum warmup/stable horizon.
    BeforeHorizon,
    /// No verified evaluation score or insufficient comparable candidates.
    MissingEvidence,
    /// Evaluation provenance, matching policy or coordinate differs.
    Incomparable,
}

impl ScreeningPlan {
    /// Require confirmation allocation and a valid integer horizon/cost total.
    pub fn validate(self, candidates: usize, available: MicroEuros) -> Result<(), PlanError> {
        self.horizon()?;
        if !self.tie_margin_bpb.is_finite()
            || self.tie_margin_bpb < 0.0
            || self.tolerance >= self.target.get()
            || self.survivors.get() as u128 >= candidates as u128
            || self.candidate_cap.get() <= 0
            || self.confirmation_budget.get() <= 0
        {
            return Err(PlanError::Screening);
        }
        let needed = i128::from(self.candidate_cap.get()) * candidates as i128
            + i128::from(self.confirmation_budget.get());
        if needed > i128::from(available.get()) {
            return Err(PlanError::Budget);
        }
        Ok(())
    }

    /// Minimum eligible committed update.
    pub fn horizon(self) -> Result<OptimizerStep, PlanError> {
        self.warmup_steps
            .checked_add(self.stable_steps.get())
            .map(OptimizerStep::new)
            .ok_or(PlanError::Overflow)
    }

    /// Decide only from comparable validation scores at the planned resource
    /// coordinate. Equal or uncertain candidates stay. No automatic spending.
    pub fn decide(
        self,
        observations: &[ScreeningObservation],
        available: MicroEuros,
    ) -> Result<Vec<(Uuid, Disposition)>, PlanError> {
        self.validate(observations.len(), available)?;
        let horizon = self.horizon()?;
        let mut ids = BTreeSet::new();
        let mut comparable = Vec::new();
        let mut decisions = Vec::with_capacity(observations.len());
        for observation in observations {
            if !ids.insert(observation.run_id) {
                return Err(PlanError::Duplicate);
            }
            let decision = if observation.step < horizon {
                Inconclusive::BeforeHorizon
            } else if observation.validation_sha256 != self.validation_sha256
                || observation.resource_sha256 != self.resource_sha256
                || observation
                    .resource
                    .is_some_and(|x| x.abs_diff(self.target.get()) > self.tolerance)
            {
                Inconclusive::Incomparable
            } else {
                if let Some(bpb) = observation
                    .validation_bpb
                    .filter(|bpb| bpb.is_finite() && *bpb >= 0.0)
                    && observation.resource.is_some()
                {
                    comparable.push((decisions.len(), bpb));
                }
                Inconclusive::MissingEvidence
            };
            decisions.push((
                observation.run_id,
                Disposition::Inconclusive { reason: decision },
            ));
        }
        let keep = self.survivors.get() as usize;
        if comparable.len() <= keep {
            return Ok(decisions);
        }
        comparable.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        let cutoff_bpb = comparable[keep - 1].1;
        for (index, observed_bpb) in comparable {
            decisions[index].1 = if observed_bpb - cutoff_bpb > self.tie_margin_bpb {
                Disposition::Eliminate {
                    observed_bpb,
                    cutoff_bpb,
                    margin_bpb: self.tie_margin_bpb,
                }
            } else {
                Disposition::Retain { observed_bpb }
            };
        }
        Ok(decisions)
    }
}

/// Invalid or incomparable research plan input.
#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    /// The architecture could not produce a validated parameter inventory.
    #[error(transparent)]
    Model(#[from] lillm_core::config::ConfigError),
    /// The required denominator cannot be attested on a sparse architecture.
    #[error(
        "unique active parameter count unavailable; explicitly select total trainable parameters"
    )]
    Activity,
    /// An exact target or horizon exceeds its representation.
    #[error("training target or screening horizon overflow")]
    Overflow,
    /// No confidence margin, valid bracket, or separate confirmation plan.
    #[error("screening needs a valid coordinate, survival count, margin and positive caps")]
    Screening,
    /// Candidate and confirmation allocation exceed what the plan may spend.
    #[error("screening and confirmation exceed the allocated experiment budget")]
    Budget,
    /// Competing evidence for one run at the predeclared coordinate.
    #[error("duplicate screening run")]
    Duplicate,
}

#[cfg(test)]
mod tests;
