//! Compare cumulative resource use at the first observed validation BPB
//! crossing (spec §8.1.1). Never extrapolate or interpolate over a data gap.

use lillm_core::units::OptimizerStep;
use lillm_data::units::TokenCount;
use lillm_telemetry::units::{Joules, MicroEuros};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::config::Sha256Digest;

/// Evaluation evidence resolved from the run and its frozen evaluation policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Basis {
    /// Digest of the ordered raw held-out bytes actually scored, not of token IDs.
    pub raw_coverage: Sha256Digest,
    /// Digest of the target and byte denominator policy.
    pub evaluation_policy: Sha256Digest,
    /// Shared starting checkpoint identity, or no parent for random initialisation.
    pub starting_checkpoint: Option<Uuid>,
    /// Token IDs need not match for BPB; they must match for the token ratio.
    pub tokenizer: Sha256Digest,
    /// How full-host energy was sourced and attributed, when known.
    pub wall_energy: Option<Sha256Digest>,
    /// Whether cost is measured or charged as a bound, with attribution policy.
    pub charged_cost: Option<Sha256Digest>,
}

/// Identity of one committed evaluation record in a canonical metrics stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvaluationId {
    /// Attempt containing the evaluation record.
    pub attempt_id: Uuid,
    /// Inclusive position within its metrics stream.
    pub sequence: u64,
}

/// Cumulative resources attributable to the comparison since its origin.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Resources {
    /// Committed valid, loss-bearing tokens, excluding rolled-back updates.
    pub valid_tokens: Option<TokenCount>,
    /// Active wall time, including failed and replayed work, not queue or pause.
    pub elapsed_ms: Option<u64>,
    /// Model forward/backward FLOPs under matching estimation conventions.
    pub model_flops: Option<f64>,
    /// Wall-system joules, not board joules.
    pub wall_joules: Option<Joules>,
    /// Actual or consistently bounded charged cost, including failed work.
    pub cost_micro_eur: Option<MicroEuros>,
}

/// One committed evaluation, including scheduled evaluations whose quality is absent.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    /// Canonical record ID.
    pub id: EvaluationId,
    /// Number of updates committed on the surviving lineage.
    pub step: OptimizerStep,
    /// Validated bits per raw byte, or absent if this evaluation cannot be used.
    pub bpb: Option<f64>,
    /// A scheduled evaluation was missing between the preceding row and this one.
    #[serde(default)]
    pub gap_before: bool,
    /// Matched-origin cumulative resources at this evaluation.
    pub resources: Resources,
}

/// One immutable, ordered evaluation trajectory.
pub struct Curve<'a> {
    /// Source run ID.
    pub run_id: Uuid,
    /// Common-coverage, policy and resource provenance.
    pub basis: Basis,
    /// Canonical chronological order after lineage/replay has been resolved.
    pub observations: &'a [Observation],
}

/// Which crossing estimator is used for both runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrossingRule {
    /// Use the first evaluation that reached the threshold.
    Observed,
    /// Interpolate between adjacent comparable evaluations that bracket it.
    Linear,
}

/// Axis and unit of the ratio. Measured wall energy never uses board counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Resource {
    /// Valid tokens.
    ValidTokens,
    /// Active time in milliseconds.
    ElapsedMs,
    /// Nominal model FLOPs.
    ModelFlops,
    /// Whole-host joules.
    WallJoules,
    /// Charged cost in millionths of a euro.
    CostMicroEur,
}

const AXES: [Resource; 5] = [
    Resource::ValidTokens,
    Resource::ElapsedMs,
    Resource::ModelFlops,
    Resource::WallJoules,
    Resource::CostMicroEur,
];

impl Resource {
    fn value(self, r: Resources) -> Option<f64> {
        match self {
            Self::ValidTokens => r.valid_tokens.map(|n| n.get() as f64),
            Self::ElapsedMs => r.elapsed_ms.map(|n| n as f64),
            Self::ModelFlops => r.model_flops,
            Self::WallJoules => r.wall_joules.map(|n| n.get() as f64),
            Self::CostMicroEur => r.cost_micro_eur.map(|n| n.get() as f64),
        }
    }
}

/// Why a comparable result is unavailable. Censoring does not imply equality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unavailable {
    /// Raw examples, order, denominator policy or resource origin differ.
    IncompatibleEvaluation,
    /// Resource attribution is unknown or inconsistent, or tokenizers differ on the token axis.
    IncompatibleResource,
    /// No comparable validation evaluation was recorded.
    NoEvaluation,
    /// Final valid evaluation did not reach the threshold, with no earlier crossing.
    ThresholdNotReached,
    /// Required neighbouring observations are missing or do not bracket the target.
    MissingBracket,
    /// A cumulative resource sample needed for the estimate is absent.
    MissingResource,
    /// The observed resource series decreased or contained a nonfinite value.
    InvalidResource,
    /// The chosen crossing is not finite and strictly positive.
    NonpositiveCrossing,
    /// The ratio or saving cannot be represented as a finite float.
    UnrepresentableRatio,
}

/// First observed hit together with the immediately preceding evaluation ID.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Crossing {
    /// Value under the requested crossing rule, in the axis's unit.
    pub value: f64,
    /// Resource used by the first observed evaluation reaching the threshold.
    pub observed_upper: f64,
    /// That evaluation's immutable ID.
    pub reached: EvaluationId,
    /// Immediately preceding evaluation, if there was one.
    pub previous: Option<EvaluationId>,
    /// Difference between the two cumulative resource values when they bracket the threshold.
    pub bracket_width: Option<f64>,
}

/// Independently computed result for either run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum CrossingOutcome {
    /// A first crossing was computed.
    Reached {
        /// Observed and estimated crossing values.
        #[serde(flatten)]
        evidence: Crossing,
    },
    /// A first crossing cannot be computed on this axis.
    Unavailable {
        /// Reason no crossing can be reported.
        reason: Unavailable,
    },
}

impl From<Result<Crossing, Unavailable>> for CrossingOutcome {
    fn from(result: Result<Crossing, Unavailable>) -> Self {
        match result {
            Ok(evidence) => Self::Reached { evidence },
            Err(reason) => Self::Unavailable { reason },
        }
    }
}

/// Ratio and supporting evaluations for one resource.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AxisResult {
    /// Unit and resource being compared.
    pub resource: Resource,
    /// Baseline crossing or its reason for absence.
    pub baseline: CrossingOutcome,
    /// Candidate crossing or its reason for absence.
    pub candidate: CrossingOutcome,
    /// Baseline divided by candidate. Greater than one favours the candidate.
    pub efficiency_gain: Option<f64>,
    /// `1 − candidate / baseline`; negative values indicate more resource use.
    pub savings_fraction: Option<f64>,
    /// Why the ratio is missing, if both crossings themselves were usable.
    pub ratio_reason: Option<Unavailable>,
}

/// Reproducible result, including where the run curves overlap.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    /// Source runs in baseline/candidate order.
    pub run_ids: [Uuid; 2],
    /// Both immutable input bases, retained for audit.
    pub basis: [Basis; 2],
    /// Chosen validation score, lower is better.
    pub threshold_bpb: f64,
    /// Same first-crossing rule used for both arms.
    pub rule: CrossingRule,
    /// Intersection of the observed minimum and maximum BPB, if comparable.
    pub observed_overlap_bpb: Option<[f64; 2]>,
    /// Results in stable axis order.
    pub axes: [AxisResult; 5],
}

/// An invalid comparison request or malformed evaluation chronology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ComparisonError {
    /// Threshold must be a finite nonnegative BPB.
    #[error("expected a finite nonnegative threshold BPB")]
    Threshold,
    /// A quality value is not a finite nonnegative BPB.
    #[error("observed BPB is negative or nonfinite")]
    Quality,
    /// Evaluation identifiers repeat or do not follow the surviving lineage order.
    #[error("evaluation order or identity is invalid")]
    Chronology,
}

/// Compute observed or interpolated resource-to-quality, independently per axis.
/// For adjacent `(q0, x0), (q1, x1)` with `q0 > q >= q1`, estimate
/// `x(q) = x0 + (x1 − x0) * (q0 − q) / (q0 − q1)`. A failed observation is
/// still a row, and cannot be skipped when selecting the interpolation bracket.
pub fn compare(
    baseline: Curve<'_>,
    candidate: Curve<'_>,
    threshold: f64,
    rule: CrossingRule,
) -> Result<Comparison, ComparisonError> {
    if !valid_quality(threshold) {
        return Err(ComparisonError::Threshold);
    }
    let (a, a_range) = first_hit(baseline.observations, threshold)?;
    let (b, b_range) = first_hit(candidate.observations, threshold)?;
    let (base, next) = (baseline.basis, candidate.basis);
    let matched = base.raw_coverage == next.raw_coverage
        && base.evaluation_policy == next.evaluation_policy
        && base.starting_checkpoint == next.starting_checkpoint;
    let observed_overlap_bpb = a_range
        .zip(b_range)
        .and_then(|([a_min, a_max], [b_min, b_max])| {
            let lo = a_min.max(b_min);
            let hi = a_max.min(b_max);
            (matched && lo <= hi).then_some([lo, hi])
        });
    let axes = AXES.map(|resource| {
        let provenance = match resource {
            Resource::ValidTokens => base.tokenizer == next.tokenizer,
            Resource::WallJoules => {
                base.wall_energy.is_some() && base.wall_energy == next.wall_energy
            }
            Resource::CostMicroEur => {
                base.charged_cost.is_some() && base.charged_cost == next.charged_cost
            }
            _ => true,
        };
        let crossing = |rows, hit| {
            if !matched {
                return Err(Unavailable::IncompatibleEvaluation);
            }
            if !provenance {
                return Err(Unavailable::IncompatibleResource);
            }
            resource_crossing(rows, hit, resource, threshold, rule)
        };
        let a = crossing(baseline.observations, a);
        let b = crossing(candidate.observations, b);
        let (efficiency_gain, savings_fraction, ratio_reason) = match (a, b) {
            (Ok(a), Ok(b)) => {
                let gain = a.value / b.value;
                let savings = 1.0 - b.value / a.value;
                if gain.is_finite() && gain > 0.0 && savings.is_finite() {
                    (Some(gain), Some(savings), None)
                } else {
                    (None, None, Some(Unavailable::UnrepresentableRatio))
                }
            }
            _ => (None, None, None),
        };
        AxisResult {
            resource,
            baseline: a.into(),
            candidate: b.into(),
            efficiency_gain,
            savings_fraction,
            ratio_reason,
        }
    });
    Ok(Comparison {
        run_ids: [baseline.run_id, candidate.run_id],
        basis: [base, next],
        threshold_bpb: threshold,
        rule,
        observed_overlap_bpb,
        axes,
    })
}

fn valid_quality(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

type Hit = Result<usize, Unavailable>;

fn first_hit(
    rows: &[Observation],
    threshold: f64,
) -> Result<(Hit, Option<[f64; 2]>), ComparisonError> {
    let mut ids = std::collections::BTreeSet::new();
    let mut hit = None;
    let mut range: Option<[f64; 2]> = None;
    for (i, row) in rows.iter().enumerate() {
        if row.id.sequence == 0
            || !ids.insert((row.id.attempt_id, row.id.sequence))
            || (i > 0
                && (rows[i - 1].step > row.step
                    || (rows[i - 1].id.attempt_id == row.id.attempt_id
                        && rows[i - 1].id.sequence >= row.id.sequence)))
        {
            return Err(ComparisonError::Chronology);
        }
        if let Some(q) = row.bpb {
            if !valid_quality(q) {
                return Err(ComparisonError::Quality);
            }
            range = Some(range.map_or([q, q], |[lo, hi]| [lo.min(q), hi.max(q)]));
            if q <= threshold && hit.is_none() {
                hit = Some(i);
            }
        }
    }
    Ok((
        hit.ok_or(if range.is_some() {
            Unavailable::ThresholdNotReached
        } else {
            Unavailable::NoEvaluation
        }),
        range,
    ))
}

fn resource_crossing(
    rows: &[Observation],
    hit: Hit,
    resource: Resource,
    threshold: f64,
    rule: CrossingRule,
) -> Result<Crossing, Unavailable> {
    let hit = hit?;
    let current = &rows[hit];
    let mut last = None;
    for value in rows.iter().filter_map(|row| resource.value(row.resources)) {
        if !valid_quality(value) || last.is_some_and(|last| value < last) {
            return Err(Unavailable::InvalidResource);
        }
        last = Some(value);
    }
    let upper = resource
        .value(current.resources)
        .ok_or(Unavailable::MissingResource)?;
    let previous = hit.checked_sub(1).map(|pos| &rows[pos]);
    let bracket = previous.filter(|_| !current.gap_before).and_then(|row| {
        row.bpb
            .filter(|&q| q > threshold)
            .zip(resource.value(row.resources))
    });
    let value = match rule {
        CrossingRule::Observed => upper,
        CrossingRule::Linear => {
            if current.gap_before {
                return Err(Unavailable::MissingBracket);
            }
            let (q0, lower) = bracket.ok_or_else(|| {
                if previous.is_some_and(|row| row.bpb.is_some()) {
                    Unavailable::MissingResource
                } else {
                    Unavailable::MissingBracket
                }
            })?;
            let q1 = current.bpb.ok_or(Unavailable::MissingBracket)?;
            lower + (upper - lower) * ((q0 - threshold) / (q0 - q1))
        }
    };
    if !value.is_finite() || value <= 0.0 {
        return Err(Unavailable::NonpositiveCrossing);
    }
    Ok(Crossing {
        value,
        observed_upper: upper,
        reached: current.id,
        previous: previous.map(|row| row.id),
        bracket_width: bracket.map(|(_, lower)| upper - lower),
    })
}

#[cfg(test)]
mod tests;
