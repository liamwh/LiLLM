use lillm_train::matched_quality::{self, AxisResult, Comparison, CrossingOutcome, CrossingRule};
use serde::{Deserialize, Serialize};
use utoipa::{IntoParams, ToSchema};
use uuid::Uuid;

/// Select two registered runs and a predeclared validation BPB threshold.
#[derive(Debug, Clone, Copy, Deserialize, IntoParams)]
#[serde(deny_unknown_fields)]
#[into_params(parameter_in = Query)]
pub struct ComparisonQuery {
    /// Baseline run ID.
    pub baseline: Uuid,
    /// Candidate run ID.
    pub candidate: Uuid,
    /// Previously reported baseline checkpoint to replay. Otherwise use the current verified head.
    pub baseline_head: Option<Uuid>,
    /// Previously reported candidate checkpoint to replay. Otherwise use the current verified head.
    pub candidate_head: Option<Uuid>,
    /// Lower is better. Only validation, never test BPB, determines the crossing.
    pub threshold_bpb: f64,
    /// Apply the same rule to both runs.
    #[serde(default)]
    pub rule: MatchRule,
}

/// Crossing rule used on both curves.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum MatchRule {
    /// The first sufficient observation.
    #[default]
    Observed,
    /// Estimate within the immediate known bracket, with no extrapolation.
    Linear,
}

impl From<MatchRule> for CrossingRule {
    fn from(rule: MatchRule) -> Self {
        match rule {
            MatchRule::Observed => Self::Observed,
            MatchRule::Linear => Self::Linear,
        }
    }
}

/// Immutable matched-quality result. Replay using the returned checkpoint IDs.
#[derive(Debug, Serialize, ToSchema)]
pub struct ComparisonReport {
    threshold_bpb: f64,
    rule: MatchRule,
    observed_overlap_bpb: Option<[f64; 2]>,
    /// Baseline and candidate, in that order.
    sources: [RunEvidence; 2],
    axes: [Axis; 5],
}

impl ComparisonReport {
    pub(super) fn new(result: Comparison, rule: MatchRule, sources: [RunEvidence; 2]) -> Self {
        Self {
            threshold_bpb: result.threshold_bpb,
            rule,
            observed_overlap_bpb: result.observed_overlap_bpb,
            sources,
            axes: result.axes.map(Axis::from),
        }
    }
}

#[derive(Debug, Serialize, ToSchema)]
pub(super) struct RunEvidence {
    pub run_id: Uuid,
    pub checkpoint_id: Uuid,
    pub tokenizer_sha256: String,
    pub raw_coverage_sha256: String,
    pub evaluation_policy_sha256: String,
    pub streams: Vec<StreamEvidence>,
}

#[derive(Debug, Serialize, ToSchema)]
pub(super) struct StreamEvidence {
    pub attempt_id: Uuid,
    pub inclusive_watermark: u64,
    pub prefix_sha256: String,
}

#[derive(Debug, Clone, Copy, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
enum Resource {
    ValidTokens,
    ElapsedMs,
    ModelFlops,
    WallJoules,
    CostMicroEur,
}

impl From<matched_quality::Resource> for Resource {
    fn from(resource: matched_quality::Resource) -> Self {
        use matched_quality::Resource as From;
        match resource {
            From::ValidTokens => Self::ValidTokens,
            From::ElapsedMs => Self::ElapsedMs,
            From::ModelFlops => Self::ModelFlops,
            From::WallJoules => Self::WallJoules,
            From::CostMicroEur => Self::CostMicroEur,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
enum Unavailable {
    IncompatibleEvaluation,
    IncompatibleResource,
    NoEvaluation,
    ThresholdNotReached,
    MissingBracket,
    MissingResource,
    InvalidResource,
    NonpositiveCrossing,
    UnrepresentableRatio,
}

impl From<matched_quality::Unavailable> for Unavailable {
    fn from(reason: matched_quality::Unavailable) -> Self {
        use matched_quality::Unavailable as From;
        match reason {
            From::IncompatibleEvaluation => Self::IncompatibleEvaluation,
            From::IncompatibleResource => Self::IncompatibleResource,
            From::NoEvaluation => Self::NoEvaluation,
            From::ThresholdNotReached => Self::ThresholdNotReached,
            From::MissingBracket => Self::MissingBracket,
            From::MissingResource => Self::MissingResource,
            From::InvalidResource => Self::InvalidResource,
            From::NonpositiveCrossing => Self::NonpositiveCrossing,
            From::UnrepresentableRatio => Self::UnrepresentableRatio,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, ToSchema)]
struct EvaluationId {
    attempt_id: Uuid,
    sequence: u64,
}

impl From<matched_quality::EvaluationId> for EvaluationId {
    fn from(id: matched_quality::EvaluationId) -> Self {
        Self {
            attempt_id: id.attempt_id,
            sequence: id.sequence,
        }
    }
}

#[derive(Debug, Serialize, ToSchema)]
#[serde(tag = "status", rename_all = "snake_case")]
enum Crossing {
    Reached {
        value: f64,
        observed_upper: f64,
        reached: EvaluationId,
        previous: Option<EvaluationId>,
        /// Width of the known crossing bracket, in the same unit as `value`.
        bracket_width: Option<f64>,
    },
    Unavailable {
        reason: Unavailable,
    },
}

impl From<CrossingOutcome> for Crossing {
    fn from(outcome: CrossingOutcome) -> Self {
        match outcome {
            CrossingOutcome::Reached { evidence } => Self::Reached {
                value: evidence.value,
                observed_upper: evidence.observed_upper,
                reached: evidence.reached.into(),
                previous: evidence.previous.map(EvaluationId::from),
                bracket_width: evidence.bracket_width,
            },
            CrossingOutcome::Unavailable { reason } => Self::Unavailable {
                reason: reason.into(),
            },
        }
    }
}

#[derive(Debug, Serialize, ToSchema)]
struct Axis {
    resource: Resource,
    baseline: Crossing,
    candidate: Crossing,
    /// Baseline divided by candidate. Greater than one favours the candidate.
    efficiency_gain: Option<f64>,
    savings_fraction: Option<f64>,
    /// Additional reason when both crossings exist but do not give a representable ratio.
    ratio_reason: Option<Unavailable>,
}

impl From<AxisResult> for Axis {
    fn from(axis: AxisResult) -> Self {
        Self {
            resource: axis.resource.into(),
            baseline: axis.baseline.into(),
            candidate: axis.candidate.into(),
            efficiency_gain: axis.efficiency_gain,
            savings_fraction: axis.savings_fraction,
            ratio_reason: axis.ratio_reason.map(Unavailable::from),
        }
    }
}
