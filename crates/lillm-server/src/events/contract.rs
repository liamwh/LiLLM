//! OpenAPI mirrors for interpreted telemetry. Other event payloads remain
//! open objects; raw storage validation is owned by lillm-telemetry.

#![allow(dead_code)]

use serde_json::Value;
use utoipa::ToSchema;

use super::EventHeaders;

#[derive(ToSchema)]
#[serde(untagged)]
pub(crate) enum TelemetryEvent {
    Stress(StressEvent),
    Validation(ValidationEvent),
    Other(OtherEvent),
}

#[derive(ToSchema)]
#[serde(rename_all = "snake_case")]
enum StressKind {
    Stress,
}

#[derive(ToSchema)]
pub(crate) struct StressEvent {
    #[serde(flatten)]
    headers: EventHeaders,
    kind: StressKind,
    payload: StressPayload,
}

#[derive(ToSchema)]
#[serde(rename_all = "snake_case")]
enum StressStatus {
    Committed,
    NonfiniteLossOrLogits,
    NonfiniteGradientOrUpdate,
    AveragingFailed,
    InvalidActivationDiagnostics,
}

#[derive(ToSchema)]
struct StressPayload {
    attempted_step: u64,
    status: StressStatus,
    lr_multiplier: f64,
    loss_nats: Option<f64>,
    loss_reference_samples: usize,
    loss_median_nats: Option<f64>,
    loss_spike: Option<bool>,
    loss_spikes: u64,
    gradient_norm: Option<f64>,
    gradient_samples: usize,
    gradient_clipped: u64,
    gradient_p50: Option<f64>,
    gradient_p95: Option<f64>,
    max_abs_activation: Option<f64>,
    max_abs_logit: Option<f64>,
    gate_samples: usize,
    gate_saturated: usize,
    gate_saturation_fraction: Option<f64>,
}

#[derive(ToSchema)]
#[serde(rename_all = "snake_case")]
enum ValidationKind {
    Validation,
}

#[derive(ToSchema)]
pub(crate) struct ValidationEvent {
    #[serde(flatten)]
    headers: EventHeaders,
    kind: ValidationKind,
    payload: ValidationPayload,
}

#[derive(ToSchema)]
struct ValidationPayload {
    optimizer_step: u64,
    split: String,
    ce_nats: f64,
    perplexity: Option<f64>,
    bpb: Option<f64>,
    n_valid_tokens: u64,
    raw_bytes: Option<u64>,
    raw_coverage: Option<RawEvaluationCoverage>,
    retention: Option<RetentionEvidence>,
    training_progress: Option<EvaluationTrainingProgress>,
    exposure: Option<TrainingExposure>,
    documents: Option<u64>,
    coverage_pct: Option<f64>,
    samples_per_second: Option<f64>,
}

#[derive(ToSchema)]
struct RawEvaluationCoverage {
    sha256: String,
    policy: ByteCoveragePolicy,
}

#[derive(ToSchema)]
#[serde(rename_all = "snake_case")]
enum ByteCoveragePolicy {
    ScoredNaturalTargetsV1,
}

#[derive(ToSchema)]
struct RetentionEvidence {
    phase: RetentionPhase,
    text_sum_nll: Option<f64>,
    loop_count: Option<u32>,
}

#[derive(ToSchema)]
#[serde(rename_all = "snake_case")]
enum RetentionPhase {
    Unchanged,
    Trained,
}

#[derive(ToSchema)]
struct EvaluationTrainingProgress {
    valid_tokens: u64,
    estimated_model_flops: f64,
}

#[derive(ToSchema)]
struct TrainingExposure {
    shards_sha256: String,
    eligible_documents: u64,
    eligible_raw_targets: u64,
    eligible_raw_bytes: u64,
    distinct_documents: u64,
    unique_raw_targets: u64,
    unique_raw_bytes: Option<u64>,
    raw_target_exposures: u64,
    raw_byte_exposures: Option<u64>,
    repeated_raw_targets: u64,
    effective_token_epochs: f64,
    epoch: usize,
    epoch_raw_targets: u64,
    epoch_documents: u64,
    buckets: Vec<ExposureBucket>,
    open_buckets: Option<u8>,
    curriculum_uniform: Option<bool>,
}

#[derive(ToSchema)]
struct ExposureBucket {
    documents_started: u64,
    raw_targets: u64,
}

// Keep branches disjoint: a malformed stress or validation payload cannot
// satisfy the legacy open-object branch in the advertised contract.
#[derive(ToSchema)]
#[serde(rename_all = "snake_case")]
enum OtherKind {
    Lifecycle,
    TrainStep,
    TrainAggregate,
    Sample,
    GradientSummary,
    ActivationSummary,
    Checkpoint,
    Failure,
    Hardware,
    EnergyReference,
    RolloutSummary,
    Benchmark,
    PostTrainMetrics,
    RecurrenceDiagnostics,
    Resume,
    JobProgress,
    Inspect,
}

#[derive(ToSchema)]
pub(crate) struct OtherEvent {
    #[serde(flatten)]
    headers: EventHeaders,
    kind: OtherKind,
    #[schema(value_type = Object)]
    payload: Value,
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use lillm_telemetry::events::{EventKind, StressPayload as CanonicalStress, StressStatus};
    use serde_json::Value;

    #[test]
    fn openapi_telemetry_partitions_kinds_and_types_nullable_stress_fields() {
        let document = serde_json::to_value(crate::openapi()).unwrap();
        let schemas = &document["components"]["schemas"];
        let kinds = |name| {
            schemas[name]["enum"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_str().unwrap())
                .collect::<Vec<_>>()
        };
        let mut documented = kinds("OtherKind");
        documented.extend(kinds("StressKind"));
        documented.extend(kinds("ValidationKind"));
        documented.sort_unstable();
        let mut actual = EventKind::ALL.map(EventKind::as_str);
        actual.sort_unstable();
        assert_eq!(documented, actual);
        let wire = serde_json::to_value(CanonicalStress {
            attempted_step: 2,
            status: StressStatus::Committed,
            lr_multiplier: 1.0,
            loss_nats: None,
            loss_reference_samples: 1,
            loss_median_nats: None,
            loss_spike: None,
            loss_spikes: 0,
            gradient_norm: None,
            gradient_samples: 2,
            gradient_clipped: 0,
            gradient_p50: None,
            gradient_p95: None,
            max_abs_activation: None,
            max_abs_logit: None,
            gate_samples: 0,
            gate_saturated: 0,
            gate_saturation_fraction: None,
        })
        .unwrap();
        let properties = &schemas["StressPayload"]["properties"];
        assert_eq!(
            wire.as_object().unwrap().len(),
            properties.as_object().unwrap().len()
        );
        for (key, value) in wire.as_object().unwrap() {
            let property = properties.get(key).unwrap();
            if value.is_null() {
                assert!(
                    property["type"]
                        .as_array()
                        .unwrap()
                        .contains(&Value::String("null".into())),
                    "{key}"
                );
            }
        }
        assert!(schemas["ValidationPayload"]["properties"]["retention"].is_object());
        assert_eq!(
            schemas["TelemetryEvent"]["oneOf"].as_array().unwrap().len(),
            3
        );
    }
}
