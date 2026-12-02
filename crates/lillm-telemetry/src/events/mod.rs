//! Versioned event schema: the stream identifiers, the event kinds, the
//! serialised envelope and the typed payload contracts (spec §2.3, ADR-006
//! rev 2, acceptance rows A04/A22).
//!
//! # Wire format
//!
//! Every record is one JSON object on one line of a JSONL file. The envelope
//! carries the identity and ordering fields and nests the payload:
//!
//! ```json
//! {"schema_version":1,"run_id":"…","attempt_id":"…","sequence":7,
//!  "timestamp":"2026-11-30T19:20:00.123456789Z","elapsed_ms":4520,
//!  "kind":"train_step","payload":{"optimizer_step":7,…}}
//! ```
//!
//! `kind` is an explicit field (no `#[serde(flatten)]`/tagged enums) so that a
//! reader can route on it before touching the payload. Timestamps are RFC 3339
//! UTC strings as printed by `jiff`; `elapsed_ms` is monotonic milliseconds
//! since the run start, measured by the writer's clock.
//!
//! # Numbers
//!
//! Every metric field is unit-suffixed and either a non-optional finite number
//! or `Option<_>`, where `None` serialises to `null` meaning *unavailable*.
//! Missing readings are never written as `0`. `serde_json` cannot represent
//! NaN/±Inf: `serde_json::to_value` turns them into `null`, so a non-finite
//! value in a required field fails [`validate_payload`] and a non-finite
//! optional reading is recorded as unavailable. Producers that compute
//! possibly non-finite diagnostics must count them explicitly (for example
//! `nonfinite_steps`) rather than relying on the log to carry them.
//!
//! # Streams
//!
//! A stream is identified by [`StreamId`] (run, attempt, kind) and stored as
//! `<run dir>/<stream>.jsonl` ([`StreamKind::file_name`]). Each stream has
//! exactly one writer, which assigns `sequence = last + 1`.

pub mod metrics;
mod payload;

pub use metrics::*;
pub use payload::*;

use std::fmt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Schema version of the event envelope understood by this build.
///
/// Records with any other version are rejected when a log is opened or
/// exported; a future version must bump this constant together with the
/// payload contracts.
pub const SCHEMA_VERSION: u16 = 1;

/// The three append-only logs of a run attempt (spec §2.3 "Suggested runtime
/// layout").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamKind {
    /// Training, validation, lifecycle, checkpoint, failure and similar events.
    Metrics,
    /// Independent hardware telemetry samples (`HardwareSample` payloads).
    Hardware,
    /// Generated text samples.
    Samples,
}

impl StreamKind {
    /// All stream kinds in declaration (and sort) order.
    pub const ALL: [StreamKind; 3] = [
        StreamKind::Metrics,
        StreamKind::Hardware,
        StreamKind::Samples,
    ];

    /// Serde name of the stream (`metrics`, `hardware`, `samples`).
    pub const fn as_str(self) -> &'static str {
        match self {
            StreamKind::Metrics => "metrics",
            StreamKind::Hardware => "hardware",
            StreamKind::Samples => "samples",
        }
    }

    /// File name of the stream inside its run directory.
    pub const fn file_name(self) -> &'static str {
        match self {
            StreamKind::Metrics => "metrics.jsonl",
            StreamKind::Hardware => "hardware.jsonl",
            StreamKind::Samples => "samples.jsonl",
        }
    }
}

impl fmt::Display for StreamKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Identity of one event stream: the run, the attempt and the log kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StreamId {
    /// Run the events belong to.
    pub run_id: Uuid,
    /// Execution attempt within the run (a resume starts a new attempt).
    pub attempt_id: Uuid,
    /// Which of the run's logs this is.
    pub stream: StreamKind,
}

impl StreamId {
    /// Builds a stream identifier.
    pub fn new(run_id: Uuid, attempt_id: Uuid, stream: StreamKind) -> Self {
        Self {
            run_id,
            attempt_id,
            stream,
        }
    }

    /// Path of this stream's log file inside `dir`.
    pub fn path_in(&self, dir: &Path) -> PathBuf {
        dir.join(self.stream.file_name())
    }
}

/// Kind of an event; selects the payload contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    /// Run/attempt lifecycle phase ([`LifecyclePayload`]).
    Lifecycle,
    /// One optimiser step ([`TrainStepPayload`]).
    TrainStep,
    /// Window aggregate over several steps ([`TrainAggregatePayload`]).
    TrainAggregate,
    /// Independent fixed-batch stress measurement ([`StressPayload`]).
    Stress,
    /// Evaluation on a split ([`ValidationPayload`]).
    Validation,
    /// Generated text sample ([`SamplePayload`]).
    Sample,
    /// Per-group gradient statistics ([`GradientSummaryPayload`]).
    GradientSummary,
    /// Sampled activation statistics ([`ActivationSummaryPayload`]).
    ActivationSummary,
    /// Checkpoint written ([`CheckpointPayload`]).
    Checkpoint,
    /// Failure of a run, job or component ([`FailurePayload`]).
    Failure,
    /// Hardware telemetry sample ([`crate::nvml::HardwareSample`]).
    Hardware,
    /// Energy reference/estimate ([`crate::energy::EnergyReferenceEvent`]).
    EnergyReference,
    /// Post-training rollout statistics ([`RolloutSummaryPayload`]).
    RolloutSummary,
    /// Throughput/memory benchmark ([`BenchmarkPayload`]).
    Benchmark,
    /// Post-training scalar metrics ([`PostTrainMetricsPayload`]).
    PostTrainMetrics,
    /// Recurrent-iteration state convergence ([`RecurrenceDiagnosticsPayload`]).
    RecurrenceDiagnostics,
    /// Attempt resumed from a checkpoint ([`ResumePayload`]).
    Resume,
    /// Unit-of-work progress of a job ([`JobProgressPayload`]).
    JobProgress,
    /// Ad-hoc inspection summary ([`InspectPayload`]).
    Inspect,
}

impl EventKind {
    /// All kinds in declaration order.
    pub const ALL: [EventKind; 19] = [
        EventKind::Lifecycle,
        EventKind::TrainStep,
        EventKind::TrainAggregate,
        EventKind::Stress,
        EventKind::Validation,
        EventKind::Sample,
        EventKind::GradientSummary,
        EventKind::ActivationSummary,
        EventKind::Checkpoint,
        EventKind::Failure,
        EventKind::Hardware,
        EventKind::EnergyReference,
        EventKind::RolloutSummary,
        EventKind::Benchmark,
        EventKind::PostTrainMetrics,
        EventKind::RecurrenceDiagnostics,
        EventKind::Resume,
        EventKind::JobProgress,
        EventKind::Inspect,
    ];

    /// Serde name of the kind (for example `train_step`).
    pub const fn as_str(self) -> &'static str {
        match self {
            EventKind::Lifecycle => "lifecycle",
            EventKind::TrainStep => "train_step",
            EventKind::TrainAggregate => "train_aggregate",
            EventKind::Stress => "stress",
            EventKind::Validation => "validation",
            EventKind::Sample => "sample",
            EventKind::GradientSummary => "gradient_summary",
            EventKind::ActivationSummary => "activation_summary",
            EventKind::Checkpoint => "checkpoint",
            EventKind::Failure => "failure",
            EventKind::Hardware => "hardware",
            EventKind::EnergyReference => "energy_reference",
            EventKind::RolloutSummary => "rollout_summary",
            EventKind::Benchmark => "benchmark",
            EventKind::PostTrainMetrics => "post_train_metrics",
            EventKind::RecurrenceDiagnostics => "recurrence_diagnostics",
            EventKind::Resume => "resume",
            EventKind::JobProgress => "job_progress",
            EventKind::Inspect => "inspect",
        }
    }
}

impl fmt::Display for EventKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One serialised event record.
///
/// `P` is the payload representation: a typed payload struct on the producer
/// side, [`serde_json::Value`] (i.e. [`RawEvent`]) on the reader side.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventEnvelope<P> {
    /// Envelope schema version, see [`SCHEMA_VERSION`].
    pub schema_version: u16,
    /// Run identifier.
    pub run_id: Uuid,
    /// Attempt identifier.
    pub attempt_id: Uuid,
    /// Strictly increasing per-stream sequence, starting at 1 for a new log.
    pub sequence: u64,
    /// Wall-clock time of the event, RFC 3339 UTC.
    pub timestamp: jiff::Timestamp,
    /// Monotonic milliseconds since the attempt started.
    pub elapsed_ms: u64,
    /// Kind of the event; selects the payload contract.
    pub kind: EventKind,
    /// The event payload.
    pub payload: P,
}

impl<P> EventEnvelope<P> {
    /// Assembles an envelope for `stream` (the stream identity is copied into
    /// `run_id`/`attempt_id`).
    pub fn new(
        stream: StreamId,
        sequence: u64,
        timestamp: jiff::Timestamp,
        elapsed_ms: u64,
        kind: EventKind,
        payload: P,
    ) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            run_id: stream.run_id,
            attempt_id: stream.attempt_id,
            sequence,
            timestamp,
            elapsed_ms,
            kind,
            payload,
        }
    }
}

impl<P: Serialize> EventEnvelope<P> {
    /// Converts a typed envelope into its raw (JSON) form.
    pub fn into_raw(self) -> Result<RawEvent, EventError> {
        let payload = serde_json::to_value(&self.payload)
            .map_err(|source| EventError::Serialize { source })?;
        Ok(RawEvent {
            schema_version: self.schema_version,
            run_id: self.run_id,
            attempt_id: self.attempt_id,
            sequence: self.sequence,
            timestamp: self.timestamp,
            elapsed_ms: self.elapsed_ms,
            kind: self.kind,
            payload,
        })
    }
}

/// A parsed record whose payload is still generic JSON.
pub type RawEvent = EventEnvelope<serde_json::Value>;

/// Errors raised by schema-level validation.
#[derive(Debug, thiserror::Error)]
pub enum EventError {
    /// The payload is not a JSON object.
    #[error("payload for {kind} must be a JSON object")]
    PayloadNotObject {
        /// Kind whose payload was rejected.
        kind: EventKind,
    },
    /// The payload does not satisfy the typed contract of its kind (missing
    /// required field, wrong type, non-numeric number such as `"NaN"`, …).
    #[error("payload for {kind} is invalid: {reason}")]
    InvalidPayload {
        /// Kind whose payload was rejected.
        kind: EventKind,
        /// Serde description of the first violation.
        reason: String,
    },
    /// A number that is not finite (defensive: `serde_json` without the
    /// `arbitrary_precision` feature cannot hold one).
    #[error("non-finite number at {path}")]
    NonFinite {
        /// JSON path of the offending number.
        path: String,
    },
    /// A metric column name that is not part of the typed analytics schema.
    #[error("unknown metric column {0:?}")]
    UnknownColumn(String),
    /// A payload field exists but cannot be stored in the typed column.
    #[error("metric column {column} expects {expected}, found {found}")]
    TypeMismatch {
        /// Column name.
        column: String,
        /// Accepted JSON shape.
        expected: &'static str,
        /// What the payload contained.
        found: String,
    },
    /// Serde could not serialise a value.
    #[error("cannot serialise event: {source}")]
    Serialize {
        /// Underlying serde error.
        #[source]
        source: serde_json::Error,
    },
}

/// Checks that `payload` satisfies the contract of `kind`.
///
/// * The payload must be a JSON object.
/// * Every number anywhere in the payload must be finite. `serde_json` cannot
///   hold NaN/Inf, and typed numeric fields reject strings such as `"NaN"`.
/// * For the typed kinds every required field must be present with the right
///   JSON type; optional fields may be absent or `null`. Unknown fields are
///   accepted so that newer producers can add fields (schema evolution).
pub fn validate_payload(kind: EventKind, payload: &serde_json::Value) -> Result<(), EventError> {
    ensure_finite(payload, "$")?;
    if !payload.is_object() {
        return Err(EventError::PayloadNotObject { kind });
    }
    let check = match kind {
        EventKind::Lifecycle => LifecyclePayload::deserialize(payload).map(|_| ()),
        EventKind::TrainStep => TrainStepPayload::deserialize(payload).map(|_| ()),
        EventKind::TrainAggregate => TrainAggregatePayload::deserialize(payload).map(|_| ()),
        EventKind::Stress => StressPayload::deserialize(payload).map(|_| ()),
        EventKind::Validation => ValidationPayload::deserialize(payload).map(|_| ()),
        EventKind::Sample => SamplePayload::deserialize(payload).map(|_| ()),
        EventKind::GradientSummary => GradientSummaryPayload::deserialize(payload).map(|_| ()),
        EventKind::Checkpoint => CheckpointPayload::deserialize(payload).map(|_| ()),
        EventKind::Failure => FailurePayload::deserialize(payload).map(|_| ()),
        EventKind::RolloutSummary => RolloutSummaryPayload::deserialize(payload).map(|_| ()),
        EventKind::Benchmark => BenchmarkPayload::deserialize(payload).map(|_| ()),
        EventKind::PostTrainMetrics => PostTrainMetricsPayload::deserialize(payload).map(|_| ()),
        EventKind::RecurrenceDiagnostics => {
            RecurrenceDiagnosticsPayload::deserialize(payload).map(|_| ())
        }
        EventKind::Resume => ResumePayload::deserialize(payload).map(|_| ()),
        EventKind::JobProgress => JobProgressPayload::deserialize(payload).map(|_| ()),
        EventKind::Inspect => InspectPayload::deserialize(payload).map(|_| ()),
        EventKind::Hardware => crate::nvml::HardwareSample::deserialize(payload).map(|_| ()),
        EventKind::EnergyReference => {
            crate::energy::EnergyReferenceEvent::deserialize(payload).map(|_| ())
        }
        EventKind::ActivationSummary => ActivationSummaryPayload::deserialize(payload).map(|_| ()),
    };
    check.map_err(|source: serde_json::Error| EventError::InvalidPayload {
        kind,
        reason: source.to_string(),
    })
}

/// Recursive finiteness check of a JSON value.
fn ensure_finite(value: &serde_json::Value, path: &str) -> Result<(), EventError> {
    match value {
        serde_json::Value::Number(n) => match n.as_f64() {
            Some(v) if v.is_finite() => Ok(()),
            Some(_) => Err(EventError::NonFinite {
                path: path.to_owned(),
            }),
            // Integers beyond 2^64 do not exist in serde_json without
            // `arbitrary_precision`; there `as_f64` is `None` only for text
            // that is not a finite number.
            None => Err(EventError::NonFinite {
                path: path.to_owned(),
            }),
        },
        serde_json::Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                ensure_finite(item, &format!("{path}[{i}]"))?;
            }
            Ok(())
        }
        serde_json::Value::Object(map) => {
            for (key, item) in map {
                ensure_finite(item, &format!("{path}.{key}"))?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;
    use serde_json::json;

    fn all_kinds_typed() -> Vec<(EventKind, serde_json::Value)> {
        vec![
            (
                EventKind::Lifecycle,
                serde_json::to_value(LifecyclePayload::new("started")).unwrap(),
            ),
            (
                EventKind::TrainStep,
                serde_json::to_value(train_step_fixture(1)).unwrap(),
            ),
            (
                EventKind::TrainAggregate,
                serde_json::to_value(TrainAggregatePayload {
                    window_steps: 10,
                    mean_ce_nats: 3.5,
                    mean_grad_norm: Some(1.0),
                    max_grad_norm: Some(2.0),
                    mean_tokens_per_s: None,
                    nonfinite_steps: 0,
                    clipped_steps: 1,
                })
                .unwrap(),
            ),
            (
                EventKind::Stress,
                json!({"attempted_step": 2, "status": "committed", "lr_multiplier": 1.5,
                    "loss_reference_samples": 1, "loss_spikes": 0, "gradient_samples": 2,
                    "gradient_clipped": 0, "gate_samples": 0, "gate_saturated": 0}),
            ),
            (
                EventKind::Validation,
                serde_json::to_value(ValidationPayload {
                    optimizer_step: 1,
                    split: "validation".into(),
                    ce_nats: 3.0,
                    perplexity: Some(20.0),
                    bpb: None,
                    n_valid_tokens: 10,
                    raw_bytes: None,
                    raw_coverage: None,
                    retention: None,
                    training_progress: None,
                    exposure: None,
                    documents: None,
                    coverage_pct: None,
                    samples_per_second: None,
                })
                .unwrap(),
            ),
            (
                EventKind::Sample,
                serde_json::to_value(SamplePayload {
                    optimizer_step: 1,
                    prompt: "p".into(),
                    prompt_token_ids: vec![1],
                    generated: "g".into(),
                    generated_token_ids: vec![2],
                    seed: 7,
                    temperature: 0.8,
                    top_k: Some(50),
                    top_p: None,
                    loop_count: None,
                    stop_reason: "length".into(),
                    logprob_mean: None,
                })
                .unwrap(),
            ),
            (
                EventKind::GradientSummary,
                serde_json::to_value(GradientSummaryPayload {
                    optimizer_step: 1,
                    group: "core".into(),
                    grad_norm: Some(1.0),
                    grad_max_abs: None,
                    nonfinite_count: 0,
                    activation_max_abs: None,
                    histogram: None,
                })
                .unwrap(),
            ),
            (
                EventKind::Checkpoint,
                serde_json::to_value(CheckpointPayload {
                    checkpoint_id: Uuid::from_u128(9),
                    optimizer_step: 1,
                    kind: "periodic".into(),
                    path_digest: "abc".into(),
                    bytes: 1,
                    duration_ms: 1,
                    resume_verified: true,
                })
                .unwrap(),
            ),
            (
                EventKind::Failure,
                serde_json::to_value(FailurePayload {
                    fatal: true,
                    code: "OOM".into(),
                    message: "out of memory".into(),
                    document_ids: None,
                    detail: None,
                })
                .unwrap(),
            ),
            (
                EventKind::RolloutSummary,
                serde_json::to_value(RolloutSummaryPayload {
                    method: "grpo".into(),
                    prompt_id: "p1".into(),
                    group_size: 8,
                    reward_mean: 0.5,
                    reward_std: 0.25,
                    success_rate: 0.5,
                    mean_length_tokens: 12.0,
                    zero_variance: false,
                    invalid_completions: 0,
                })
                .unwrap(),
            ),
            (
                EventKind::Benchmark,
                serde_json::to_value(BenchmarkPayload {
                    name: "step".into(),
                    tokens_per_s: 1000.0,
                    step_ms: 12.5,
                    micro_batch: 4,
                    seq_len: 256,
                    peak_vram_bytes: Some(1),
                    gpu_joules: Some(2),
                    wall_joules: Some(3),
                    joules_per_million_tokens: None,
                    device: "cuda:0".into(),
                    precision: "bf16".into(),
                })
                .unwrap(),
            ),
            (
                EventKind::PostTrainMetrics,
                serde_json::to_value(PostTrainMetricsPayload {
                    method: "sft".into(),
                    optimizer_step: 1,
                    metrics: vec![GroupValue {
                        group: "accuracy".into(),
                        value: 0.9,
                    }],
                })
                .unwrap(),
            ),
            (
                EventKind::RecurrenceDiagnostics,
                serde_json::to_value(RecurrenceDiagnosticsPayload {
                    optimizer_step: 1,
                    loop_count: 2,
                    state: None,
                    iterations: vec![
                        IterationDelta {
                            iteration: 1,
                            rel_l2_delta: 0.5,
                            cosine: 0.9,
                        },
                        IterationDelta {
                            iteration: 2,
                            rel_l2_delta: 0.1,
                            cosine: 0.99,
                        },
                    ],
                })
                .unwrap(),
            ),
            (
                EventKind::Resume,
                serde_json::to_value(ResumePayload {
                    from_checkpoint_id: Uuid::from_u128(4),
                    optimizer_step: 10,
                    last_logged_sequence: 40,
                    segments_superseded: vec!["attempt-1".into()],
                    reason: "worker restart".into(),
                })
                .unwrap(),
            ),
            (
                EventKind::JobProgress,
                serde_json::to_value(JobProgressPayload {
                    job_id: Uuid::from_u128(5),
                    phase: "tokenizing".into(),
                    completed_units: Some(1),
                    total_units: Some(2),
                    message: None,
                })
                .unwrap(),
            ),
            (
                EventKind::Inspect,
                serde_json::to_value(InspectPayload {
                    kind: "attention".into(),
                    logical_layer: Some("core".into()),
                    iteration: Some(1),
                    summary: json!({"max": 0.5}),
                })
                .unwrap(),
            ),
        ]
    }

    #[test]
    fn envelope_round_trips_through_json() {
        let payload = train_step_fixture(3);
        let stream = StreamId::new(Uuid::from_u128(1), Uuid::from_u128(2), StreamKind::Metrics);
        let envelope = EventEnvelope::new(
            stream,
            7,
            "2026-11-30T19:20:00.123456789Z".parse().unwrap(),
            4520,
            EventKind::TrainStep,
            payload.clone(),
        );
        let line = serde_json::to_string(&envelope).unwrap();
        assert!(line.contains("\"kind\":\"train_step\""));
        assert!(line.contains("\"payload\":{\"optimizer_step\":3"));
        assert!(!line.contains("\n"));

        let raw: RawEvent = serde_json::from_str(&line).unwrap();
        assert_eq!(raw.sequence, 7);
        assert_eq!(raw.kind, EventKind::TrainStep);
        assert_eq!(
            raw.timestamp.as_nanosecond(),
            envelope.timestamp.as_nanosecond()
        );
        assert_eq!(serde_json::to_value(&payload).unwrap(), raw.payload);

        let typed: EventEnvelope<TrainStepPayload> = serde_json::from_str(&line).unwrap();
        assert_eq!(typed, envelope);
    }

    #[test]
    fn unknown_kind_is_rejected() {
        let line = format!(
            r#"{{"schema_version":1,"run_id":"{}","attempt_id":"{}","sequence":1,"timestamp":"2026-11-30T19:20:00Z","elapsed_ms":0,"kind":"telepathy","payload":{{}}}}"#,
            Uuid::from_u128(1),
            Uuid::from_u128(2)
        );
        let err = serde_json::from_str::<RawEvent>(&line).unwrap_err();
        assert!(err.to_string().contains("telepathy"), "{err}");
    }

    #[test]
    fn non_finite_numbers_are_rejected() {
        let base = serde_json::to_value(train_step_fixture(1)).unwrap();
        for bad in ["NaN", "nan", "inf", "-Infinity", "1e999"] {
            let mut payload = base.clone();
            payload["train_ce_nats"] = json!(bad);
            let err = validate_payload(EventKind::TrainStep, &payload).unwrap_err();
            assert!(
                matches!(err, EventError::InvalidPayload { .. }),
                "{bad}: {err}"
            );
        }
        let mut payload = base.clone();
        payload["grad_norm_before_clip"] = json!("NaN");
        assert!(validate_payload(EventKind::TrainStep, &payload).is_err());

        // A typed payload with a non-finite required float serialises to
        // `null`, which the required-field check rejects.
        let mut payload = train_step_fixture(1);
        payload.train_ce_nats = f64::NAN;
        let value = serde_json::to_value(&payload).unwrap();
        assert!(validate_payload(EventKind::TrainStep, &value).is_err());

        // A string in free-form data is not a numeric reading.
        let inspect = json!({"kind": "attention", "summary": {"status": "NaN"}});
        validate_payload(EventKind::Inspect, &inspect).unwrap();
        assert!(
            serde_json::from_str::<serde_json::Value>(r#"{"summary":{"x":1e999}}"#).is_err(),
            "out-of-range JSON numbers must fail parsing"
        );
    }

    #[test]
    fn required_fields_are_validated_per_kind() {
        for (kind, payload) in all_kinds_typed() {
            validate_payload(kind, &payload)
                .unwrap_or_else(|e| panic!("{kind} fixture must validate: {e}"));
            let object = payload.as_object().unwrap();
            let required: &[&str] = match kind {
                EventKind::Lifecycle => &["phase"],
                EventKind::TrainStep => &[
                    "optimizer_step",
                    "valid_tokens",
                    "padded_tokens",
                    "processed_tokens",
                    "total_tokens",
                    "train_ce_nats",
                    "lr",
                    "weight_decay",
                ],
                EventKind::TrainAggregate => &[
                    "window_steps",
                    "mean_ce_nats",
                    "nonfinite_steps",
                    "clipped_steps",
                ],
                EventKind::Stress => &[
                    "attempted_step",
                    "status",
                    "lr_multiplier",
                    "loss_reference_samples",
                    "loss_spikes",
                    "gradient_samples",
                    "gradient_clipped",
                    "gate_samples",
                    "gate_saturated",
                ],
                EventKind::Validation => &["optimizer_step", "split", "ce_nats", "n_valid_tokens"],
                EventKind::Sample => &[
                    "optimizer_step",
                    "prompt",
                    "prompt_token_ids",
                    "generated",
                    "generated_token_ids",
                    "seed",
                    "temperature",
                    "stop_reason",
                ],
                EventKind::GradientSummary => &["optimizer_step", "group", "nonfinite_count"],
                EventKind::Checkpoint => &[
                    "checkpoint_id",
                    "optimizer_step",
                    "kind",
                    "path_digest",
                    "bytes",
                    "duration_ms",
                    "resume_verified",
                ],
                EventKind::Failure => &["fatal", "code", "message"],
                EventKind::RolloutSummary => &[
                    "method",
                    "prompt_id",
                    "group_size",
                    "reward_mean",
                    "reward_std",
                    "success_rate",
                    "mean_length_tokens",
                    "zero_variance",
                    "invalid_completions",
                ],
                EventKind::Benchmark => &[
                    "name",
                    "tokens_per_s",
                    "step_ms",
                    "micro_batch",
                    "seq_len",
                    "device",
                    "precision",
                ],
                EventKind::PostTrainMetrics => &["method", "optimizer_step", "metrics"],
                EventKind::RecurrenceDiagnostics => &["optimizer_step", "loop_count", "iterations"],
                EventKind::Resume => &[
                    "from_checkpoint_id",
                    "optimizer_step",
                    "last_logged_sequence",
                    "segments_superseded",
                    "reason",
                ],
                EventKind::JobProgress => &["job_id", "phase"],
                EventKind::Inspect => &["kind", "summary"],
                _ => unreachable!("fixture must list its required fields"),
            };
            for &field in required {
                let mut missing = object.clone();
                missing.remove(field);
                let err = validate_payload(kind, &serde_json::Value::Object(missing))
                    .expect_err("required field must be rejected when missing");
                assert!(err.to_string().contains(field), "{kind}.{field}: {err}");
            }
            let mut wrong_type = object.clone();
            let first_field = required[0];
            wrong_type.insert(first_field.to_owned(), json!([]));
            assert!(
                validate_payload(kind, &serde_json::Value::Object(wrong_type)).is_err(),
                "{kind}.{first_field} must reject the wrong type"
            );
            assert!(
                validate_payload(kind, &json!("text")).is_err(),
                "{kind} must require an object"
            );
        }
        validate_payload(EventKind::ActivationSummary, &json!({"anything": [1, 2.5]})).unwrap();
        for kind in [EventKind::Hardware, EventKind::EnergyReference] {
            assert!(
                validate_payload(kind, &json!({})).is_err(),
                "{kind} must have provenance"
            );
        }
    }

    #[test]
    fn gate_summary_rejects_malformed_nested_statistics() {
        let stats = json!({"samples":4,"p05":0.1,"p50":0.5,"p95":0.9,
            "saturation_fraction":0.0,"activation_rms":0.35});
        let mut payload = json!({"optimizer_step":9,"logit_rms":0.2,"gate_summaries":[{
            "layer":{"physical_block":1,"iteration":2},"attention":stats,"mlp":stats
        }]});
        assert!(
            validate_payload(EventKind::ActivationSummary, &payload).is_ok(),
            "a sampled logical-layer gate report follows the typed contract"
        );
        payload["gate_summaries"][0]["mlp"]["saturation_fraction"] = json!("99%");
        assert!(
            validate_payload(EventKind::ActivationSummary, &payload).is_err(),
            "the nullable field is optional but each present gate record is typed"
        );
    }

    #[test]
    fn optional_fields_may_be_absent_or_null() {
        let base = serde_json::to_value(train_step_fixture(1)).unwrap();
        let mut absent = base.clone();
        absent.as_object_mut().unwrap().remove("micro_step");
        validate_payload(EventKind::TrainStep, &absent).unwrap();
        let mut null = base;
        null["micro_step"] = serde_json::Value::Null;
        let typed: TrainStepPayload = serde_json::from_value(null).unwrap();
        assert_eq!(typed.micro_step, None);
        assert_eq!(
            serde_json::to_value(&typed).unwrap()["micro_step"],
            serde_json::Value::Null
        );
    }

    #[test]
    fn stream_file_names_and_kind_names_are_snake_case() {
        assert_eq!(StreamKind::Metrics.file_name(), "metrics.jsonl");
        assert_eq!(StreamKind::Hardware.file_name(), "hardware.jsonl");
        assert_eq!(StreamKind::Samples.file_name(), "samples.jsonl");
        assert_eq!(
            serde_json::to_value(StreamKind::Samples).unwrap(),
            json!("samples")
        );
        for kind in EventKind::ALL {
            let text = serde_json::to_string(&kind).unwrap();
            assert!(!text.contains("::"), "{text}");
            assert_eq!(serde_json::from_str::<EventKind>(&text).unwrap(), kind);
        }
        assert!(StreamKind::Metrics < StreamKind::Hardware);
    }
}
