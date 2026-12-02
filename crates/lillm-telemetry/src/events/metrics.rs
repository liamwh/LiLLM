//! Typed analytics columns of the LiLLM Parquet schemas and their
//! extraction from event payloads (spec §2.3.1, A22).
//!
//! # Rules
//!
//! * A metric column is populated from the payload field of the same name
//!   whenever the payload carries it as a number/string of the right shape.
//!   A missing field or `null` yields a null cell (unavailable), never `0`.
//! * `ce_nats` reads `train_ce_nats` on `train_step` events and `ce_nats`
//!   on `validation` events.
//! * `lr` and `weight_decay` are per-group arrays in the payload. The column
//!   keeps the **first group's** value only; the complete array is preserved
//!   in the `payload_json` column, which is the lossless record.
//! * `rel_l2_delta`, `cosine` and `iteration` come from the `iterations` array
//!   of `recurrence_diagnostics` events, one exported row per iteration (the
//!   exporter flattens the i-th entry before extraction).
//! * Money and energy are exact integers (`UInt64` micro-euros / joules). A
//!   fractional number in an integer column is an error, never rounded.
//! * `util_gpu_pct` and `temp_c` are stored as `Float32`: percentages and
//!   temperatures in Celsius need no double precision.

use serde_json::Value;

use super::{EventError, EventKind};

/// Physical type of a metric column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetricType {
    /// 16-bit unsigned integer.
    UInt16,
    /// 32-bit unsigned integer.
    UInt32,
    /// 64-bit unsigned integer.
    UInt64,
    /// 32-bit IEEE float.
    Float32,
    /// 64-bit IEEE float.
    Float64,
    /// UTF-8 string.
    Utf8,
    /// Boolean, without numeric coercion.
    Boolean,
}

impl MetricType {
    /// Arrow type name of the column.
    pub const fn arrow_name(self) -> &'static str {
        match self {
            MetricType::UInt16 => "UInt16",
            MetricType::UInt32 => "UInt32",
            MetricType::UInt64 => "UInt64",
            MetricType::Float32 => "Float32",
            MetricType::Float64 => "Float64",
            MetricType::Utf8 => "Utf8",
            MetricType::Boolean => "Boolean",
        }
    }

    /// Human description of the accepted JSON shape.
    const fn accepted(self) -> &'static str {
        match self {
            MetricType::UInt16 | MetricType::UInt32 | MetricType::UInt64 => {
                "a non-negative integer"
            }
            MetricType::Float32 | MetricType::Float64 => "a number",
            MetricType::Utf8 => "a string",
            MetricType::Boolean => "a boolean",
        }
    }
}

/// Name and physical type of one metric column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetricColumn {
    /// Column name (identical to the payload field it reads).
    pub name: &'static str,
    /// Physical type.
    pub ty: MetricType,
}

const fn col(name: &'static str, ty: MetricType) -> MetricColumn {
    MetricColumn { name, ty }
}

/// The typed metric columns in schema order, between the identity columns and
/// `payload_json`.
pub const METRIC_COLUMNS: &[MetricColumn] = &[
    col("optimizer_step", MetricType::UInt64),
    col("micro_step", MetricType::UInt64),
    col("loop_count", MetricType::UInt32),
    col("iteration", MetricType::UInt32),
    col("valid_tokens", MetricType::UInt64),
    col("padded_tokens", MetricType::UInt64),
    col("processed_tokens", MetricType::UInt64),
    col("total_tokens", MetricType::UInt64),
    col("ce_nats", MetricType::Float64),
    col("perplexity", MetricType::Float64),
    col("bpb", MetricType::Float64),
    col("lr", MetricType::Float64),
    col("weight_decay", MetricType::Float64),
    col("grad_norm_before_clip", MetricType::Float64),
    col("grad_norm_after_clip", MetricType::Float64),
    col("update_norm", MetricType::Float64),
    col("param_norm", MetricType::Float64),
    col("tokens_per_s", MetricType::Float64),
    col("wall_joules", MetricType::UInt64),
    col("gpu_joules", MetricType::UInt64),
    col("cost_micro_eur", MetricType::UInt64),
    col("energy_delta_j", MetricType::UInt64),
    col("power_mw", MetricType::UInt32),
    col("util_gpu_pct", MetricType::Float32),
    col("vram_used_bytes", MetricType::UInt64),
    col("temp_c", MetricType::Float32),
    col("peak_vram_bytes", MetricType::UInt64),
    col("rel_l2_delta", MetricType::Float64),
    col("cosine", MetricType::Float64),
    col("reward_mean", MetricType::Float64),
    col("reward_std", MetricType::Float64),
    col("split", MetricType::Utf8),
    col("phase", MetricType::Utf8),
    col("stop_reason", MetricType::Utf8),
    col("raw_coverage_sha256", MetricType::Utf8),
    col("byte_coverage_policy", MetricType::Utf8),
    col("cumulative_valid_tokens", MetricType::UInt64),
    col("cumulative_model_flops", MetricType::Float64),
    col("step_wall_ms", MetricType::UInt64),
    col("forward_backward_host_ms", MetricType::UInt64),
    col("optimizer_ms", MetricType::UInt64),
    col("data_ms", MetricType::UInt64),
    col("unclassified_step_ms", MetricType::UInt64),
    col("estimated_flops", MetricType::Float64),
    col("estimated_mfu", MetricType::Float64),
    col("mfu_unavailable", MetricType::Utf8),
    col("mfu_peak_flops_per_second", MetricType::UInt64),
    col("mfu_peak_source", MetricType::Utf8),
    col("eligible_raw_targets", MetricType::UInt64),
    col("eligible_raw_bytes", MetricType::UInt64),
    col("eligible_documents", MetricType::UInt64),
    col("unique_raw_targets", MetricType::UInt64),
    col("unique_raw_bytes", MetricType::UInt64),
    col("distinct_documents", MetricType::UInt64),
    col("raw_target_exposures", MetricType::UInt64),
    col("raw_byte_exposures", MetricType::UInt64),
    col("repeated_raw_targets", MetricType::UInt64),
    col("epoch", MetricType::UInt64),
    col("epoch_raw_targets", MetricType::UInt64),
    col("epoch_documents", MetricType::UInt64),
    col("effective_token_epochs", MetricType::Float64),
    col("open_buckets", MetricType::UInt16),
    col("muon_orthogonalization_ms", MetricType::UInt64),
    col("stress_attempted_step", MetricType::UInt64),
    col("stress_status", MetricType::Utf8),
    col("stress_lr_multiplier", MetricType::Float64),
    col("stress_loss_nats", MetricType::Float64),
    col("stress_loss_reference_samples", MetricType::UInt64),
    col("stress_loss_median_nats", MetricType::Float64),
    col("stress_loss_spike", MetricType::Boolean),
    col("stress_loss_spikes", MetricType::UInt64),
    col("stress_gradient_norm", MetricType::Float64),
    col("stress_gradient_samples", MetricType::UInt64),
    col("stress_gradient_clipped", MetricType::UInt64),
    col("stress_gradient_p50", MetricType::Float64),
    col("stress_gradient_p95", MetricType::Float64),
    col("stress_max_abs_activation", MetricType::Float64),
    col("stress_max_abs_logit", MetricType::Float64),
    col("stress_gate_samples", MetricType::UInt64),
    col("stress_gate_saturated", MetricType::UInt64),
    col("stress_gate_saturation_fraction", MetricType::Float64),
    col("retention_phase", MetricType::Utf8),
    col("retention_text_sum_nll", MetricType::Float64),
    col("retention_loop_count", MetricType::UInt32),
];

/// Name of the lossless payload column.
pub const PAYLOAD_JSON_COLUMN: &str = "payload_json";

/// Looks a metric column up by name.
pub fn metric_column(name: &str) -> Option<&'static MetricColumn> {
    METRIC_COLUMNS.iter().find(|c| c.name == name)
}

/// A typed cell value of a metric column.
#[derive(Debug, Clone, PartialEq)]
pub enum MetricValue {
    /// 16-bit unsigned integer.
    UInt16(u16),
    /// 32-bit unsigned integer.
    UInt32(u32),
    /// 64-bit unsigned integer.
    UInt64(u64),
    /// 32-bit IEEE float.
    Float32(f32),
    /// 64-bit IEEE float.
    Float64(f64),
    /// UTF-8 string.
    Utf8(String),
    /// Boolean outcome, not a count.
    Boolean(bool),
}

impl MetricValue {
    /// Numeric value as `f64` (integers lose precision above 2^53); `None`
    /// for strings and booleans.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            MetricValue::UInt16(v) => Some(f64::from(*v)),
            MetricValue::UInt32(v) => Some(f64::from(*v)),
            MetricValue::UInt64(v) => Some(*v as f64),
            MetricValue::Float32(v) => Some(f64::from(*v)),
            MetricValue::Float64(v) => Some(*v),
            MetricValue::Utf8(_) | MetricValue::Boolean(_) => None,
        }
    }

    /// Name of the JSON type actually held.
    pub fn type_name(&self) -> &'static str {
        match self {
            MetricValue::UInt16(_) | MetricValue::UInt32(_) | MetricValue::UInt64(_) => "integer",
            MetricValue::Float32(_) | MetricValue::Float64(_) => "number",
            MetricValue::Utf8(_) => "string",
            MetricValue::Boolean(_) => "boolean",
        }
    }
}

/// Extracts one metric column from a payload.
///
/// Returns `Ok(None)` (a null cell) when the payload does not carry the
/// field or carries it as `null`; a present field with the wrong shape is an
/// error so that a producer bug fails the export instead of silently hiding
/// data. The column must be one of [`METRIC_COLUMNS`].
pub fn extract_metric(
    kind: EventKind,
    payload: &Value,
    column: &str,
) -> Result<Option<MetricValue>, EventError> {
    let spec = metric_column(column).ok_or_else(|| EventError::UnknownColumn(column.to_owned()))?;
    if let Some(field) = column.strip_prefix("stress_") {
        return if kind == EventKind::Stress {
            convert(payload.get(field), spec)
        } else {
            Ok(None)
        };
    }
    let nested = match column {
        "raw_coverage_sha256" => Some(("raw_coverage", "sha256")),
        "byte_coverage_policy" => Some(("raw_coverage", "policy")),
        "cumulative_valid_tokens" => Some(("training_progress", "valid_tokens")),
        "cumulative_model_flops" => Some(("training_progress", "estimated_model_flops")),
        "retention_phase" => Some(("retention", "phase")),
        "retention_text_sum_nll" => Some(("retention", "text_sum_nll")),
        "retention_loop_count" => Some(("retention", "loop_count")),
        "eligible_raw_targets"
        | "eligible_raw_bytes"
        | "eligible_documents"
        | "unique_raw_targets"
        | "unique_raw_bytes"
        | "distinct_documents"
        | "raw_target_exposures"
        | "raw_byte_exposures"
        | "repeated_raw_targets"
        | "epoch"
        | "epoch_raw_targets"
        | "epoch_documents"
        | "effective_token_epochs"
        | "open_buckets" => Some(("exposure", spec.name)),
        _ => None,
    };
    if let Some((parent, field)) = nested {
        let value = if kind == EventKind::Validation
            || (parent == "exposure" && kind == EventKind::TrainStep)
        {
            match payload.get(parent) {
                Some(Value::Object(fields)) => fields.get(field),
                None | Some(Value::Null) => None,
                Some(other) => {
                    return Err(EventError::TypeMismatch {
                        column: column.to_owned(),
                        expected: "an object or null",
                        found: describe(other),
                    });
                }
            }
        } else {
            None
        };
        return convert(value, spec);
    }
    let field = if kind == EventKind::TrainStep && column == "ce_nats" {
        "train_ce_nats"
    } else {
        column
    };
    let per_group = column == "lr" || column == "weight_decay";
    let raw = match payload.get(field) {
        None => return Ok(None),
        Some(Value::Array(groups)) if per_group => {
            // First optimiser group only; the full array stays in payload_json.
            match groups.first() {
                Some(group) => group.get("value"),
                None => return Ok(None),
            }
        }
        Some(value) => Some(value),
    };
    convert(raw, spec)
}

/// Converts one raw JSON value into the column's physical type; `None` and
/// `null` both mean *unavailable*.
fn convert(raw: Option<&Value>, spec: &MetricColumn) -> Result<Option<MetricValue>, EventError> {
    let Some(raw) = raw else { return Ok(None) };
    if raw.is_null() {
        return Ok(None);
    }
    let mismatch = || EventError::TypeMismatch {
        column: spec.name.to_owned(),
        expected: spec.ty.accepted(),
        found: describe(raw),
    };
    match (spec.ty, raw) {
        (MetricType::Boolean, Value::Bool(v)) => Ok(Some(MetricValue::Boolean(*v))),
        (MetricType::Boolean, _) => Err(mismatch()),
        (MetricType::Utf8, Value::String(s)) => Ok(Some(MetricValue::Utf8(s.clone()))),
        (MetricType::Utf8, _) => Err(mismatch()),
        (MetricType::Float32, Value::Number(n)) => n
            .as_f64()
            .map(|v| v as f32)
            .filter(|v| v.is_finite())
            .map(|v| Some(MetricValue::Float32(v)))
            .ok_or_else(mismatch),
        (MetricType::Float64, Value::Number(n)) => n
            .as_f64()
            .map(|v| Some(MetricValue::Float64(v)))
            .ok_or_else(mismatch),
        (MetricType::Float32, _) | (MetricType::Float64, _) => Err(mismatch()),
        (ty, Value::Number(n)) => match integer_value(n) {
            Some(v) => fit_integer(ty, v)
                .map(Some)
                .ok_or_else(|| EventError::TypeMismatch {
                    column: spec.name.to_owned(),
                    expected: ty.arrow_name(),
                    found: v.to_string(),
                }),
            None => Err(mismatch()),
        },
        (MetricType::UInt16, _) | (MetricType::UInt32, _) | (MetricType::UInt64, _) => {
            Err(mismatch())
        }
    }
}

/// Integer value of a JSON number: exact for integers, accepted for
/// integral-valued floats (written by producers that store counts as `f64`).
fn integer_value(n: &serde_json::Number) -> Option<u64> {
    if let Some(v) = n.as_u64() {
        return Some(v);
    }
    let v = n.as_f64()?;
    // Above this limit an integer-valued float can conceal a rounded count.
    (v >= 0.0 && v < (1u64 << f64::MANTISSA_DIGITS) as f64 && v.fract() == 0.0).then_some(v as u64)
}

fn fit_integer(ty: MetricType, v: u64) -> Option<MetricValue> {
    match ty {
        MetricType::UInt16 => u16::try_from(v).ok().map(MetricValue::UInt16),
        MetricType::UInt32 => u32::try_from(v).ok().map(MetricValue::UInt32),
        _ => Some(MetricValue::UInt64(v)),
    }
}

fn describe(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(_) => "a boolean".to_owned(),
        Value::Number(n) => format!("the number {n}"),
        Value::String(_) => "a string".to_owned(),
        Value::Array(_) => "an array".to_owned(),
        Value::Object(_) => "an object".to_owned(),
    }
}

/// Number of exported rows an event produces: one per `iterations` entry for
/// `recurrence_diagnostics` (at least one), otherwise exactly one.
pub fn row_count(kind: EventKind, payload: &Value) -> usize {
    if kind == EventKind::RecurrenceDiagnostics {
        payload
            .get("iterations")
            .and_then(Value::as_array)
            .map_or(1, |its| its.len().max(1))
    } else {
        1
    }
}

/// Payload view used for the `i`-th exported row of an event.
///
/// For `recurrence_diagnostics` the `i`-th iteration is flattened into the
/// top level (`iteration`, `rel_l2_delta`, `cosine`); every other event has a
/// single row that reads the payload as is.
pub fn row_payload(kind: EventKind, payload: &Value, row: usize) -> Value {
    if kind != EventKind::RecurrenceDiagnostics {
        return payload.clone();
    }
    let mut view = payload.clone();
    let delta = payload
        .get("iterations")
        .and_then(Value::as_array)
        .and_then(|its| its.get(row));
    if let (Some(object), Some(delta)) = (view.as_object_mut(), delta) {
        for name in ["iteration", "rel_l2_delta", "cosine"] {
            if let Some(value) = delta.get(name) {
                object.insert(name.to_owned(), value.clone());
            }
        }
    }
    view
}

/// Lossless tagged payload stored in `payload_json`:
/// `{"kind": "<kind>", "payload": <payload>}`. The wrapper keeps a payload
/// field named `kind` (checkpoints, inspections) from colliding with the tag.
pub fn tagged_payload(kind: EventKind, payload: &Value) -> Value {
    let mut tagged = serde_json::Map::with_capacity(2);
    tagged.insert("kind".to_owned(), Value::String(kind.as_str().to_owned()));
    tagged.insert("payload".to_owned(), payload.clone());
    Value::Object(tagged)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use serde_json::json;

    #[test]
    fn extracts_by_name_with_units_and_null_for_missing() {
        let payload = json!({
            "optimizer_step": 3, "train_ce_nats": 2.5,
            "lr": [{"group": "a", "value": 0.1}, {"group": "b", "value": 0.2}],
            "weight_decay": [], "grad_norm_before_clip": null, "cost_micro_eur": 1234567
        });
        let get = |c: &str| extract_metric(EventKind::TrainStep, &payload, c).unwrap();
        assert_eq!(get("optimizer_step"), Some(MetricValue::UInt64(3)));
        assert_eq!(get("ce_nats"), Some(MetricValue::Float64(2.5)));
        assert_eq!(get("lr"), Some(MetricValue::Float64(0.1)));
        assert_eq!(get("weight_decay"), None);
        assert_eq!(get("grad_norm_before_clip"), None);
        assert_eq!(get("tokens_per_s"), None);
        assert_eq!(get("cost_micro_eur"), Some(MetricValue::UInt64(1_234_567)));

        let validation = json!({"ce_nats": 1.5, "split": "validation", "perplexity": 4.5});
        for (column, expected) in [
            ("ce_nats", Some(MetricValue::Float64(1.5))),
            ("split", Some(MetricValue::Utf8("validation".into()))),
            ("perplexity", Some(MetricValue::Float64(4.5))),
        ] {
            assert_eq!(
                extract_metric(EventKind::Validation, &validation, column).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn hardware_and_energy_columns_are_typed_exactly() {
        let hardware = json!({
            "ts": "2026-11-30T19:20:00Z", "elapsed_ms": 1000, "gpu_index": 0, "gpu_uuid": "GPU-abc",
            "util_gpu_pct": 37.5, "util_mem_pct": 10.0, "vram_used_bytes": 12_345_678_901_u64,
            "vram_total_bytes": 25_769_803_776_u64, "temp_c": 61, "power_mw": 310000, "power_limit_mw": 350000,
            "sm_clock_mhz": 1700, "mem_clock_mhz": 9751, "pstate": 2, "throttle_reasons": [],
            "energy_counter_j": 1200, "energy_delta_j": 3, "competing_processes": null,
            "stale": false, "quality": "measured"
        });
        let get = |c: &str| extract_metric(EventKind::Hardware, &hardware, c).unwrap();
        assert_eq!(get("power_mw"), Some(MetricValue::UInt32(310_000)));
        assert_eq!(get("energy_delta_j"), Some(MetricValue::UInt64(3)));
        assert_eq!(get("util_gpu_pct"), Some(MetricValue::Float32(37.5)));
        assert_eq!(
            get("vram_used_bytes"),
            Some(MetricValue::UInt64(12_345_678_901))
        );
        assert_eq!(get("temp_c"), Some(MetricValue::Float32(61.0)));
        assert_eq!(get("cost_micro_eur"), None);
        // Envelope-like payload fields are not metric columns.
        assert!(extract_metric(EventKind::Hardware, &hardware, "elapsed_ms").is_err());

        let energy = json!({
            "ts": "2026-11-30T19:20:00Z", "elapsed_ms": 1000, "source_kind": "wall_meter_feed",
            "interval_joules": 120, "interval_ms": 1000, "cumulative_joules": 5000,
            "cost_micro_eur": 9_007_199_254_740_993u64, "is_estimate": false,
            "reservation_micro_eur": 5_000_000, "remaining_micro_eur": 4_999_000,
            "budget_remaining_micro_eur": 11_000_000, "quality": "measured"
        });
        assert_eq!(
            extract_metric(EventKind::EnergyReference, &energy, "cost_micro_eur").unwrap(),
            Some(MetricValue::UInt64(9_007_199_254_740_993))
        );
    }

    #[test]
    fn wrong_shapes_are_errors_not_zeros() {
        let base = json!({"power_mw": 310000, "cost_micro_eur": 0, "phase": "started", "util_gpu_pct": 1.0});
        for (column, bad) in [
            ("power_mw", json!(3.5)),
            ("power_mw", json!("310000")),
            ("power_mw", json!(-1)),
            ("power_mw", json!(1u64 << 32)),
            ("cost_micro_eur", json!(0.5)),
            ("cost_micro_eur", json!(18_446_744_073_709_551_616.0)),
            ("cost_micro_eur", json!(true)),
            ("phase", json!(7)),
            ("util_gpu_pct", json!("37")),
            ("util_gpu_pct", json!(1e40)),
        ] {
            let mut payload = base.clone();
            payload[column] = bad;
            let err = extract_metric(EventKind::Hardware, &payload, column).unwrap_err();
            assert!(
                matches!(err, EventError::TypeMismatch { .. }),
                "{column}: {err}"
            );
        }
        assert!(matches!(
            extract_metric(EventKind::TrainStep, &base, "nope").unwrap_err(),
            EventError::UnknownColumn(_)
        ));
        // Integral-valued floats are accepted for integer columns.
        let integral = json!({"power_mw": 310000.0, "cost_micro_eur": 1e6});
        assert_eq!(
            extract_metric(EventKind::Hardware, &integral, "power_mw").unwrap(),
            Some(MetricValue::UInt32(310_000))
        );
        assert_eq!(
            extract_metric(EventKind::Hardware, &integral, "cost_micro_eur").unwrap(),
            Some(MetricValue::UInt64(1_000_000))
        );
    }

    #[test]
    fn recurrence_rows_are_flattened_per_iteration() {
        let payload = json!({"optimizer_step": 4, "loop_count": 3, "iterations": [
            {"iteration": 1, "rel_l2_delta": 0.5, "cosine": 0.9},
            {"iteration": 2, "rel_l2_delta": 0.2, "cosine": 0.95},
            {"iteration": 3, "rel_l2_delta": 0.1, "cosine": 0.99}
        ]});
        assert_eq!(row_count(EventKind::RecurrenceDiagnostics, &payload), 3);
        assert_eq!(
            row_count(EventKind::RecurrenceDiagnostics, &json!({"iterations": []})),
            1
        );
        assert_eq!(row_count(EventKind::TrainStep, &json!({})), 1);
        for (i, (delta, cosine)) in [(0.5, 0.9), (0.2, 0.95), (0.1, 0.99)]
            .into_iter()
            .enumerate()
        {
            let view = row_payload(EventKind::RecurrenceDiagnostics, &payload, i);
            let get = |c: &str| extract_metric(EventKind::RecurrenceDiagnostics, &view, c).unwrap();
            assert_eq!(get("iteration"), Some(MetricValue::UInt32(i as u32 + 1)));
            assert_eq!(get("rel_l2_delta"), Some(MetricValue::Float64(delta)));
            assert_eq!(get("cosine"), Some(MetricValue::Float64(cosine)));
            assert_eq!(get("loop_count"), Some(MetricValue::UInt32(3)));
        }
        let empty = row_payload(
            EventKind::RecurrenceDiagnostics,
            &json!({"iterations": []}),
            0,
        );
        assert_eq!(
            extract_metric(EventKind::RecurrenceDiagnostics, &empty, "rel_l2_delta").unwrap(),
            None
        );
    }

    #[test]
    fn tagged_payload_wraps_the_payload() {
        let tagged = tagged_payload(EventKind::Checkpoint, &json!({"kind": "periodic"}));
        assert_eq!(tagged["kind"], json!("checkpoint"));
        assert_eq!(tagged["payload"]["kind"], json!("periodic"));
    }
}
