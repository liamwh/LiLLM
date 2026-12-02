use serde::{Deserialize, Serialize};
use serde_json::Value;
use utoipa::{IntoParams, ToSchema};
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult};

pub(crate) fn redact(value: Value) -> Value {
    if let Value::String(text) = &value
        && (text.starts_with('/')
            || text.starts_with("file://")
            || text.starts_with("\\\\")
            || text.as_bytes().get(1..3) == Some(b":\\"))
    {
        return Value::Null;
    }
    match value {
        Value::Object(mut object) => {
            object.retain(|key, _| {
                let key = key.to_ascii_lowercase();
                !(key.contains("secret")
                    || key.contains("password")
                    || key.contains("credential")
                    || key.ends_with("_path")
                    || key.ends_with("_token")
                    || matches!(
                        key.as_str(),
                        "path"
                            | "directory"
                            | "token"
                            | "authorization"
                            | "api_key"
                            | "config_toml"
                            | "traceback"
                            | "stderr"
                    ))
            });
            for field in object.values_mut() {
                *field = redact(std::mem::take(field));
            }
            Value::Object(object)
        }
        Value::Array(values) => Value::Array(values.into_iter().map(redact).collect()),
        value => value,
    }
}

#[derive(Serialize, ToSchema)]
pub(crate) struct Listing<T> {
    pub items: Vec<T>,
    pub limit: u32,
    pub offset: u64,
}

#[derive(Deserialize, IntoParams)]
#[into_params(parameter_in = Query)]
#[serde(deny_unknown_fields)]
pub(crate) struct Pagination {
    /// Number of items, 1 to 500 (default 50).
    pub limit: Option<u32>,
    /// Zero-based row offset (default 0).
    pub offset: Option<u64>,
}

impl Pagination {
    pub(crate) fn page(self) -> ApiResult<lillm_registry::Page> {
        let limit = self.limit.unwrap_or(50);
        let offset = self.offset.unwrap_or(0);
        if limit == 0 || offset > 1_000_000 {
            return Err(ApiError::invalid(
                "Page must have a positive limit and offset no greater than 1000000",
            ));
        }
        Ok(lillm_registry::Page::new(limit, offset)?)
    }
}

pub(crate) fn listing<T>(page: lillm_registry::Page, items: Vec<T>) -> axum::Json<Listing<T>> {
    axum::Json(Listing {
        items,
        limit: page.limit,
        offset: page.offset,
    })
}

macro_rules! names {
    ($type:ident, $($member:ident),+ $(,)?) => {
        #[derive(Serialize, Deserialize, ToSchema)]
        #[serde(rename_all = "snake_case")]
        pub(crate) enum $type { $($member),+ }
    };
}

names!(
    JobState,
    Queued,
    Validating,
    Reserved,
    Running,
    CancelRequested,
    Stopping,
    Completed,
    Failed,
    Cancelled,
    BudgetStopped,
    Interrupted,
    Reconciling
);
names!(
    Operation,
    DownloadDataset,
    PrepareDataset,
    TrainTokenizer,
    Pretrain,
    Sft,
    Lora,
    Dpo,
    Grpo,
    Distill,
    Evaluate,
    Benchmark,
    Qualify,
    Generate,
    ExportModel,
    ExportMetrics,
    Quantise,
    Inspect,
    StatisticalFit,
    StatisticalEvaluate,
    StatisticalGenerate,
);
names!(Availability, Queued, Running, Ready, Failed);
names!(
    ExperimentState,
    Draft,
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
    BudgetStopped
);
names!(ExportState, Queued, Running, Validated, Failed, Unsupported);
names!(ExportCategory, Model, Metrics);
names!(Device, Cpu, Cuda);
names!(Source, Fixture, TinyStories);
names!(Profile, LillmDefault, Qwen2);
names!(Format, SafeTensors, Onnx, Gguf);
names!(Dtype, F32, Bf16);
#[derive(Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Quantisation {
    None,
    #[serde(rename = "q8_0")]
    Q8_0,
    Q4KM,
}

names!(StatisticalOrderBody, Unigram, Bigram, Trigram);
names!(StatisticalSplitBody, Validation, Test);
names!(StatisticalGenerationModeBody, Greedy, Sample);

#[derive(Serialize, Deserialize, ToSchema)]
pub(crate) struct StatisticalSourceBody {
    #[schema(minimum = 1, maximum = 64)]
    rows: u64,
    seed: u64,
    #[schema(minimum = 1, maximum = 16)]
    epochs: usize,
    comparator_run_id: Option<Uuid>,
}

#[derive(Serialize, Deserialize, ToSchema)]
struct StatisticalFitLimitsBody {
    #[schema(minimum = 1, maximum = 10_000_000)]
    max_valid_tokens: u64,
    #[schema(minimum = 1, maximum = 16_384)]
    max_batches: u64,
    #[schema(minimum = 1, maximum = 900_000)]
    max_elapsed_ms: u64,
    #[schema(minimum = 1, maximum = 2_000_000)]
    max_entries: u64,
}

/// OpenAPI representation of the shared, flattened, strict JobEnvelope.
#[derive(Serialize, Deserialize, ToSchema)]
pub(crate) struct JobInput {
    #[serde(flatten)]
    spec: JobInputSpec,
    device: Option<Device>,
    requires_cuda: bool,
    max_cost_micro_eur: Option<i64>,
    priority: Option<i32>,
    idempotency_key: Option<String>,
}

/// Mirror of `lillm_registry::specs::JobSpec` used only to document the
/// contract. `tests::openapi_job_kinds_match_the_codec` pins it to the codec.
#[derive(Serialize, Deserialize, ToSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum JobInputSpec {
    DownloadDataset {
        source: Source,
        max_bytes: Option<u64>,
    },
    PrepareDataset {
        dataset_id: String,
        tokenizer_id: String,
        seq_len: u32,
        max_doc_tokens: u32,
        max_documents: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schema(value_type = Option<u8>, minimum = 1)]
        difficulty_buckets: Option<std::num::NonZeroU8>,
    },
    TrainTokenizer {
        dataset_id: String,
        vocab_size: u32,
        profile: Profile,
        max_documents: Option<u64>,
    },
    Pretrain {
        run_id: Uuid,
        config_toml: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_checkpoint_id: Option<Uuid>,
    },
    Sft {
        run_id: Uuid,
        config_toml: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_checkpoint_id: Option<Uuid>,
    },
    Lora {
        run_id: Uuid,
        config_toml: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_checkpoint_id: Option<Uuid>,
    },
    Dpo {
        run_id: Uuid,
        config_toml: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_checkpoint_id: Option<Uuid>,
    },
    Grpo {
        run_id: Uuid,
        config_toml: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_checkpoint_id: Option<Uuid>,
    },
    Distill {
        run_id: Uuid,
        config_toml: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_checkpoint_id: Option<Uuid>,
    },
    Evaluate {
        run_id: Option<Uuid>,
        checkpoint_id: Uuid,
        config_toml: String,
    },
    Benchmark {
        run_id: Option<Uuid>,
        config_toml: String,
    },
    Qualify {
        run_id: Option<Uuid>,
        suites: Vec<String>,
    },
    Generate {
        session_id: Uuid,
        checkpoint_id: Uuid,
        prompt: String,
        generation_json: Value,
        loops: Option<u32>,
        compare_with: Vec<Uuid>,
    },
    ExportModel {
        export_id: Uuid,
        checkpoint_id: Uuid,
        format: Format,
        dtype: Dtype,
        loops: Option<u32>,
        gguf_quantisation: Option<Quantisation>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schema(value_type = Option<WeightSelectionBody>)]
        weights: Option<lillm_registry::specs::WeightSelection>,
    },
    ExportMetrics {
        export_id: Uuid,
        run_ids: Vec<Uuid>,
    },
    Quantise {
        export_id: Uuid,
        checkpoint_id: Uuid,
        bits: u8,
        scheme: String,
    },
    Inspect {
        checkpoint_id: Uuid,
        request_json: Value,
    },
    StatisticalFit {
        model_id: Uuid,
        dataset_id: Uuid,
        tokenizer_id: Uuid,
        source: StatisticalSourceBody,
        order: StatisticalOrderBody,
        #[schema(exclusive_minimum = 0)]
        alpha: f64,
        limits: StatisticalFitLimitsBody,
    },
    StatisticalEvaluate {
        model_id: Uuid,
        split: StatisticalSplitBody,
        #[schema(minimum = 1, maximum = 4096)]
        max_batches: u64,
        compare_checkpoint_id: Option<Uuid>,
    },
    StatisticalGenerate {
        model_id: Uuid,
        #[schema(min_length = 1, max_length = 16_384)]
        prompt: String,
        mode: StatisticalGenerationModeBody,
        seed: u64,
        #[schema(minimum = 1, maximum = 512)]
        max_new_tokens: usize,
    },
}

#[derive(ToSchema)]
#[allow(dead_code)]
#[serde(tag = "variant", rename_all = "snake_case")]
enum WeightSelectionBody {
    Ema,
    Tail {
        earlier_checkpoints: Vec<Uuid>,
        weights: Option<Vec<f64>>,
    },
}

pub(crate) fn digest(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::num::{NonZeroU64, NonZeroUsize};

    use lillm_registry::specs::{
        DatasetSource, DeviceSelection, ExportDtype, JobEnvelope, JobSpec, ModelFormat,
        PretokenizerProfileName, StatisticalFitLimits, StatisticalGenerationMode, StatisticalOrder,
        StatisticalSource, StatisticalSplit,
    };
    use serde_json::json;
    use uuid::Uuid;

    use super::*;

    /// Every job kind the durable codec accepts is documented by the OpenAPI
    /// mirror with the same tag and the same payload keys, so a new or
    /// reshaped `JobSpec` cannot silently drift from the published contract.
    #[test]
    fn openapi_job_kinds_match_the_codec() {
        let id = Uuid::now_v7();
        let specs = vec![
            JobSpec::DownloadDataset {
                source: DatasetSource::Fixture,
                max_bytes: None,
            },
            JobSpec::PrepareDataset {
                dataset_id: "d".into(),
                tokenizer_id: "t".into(),
                seq_len: 8,
                max_doc_tokens: 8,
                max_documents: None,
                difficulty_buckets: std::num::NonZeroU8::new(4),
            },
            JobSpec::TrainTokenizer {
                dataset_id: "d".into(),
                vocab_size: 300,
                profile: PretokenizerProfileName::LillmDefault,
                max_documents: None,
            },
            JobSpec::Pretrain {
                run_id: id,
                config_toml: "x".into(),
                resume_checkpoint_id: Some(id),
            },
            JobSpec::Sft {
                run_id: id,
                config_toml: "x".into(),
                resume_checkpoint_id: None,
            },
            JobSpec::Lora {
                run_id: id,
                config_toml: "x".into(),
                resume_checkpoint_id: Some(id),
            },
            JobSpec::Dpo {
                run_id: id,
                config_toml: "x".into(),
                resume_checkpoint_id: Some(id),
            },
            JobSpec::Grpo {
                run_id: id,
                config_toml: "x".into(),
                resume_checkpoint_id: None,
            },
            JobSpec::Distill {
                run_id: id,
                config_toml: "x".into(),
                resume_checkpoint_id: Some(id),
            },
            JobSpec::Evaluate {
                run_id: Some(id),
                checkpoint_id: id,
                config_toml: "x".into(),
            },
            JobSpec::Benchmark {
                run_id: None,
                config_toml: "x".into(),
            },
            JobSpec::Qualify {
                run_id: None,
                suites: vec!["forward".into()],
            },
            JobSpec::Generate {
                session_id: id,
                checkpoint_id: id,
                prompt: "p".into(),
                generation_json: json!({}),
                loops: None,
                compare_with: vec![],
            },
            JobSpec::ExportModel {
                export_id: id,
                checkpoint_id: id,
                format: ModelFormat::SafeTensors,
                dtype: ExportDtype::F32,
                loops: None,
                gguf_quantisation: None,
                weights: Some(lillm_registry::specs::WeightSelection::Ema),
            },
            JobSpec::ExportMetrics {
                export_id: id,
                run_ids: vec![id],
            },
            JobSpec::Quantise {
                export_id: id,
                checkpoint_id: id,
                bits: 8,
                scheme: "symmetric_int8".into(),
            },
            JobSpec::Inspect {
                checkpoint_id: id,
                request_json: json!({}),
            },
            JobSpec::StatisticalFit {
                model_id: id,
                dataset_id: id,
                tokenizer_id: id,
                source: StatisticalSource {
                    rows: NonZeroU64::MIN,
                    seed: 1,
                    epochs: NonZeroUsize::MIN,
                    comparator_run_id: Some(id),
                },
                order: StatisticalOrder::Trigram,
                alpha: 0.5,
                limits: StatisticalFitLimits {
                    max_valid_tokens: NonZeroU64::MIN,
                    max_batches: NonZeroU64::MIN,
                    max_elapsed_ms: NonZeroU64::MIN,
                    max_entries: NonZeroU64::MIN,
                },
            },
            JobSpec::StatisticalEvaluate {
                model_id: id,
                split: StatisticalSplit::Test,
                max_batches: NonZeroU64::MIN,
                compare_checkpoint_id: Some(id),
            },
            JobSpec::StatisticalGenerate {
                model_id: id,
                prompt: "Once".into(),
                mode: StatisticalGenerationMode::Sample,
                seed: 1,
                max_new_tokens: NonZeroUsize::MIN,
            },
        ];
        let document = serde_json::to_value(crate::openapi()).unwrap();
        let schema = json_pointer(&document, "/components/schemas/JobInput");
        assert!(!schema.is_null(), "OpenAPI must document the job envelope");
        for spec in specs {
            let kind = spec.kind_name();
            let envelope = JobEnvelope::new(spec, DeviceSelection::Cpu, None);
            let real = serde_json::to_value(&envelope).unwrap();
            let mirrored =
                serde_json::to_value(serde_json::from_value::<JobInput>(real.clone()).unwrap())
                    .unwrap();
            assert_eq!(
                mirrored["kind"], kind,
                "{kind}: OpenAPI mirror must keep the kind tag"
            );
            let real_keys: Vec<_> = real.as_object().unwrap().keys().cloned().collect();
            let mirror_keys: Vec<_> = mirrored.as_object().unwrap().keys().cloned().collect();
            assert_eq!(
                mirror_keys, real_keys,
                "{kind}: OpenAPI mirror must carry exactly the codec's payload keys"
            );
            let text = document.to_string();
            assert!(
                text.contains(&format!("\"{kind}\"")),
                "{kind}: OpenAPI must name the operation"
            );
        }
    }

    fn json_pointer<'a>(value: &'a Value, pointer: &str) -> &'a Value {
        pointer
            .trim_start_matches('/')
            .split('/')
            .try_fold(value, |node, key| node.get(key))
            .unwrap_or(&Value::Null)
    }
}
