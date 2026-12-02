//! Job payload contracts shared by the API server, the CLI and the worker.
//!
//! The registry stores the [`JobEnvelope`] as the job payload. `kind` and
//! `requires_cuda` are top-level keys, so routing need not decode the operation.

use std::num::{NonZeroU64, NonZeroUsize};

use lillm_telemetry::units::MicroEuros;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Which device a job asks for. `Cuda` fails explicitly when the binary was built
/// without the `cuda` feature or no device is available; nothing falls back silently.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DeviceSelection {
    /// Burn flex CPU backend.
    #[default]
    Cpu,
    /// Burn CUDA backend (RTX 3090, selected by UUID when configured).
    Cuda,
}

impl DeviceSelection {
    /// Whether this selection needs a CUDA-capable worker.
    pub fn requires_cuda(self) -> bool {
        matches!(self, DeviceSelection::Cuda)
    }
}

/// Allowlisted dataset sources (spec §9.1: no arbitrary URLs from the UI).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSource {
    /// The committed original fixture corpus (`fixtures/corpus`).
    Fixture,
    /// TinyStories at the pinned Hugging Face revision.
    TinyStories,
}

/// Byte-level BPE pre-tokenisation profile names (see `lillm_data::tokenizer`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PretokenizerProfileName {
    /// LiLLM's default GPT-2-style segmentation.
    #[default]
    LillmDefault,
    /// The Qwen2/Qwen3 segmentation used by the interoperability profile.
    Qwen2,
}

/// Portable model export formats (spec §6.2.1 capability matrix).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormat {
    /// Canonical FP32/BF16 SafeTensors bundle.
    SafeTensors,
    /// ONNX full-prefix graph (loop models unrolled at `loops`).
    Onnx,
    /// GGUF for the `qwen-compatible` family.
    Gguf,
}

/// Weight dtype of a portable export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExportDtype {
    /// 32-bit floats (canonical reference bundle).
    #[default]
    F32,
    /// Brain float 16 distribution copy.
    Bf16,
}

/// GGUF quantisation requested from the pinned llama.cpp quantiser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GgufQuantisation {
    /// No quantisation (F32).
    #[default]
    None,
    /// llama.cpp Q8_0.
    Q8_0,
    /// llama.cpp Q4_K_M (rejected with a precise reason when dimensions are ineligible).
    Q4KM,
}

/// An inference-only weight variant at the selected source checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "variant", rename_all = "snake_case", deny_unknown_fields)]
pub enum WeightSelection {
    /// Detached EMA weights from the source checkpoint.
    Ema,
    /// Strictly ordered raw ancestors, followed by the selected checkpoint.
    Tail {
        /// Earlier checkpoints in ascending optimiser-step order.
        earlier_checkpoints: Vec<Uuid>,
        /// Optional nonnegative coefficients in source order, including the final checkpoint.
        weights: Option<Vec<f64>>,
    },
}

impl WeightSelection {
    /// Check bounds and uniqueness before admission or reading a source.
    pub fn validate_for(&self, checkpoint: Uuid) -> Result<(), SpecError> {
        if let Self::Tail {
            earlier_checkpoints,
            weights,
        } = self
            && (!(1..=15).contains(&earlier_checkpoints.len())
                || earlier_checkpoints.contains(&checkpoint)
                || earlier_checkpoints
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    != earlier_checkpoints.len()
                || weights.as_ref().is_some_and(|weights| {
                    weights.len() != earlier_checkpoints.len() + 1
                        || weights
                            .iter()
                            .any(|weight| !weight.is_finite() || *weight < 0.0)
                        || weights.iter().all(|weight| *weight == 0.0)
                }))
        {
            return Err(SpecError::Invalid("tail average needs 2..=16 distinct checkpoints in step order and matching positive total weight".into()));
        }
        Ok(())
    }
}

/// Conditional next-token model order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatisticalOrder {
    /// One target without history.
    Unigram,
    /// One history token and the target.
    Bigram,
    /// Two history tokens and the target.
    Trigram,
}

/// Only held-out splits can be requested for statistical evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatisticalSplit {
    /// The validation split.
    Validation,
    /// The frozen test split.
    Test,
}

/// Statistical generation selection policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatisticalGenerationMode {
    /// Select the highest-probability token.
    Greedy,
    /// Sample from the smoothed distribution with a fixed seed.
    Sample,
}

/// Deterministic batching plan of the prepared training stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatisticalSource {
    /// Rows read in each micro-batch.
    pub rows: NonZeroU64,
    /// Dataset ordering seed.
    pub seed: u64,
    /// Upper bound on passes over the eligible corpus.
    pub epochs: NonZeroUsize,
    /// Optional pretraining run whose training stream must match this fit.
    pub comparator_run_id: Option<Uuid>,
}

/// Hard bounds for CPU fitting, in addition to the worker's energy guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatisticalFitLimits {
    /// Maximum loss-masked targets to count.
    pub max_valid_tokens: NonZeroU64,
    /// Maximum whole micro-batches to count.
    pub max_batches: NonZeroU64,
    /// Maximum active milliseconds before the next micro-batch.
    pub max_elapsed_ms: NonZeroU64,
    /// Maximum distinct sparse entries; exceeding this fails the fit.
    pub max_entries: NonZeroU64,
}

/// Job payloads. Every variant is `deny_unknown_fields`; unknown keys are a 422 at
/// the API boundary and a validation error in the CLI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum JobSpec {
    /// Download a pinned dataset into `$LILLM_HOME/datasets`.
    DownloadDataset {
        /// Allowlisted source.
        source: DatasetSource,
        /// Hard byte bound for the download (fails when exceeded).
        max_bytes: Option<u64>,
    },
    /// Tokenise a dataset split into versioned shards.
    PrepareDataset {
        /// Dataset id from the registry.
        dataset_id: String,
        /// Tokenizer id whose digest is recorded in the shard headers.
        tokenizer_id: String,
        /// Packed window length in tokens.
        seq_len: u32,
        /// Documents longer than this are split into continuation chunks.
        max_doc_tokens: u32,
        /// Budget-limited subset (document count from the training split).
        max_documents: Option<u64>,
        /// Fit these many immutable difficulty buckets on the eligible training prefix.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        difficulty_buckets: Option<std::num::NonZeroU8>,
    },
    /// Train a byte-level BPE tokenizer on the training split only.
    TrainTokenizer {
        /// Dataset providing the training text.
        dataset_id: String,
        /// Target vocabulary size (>= 263, < 65536).
        vocab_size: u32,
        /// Pre-tokenisation profile.
        profile: PretokenizerProfileName,
        /// Optional cap on training documents.
        max_documents: Option<u64>,
    },
    /// Pre-training from random weights.
    Pretrain {
        /// Run to create/update.
        run_id: Uuid,
        /// Full run config TOML (validated by `lillm_train`).
        config_toml: String,
        /// Explicit source for exact resume. Absent for a fresh run.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_checkpoint_id: Option<Uuid>,
    },
    /// Full-parameter supervised fine-tuning.
    Sft {
        /// Run id.
        run_id: Uuid,
        /// Stage config TOML.
        config_toml: String,
        /// Explicit source for exact resume. Absent for a fresh branch.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_checkpoint_id: Option<Uuid>,
    },
    /// LoRA supervised fine-tuning.
    Lora {
        /// Run id.
        run_id: Uuid,
        /// Stage config TOML.
        config_toml: String,
        /// Explicit source for exact resume. Absent for a fresh branch.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_checkpoint_id: Option<Uuid>,
    },
    /// Direct preference optimisation.
    Dpo {
        /// Run id.
        run_id: Uuid,
        /// Stage config TOML.
        config_toml: String,
        /// Explicit verified checkpoint when resuming the same DPO run.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_checkpoint_id: Option<Uuid>,
    },
    /// Group-relative policy optimisation with verifiable rewards.
    Grpo {
        /// Run id.
        run_id: Uuid,
        /// Stage config TOML.
        config_toml: String,
        /// Explicit verified checkpoint when resuming the same GRPO run.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_checkpoint_id: Option<Uuid>,
    },
    /// Teacher/student distillation.
    Distill {
        /// Run id.
        run_id: Uuid,
        /// Stage config TOML.
        config_toml: String,
        /// Explicit verified checkpoint when resuming the same distillation run.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resume_checkpoint_id: Option<Uuid>,
    },
    /// Evaluate a checkpoint (CE, perplexity, BPB, samples).
    Evaluate {
        /// Run to attach the evaluation to.
        run_id: Option<Uuid>,
        /// Checkpoint under evaluation.
        checkpoint_id: Uuid,
        /// Evaluation config TOML.
        config_toml: String,
    },
    /// Throughput/energy benchmark of a config.
    Benchmark {
        /// Run to attach the benchmark to.
        run_id: Option<Uuid>,
        /// Run config TOML.
        config_toml: String,
    },
    /// Framework qualification suite (spec §1.4). The device under
    /// qualification is the envelope's `device`, the single routing source.
    Qualify {
        /// Run to attach the report to.
        run_id: Option<Uuid>,
        /// Named suites to execute (e.g. `forward`, `backward`, `checkpoint`).
        suites: Vec<String>,
    },
    /// Generation session streamed through `runs/<session_id>/stream.jsonl`.
    Generate {
        /// Session id (also the stream directory name).
        session_id: Uuid,
        /// Checkpoint to sample from.
        checkpoint_id: Uuid,
        /// Prompt text (continuation) or rendered chat messages.
        prompt: String,
        /// Generation config JSON (`lillm_inference::GenerationConfig`).
        generation_json: serde_json::Value,
        /// Fixed inference loop count for the loop family.
        loops: Option<u32>,
        /// Additional checkpoints to compare on the same prompt/settings.
        compare_with: Vec<Uuid>,
    },
    /// Export a checkpoint to a portable format.
    ExportModel {
        /// Export id.
        export_id: Uuid,
        /// Source checkpoint.
        checkpoint_id: Uuid,
        /// Target format.
        format: ModelFormat,
        /// Weight dtype.
        dtype: ExportDtype,
        /// Loop count for ONNX export of loop models.
        loops: Option<u32>,
        /// GGUF quantisation (only with `Gguf`).
        gguf_quantisation: Option<GgufQuantisation>,
        /// Derived weights when explicitly selected; otherwise use the raw checkpoint.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weights: Option<WeightSelection>,
    },
    /// Derived typed Parquet export of run metrics.
    ExportMetrics {
        /// Export id.
        export_id: Uuid,
        /// Runs to include (bounded).
        run_ids: Vec<Uuid>,
    },
    /// Post-training quantisation (INT8/INT4) of a checkpoint.
    Quantise {
        /// Export id.
        export_id: Uuid,
        /// Source checkpoint.
        checkpoint_id: Uuid,
        /// Bits: 8 or 4.
        bits: u8,
        /// Scheme: `symmetric_int8`, `symmetric_int8_per_channel`, `symmetric_int4`.
        scheme: String,
    },
    /// Bounded attention/activation/embedding inspection of a checkpoint.
    Inspect {
        /// Checkpoint to inspect.
        checkpoint_id: Uuid,
        /// Inspection request JSON (`lillm_inference::InspectRequest`).
        request_json: serde_json::Value,
    },
    /// Count a bounded prepared training stream into a versioned CPU model.
    StatisticalFit {
        /// Identity reserved by this fit.
        model_id: Uuid,
        /// Registered corpus with a prepared training split.
        dataset_id: Uuid,
        /// Registered tokenizer used for the prepared split.
        tokenizer_id: Uuid,
        /// Deterministic source settings.
        source: StatisticalSource,
        /// Number of tokens in each event.
        order: StatisticalOrder,
        /// Additive smoothing constant.
        alpha: f64,
        /// Hard fit budget.
        limits: StatisticalFitLimits,
    },
    /// Score a published statistical model on a held-out split.
    StatisticalEvaluate {
        /// Published model to load.
        model_id: Uuid,
        /// Held-out split of the model's corpus.
        split: StatisticalSplit,
        /// Maximum whole micro-batches to score.
        max_batches: NonZeroU64,
        /// Optional neural checkpoint to score on exactly the same stream.
        compare_checkpoint_id: Option<Uuid>,
    },
    /// Generate a real bounded continuation from a published statistical model.
    StatisticalGenerate {
        /// Published model to load.
        model_id: Uuid,
        /// Prompt text for continuation.
        prompt: String,
        /// Selection policy.
        mode: StatisticalGenerationMode,
        /// Seed for sampling.
        seed: u64,
        /// Maximum completion tokens, including an end token.
        max_new_tokens: NonZeroUsize,
    },
}

impl JobSpec {
    /// The registry `JobKind` name for this spec (`snake_case`).
    pub fn kind_name(&self) -> &'static str {
        match self {
            JobSpec::DownloadDataset { .. } => "download_dataset",
            JobSpec::PrepareDataset { .. } => "prepare_dataset",
            JobSpec::TrainTokenizer { .. } => "train_tokenizer",
            JobSpec::Pretrain { .. } => "pretrain",
            JobSpec::Sft { .. } => "sft",
            JobSpec::Lora { .. } => "lora",
            JobSpec::Dpo { .. } => "dpo",
            JobSpec::Grpo { .. } => "grpo",
            JobSpec::Distill { .. } => "distill",
            JobSpec::Evaluate { .. } => "evaluate",
            JobSpec::Benchmark { .. } => "benchmark",
            JobSpec::Qualify { .. } => "qualify",
            JobSpec::Generate { .. } => "generate",
            JobSpec::ExportModel { .. } => "export_model",
            JobSpec::ExportMetrics { .. } => "export_metrics",
            JobSpec::Quantise { .. } => "quantise",
            JobSpec::Inspect { .. } => "inspect",
            JobSpec::StatisticalFit { .. } => "statistical_fit",
            JobSpec::StatisticalEvaluate { .. } => "statistical_evaluate",
            JobSpec::StatisticalGenerate { .. } => "statistical_generate",
        }
    }
}

/// The full job payload stored by the registry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
// The strict flattened `JobSpec` rejects every key not consumed by the
// envelope. Applying `deny_unknown_fields` here too rejects the operation tag.
pub struct JobEnvelope {
    /// The spec (its `kind` tag is the job kind).
    #[serde(flatten)]
    pub spec: JobSpec,
    /// Device the job must run on.
    #[serde(default)]
    pub device: DeviceSelection,
    /// Mirrors `device.requires_cuda()` as a top-level key for the queue.
    pub requires_cuda: bool,
    /// Owner-approved run cap in micro-euros; `None` means the ledger's planned
    /// allowance is the only limit.
    pub max_cost_micro_eur: Option<MicroEuros>,
    /// Queue priority (higher first).
    #[serde(default)]
    pub priority: i32,
    /// Idempotency key deduplicating duplicate submissions.
    #[serde(default)]
    pub idempotency_key: Option<String>,
}

impl JobEnvelope {
    /// Build an envelope for `spec`, deriving `requires_cuda` from the device.
    pub fn new(
        spec: JobSpec,
        device: DeviceSelection,
        max_cost_micro_eur: Option<MicroEuros>,
    ) -> Self {
        Self {
            spec,
            device,
            requires_cuda: device.requires_cuda(),
            max_cost_micro_eur,
            priority: 0,
            idempotency_key: None,
        }
    }

    /// Set the queue priority.
    pub fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Set the idempotency key.
    pub fn with_idempotency_key(mut self, key: impl Into<String>) -> Self {
        self.idempotency_key = Some(key.into());
        self
    }

    /// Validate internal consistency (bits, formats, quantisation pairing, limits).
    pub fn validate(&self) -> Result<(), SpecError> {
        if self.requires_cuda != self.device.requires_cuda() {
            return Err(SpecError::Invalid(
                "device and CUDA routing disagree".into(),
            ));
        }
        match &self.spec {
            JobSpec::TrainTokenizer { vocab_size, .. } => {
                if *vocab_size < 263 || *vocab_size >= 65_536 {
                    return Err(SpecError::Invalid(
                        "vocab_size must be in 263..65535".into(),
                    ));
                }
            }
            JobSpec::PrepareDataset { seq_len: 0, .. }
            | JobSpec::PrepareDataset {
                max_doc_tokens: 0, ..
            } => {
                return Err(SpecError::Invalid(
                    "seq_len and max_doc_tokens must be positive".into(),
                ));
            }
            JobSpec::ExportModel {
                checkpoint_id,
                weights,
                format,
                loops,
                gguf_quantisation,
                ..
            } => {
                if *format == ModelFormat::Onnx && *loops == Some(0) {
                    return Err(SpecError::Invalid("loops must be >= 1".into()));
                }
                if *format != ModelFormat::Gguf && gguf_quantisation.is_some() {
                    return Err(SpecError::Invalid(
                        "gguf_quantisation is only valid for the gguf format".into(),
                    ));
                }
                if let Some(weights) = weights {
                    weights.validate_for(*checkpoint_id)?;
                }
            }
            JobSpec::Quantise { bits, .. } => {
                if *bits != 8 && *bits != 4 {
                    return Err(SpecError::Invalid("bits must be 8 or 4".into()));
                }
            }
            JobSpec::ExportMetrics { run_ids, .. } => {
                if run_ids.is_empty() || run_ids.len() > 64 {
                    return Err(SpecError::Invalid(
                        "export_metrics needs 1..=64 runs".into(),
                    ));
                }
            }
            JobSpec::Generate { prompt, .. } if prompt.is_empty() => {
                return Err(SpecError::Invalid("prompt must not be empty".into()));
            }
            JobSpec::StatisticalFit {
                source,
                alpha,
                limits,
                ..
            } => {
                require_statistical_cpu(self.device)?;
                if source.rows.get() > 64
                    || source.epochs.get() > 16
                    || limits.max_valid_tokens.get() > 10_000_000
                    || limits.max_batches.get() > 16_384
                    || limits.max_elapsed_ms.get() > 900_000
                    || limits.max_entries.get() > 2_000_000
                {
                    return Err(SpecError::Invalid("Statistical fit bounds exceeded".into()));
                }
                if (alpha / limits.max_valid_tokens.get() as f64) <= 0.0
                    || !(alpha * f64::from(u16::MAX)).is_finite()
                {
                    return Err(SpecError::Invalid(
                        "Statistical smoothing must be positive and finite at the supported scale"
                            .into(),
                    ));
                }
            }
            JobSpec::StatisticalEvaluate { max_batches, .. } => {
                require_statistical_cpu(self.device)?;
                if max_batches.get() > 4096 {
                    return Err(SpecError::Invalid(
                        "Statistical evaluation may score at most 4096 batches".into(),
                    ));
                }
            }
            JobSpec::StatisticalGenerate {
                prompt,
                max_new_tokens,
                ..
            } => {
                require_statistical_cpu(self.device)?;
                if prompt.is_empty() || prompt.len() > 16 * 1024 || max_new_tokens.get() > 512 {
                    return Err(SpecError::Invalid(
                        "Statistical generation needs a 1..=16384 byte prompt and at most 512 tokens"
                            .into(),
                    ));
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn require_statistical_cpu(device: DeviceSelection) -> Result<(), SpecError> {
    if device != DeviceSelection::Cpu {
        return Err(SpecError::Invalid(
            "Statistical jobs require the CPU worker".into(),
        ));
    }
    Ok(())
}

/// Validation error for a [`JobEnvelope`].
#[derive(Debug, thiserror::Error)]
pub enum SpecError {
    /// A field value is out of range or inconsistent.
    #[error("invalid job spec: {0}")]
    Invalid(String),
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;

    #[test]
    fn round_trip_and_top_level_routing_keys() {
        let env = JobEnvelope::new(
            JobSpec::Pretrain {
                run_id: Uuid::now_v7(),
                config_toml: "x = 1".into(),
                resume_checkpoint_id: None,
            },
            DeviceSelection::Cuda,
            Some(MicroEuros::new(1_000_000).unwrap()),
        );
        let json = serde_json::to_value(&env).unwrap();
        assert_eq!(json["kind"], "pretrain", "top-level operation tag");
        assert_eq!(json["requires_cuda"], true, "queue routing key");
        let back: JobEnvelope = serde_json::from_value(json).unwrap();
        assert_eq!(back, env, "persisted job must survive a round trip");
        assert_eq!(env.spec.kind_name(), "pretrain", "registry operation name");
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let env = JobEnvelope::new(
            JobSpec::Pretrain {
                run_id: Uuid::nil(),
                config_toml: "x = 1".into(),
                resume_checkpoint_id: None,
            },
            DeviceSelection::Cpu,
            None,
        );
        let mut invalid = serde_json::to_value(env).unwrap();
        invalid["bogus"] = 1.into();
        assert!(
            serde_json::from_value::<JobEnvelope>(invalid).is_err(),
            "unknown payload field"
        );
    }

    #[test]
    fn every_variant_round_trips_through_the_flattened_payload() {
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
                resume_checkpoint_id: None,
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
                generation_json: serde_json::json!({}),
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
                weights: Some(WeightSelection::Ema),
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
                request_json: serde_json::json!({}),
            },
        ];
        for spec in specs {
            for device in [DeviceSelection::Cpu, DeviceSelection::Cuda] {
                let envelope =
                    JobEnvelope::new(spec.clone(), device, Some(MicroEuros::new(1).unwrap()))
                        .with_priority(3)
                        .with_idempotency_key("k");
                let json = serde_json::to_value(&envelope).unwrap();
                assert_eq!(
                    json["kind"],
                    spec.kind_name(),
                    "top-level tag routes the queue"
                );
                assert_eq!(
                    json["requires_cuda"],
                    device.requires_cuda(),
                    "routing flag is top-level"
                );
                let back: JobEnvelope = serde_json::from_value(json).unwrap_or_else(|error| {
                    panic!(
                        "{} on {device:?} must round trip: {error}",
                        spec.kind_name()
                    )
                });
                assert_eq!(
                    back,
                    envelope,
                    "{} must survive the durable payload",
                    spec.kind_name()
                );
            }
        }
    }

    #[test]
    fn routing_flag_must_agree_with_the_device() {
        let mut envelope = JobEnvelope::new(
            JobSpec::Qualify {
                run_id: None,
                suites: vec![],
            },
            DeviceSelection::Cpu,
            None,
        );
        envelope.requires_cuda = true;
        assert!(
            envelope.validate().is_err(),
            "queue routing flag must match the device"
        );
    }

    #[test]
    fn validate_catches_inconsistent_requests() {
        let id = Uuid::now_v7();
        let bad = JobEnvelope::new(
            JobSpec::ExportModel {
                export_id: id,
                checkpoint_id: id,
                format: ModelFormat::Onnx,
                dtype: ExportDtype::F32,
                loops: Some(0),
                gguf_quantisation: None,
                weights: None,
            },
            DeviceSelection::Cpu,
            None,
        );
        assert!(bad.validate().is_err());
        let bad = JobEnvelope::new(
            JobSpec::ExportModel {
                export_id: id,
                checkpoint_id: id,
                format: ModelFormat::SafeTensors,
                dtype: ExportDtype::F32,
                loops: None,
                gguf_quantisation: Some(GgufQuantisation::Q8_0),
                weights: None,
            },
            DeviceSelection::Cpu,
            None,
        );
        assert!(bad.validate().is_err());
        let bad = JobEnvelope::new(
            JobSpec::Quantise {
                export_id: id,
                checkpoint_id: id,
                bits: 5,
                scheme: "symmetric_int8".into(),
            },
            DeviceSelection::Cpu,
            None,
        );
        assert!(bad.validate().is_err());
        let good = JobEnvelope::new(
            JobSpec::TrainTokenizer {
                dataset_id: "d".into(),
                vocab_size: 4096,
                profile: PretokenizerProfileName::Qwen2,
                max_documents: None,
            },
            DeviceSelection::Cpu,
            None,
        );
        assert!(good.validate().is_ok());
    }
}
