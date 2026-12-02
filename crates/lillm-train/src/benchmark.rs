//! Bounded CPU throughput qualification on an actual prepared training split.

use std::num::NonZeroU8;

use lillm_core::registry::count_unique_parameters;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::config::{DeviceConfig, TrainConfig};

/// Separate warmup and measurement windows of one disposable training attempt.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkRecipe {
    /// Existing prepared corpus.
    pub dataset_id: Uuid,
    /// Existing tokenizer bound to the prepared corpus.
    pub tokenizer_id: Uuid,
    /// Complete updates to perform before measurement starts.
    pub warmup_steps: NonZeroU8,
    /// Complete post-warmup updates required for a successful report.
    pub measured_steps: NonZeroU8,
    /// Frozen model, data, sampler and optimiser; never attached to a run.
    pub training: TrainConfig,
}

/// Invalid benchmark recipes are rejected before reserving work.
#[derive(Debug, thiserror::Error)]
pub enum BenchmarkError {
    /// TOML syntax or unsupported fields.
    #[error(transparent)]
    Syntax(#[from] toml::de::Error),
    /// Invalid training recipe.
    #[error(transparent)]
    Training(#[from] crate::config::ConfigError),
    /// Invalid model parameter inventory.
    #[error(transparent)]
    Model(#[from] lillm_core::config::ConfigError),
    /// CUDA throughput has not been qualified.
    #[error("Only the CPU throughput benchmark is available")]
    Device,
    /// Workload would exceed the CPU qualification bounds.
    #[error(
        "Benchmark requires 1–16 warmup and 1–32 measured steps, ≤1.5M parameters, and bounded batch and context"
    )]
    Bounds,
    /// A benchmark cannot write periodic checkpoints or run validation inside its measure window.
    #[error(
        "Benchmark training.max_steps must equal warmup + measured steps, with no validation or periodic checkpoints"
    )]
    Schedule,
}

impl BenchmarkRecipe {
    /// Decode and bound the whole job before constructing a runtime model.
    pub fn from_toml(text: &str) -> Result<Self, BenchmarkError> {
        let recipe: Self = toml::from_str(text)?;
        let training = &recipe.training;
        if training.device != DeviceConfig::Cpu {
            return Err(BenchmarkError::Device);
        }
        training.validate()?;
        if recipe.warmup_steps.get() > 16
            || recipe.measured_steps.get() > 32
            || training.model.shape().context_length > 512
            || training.micro_batch_rows.get() > 8
            || training.accumulate_batches.get() > 4
            || count_unique_parameters(&training.model)?.get() > 1_500_000
        {
            return Err(BenchmarkError::Bounds);
        }
        if training.limits.max_steps.get() != recipe.total_steps()
            || training.validation.is_some()
            || training.checkpoint_every.is_some()
        {
            return Err(BenchmarkError::Schedule);
        }
        Ok(recipe)
    }

    /// Verified work horizon independent of electricity admission.
    #[must_use]
    pub fn total_steps(&self) -> u64 {
        u64::from(self.warmup_steps.get()) + u64::from(self.measured_steps.get())
    }
}
