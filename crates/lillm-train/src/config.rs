//! Immutable training recipes, reproducibility identities and execution limits.

use std::fmt;
use std::num::{NonZeroU8, NonZeroU64, NonZeroUsize};
use std::str::FromStr;

use burn::prelude::Device;
use lillm_core::config::ModelConfig;
use lillm_core::model::InitConfig;
use lillm_core::units::OptimizerStep;
use lillm_data::units::TokenCount;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::averaging::{AveragingError, EmaConfig};
use crate::optim::{OptimError, OptimizerConfig};
use crate::scheduler::{Schedule, ScheduleError};
use crate::stress::StressConfig;

/// Canonical lowercase SHA-256, encoded as a 64-digit hex string.
#[derive(Clone, Copy, Debug, Deserialize, Hash, PartialEq, Eq, Serialize)]
#[serde(try_from = "String", into = "String")]
pub struct Sha256Digest([u8; 32]);

impl Sha256Digest {
    /// Hash the supplied bytes.
    pub fn of(bytes: &[u8]) -> Self {
        Self(Sha256::digest(bytes).into())
    }

    pub(crate) fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Display for Sha256Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&hex::encode(self.0))
    }
}

/// An expected digest was not canonical lowercase SHA-256.
#[derive(Debug, thiserror::Error)]
#[error("expected 64 lowercase SHA-256 hex digits")]
pub struct DigestError;

impl FromStr for Sha256Digest {
    type Err = DigestError;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if text.len() != 64
            || text
                .bytes()
                .any(|b| !matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(DigestError);
        }
        let mut bytes = [0; 32];
        hex::decode_to_slice(text, &mut bytes).map_err(|_| DigestError)?;
        Ok(Self(bytes))
    }
}

impl TryFrom<String> for Sha256Digest {
    type Error = DigestError;
    fn try_from(text: String) -> Result<Self, Self::Error> {
        text.parse()
    }
}

impl From<Sha256Digest> for String {
    fn from(digest: Sha256Digest) -> Self {
        digest.to_string()
    }
}

impl From<[u8; 32]> for Sha256Digest {
    fn from(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
}

impl From<Sha256Digest> for [u8; 32] {
    fn from(digest: Sha256Digest) -> Self {
        digest.0
    }
}

/// Content identity of a frozen split and the tokenizer used to encode it.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DataIdentity {
    /// The split's dataset or shard manifest, including sampling/preprocessing provenance.
    pub dataset: Sha256Digest,
    /// The canonical tokenizer (merge rules, vocabulary and control IDs).
    pub tokenizer: Sha256Digest,
}

/// Burn runtime device selection, recorded in the exact-resume recipe.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DeviceConfig {
    /// Burn's native Flex CPU device.
    Cpu,
    /// Burn CUDA backend, if compiled in.
    Cuda {
        /// CUDA device ordinal.
        index: usize,
    },
}

impl DeviceConfig {
    /// Resolve a plain Burn runtime device; the training engine enables autodiff.
    pub fn resolve(self) -> Result<Device, ConfigError> {
        match self {
            Self::Cpu => Ok(Device::flex()),
            #[cfg(feature = "cuda")]
            Self::Cuda { index } => Ok(Device::cuda(index)),
            #[cfg(not(feature = "cuda"))]
            Self::Cuda { .. } => Err(ConfigError::CudaUnavailable),
        }
    }
}

/// Requested compute precision. FP32 remains the reference and exact CPU path.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    /// FP32 compute, reductions, master parameters, and optimiser state.
    F32,
    /// BF16 compute with FP32 masters. Rejected until this path is qualified.
    Bf16,
}

/// Independent ChaCha20 RNG streams and weight initialization options.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Seeds {
    /// Seed for random weights.
    pub weights: u64,
    /// Base seed for loop depth; the completed update number is the stream ID.
    pub depth: u64,
    /// Initial standard deviation for the embedding and output matrices.
    pub embedding_std: f64,
}

impl Seeds {
    pub(crate) fn init(self) -> InitConfig {
        InitConfig {
            seed: self.weights,
            embedding_std: self.embedding_std,
            ..InitConfig::default()
        }
    }
}

/// Resource caps local to one run. System energy is enforced by the supervisor.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    /// Absolute maximum committed updates, including those before resume or fork.
    pub max_steps: OptimizerStep,
    /// Absolute maximum valid training targets; a micro-batch is never sliced.
    pub max_valid_tokens: Option<TokenCount>,
    /// Cumulative active wall time in milliseconds, excluding time between attempts.
    pub max_elapsed_ms: Option<NonZeroU64>,
}

/// Bounded evaluation against an independent frozen split.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ValidationConfig {
    /// Identity of the held-out split. Its tokenizer must match training.
    pub data: DataIdentity,
    /// Evaluate after this many committed updates and on a planned terminal boundary.
    pub every_steps: NonZeroU64,
    /// Maximum number of validation micro-batches per evaluation.
    pub max_batches: NonZeroU64,
    /// Explicit validation depth for Loop. Dense requires `None`.
    pub loop_count: Option<u32>,
}

/// Optional sampler overrides. Omitting this section retains the legacy recipe
/// and its digest, including ordinary packing and shuffled traversal.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingConfig {
    /// Stop at this many complete passes rather than the automatic epoch bound.
    pub max_epochs: Option<NonZeroUsize>,
    /// Give each document its own fixed windows for order-only comparisons.
    #[serde(default)]
    pub fixed_windows: bool,
    /// Open train-only difficulty buckets during the first epoch.
    pub curriculum: Option<CurriculumConfig>,
}

/// A precomputed difficulty fit and an independent curriculum warmup horizon.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CurriculumConfig {
    /// Number of score quantile buckets in the immutable fit.
    pub buckets: NonZeroU8,
    /// Digest shown by the dataset preview. Must match the frozen fit.
    pub scores_sha256: Sha256Digest,
    /// Number of raw next-token targets before switching to uniform remaining data.
    pub warmup_raw_targets: NonZeroU64,
}

/// Full materialised pre-training recipe checked before constructing a model.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TrainConfig {
    /// Architecture, including tied embeddings and recurrence distribution.
    pub model: ModelConfig,
    /// Training split and tokenizer provenance.
    pub data: DataIdentity,
    /// Optional epoch and curriculum policy, independent of the LR schedule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<SamplingConfig>,
    /// Independent, reproducible random streams.
    pub seeds: Seeds,
    /// Burn device selection.
    pub device: DeviceConfig,
    /// Compute precision.
    pub precision: Precision,
    /// Fixed row budget per micro-batch from the first update, independent of LR warmup.
    pub micro_batch_rows: NonZeroU64,
    /// Fixed micro-batches per update, except for an explicit final partial update.
    pub accumulate_batches: NonZeroU64,
    /// Maximum global L2 of the token-averaged gradient.
    pub max_grad_norm: f64,
    /// Per-role hyperparameters.
    pub optimizer: OptimizerConfig,
    /// Rate multiplier as a function of committed updates.
    pub schedule: Schedule,
    /// Optional, independently bounded learning-rate stress pilot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stress: Option<StressConfig>,
    /// Optional detached FP32 exponential moving average of committed updates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ema: Option<EmaConfig>,
    /// Work bounds independent from the supervisor's energy limits.
    pub limits: Limits,
    /// Emit detailed training metrics every this many updates, and at update one.
    pub log_every: NonZeroU64,
    /// Sample logit/recurrence diagnostics on the first micro-batch of these updates.
    pub diagnostics_every: Option<NonZeroU64>,
    /// Write periodic checkpoints every this many committed updates.
    pub checkpoint_every: Option<NonZeroU64>,
    /// Held-out evaluation cadence and bounds.
    pub validation: Option<ValidationConfig>,
}

/// A training recipe cannot be used with the requested policy or runtime.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// A recipe field or field combination is invalid.
    #[error("{0}")]
    Invalid(&'static str),
    /// This build does not provide CUDA.
    #[error("CUDA training requires a CUDA-enabled build")]
    CudaUnavailable,
    /// No qualified BF16 engine path is exposed.
    #[error("BF16 compute with FP32 master state is not qualified for this engine")]
    Bf16Unavailable,
    /// Optimiser hyperparameters failed their validation.
    #[error(transparent)]
    Optimizer(#[from] OptimError),
    /// Schedule failed its validation.
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    /// Invalid EMA activation or decay policy.
    #[error(transparent)]
    Averaging(#[from] AveragingError),
    /// Serialisation required for a recipe digest failed.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

impl TrainConfig {
    /// Fail before consuming any data or creating a trainable module.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.precision != Precision::F32 {
            return Err(ConfigError::Bf16Unavailable);
        }
        if matches!(self.device, DeviceConfig::Cuda { .. }) && !cfg!(feature = "cuda") {
            return Err(ConfigError::CudaUnavailable);
        }
        let std = self.seeds.embedding_std as f32;
        if !std.is_normal()
            || std <= 0.0
            || !self.max_grad_norm.is_finite()
            || self.max_grad_norm <= 0.0
        {
            return Err(ConfigError::Invalid(
                "initial standard deviation and gradient norm must be positive and finite",
            ));
        }
        if self.limits.max_steps == OptimizerStep::ZERO
            || self.limits.max_valid_tokens == Some(TokenCount::ZERO)
        {
            return Err(ConfigError::Invalid(
                "training step and token bounds must be positive",
            ));
        }
        if self
            .micro_batch_rows
            .get()
            .checked_mul(self.model.shape().context_length as u64)
            .is_none_or(|positions| positions > i32::MAX as u64)
        {
            return Err(ConfigError::Invalid(
                "configured micro-batch exceeds the loss index range",
            ));
        }
        if let Some(eval) = self.validation {
            if eval.data.tokenizer != self.data.tokenizer || eval.data.dataset == self.data.dataset
            {
                return Err(ConfigError::Invalid(
                    "validation must use a distinct frozen split with the training tokenizer",
                ));
            }
            check_depth(&self.model, eval.loop_count)?;
        }
        self.optimizer.validate()?;
        self.schedule.validate()?;
        if let Some(stress) = self.stress {
            stress.validate(self.limits.max_steps)?;
            self.optimizer.validate_rate_scale(stress.lr_multiplier)?;
        }
        if let Some(ema) = self.ema {
            ema.validate()?;
        }
        Ok(())
    }

    /// Outer epoch bound for replaying this recipe's deterministic training stream.
    /// Each nonempty epoch produces at least one batch, so the default lets the
    /// recipe's other limits stop training without an implicit epoch cap.
    pub fn training_epoch_limit(&self) -> Result<NonZeroUsize, ConfigError> {
        if let Some(epochs) = self.sampling.and_then(|sampling| sampling.max_epochs) {
            return Ok(epochs);
        }
        self.limits
            .max_steps
            .get()
            .checked_mul(self.accumulate_batches.get())
            .and_then(|batches| usize::try_from(batches).ok())
            .and_then(NonZeroUsize::new)
            .ok_or(ConfigError::Invalid(
                "training batch horizon is not representable",
            ))
    }

    /// Canonical hash of the full trainer recipe, not just its architecture.
    pub fn digest(&self) -> Result<Sha256Digest, ConfigError> {
        let mut value = serde_json::to_value(self)?;
        value.sort_all_objects();
        Ok(Sha256Digest::of(&serde_json::to_vec(&value)?))
    }
}

pub(crate) fn check_depth(model: &ModelConfig, loops: Option<u32>) -> Result<(), ConfigError> {
    match (model.recurrence(), loops) {
        (None, None) => Ok(()),
        (Some(cfg), Some(n)) if (1..=cfg.max_inference_loops).contains(&n) => Ok(()),
        _ => Err(ConfigError::Invalid(
            "evaluation depth must match the architecture and configured recurrence bound",
        )),
    }
}
