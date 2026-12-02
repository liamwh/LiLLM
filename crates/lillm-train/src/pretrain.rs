//! Deterministic pre-training at optimiser boundaries. The supervised caller owns permits and I/O events.

use std::collections::BTreeMap;
use std::error::Error;
use std::num::NonZeroU64;
use std::path::Path;
use std::time::{Duration, Instant};

use burn::module::Module;
use burn::optim::GradientsParams;
use burn::prelude::{Bool, Device, Int, Tensor};
use burn::tensor::TensorData;
use lillm_core::config::{ModelConfig, PreNorm, Residual};
use lillm_core::loss::{LossError, masked_cross_entropy};
use lillm_core::model::{
    ForwardInput, ForwardOutput, LayerGateSummary, LayerResidualGateSummary, Model, ModelError,
};
use lillm_core::ngram::{NgramDiagnostics, NgramDiagnosticsError, NgramReport};
use lillm_core::registry::training_flops;
use lillm_core::units::OptimizerStep;
use lillm_data::batching::{BatchConfig, BatchCursor, Batcher, CurriculumPlan, Exposure};
use lillm_data::shards::ShardSet;
use lillm_data::tokenizer::BpeTokenizer;
use lillm_data::units::{CountError, TokenCount};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::averaging::{AveragingError, EmaState};
use crate::checkpoint::{
    self, CheckpointError, CheckpointKind, Lineage, Manifest, Metadata, Parent, Published, Stage,
};
use crate::config::{ConfigError, DataIdentity, Sha256Digest, TrainConfig, ValidationConfig};
use crate::efficiency::TrainingWallTime;
use crate::evaluation::{self, EvaluationOptions, EvaluationOutcome, EvaluationReport};
use crate::optim::{Group, GroupedOptimizer, OptimError, UpdateStats};
use crate::scheduler::{Phase, Schedule, ScheduleError, ScheduledRate};
use crate::stability;
use crate::stress::{ActivationSample, StressReport, StressState, StressStatus};

/// Adapter error with source context preserved, e.g. a corrupt shard and document ID.
pub type SourceError = Box<dyn Error + Send + Sync>;
/// Failure to authorize or record a training operation. The engine fails closed.
pub type CallbackError = Box<dyn Error + Send + Sync>;

/// A packed micro-batch in row-major order. Adapters may move shard vectors
/// directly into this structure without copying. Attention is causal and
/// restricted to equal nonnegative segment IDs in the same row.
#[derive(Clone, Debug)]
pub struct Batch {
    /// Number of independent rows.
    pub rows: usize,
    /// Number of positions per row, including any padding.
    pub sequence_len: usize,
    /// Vocabulary IDs at the input positions.
    pub input_ids: Vec<i32>,
    /// Rotary positions; each new packed document may reset to zero.
    pub position_ids: Vec<i32>,
    /// Shifted targets at the input positions. Ignored positions may use a sentinel.
    pub target_ids: Vec<i32>,
    /// True for valid next-token targets, including predicted EOS where configured.
    pub loss_mask: Vec<bool>,
    /// Nonnegative per-row document segments and `-1` for padding.
    pub segment_ids: Vec<i32>,
    /// Optional per-target natural raw byte lengths; zero for masked or synthetic targets.
    pub byte_lengths: Option<Vec<u32>>,
}

/// Cursor-addressed access to a deterministic tokenizer/split and batch recipe.
/// `next` must depend on its input cursor, not mutable hidden RNG state, so an
/// uncommitted accumulation can be discarded and fetched again. The cursor
/// must bind the sequence, packing/shuffle recipe and source identity.
pub trait BatchSource {
    /// Stable sampler cursor. Serialization must preserve it exactly.
    type Cursor: Clone + Eq + Serialize + DeserializeOwned;

    /// Verified immutable split and tokenizer identity for this source.
    fn identity(&self) -> DataIdentity;
    /// Validated raw split identity and its reversible tokenizer. Sources that
    /// cannot attest the natural target bytes must leave this absent.
    fn scored_text(&self) -> Option<(Sha256Digest, &BpeTokenizer)> {
        None
    }
    /// Exact committed source exposure, if the adapter supplies it.
    fn exposure<'a>(&'a self, _cursor: &'a Self::Cursor) -> Option<&'a Exposure> {
        None
    }
    /// Reject mismatched provenance, sampler recipe or out-of-range positions.
    fn validate_cursor(&self, cursor: &Self::Cursor) -> Result<(), SourceError>;
    /// Read one micro-batch without committing the returned next cursor.
    fn next(&mut self, cursor: &Self::Cursor)
    -> Result<Option<(Batch, Self::Cursor)>, SourceError>;
}

/// Adapter from production shard batches to the training/evaluation iterator.
/// The byte table records natural text lengths once per vocabulary entry;
/// synthetic target tokens never contribute to cross-tokenizer BPB.
pub struct ShardSource<'a> {
    batcher: Batcher,
    identity: DataIdentity,
    raw_split: Sha256Digest,
    tokenizer: &'a BpeTokenizer,
}

impl<'a> ShardSource<'a> {
    /// Bind the checked shard manifest, canonical tokenizer and batch plan.
    pub fn new(
        shards: ShardSet,
        plan: BatchConfig,
        tokenizer: &'a BpeTokenizer,
    ) -> Result<Self, SourceError> {
        Self::with_sampling(shards, plan, tokenizer, None, false)
    }

    /// Bind an optional train-only curriculum or fixed document windows.
    pub fn with_sampling(
        shards: ShardSet,
        plan: BatchConfig,
        tokenizer: &'a BpeTokenizer,
        curriculum: Option<CurriculumPlan>,
        fixed_windows: bool,
    ) -> Result<Self, SourceError> {
        let token_digest = tokenizer.digest()?;
        if token_digest != shards.manifest().tokenizer_sha256
            || tokenizer.vocab_size() != shards.manifest().vocab_size
        {
            return Err(TrainError::Provenance(
                "provided tokenizer does not match the shard manifest",
            )
            .into());
        }
        let identity = DataIdentity {
            dataset: Sha256Digest::from(shards.digest()),
            tokenizer: Sha256Digest::from(token_digest),
        };
        let raw_split = shards.manifest().source_documents_sha256.parse()?;
        Ok(Self {
            batcher: if fixed_windows {
                Batcher::with_fixed_windows(shards, plan, tokenizer, curriculum)?
            } else {
                Batcher::with_sampling(shards, plan, tokenizer, curriculum)?
            },
            identity,
            raw_split,
            tokenizer,
        })
    }

    /// Cursor at the origin of the bound batch plan.
    pub fn start(&self) -> BatchCursor {
        self.batcher.start()
    }
}

impl BatchSource for ShardSource<'_> {
    type Cursor = BatchCursor;

    fn identity(&self) -> DataIdentity {
        self.identity
    }

    fn scored_text(&self) -> Option<(Sha256Digest, &BpeTokenizer)> {
        Some((self.raw_split, self.tokenizer))
    }

    fn exposure<'a>(&'a self, cursor: &'a BatchCursor) -> Option<&'a Exposure> {
        cursor.exposure()
    }

    fn validate_cursor(&self, cursor: &BatchCursor) -> Result<(), SourceError> {
        Ok(self.batcher.validate_cursor(cursor)?)
    }

    fn next(&mut self, cursor: &BatchCursor) -> Result<Option<(Batch, BatchCursor)>, SourceError> {
        let Some((packed, next)) = self.batcher.next(cursor)? else {
            return Ok(None);
        };
        let widths = self.batcher.token_byte_lengths().ok_or(TrainError::Batch(
            "shard source requires a verified tokenizer width table",
        ))?;
        let bytes = packed
            .target_ids
            .iter()
            .zip(&packed.loss_mask)
            .map(|(&id, &valid)| {
                if !valid {
                    return Ok(0);
                }
                let width = widths.get(id as usize).copied().ok_or(TrainError::Batch(
                    "target outside verified tokenizer vocabulary",
                ))?;
                u32::try_from(width).map_err(|_| TrainError::CounterOverflow)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Some((
            Batch {
                rows: packed.rows,
                sequence_len: packed.sequence_len,
                input_ids: packed.input_ids,
                position_ids: packed.position_ids,
                target_ids: packed.target_ids,
                loss_mask: packed.loss_mask,
                segment_ids: packed.segment_ids,
                byte_lengths: Some(bytes),
            },
            next,
        )))
    }
}

pub(crate) struct BatchCounts {
    pub(crate) valid: TokenCount,
    pub(crate) processed: TokenCount,
    pub(crate) raw_bytes: Option<u64>,
}

pub(crate) struct BatchTensors {
    pub(crate) input: ForwardInput,
    pub(crate) targets: Tensor<2, Int>,
    pub(crate) mask: Tensor<2, Bool>,
}

impl Batch {
    pub(crate) fn validate(
        &self,
        config: &ModelConfig,
        max_rows: NonZeroU64,
    ) -> Result<BatchCounts, TrainError> {
        let n = self
            .rows
            .checked_mul(self.sequence_len)
            .ok_or(TrainError::CounterOverflow)?;
        if n == 0
            || n > i32::MAX as usize
            || self.rows as u64 > max_rows.get()
            || self.sequence_len > config.shape().context_length
            || [
                self.input_ids.len(),
                self.position_ids.len(),
                self.target_ids.len(),
                self.loss_mask.len(),
                self.segment_ids.len(),
            ]
            .into_iter()
            .any(|len| len != n)
            || self.byte_lengths.as_ref().is_some_and(|v| v.len() != n)
        {
            return Err(TrainError::Batch("invalid packed batch dimensions"));
        }
        let vocab = config.shape().vocab_size;
        let mut valid = 0;
        let mut raw = 0u64;
        for (i, &selected) in self.loss_mask.iter().enumerate() {
            let segment = self.segment_ids[i];
            let bytes = self.byte_lengths.as_ref().map_or(0, |v| v[i]);
            let valid_id = |id: i32| id >= 0 && (id as usize) < vocab;
            if segment < -1
                || !valid_id(self.input_ids[i])
                || self.position_ids[i] < 0
                || (selected && (segment < 0 || !valid_id(self.target_ids[i])))
                || (!selected && bytes != 0)
            {
                return Err(TrainError::Batch(
                    "invalid packed token, position, segment, target or byte length",
                ));
            }
            valid += u64::from(selected);
            raw = raw
                .checked_add(u64::from(bytes))
                .ok_or(TrainError::CounterOverflow)?;
        }
        if valid == 0 {
            return Err(TrainError::Batch("micro-batch selects no valid targets"));
        }
        Ok(BatchCounts {
            valid: TokenCount::new(valid),
            processed: TokenCount::new(n as u64),
            raw_bytes: self.byte_lengths.as_ref().map(|_| raw),
        })
    }

    pub(crate) fn into_tensors(self, device: &Device, loop_count: Option<u32>) -> BatchTensors {
        let shape = [self.rows, self.sequence_len];
        let segments =
            Tensor::<2, Int>::from_data(TensorData::new(self.segment_ids, shape), device);
        let query = segments.clone().unsqueeze_dim::<3>(2);
        let key = segments.unsqueeze_dim::<3>(1);
        let attention = query
            .clone()
            .equal(key)
            .bool_and(query.greater_equal_elem(0))
            .unsqueeze_dim::<4>(1);
        BatchTensors {
            input: ForwardInput {
                token_ids: Tensor::from_data(TensorData::new(self.input_ids, shape), device),
                position_ids: Tensor::from_data(TensorData::new(self.position_ids, shape), device),
                attention_mask: attention,
                loop_count,
            },
            targets: Tensor::from_data(TensorData::new(self.target_ids, shape), device),
            mask: Tensor::from_data(TensorData::new(self.loss_mask, shape), device),
        }
    }
}

pub(crate) fn check_transition<C: Eq>(cursor: &C, next: &C) -> Result<(), TrainError> {
    if cursor == next {
        return Err(TrainError::Batch("batch source returned the same cursor"));
    }
    Ok(())
}

/// Why the engine stopped at the most recent committed update.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The caller explicitly cancelled.
    Cancelled,
    /// The caller withheld additional compute to preserve its budget.
    Budget,
    /// Local configured update target reached.
    StepLimit,
    /// No complete next micro-batch fits the remaining valid-token allowance.
    TokenLimit,
    /// Cumulative active wall time reached the configured limit.
    TimeLimit,
    /// The frozen training source returned no further batch.
    DataExhausted,
}

/// Next unit of work that requires explicit authorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    /// Initialise random model parameters.
    Initialize,
    /// Read and validate a native checkpoint and construct runtime tensors.
    Restore,
    /// Fetch, evaluate and backpropagate through one micro-batch.
    TrainBatch,
    /// Transform accumulated gradients and perform one atomic model update.
    OptimizerUpdate,
    /// Score at most one held-out batch, or initialize a frozen evaluation view.
    Evaluate,
    /// Write and fsync a checkpoint. Terminal saves need an independent permit.
    Checkpoint(CheckpointKind),
}

/// Result of a checked supervisory callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    /// This operation may proceed.
    Continue,
    /// Stop without starting this operation.
    Stop(StopReason),
}

/// Required, fallible authorization and reporting. No production no-op permit
/// is provided. A supervisor must independently reserve shutdown I/O and
/// enforce energy beyond these cooperative micro-batch boundaries.
pub trait Hooks {
    /// Check the next operation against the current permit and cancellation state.
    fn authorize(
        &mut self,
        operation: Operation,
        progress: &Progress,
    ) -> Result<Control, CallbackError>;
    /// Persist/report an event. Failure stops further computation.
    fn report(&mut self, event: Event<'_>) -> Result<(), CallbackError>;
}

/// Completed training work only; pending micro-batches do not advance it.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Progress {
    /// Number of committed optimiser updates.
    pub step: OptimizerStep,
    /// Actual valid target count across committed updates.
    pub valid_tokens: TokenCount,
    /// Actual input positions, including padding, across committed updates.
    pub processed_tokens: TokenCount,
    /// Raw target bytes, absent if any committed batch lacks provenance.
    pub raw_bytes: Option<u64>,
    /// Cumulative active time in milliseconds across committed attempts.
    pub elapsed_ms: u64,
    /// Sum of `ln(1 - eta * lambda)` for active group updates.
    pub integrated_log_decay: BTreeMap<Group, f64>,
    /// One count per sampled Loop depth per successful update.
    pub loop_histogram: BTreeMap<u32, OptimizerStep>,
    /// Nominal forward/backward FLOPs (not measured kernel work).
    pub estimated_flops: f64,
    /// Classified host intervals. Absent in checkpoints written before timing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing: Option<TrainingWallTime>,
}

impl Progress {
    fn timing_mut(&mut self) -> &mut TrainingWallTime {
        self.timing.get_or_insert_with(|| TrainingWallTime {
            measured_from_step: self.step.get(),
            ..TrainingWallTime::default()
        })
    }

    fn discard(&mut self, forward_backward: Duration) -> Result<(), TrainError> {
        add_wall(&mut self.timing_mut().discarded_ns, forward_backward)
    }
}

/// Sampled activation and Loop convergence diagnostics on one micro-batch.
#[derive(Debug)]
pub struct Diagnostics {
    /// RMS of full logits (including padded positions) before loss masking.
    pub logit_rms: f64,
    /// `(iteration, relative L2 change, cosine similarity)` in logical order.
    pub loop_deltas: Vec<(u32, f32, f32)>,
    /// Sampled attention and MLP gate statistics per logical block.
    pub gate_summaries: Vec<LayerGateSummary>,
    /// Sampled read and write gates per logical block and residual branch.
    pub residual_gate_summaries: Vec<LayerResidualGateSummary>,
    /// Exact collisions and bucket frequencies on a capped training micro-batch prefix.
    pub ngram: Option<NgramReport>,
}

/// Actual metrics of one committed optimiser update.
#[derive(Debug)]
pub struct StepReport {
    /// Exact numerator aggregated across the accepted micro-batches.
    pub sum_nll: f64,
    /// Exact valid-token denominator for `sum_nll`.
    pub valid_tokens: TokenCount,
    /// Processed positions including padding for this update.
    pub processed_tokens: TokenCount,
    /// Decoded raw bytes represented only by scored targets, if known for every batch.
    pub raw_bytes: Option<u64>,
    /// Mean CE in nats per valid token.
    pub cross_entropy: f64,
    /// Number of micro-batches included in this update.
    pub micro_batches: u64,
    /// The accumulation or a source micro-batch was smaller than the fixed recipe.
    pub partial: bool,
    /// Runtime sampled recurrence depth for the entire accumulated update.
    pub loop_count: Option<u32>,
    /// Schedule phase and multiplier before any declared stress factor.
    pub rate: ScheduledRate,
    /// Checked parameter, gradient and update norms and per-group rates.
    pub optimizer: UpdateStats,
    /// Host critical-path interval enclosing forward/backward and accumulation.
    /// This is not a GPU kernel timing and includes sampled model diagnostics.
    pub forward_backward_elapsed: Duration,
    /// Host critical-path data fetch, excluding the budget grant wait.
    pub data_elapsed: Duration,
    /// Wall time spent in the optimiser, including required finite checks.
    pub optimizer_elapsed: Duration,
    /// Host critical-path duration for the optional EMA update.
    pub averaging_elapsed: Option<Duration>,
    /// Wall time for this accumulation and update.
    pub update_elapsed: Duration,
    /// Real valid targets per second over this accumulation and update.
    pub tokens_per_second: f64,
    /// Nominal training FLOPs for this accumulation at its actual context and logical depth.
    pub estimated_flops: f64,
    /// Sampled diagnostics, when configured at this update.
    pub diagnostics: Option<Diagnostics>,
}

/// Progress events for the worker. Energy fields come from measured or charged
/// supervisor accounting, never from this unmetered library.
#[derive(Debug)]
pub enum Event<'a> {
    /// Successful optimiser update at the configured logging cadence.
    Step {
        /// Cumulative committed state.
        progress: &'a Progress,
        /// Metrics for this update.
        report: &'a StepReport,
        /// Source coverage at the same committed cursor, not prefetched work.
        exposure: Option<&'a Exposure>,
    },
    /// Independent, bounded validation completed for the given committed state.
    Validation {
        /// Evaluated step and counters.
        progress: &'a Progress,
        /// Measured evaluation metrics.
        report: &'a EvaluationReport,
        /// Training exposure at this validation boundary.
        exposure: Option<&'a Exposure>,
    },
    /// One measured stress attempt, including a rejected nonfinite update.
    Stress {
        /// Committed state, unchanged by a failed stress attempt.
        progress: &'a Progress,
        /// Measurements taken at this attempted optimiser boundary.
        report: &'a StressReport,
    },
    /// A native checkpoint is durable and eligible for registry publication.
    Checkpoint(&'a Published),
}

/// Frozen held-out source and its independent initial cursor.
#[derive(Debug)]
pub struct Validation<'a, S: BatchSource> {
    /// Evaluation adapter; never borrowed as the training source.
    pub source: &'a mut S,
    /// Start of the same frozen coverage for every evaluation.
    pub start: &'a S::Cursor,
}

/// Placeholder type for inference when a run deliberately has no evaluation.
/// Pass `None::<Validation<'_, NoValidation>>` to [`Trainer::run`].
#[derive(Debug)]
pub enum NoValidation {}

impl BatchSource for NoValidation {
    type Cursor = ();
    fn identity(&self) -> DataIdentity {
        match *self {}
    }
    fn validate_cursor(&self, _: &Self::Cursor) -> Result<(), SourceError> {
        match *self {}
    }
    fn next(&mut self, _: &Self::Cursor) -> Result<Option<(Batch, Self::Cursor)>, SourceError> {
        match *self {}
    }
}

/// Successful stop and its terminal safe checkpoint.
#[derive(Debug)]
pub struct Outcome {
    /// Why no further update was attempted.
    pub reason: StopReason,
    /// Durable terminal checkpoint for the last committed state.
    pub checkpoint: Published,
    /// Most recent complete held-out evaluation, including its step.
    pub last_validation: Option<ValidationAtStep>,
    /// Best validation result over identical held-out coverage, including its step.
    pub best_validation: Option<ValidationAtStep>,
}

/// One held-out evaluation and the exact committed training step it scored.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ValidationAtStep {
    /// Committed model step.
    pub step: OptimizerStep,
    /// Frozen held-out measurements.
    pub report: EvaluationReport,
}

/// Invalid input, unsafe work, failed computation or incomplete publication.
#[derive(Debug, thiserror::Error)]
pub enum TrainError {
    /// Invalid training configuration.
    #[error(transparent)]
    Config(#[from] ConfigError),
    /// Shard source or cursor error.
    #[error("batch source: {0}")]
    Source(#[source] SourceError),
    /// Budget/cancellation authorization or event reporting failed.
    #[error("training callback: {0}")]
    Callback(#[from] CallbackError),
    /// A required initialization, restoration or terminal write was denied.
    #[error("required {operation:?} was denied: {reason:?}")]
    Denied {
        /// Work that was not performed.
        operation: Operation,
        /// Supervisor denial reason.
        reason: StopReason,
    },
    /// Batch contents or contract are invalid.
    #[error("invalid batch: {0}")]
    Batch(&'static str),
    /// Invalid packed metadata for sampled hashed-memory diagnostics.
    #[error(transparent)]
    NgramDiagnostics(#[from] NgramDiagnosticsError),
    /// Nonfinite computation; safe checkpoint state was not advanced.
    #[error("nonfinite {0}")]
    Nonfinite(&'static str),
    /// Current source, recipe or lineage is not compatible with the checkpoint.
    #[error("training provenance mismatch: {0}")]
    Provenance(&'static str),
    /// Wall-time, processed byte or update counter exceeds u64.
    #[error("training counter overflow")]
    CounterOverflow,
    /// Token counter overflow.
    #[error(transparent)]
    Count(#[from] CountError),
    /// Forward or construction error.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// Training loss error.
    #[error(transparent)]
    Loss(#[from] LossError),
    /// Optimiser error.
    #[error(transparent)]
    Optim(#[from] OptimError),
    /// EMA update or state restore failed.
    #[error(transparent)]
    Averaging(#[from] AveragingError),
    /// Scheduler error.
    #[error(transparent)]
    Schedule(#[from] ScheduleError),
    /// Checkpoint remained unpublished or failed integrity/compatibility checks.
    #[error(transparent)]
    Checkpoint(#[from] CheckpointError),
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Snapshot<C, R = StressState> {
    config: TrainConfig,
    progress: Progress,
    cursor: C,
    schedule_origin: OptimizerStep,
    next_rate: ScheduledRate,
    last_validation: Option<ValidationAtStep>,
    best_validation: Option<ValidationAtStep>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stress: Option<R>,
}

/// Model, optimiser and cursor that advance together at a committed update.
/// If a run returns an error, restart from a verified checkpoint; do not retry
/// a failed reporting callback against volatile in-memory state.
#[derive(Debug)]
pub struct Trainer<C> {
    config: TrainConfig,
    lineage: Lineage,
    device: Device,
    model: Model,
    optimizer: GroupedOptimizer,
    ema: Option<EmaState>,
    stress: Option<StressState>,
    progress: Progress,
    cursor: C,
    schedule_origin: OptimizerStep,
    last_validation: Option<ValidationAtStep>,
    best_validation: Option<ValidationAtStep>,
    needs_initial: bool,
}

impl<C: Clone + Eq + Serialize + DeserializeOwned> Trainer<C> {
    /// Construct deterministic random weights only after an initialization permit.
    #[tracing::instrument(level = "debug", skip_all, fields(run_id = %lineage.run_id), err)]
    pub fn new<S: BatchSource<Cursor = C>>(
        config: TrainConfig,
        lineage: Lineage,
        source: &S,
        cursor: C,
        hooks: &mut impl Hooks,
    ) -> Result<Self, TrainError> {
        config.validate()?;
        require_identity(&config, source)?;
        let progress = Progress::default();
        require_permit(hooks, Operation::Initialize, &progress)?;
        source
            .validate_cursor(&cursor)
            .map_err(TrainError::Source)?;
        let device = config.device.resolve()?.autodiff();
        let model = Model::new(&config.model, &config.seeds.init(), &device)?.train();
        let optimizer = GroupedOptimizer::for_model(&model, config.optimizer)?;
        let ema = config
            .ema
            .map(|config| EmaState::new(config, &model, progress.step, progress.valid_tokens))
            .transpose()?;
        let stress = config.stress.map(StressState::new);
        Ok(Self {
            config,
            lineage,
            device,
            model,
            optimizer,
            ema,
            stress,
            progress,
            cursor,
            schedule_origin: OptimizerStep::ZERO,
            last_validation: None,
            best_validation: None,
            needs_initial: true,
        })
    }

    /// Restore the exact recorded recipe, schedule, optimiser, data cursor and
    /// stateless RNG counter. Device/precision changes are not exact resume.
    pub fn resume<S: BatchSource<Cursor = C>>(
        path: &Path,
        config: &TrainConfig,
        source: &S,
        hooks: &mut impl Hooks,
    ) -> Result<Self, TrainError> {
        config.validate()?;
        require_identity(config, source)?;
        let (manifest, snapshot) = load_snapshot(path, hooks)?;
        if snapshot.config != *config {
            return Err(TrainError::Provenance(
                "exact resume requires the complete original training recipe",
            ));
        }
        Self::restore(path, manifest, snapshot, source)
    }

    /// Explicit WSD plateau fork. The next update uses the new decay schedule
    /// from local index zero, preserving model, data, depth stream and optimiser.
    pub fn fork_schedule<S: BatchSource<Cursor = C>>(
        path: &Path,
        config: TrainConfig,
        lineage: Lineage,
        source: &S,
        hooks: &mut impl Hooks,
    ) -> Result<Self, TrainError> {
        config.validate()?;
        require_identity(&config, source)?;
        let (manifest, snapshot) = load_snapshot::<C>(path, hooks)?;
        let local = snapshot
            .progress
            .step
            .checked_since(snapshot.schedule_origin)
            .ok_or(TrainError::CounterOverflow)?;
        let was_stable = matches!(snapshot.config.schedule, Schedule::Wsd { .. })
            && local > 0
            && snapshot
                .config
                .schedule
                .at(OptimizerStep::new(local - 1))?
                .phase
                == Phase::Stable;
        let starts_decay = config.schedule.at(OptimizerStep::ZERO)?.phase == Phase::Decay;
        let mut comparable = config.clone();
        comparable.schedule = snapshot.config.schedule;
        comparable.limits = snapshot.config.limits;
        let parent = Parent {
            run_id: manifest.metadata.lineage.run_id,
            checkpoint_id: manifest.checkpoint_id,
        };
        if !was_stable
            || !starts_decay
            || comparable != snapshot.config
            || lineage.parent != Some(parent)
            || lineage.run_id == parent.run_id
            || config.limits.max_steps <= snapshot.progress.step
        {
            return Err(TrainError::Provenance(
                "fork must identify a WSD plateau parent, keep the same recipe and start an explicit decay",
            ));
        }
        let mut trainer = Self::restore(path, manifest, snapshot, source)?;
        trainer.config = config;
        trainer.lineage = lineage;
        trainer.schedule_origin = trainer.progress.step;
        trainer.needs_initial = true;
        trainer.progress.timing = None;
        trainer.last_validation = None;
        trainer.best_validation = None;
        Ok(trainer)
    }

    fn restore<S: BatchSource<Cursor = C>>(
        path: &Path,
        manifest: Manifest,
        snapshot: Snapshot<C>,
        source: &S,
    ) -> Result<Self, TrainError> {
        source
            .validate_cursor(&snapshot.cursor)
            .map_err(TrainError::Source)?;
        let device = snapshot.config.device.resolve()?.autodiff();
        let model = Model::new(
            &snapshot.config.model,
            &snapshot.config.seeds.init(),
            &device,
        )?
        .train();
        let model = checkpoint::restore_model(path, model, &manifest)?;
        let mut optimizer = GroupedOptimizer::for_model(&model, snapshot.config.optimizer)?;
        checkpoint::restore_optimizer(path, &device, &mut optimizer, &manifest)?;
        let ema = match (snapshot.config.ema, manifest.ema) {
            (None, None) => None,
            (Some(config), Some(metadata)) => {
                let weights = if metadata.is_active() {
                    checkpoint::restore_ema(path, model.valid(), &manifest)?
                } else {
                    None
                };
                Some(EmaState::restore(
                    config,
                    metadata,
                    weights,
                    &model,
                    snapshot.progress.step,
                    snapshot.progress.valid_tokens,
                )?)
            }
            _ => {
                return Err(TrainError::Provenance(
                    "checkpoint EMA state disagrees with the immutable recipe",
                ));
            }
        };
        Ok(Self {
            config: snapshot.config,
            lineage: manifest.metadata.lineage,
            device,
            model,
            optimizer,
            ema,
            stress: snapshot.stress,
            progress: snapshot.progress,
            cursor: snapshot.cursor,
            schedule_origin: snapshot.schedule_origin,
            last_validation: snapshot.last_validation,
            best_validation: snapshot.best_validation,
            needs_initial: false,
        })
    }

    /// Record a new worker attempt within the same run without affecting RNG or schedule.
    pub fn set_attempt(&mut self, lineage: Lineage) -> Result<(), TrainError> {
        if lineage.run_id != self.lineage.run_id
            || lineage.parent != self.lineage.parent
            || lineage.attempt <= self.lineage.attempt
        {
            return Err(TrainError::Provenance(
                "new attempt must preserve the same run and parent and increase the attempt number",
            ));
        }
        self.lineage = lineage;
        Ok(())
    }

    /// Current safe model.
    pub fn model(&self) -> &Model {
        &self.model
    }
    /// Semantic matrix slices in the live optimiser, empty for an AdamW-only recipe.
    pub fn muon_layout(&self) -> &[crate::optim::MuonParent] {
        self.optimizer.muon_layout()
    }

    /// Current runtime training device.
    pub fn device(&self) -> &Device {
        &self.device
    }
    /// Current committed counters.
    pub fn progress(&self) -> &Progress {
        &self.progress
    }
    /// Dataset position of the next uncommitted micro-batch.
    pub fn cursor(&self) -> &C {
        &self.cursor
    }

    /// Execute until a local cap, source exhaustion, or a checked supervisor stop.
    /// An incomplete accumulation is discarded on cancellation/budget/time stop.
    /// At data exhaustion or if the next whole micro-batch would exceed the
    /// token cap, flush a nonempty accumulation with its true denominator.
    #[tracing::instrument(level = "info", skip_all, fields(run_id = %self.lineage.run_id, attempt = self.lineage.attempt), err)]
    pub fn run<S, V>(
        &mut self,
        source: &mut S,
        mut validation: Option<Validation<'_, V>>,
        checkpoint_root: &Path,
        hooks: &mut impl Hooks,
    ) -> Result<Outcome, TrainError>
    where
        S: BatchSource<Cursor = C>,
        V: BatchSource,
    {
        require_identity(&self.config, source)?;
        if self.config.validation.map(|c| c.data)
            != validation.as_ref().map(|v| v.source.identity())
        {
            return Err(TrainError::Provenance(
                "validation adapter and configured frozen validation split must match",
            ));
        }
        let clock = Clock {
            started: Instant::now(),
            previous_ms: self.progress.elapsed_ms,
        };
        self.progress.timing_mut();
        if self.needs_initial {
            let kind = CheckpointKind::Initial;
            self.progress.elapsed_ms = clock.elapsed()?;
            require_permit(hooks, Operation::Checkpoint(kind), &self.progress)?;
            self.save(checkpoint_root, kind, hooks)?;
            self.needs_initial = false;
        }
        let mut reason = self.train(source, validation.as_mut(), checkpoint_root, hooks, &clock)?;
        if matches!(
            reason,
            StopReason::StepLimit | StopReason::TokenLimit | StopReason::DataExhausted
        ) && let (Some(eval), Some(val)) = (self.config.validation, validation.as_mut())
            && self
                .last_validation
                .is_none_or(|last| last.step != self.progress.step)
            && let Some(stop) = self.validate(eval, val, source, checkpoint_root, hooks, &clock)?
        {
            reason = stop;
        }
        self.progress.elapsed_ms = clock.elapsed()?;
        let kind = CheckpointKind::Terminal { reason };
        require_permit(hooks, Operation::Checkpoint(kind), &self.progress)?;
        let checkpoint = self.save(checkpoint_root, kind, hooks)?;
        Ok(Outcome {
            reason,
            checkpoint,
            last_validation: self.last_validation,
            best_validation: self.best_validation,
        })
    }

    fn train<S: BatchSource<Cursor = C>, V: BatchSource>(
        &mut self,
        source: &mut S,
        mut validation: Option<&mut Validation<'_, V>>,
        root: &Path,
        hooks: &mut impl Hooks,
        clock: &Clock,
    ) -> Result<StopReason, TrainError> {
        loop {
            if let Some(reason) = self.local_stop(clock)? {
                return Ok(reason);
            }
            let (pending, tail_stop) = match self.collect(source, hooks, clock)? {
                Collection::Ready(pending, tail_stop) => (pending, tail_stop),
                Collection::Stopped(reason, forward_backward) => {
                    self.progress.discard(forward_backward)?;
                    return Ok(reason);
                }
            };
            self.progress.elapsed_ms = clock.elapsed()?;
            if let Control::Stop(reason) =
                hooks.authorize(Operation::OptimizerUpdate, &self.progress)?
            {
                self.progress.discard(pending.forward_backward_elapsed)?;
                return Ok(reason);
            }
            if clock.reached(self.config.limits.max_elapsed_ms)? {
                self.progress.discard(pending.forward_backward_elapsed)?;
                return Ok(StopReason::TimeLimit);
            }
            let step = self
                .progress
                .step
                .checked_next()
                .ok_or(TrainError::CounterOverflow)?;
            let next_valid = self.progress.valid_tokens.checked_add(pending.valid)?;
            let next_processed = self
                .progress
                .processed_tokens
                .checked_add(pending.processed)?;
            let next_raw = merged_bytes(
                self.progress.raw_bytes,
                pending.bytes,
                self.progress.step == OptimizerStep::ZERO,
            )?;
            let next_depth = pending
                .loop_count
                .map(|depth| {
                    self.progress
                        .loop_histogram
                        .get(&depth)
                        .copied()
                        .unwrap_or_default()
                        .checked_next()
                        .map(|count| (depth, count))
                        .ok_or(TrainError::CounterOverflow)
                })
                .transpose()?;
            let rate = self.next_rate()?;
            let rate_multiplier = rate.multiplier
                * self
                    .config
                    .stress
                    .map_or(1.0, |config| config.lr_multiplier);
            let loss = pending.sum_nll / pending.valid.get() as f64;
            let optimizer_started = Instant::now();
            let (model, stats) = self
                .optimizer
                .step(
                    &self.model,
                    pending.gradients,
                    pending.valid.get(),
                    self.config.max_grad_norm,
                    rate_multiplier,
                )
                .inspect_err(|error| {
                    if matches!(error, OptimError::Nonfinite(_)) {
                        self.report_stress_failure(
                            hooks,
                            step,
                            StressStatus::NonfiniteGradientOrUpdate,
                            Some(loss),
                            pending.activation,
                            None,
                        );
                    }
                })?;
            let optimizer_elapsed = optimizer_started.elapsed();
            let averaging_elapsed = if let Some(ema) = self.ema.as_mut() {
                let start = Instant::now();
                ema.commit(&model, step, next_valid).inspect_err(|_| {
                    self.report_stress_failure(
                        hooks,
                        step,
                        StressStatus::AveragingFailed,
                        Some(loss),
                        pending.activation,
                        Some(stats.gradients.norm_before_clip),
                    );
                })?;
                Some(start.elapsed())
            } else {
                None
            };
            let timing = self.progress.timing_mut();
            add_wall(
                &mut timing.forward_backward_ns,
                pending.forward_backward_elapsed,
            )?;
            add_wall(&mut timing.optimizer_ns, optimizer_elapsed)?;
            add_wall(
                &mut timing.muon_orthogonalization_ns,
                stats.muon_orthogonalization,
            )?;
            if let Some(elapsed) = averaging_elapsed {
                add_wall(&mut timing.averaging_ns, elapsed)?;
            }
            self.model = model;
            self.cursor = pending.cursor;
            self.progress.step = step;
            self.progress.valid_tokens = next_valid;
            self.progress.processed_tokens = next_processed;
            self.progress.raw_bytes = next_raw;
            self.progress.estimated_flops += pending.flops;
            if let Some((depth, count)) = next_depth {
                self.progress.loop_histogram.insert(depth, count);
            }
            for (&group, rate) in &stats.group_rates {
                *self.progress.integrated_log_decay.entry(group).or_default() +=
                    (-rate.delta).ln_1p();
            }
            let update_elapsed = pending.started.elapsed();
            self.progress.elapsed_ms = clock.elapsed()?;
            let stress = self
                .config
                .stress
                .zip(self.stress.as_mut())
                .map(|(cfg, state)| {
                    state.commit(cfg, step, loss, stats.gradients, pending.activation)
                });
            if step.get() == 1
                || step.get().is_multiple_of(self.config.log_every.get())
                || tail_stop.is_some()
            {
                let report = StepReport {
                    sum_nll: pending.sum_nll,
                    valid_tokens: pending.valid,
                    processed_tokens: pending.processed,
                    raw_bytes: pending.bytes,
                    cross_entropy: loss,
                    micro_batches: pending.batches,
                    partial: pending.partial_micro_batch
                        || pending.batches < self.config.accumulate_batches.get(),
                    loop_count: pending.loop_count,
                    rate,
                    optimizer: stats,
                    forward_backward_elapsed: pending.forward_backward_elapsed,
                    data_elapsed: pending.data_elapsed,
                    optimizer_elapsed,
                    averaging_elapsed,
                    update_elapsed,
                    tokens_per_second: pending.valid.get() as f64
                        / update_elapsed.as_secs_f64().max(1e-9),
                    estimated_flops: pending.flops,
                    diagnostics: pending.diagnostics.map(|sample| *sample),
                };
                hooks.report(Event::Step {
                    progress: &self.progress,
                    report: &report,
                    exposure: source.exposure(&self.cursor),
                })?;
            }
            if let Some(report) = &stress {
                hooks.report(Event::Stress {
                    progress: &self.progress,
                    report,
                })?;
            }
            if let Some(interval) = self.config.checkpoint_every
                && step.get().is_multiple_of(interval.get())
            {
                let kind = CheckpointKind::Periodic;
                if let Control::Stop(reason) =
                    hooks.authorize(Operation::Checkpoint(kind), &self.progress)?
                {
                    return Ok(reason);
                }
                self.save(root, kind, hooks)?;
            }
            if let (Some(eval), Some(val)) = (self.config.validation, validation.as_deref_mut())
                && step.get().is_multiple_of(eval.every_steps.get())
                && let Some(stop) = self.validate(eval, val, source, root, hooks, clock)?
            {
                return Ok(stop);
            }
            if let Some(reason) = tail_stop {
                return Ok(reason);
            }
        }
    }

    fn collect<S: BatchSource<Cursor = C>>(
        &mut self,
        source: &mut S,
        hooks: &mut impl Hooks,
        clock: &Clock,
    ) -> Result<Collection<C>, TrainError> {
        let loop_count = self.config.model.recurrence().map(|cfg| {
            let mut rng = ChaCha20Rng::seed_from_u64(self.config.seeds.depth);
            rng.set_stream(self.progress.step.get());
            cfg.sample_train_loops(&mut rng)
        });
        let step = self
            .progress
            .step
            .checked_next()
            .ok_or(TrainError::CounterOverflow)?;
        let want_diagnostics = self
            .config
            .diagnostics_every
            .is_some_and(|interval| step.get().is_multiple_of(interval.get()));
        let stress_activation = self.config.stress.is_some_and(|cfg| {
            want_diagnostics
                || cfg
                    .activation_every
                    .is_some_and(|interval| step.get().is_multiple_of(interval.get()))
        });
        let mut pending = Pending::new(self.cursor.clone(), loop_count);
        let mut stop = None;
        for i in 0..self.config.accumulate_batches.get() {
            self.progress.elapsed_ms = clock.elapsed()?;
            if clock.reached(self.config.limits.max_elapsed_ms)? {
                return Ok(Collection::Stopped(
                    StopReason::TimeLimit,
                    pending.forward_backward_elapsed,
                ));
            }
            if let Control::Stop(reason) = hooks.authorize(Operation::TrainBatch, &self.progress)? {
                return Ok(Collection::Stopped(
                    reason,
                    pending.forward_backward_elapsed,
                ));
            }
            let data_started = Instant::now();
            let batch = source.next(&pending.cursor).map_err(TrainError::Source)?;
            let elapsed = data_started.elapsed();
            pending.data_elapsed += elapsed;
            add_wall(&mut self.progress.timing_mut().data_ns, elapsed)?;
            let Some((batch, next)) = batch else {
                stop = Some(StopReason::DataExhausted);
                break;
            };
            check_transition(&pending.cursor, &next)?;
            let counts = batch.validate(&self.config.model, self.config.micro_batch_rows)?;
            let total = self
                .progress
                .valid_tokens
                .checked_add(pending.valid)?
                .checked_add(counts.valid)?;
            if self
                .config
                .limits
                .max_valid_tokens
                .is_some_and(|cap| total > cap)
            {
                stop = Some(StopReason::TokenLimit);
                break;
            }
            pending.partial_micro_batch |= (batch.rows as u64) < self.config.micro_batch_rows.get()
                || batch.sequence_len < self.config.model.shape().context_length;
            pending.flops += nominal_flops(
                &self.config.model,
                batch.sequence_len,
                counts.processed,
                loop_count,
            );
            let capture = want_diagnostics && i == 0;
            let ngram = if capture {
                NgramDiagnostics::new(&self.config.model)
                    .map(|mut sampler| {
                        sampler.observe(
                            &batch.input_ids,
                            &batch.position_ids,
                            &batch.segment_ids,
                            [batch.rows, batch.sequence_len],
                        )?;
                        Ok::<_, NgramDiagnosticsError>(sampler.finish())
                    })
                    .transpose()?
            } else {
                None
            };
            let forward_started = Instant::now();
            let tensors = batch.into_tensors(&self.device, loop_count);
            let capture_stress = stress_activation && i == 0;
            let capture_gates = capture_stress
                && (self.config.model.pre_norm() == PreNorm::Gated
                    || self.config.model.residual() == Residual::GatedBranches);
            let mut output = if capture || capture_gates {
                self.model.forward_with_diagnostics(tensors.input)
            } else {
                self.model.forward(tensors.input)
            }
            .inspect_err(|error| {
                if matches!(error, ModelError::GateDiagnostics) {
                    self.report_stress_failure(
                        hooks,
                        step,
                        StressStatus::InvalidActivationDiagnostics,
                        None,
                        pending.activation,
                        None,
                    );
                }
            })?;
            let finite = output.logits.clone().inner().is_finite().all().float();
            let max_logit = capture_stress.then(|| sampled_max_logit(&output));
            if capture_gates {
                pending.activation = ActivationSample::from_gates(&output);
            }
            if capture {
                let report = diagnostics(&mut output, ngram).inspect_err(|_| {
                    self.report_stress_failure(
                        hooks,
                        step,
                        StressStatus::InvalidActivationDiagnostics,
                        None,
                        pending.activation,
                        None,
                    );
                })?;
                pending.diagnostics = Some(Box::new(report));
            }
            let loss = masked_cross_entropy(output.logits, tensors.targets, tensors.mask)?;
            if loss.n_valid != counts.valid.get() {
                return Err(TrainError::Batch(
                    "host and device valid token counts differ",
                ));
            }
            let sum = loss.sum_nll.clone().inner();
            let values = if let Some(max) = max_logit {
                Tensor::cat(vec![sum, finite, max], 0).into_data()
            } else {
                Tensor::cat(vec![sum, finite], 0).into_data()
            };
            let [sum, finite, activation @ ..] = values
                .as_slice::<f32>()
                .map_err(|_| TrainError::Nonfinite("training loss dtype"))?
            else {
                return Err(TrainError::Batch("invalid training loss shape"));
            };
            if activation.len() != usize::from(capture_stress) {
                return Err(TrainError::Batch("invalid activation diagnostics shape"));
            }
            if let [max] = activation {
                pending.activation.max_abs_logit =
                    (*finite == 1.0 && max.is_finite()).then_some(f64::from(*max));
            }
            if !sum.is_finite() || *finite != 1.0 {
                self.report_stress_failure(
                    hooks,
                    step,
                    StressStatus::NonfiniteLossOrLogits,
                    None,
                    pending.activation,
                    None,
                );
                return Err(TrainError::Nonfinite("training logits or loss"));
            }
            let grads = GradientsParams::from_grads(loss.sum_nll.backward(), &self.model);
            stability::accumulate(&self.model, &mut pending.gradients, grads)?;
            pending.forward_backward_elapsed += forward_started.elapsed();
            pending.sum_nll += f64::from(*sum);
            pending.valid = pending.valid.checked_add(counts.valid)?;
            pending.processed = pending.processed.checked_add(counts.processed)?;
            pending.bytes = merged_bytes(pending.bytes, counts.raw_bytes, i == 0)?;
            pending.batches += 1;
            pending.cursor = next;
            if self.config.limits.max_valid_tokens == Some(total) {
                stop = Some(StopReason::TokenLimit);
                break;
            }
        }
        Ok(match (pending.batches, stop) {
            (0, Some(reason)) => Collection::Stopped(reason, Duration::ZERO),
            _ => Collection::Ready(pending, stop),
        })
    }

    fn report_stress_failure(
        &self,
        hooks: &mut impl Hooks,
        step: OptimizerStep,
        status: StressStatus,
        loss: Option<f64>,
        activation: ActivationSample,
        gradient_norm: Option<f64>,
    ) {
        if let Some((config, stress)) = self.config.stress.zip(self.stress.as_ref()) {
            let mut report = stress.fail(config, step, status, loss, activation);
            report.gradient_norm = gradient_norm;
            if let Err(error) = hooks.report(Event::Stress {
                progress: &self.progress,
                report: &report,
            }) {
                tracing::error!(
                    run_id = %self.lineage.run_id,
                    job_id = %self.lineage.job_id,
                    step = step.get(),
                    %error,
                    "could not report stress failure"
                );
            }
        }
    }

    fn validate<V: BatchSource>(
        &mut self,
        cfg: ValidationConfig,
        validation: &mut Validation<'_, V>,
        source: &impl BatchSource<Cursor = C>,
        root: &Path,
        hooks: &mut impl Hooks,
        clock: &Clock,
    ) -> Result<Option<StopReason>, TrainError> {
        let options = EvaluationOptions {
            max_batches: cfg.max_batches,
            max_rows: self.config.micro_batch_rows,
            loop_count: cfg.loop_count,
        };
        let started = Instant::now();
        let mut outside_evaluation = Duration::ZERO;
        let result = evaluation::evaluate(
            &self.model,
            &self.device,
            validation.source,
            validation.start,
            options,
            || {
                self.progress.elapsed_ms = clock.elapsed()?;
                if clock.reached(self.config.limits.max_elapsed_ms)? {
                    return Ok(Control::Stop(StopReason::TimeLimit));
                }
                let permit_started = Instant::now();
                let permit = hooks.authorize(Operation::Evaluate, &self.progress)?;
                outside_evaluation += permit_started.elapsed();
                Ok(permit)
            },
        )?;
        add_wall(
            &mut self.progress.timing_mut().validation_ns,
            started.elapsed() - outside_evaluation,
        )?;
        let report = match result {
            EvaluationOutcome::Complete(report) => report,
            EvaluationOutcome::Stopped(reason) => return Ok(Some(reason)),
        };
        let current = ValidationAtStep {
            step: self.progress.step,
            report,
        };
        if let Some(best) = self.best_validation
            && (best.report.valid_tokens != report.valid_tokens
                || best.report.processed_tokens != report.processed_tokens
                || best.report.batches != report.batches
                || best.report.exhausted != report.exhausted
                || best.report.raw_bytes != report.raw_bytes
                || (best.report.raw_coverage.is_some()
                    && best.report.raw_coverage != report.raw_coverage))
        {
            return Err(TrainError::Provenance(
                "held-out evaluation coverage changed within this run",
            ));
        }
        self.progress.elapsed_ms = clock.elapsed()?;
        hooks.report(Event::Validation {
            progress: &self.progress,
            report: &report,
            exposure: source.exposure(&self.cursor),
        })?;
        self.last_validation = Some(current);
        if self
            .best_validation
            .is_none_or(|best| current.report.cross_entropy < best.report.cross_entropy)
        {
            let kind = CheckpointKind::Best;
            if let Control::Stop(reason) =
                hooks.authorize(Operation::Checkpoint(kind), &self.progress)?
            {
                return Ok(Some(reason));
            }
            self.best_validation = Some(current);
            self.save(root, kind, hooks)?;
        }
        Ok(None)
    }

    fn local_stop(&self, clock: &Clock) -> Result<Option<StopReason>, TrainError> {
        if self.progress.step >= self.config.limits.max_steps {
            return Ok(Some(StopReason::StepLimit));
        }
        if self
            .config
            .limits
            .max_valid_tokens
            .is_some_and(|cap| self.progress.valid_tokens >= cap)
        {
            return Ok(Some(StopReason::TokenLimit));
        }
        if clock.reached(self.config.limits.max_elapsed_ms)? {
            return Ok(Some(StopReason::TimeLimit));
        }
        Ok(None)
    }

    fn next_rate(&self) -> Result<ScheduledRate, TrainError> {
        let step = self
            .progress
            .step
            .checked_since(self.schedule_origin)
            .ok_or(TrainError::CounterOverflow)?;
        Ok(self.config.schedule.at(OptimizerStep::new(step))?)
    }

    fn save(
        &self,
        root: &Path,
        kind: CheckpointKind,
        hooks: &mut impl Hooks,
    ) -> Result<Published, TrainError> {
        let metadata = Metadata {
            stage: Stage::Pretrain,
            kind,
            lineage: self.lineage,
            model: self.config.model.clone(),
            recipe_digest: self.config.digest()?,
            data: self.config.data,
            precision: self.config.precision,
            step: self.progress.step,
        };
        let snapshot = Snapshot {
            config: self.config.clone(),
            progress: self.progress.clone(),
            cursor: &self.cursor,
            schedule_origin: self.schedule_origin,
            next_rate: self.next_rate()?,
            last_validation: self.last_validation,
            best_validation: self.best_validation,
            stress: self.stress.as_ref(),
        };
        let published = checkpoint::publish_pretrain(
            root,
            metadata,
            &self.model,
            &self.optimizer,
            &snapshot,
            self.ema.as_ref(),
        )?;
        hooks.report(Event::Checkpoint(&published))?;
        Ok(published)
    }
}

struct Clock {
    started: Instant,
    previous_ms: u64,
}

impl Clock {
    fn elapsed(&self) -> Result<u64, TrainError> {
        let ms = u64::try_from(self.started.elapsed().as_millis())
            .map_err(|_| TrainError::CounterOverflow)?;
        self.previous_ms
            .checked_add(ms)
            .ok_or(TrainError::CounterOverflow)
    }

    fn reached(&self, limit: Option<NonZeroU64>) -> Result<bool, TrainError> {
        Ok(limit.is_some_and(|limit| self.elapsed().is_ok_and(|ms| ms >= limit.get())))
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "Do not allocate the common successful accumulation"
)]
enum Collection<C> {
    Ready(Pending<C>, Option<StopReason>),
    Stopped(StopReason, Duration),
}

struct Pending<C> {
    cursor: C,
    gradients: GradientsParams,
    valid: TokenCount,
    processed: TokenCount,
    bytes: Option<u64>,
    sum_nll: f64,
    flops: f64,
    batches: u64,
    loop_count: Option<u32>,
    diagnostics: Option<Box<Diagnostics>>,
    activation: ActivationSample,
    partial_micro_batch: bool,
    forward_backward_elapsed: Duration,
    data_elapsed: Duration,
    started: Instant,
}

impl<C> Pending<C> {
    fn new(cursor: C, loop_count: Option<u32>) -> Self {
        Self {
            cursor,
            gradients: GradientsParams::new(),
            valid: TokenCount::ZERO,
            processed: TokenCount::ZERO,
            bytes: None,
            sum_nll: 0.0,
            flops: 0.0,
            batches: 0,
            loop_count,
            diagnostics: None,
            activation: ActivationSample::default(),
            partial_micro_batch: false,
            forward_backward_elapsed: Duration::ZERO,
            data_elapsed: Duration::ZERO,
            started: Instant::now(),
        }
    }
}

fn add_wall(total_ns: &mut u64, elapsed: Duration) -> Result<(), TrainError> {
    let ns = u64::try_from(elapsed.as_nanos()).map_err(|_| TrainError::CounterOverflow)?;
    *total_ns = total_ns
        .checked_add(ns)
        .ok_or(TrainError::CounterOverflow)?;
    Ok(())
}

fn load_snapshot<C: DeserializeOwned>(
    path: &Path,
    hooks: &mut impl Hooks,
) -> Result<(Manifest, Snapshot<C>), TrainError> {
    require_permit(hooks, Operation::Restore, &Progress::default())?;
    let manifest = checkpoint::verify(path)?;
    let snapshot: Snapshot<C> = checkpoint::read_state(path)?;
    snapshot.config.validate()?;
    let info = &manifest.metadata;
    let progress = &snapshot.progress;
    let relative = progress
        .step
        .checked_since(snapshot.schedule_origin)
        .ok_or(TrainError::Provenance(
            "schedule origin after committed step",
        ))?;
    let expected_rate = snapshot.config.schedule.at(OptimizerStep::new(relative))?;
    let depth_sum = progress
        .loop_histogram
        .values()
        .try_fold(OptimizerStep::ZERO, |s, n| s.checked_add(n.get()));
    let depth_valid = match snapshot.config.model.recurrence() {
        None => progress.loop_histogram.is_empty(),
        Some(r) => {
            depth_sum == Some(progress.step)
                && progress.loop_histogram.iter().all(|(&n, &count)| {
                    let allowed = match r.training_loops() {
                        lillm_core::config::TrainingLoops::Fixed { train_loops } => {
                            n == train_loops
                        }
                        lillm_core::config::TrainingLoops::Variable { variable_loops: v } => {
                            (v.min..=v.max).contains(&n)
                        }
                    };
                    allowed && count != OptimizerStep::ZERO
                })
        }
    };
    if info.stage != Stage::Pretrain
        || info.model != snapshot.config.model
        || info.step != progress.step
        || info.precision != snapshot.config.precision
        || info.data != snapshot.config.data
        || info.recipe_digest != snapshot.config.digest()?
        || manifest.optimizer != snapshot.config.optimizer
        || expected_rate != snapshot.next_rate
        || !depth_valid
        || match (snapshot.config.stress, &snapshot.stress) {
            (None, None) => false,
            (Some(config), Some(state)) => !state.is_valid(config, progress.step),
            _ => true,
        }
        || progress.processed_tokens < progress.valid_tokens
        || progress.valid_tokens.get() < progress.step.get()
        || progress.step > snapshot.config.limits.max_steps
        || snapshot
            .config
            .limits
            .max_valid_tokens
            .is_some_and(|cap| progress.valid_tokens > cap)
        || !progress.estimated_flops.is_finite()
        || progress.estimated_flops < 0.0
        || progress
            .timing
            .is_some_and(|timing| timing.measured_from_step > progress.step.get())
        || progress
            .integrated_log_decay
            .values()
            .any(|x| !x.is_finite() || *x > 0.0)
        || [snapshot.best_validation, snapshot.last_validation]
            .into_iter()
            .flatten()
            .any(|eval| {
                eval.step > progress.step
                    || eval.report.valid_tokens == TokenCount::ZERO
                    || !eval.report.cross_entropy.is_finite()
            })
    {
        return Err(TrainError::Provenance(
            "checkpoint state is inconsistent with its manifest or scheduler",
        ));
    }
    Ok((manifest, snapshot))
}

fn require_identity<S: BatchSource>(config: &TrainConfig, source: &S) -> Result<(), TrainError> {
    if config.data != source.identity() {
        return Err(TrainError::Provenance(
            "training split or tokenizer digest changed",
        ));
    }
    Ok(())
}

fn require_permit(
    hooks: &mut impl Hooks,
    operation: Operation,
    progress: &Progress,
) -> Result<(), TrainError> {
    match hooks.authorize(operation, progress)? {
        Control::Continue => Ok(()),
        Control::Stop(reason) => Err(TrainError::Denied { operation, reason }),
    }
}

fn merged_bytes(
    prev: Option<u64>,
    current: Option<u64>,
    first: bool,
) -> Result<Option<u64>, TrainError> {
    if first {
        return Ok(current);
    }
    prev.zip(current)
        .map(|(a, b)| a.checked_add(b).ok_or(TrainError::CounterOverflow))
        .transpose()
}

// Use the runtime sampled depth, not the maximum-depth profile estimate.
fn nominal_flops(
    cfg: &ModelConfig,
    positions: usize,
    tokens: TokenCount,
    loops: Option<u32>,
) -> f64 {
    let depth = cfg
        .recurrence()
        .zip(loops)
        .map_or(cfg.shape().n_layers, |(cfg, loops)| {
            cfg.prelude_layers + cfg.core_layers * loops + cfg.coda_layers
        });
    let (matmul, attention) = training_flops(cfg, tokens.get(), positions, depth);
    matmul + attention
}

fn sampled_max_logit(output: &ForwardOutput) -> Tensor<1> {
    let [rows, tokens, vocab] = output.logits.dims();
    output
        .logits
        .clone()
        .inner()
        .slice([0..rows.min(2), 0..tokens.min(8), 0..vocab.min(16)])
        .abs()
        .max()
}

fn diagnostics(
    output: &mut ForwardOutput,
    ngram: Option<NgramReport>,
) -> Result<Diagnostics, TrainError> {
    let mut values = Vec::with_capacity(1 + 2 * output.loop_deltas.len());
    values.push(output.logits.clone().inner().square().mean().sqrt());
    for delta in &output.loop_deltas {
        values.push(delta.rel_l2_delta.clone().inner());
        values.push(delta.cosine.clone().inner());
    }
    let values = Tensor::cat(values, 0).into_data();
    let values = values
        .as_slice::<f32>()
        .map_err(|_| TrainError::Nonfinite("activation diagnostics dtype"))?;
    if values.iter().any(|n| !n.is_finite()) {
        return Err(TrainError::Nonfinite("activation diagnostics"));
    }
    let loop_deltas = output
        .loop_deltas
        .iter()
        .zip(values[1..].as_chunks::<2>().0)
        .map(|(delta, pair)| (delta.iteration, pair[0], pair[1]))
        .collect();
    Ok(Diagnostics {
        logit_rms: f64::from(values[0]),
        loop_deltas,
        gate_summaries: std::mem::take(&mut output.gate_summaries),
        residual_gate_summaries: std::mem::take(&mut output.residual_gate_summaries),
        ngram,
    })
}

#[cfg(test)]
#[path = "pretrain/timing_tests.rs"]
mod timing_tests;
