//! Typed payload contracts, one struct per [`EventKind`](super::EventKind).
//!
//! All fields are unit-suffixed. Optional readings (`Option<f64>` and friends)
//! serialise to `null` and mean *unavailable*; they are never `0` or NaN.

use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// One entry of a per-parameter-group scalar (learning rate, weight decay, …).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupValue {
    /// Optimiser group name (for example `embeddings`, `matrices`, `scalars`).
    pub group: String,
    /// Value of the scalar for that group.
    pub value: f64,
}

/// Histogram of a gradient or activation statistic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Histogram {
    /// Bin edges, `counts.len() + 1` ascending values.
    pub bin_edges: Vec<f64>,
    /// Number of observations per bin.
    pub counts: Vec<u64>,
}

/// State change between two recurrent iterations of the shared core block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IterationDelta {
    /// Iteration index starting at 1.
    pub iteration: u32,
    /// Relative L2 change of the residual state,
    /// `‖h_t − h_{t−1}‖₂ / (‖h_{t−1}‖₂ + ε)`, evaluated over valid positions.
    pub rel_l2_delta: f64,
    /// Cosine similarity `⟨h_t, h_{t−1}⟩ / (‖h_t‖₂ ‖h_{t−1}‖₂ + ε)`.
    pub cosine: f64,
}

/// Logical placement of one inspected block. A repeated block retains its
/// physical index but receives a distinct iteration number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticLayer {
    /// Index in the shared parameter stack.
    pub physical_block: usize,
    /// Logical application of a recurrent block; zero outside the core.
    pub iteration: u32,
}

/// Distribution of sampled read probabilities or residual write scales.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GateStatistics {
    /// Number of sampled entries.
    pub samples: usize,
    /// Empirical fifth percentile.
    pub p05: f64,
    /// Empirical median.
    pub p50: f64,
    /// Empirical 95th percentile.
    pub p95: f64,
    /// Fraction in the lowest or highest 1% of the gate's output range.
    pub saturation_fraction: f64,
    /// RMS of the sampled gated activation.
    pub activation_rms: f64,
}

/// Attention and MLP pre-normalisation gate statistics for one application.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GateLayerDiagnostics {
    /// Shared parameter and logical iteration indices.
    pub layer: DiagnosticLayer,
    /// Gate immediately upstream of attention.
    pub attention: GateStatistics,
    /// Gate immediately upstream of the MLP.
    pub mlp: GateStatistics,
}

/// Read and write telemetry for a single widened residual branch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResidualBranchDiagnostics {
    /// Zero-based index of the branch.
    pub branch: usize,
    /// Elementwise read gate in `[0,1]`, with RMS before the branch mean.
    pub read: GateStatistics,
    /// Scalar write scale in `[0,2]`, with RMS of the actual residual update.
    pub write: GateStatistics,
}

/// All widened branches for both sublayers of one logical application.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualLayerDiagnostics {
    /// Physical block and recurrent iteration indices.
    pub layer: DiagnosticLayer,
    /// Per-branch attention gates, in branch order.
    pub attention: Vec<ResidualBranchDiagnostics>,
    /// Per-branch MLP gates, in branch order.
    pub mlp: Vec<ResidualBranchDiagnostics>,
}

/// Stable hash algorithm recorded in hashed-memory diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NgramHashKind {
    /// Fixed-width 64-bit FNV-1a.
    Fnv1a64,
}

/// Access counts for one order within a bounded training sample.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NgramOrderDiagnostics {
    /// Bigram or trigram.
    pub order: u8,
    /// Usable buckets, excluding row zero.
    pub buckets: u32,
    /// Number of valid lookups, including repeated keys.
    pub valid_hits: u64,
    /// Slots masked because of padding, a boundary or short history.
    pub masked_hits: u64,
    /// Distinct valid n-gram keys, excluding repetitions.
    pub distinct_ngrams: u64,
    /// Number of nonzero buckets accessed.
    pub occupied_buckets: u64,
    /// Distinct keys minus occupied buckets.
    pub collision_keys: u64,
    /// Nonzero bucket ID and access count, ordered by bucket.
    pub bucket_hits: Vec<(u32, u64)>,
}

/// Hash settings and a bounded sample. This event stores no token sequences.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NgramDiagnosticsPayload {
    /// Stable hash algorithm.
    pub hash_algorithm: NgramHashKind,
    /// Version of byte framing and bucket mapping.
    pub hash_version: u32,
    /// Fixed seed of the hash.
    pub seed: u64,
    /// Width of one table row.
    pub width: usize,
    /// Maximum sampled input positions.
    pub sample_limit: usize,
    /// Actual positions sampled, including padding.
    pub sampled_positions: usize,
    /// Each enabled order in concatenation order.
    pub orders: Vec<NgramOrderDiagnostics>,
}

/// Sampled activation telemetry. Legacy writers may omit these fields and
/// keep any other diagnostics in the event's lossless payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActivationSummaryPayload {
    /// Update on which activations were sampled.
    pub optimizer_step: Option<u64>,
    /// RMS of the complete logits tensor before loss masking.
    pub logit_rms: Option<f64>,
    /// Per-logical-block statistics, absent for standard RMSNorm or old runs.
    pub gate_summaries: Option<Vec<GateLayerDiagnostics>>,
    /// Residual read/write statistics, absent for standard residuals or old runs.
    pub residual_gate_summaries: Option<Vec<ResidualLayerDiagnostics>>,
    /// Bounded hashed-memory traffic and collision counts, absent when disabled.
    pub ngram: Option<NgramDiagnosticsPayload>,
}

/// Checkpoint lineage of a resumed attempt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lineage {
    /// Run the parent attempt belonged to.
    pub parent_run_id: Uuid,
    /// Checkpoint the attempt was resumed from.
    pub checkpoint_id: Uuid,
    /// Stage name the checkpoint belongs to (for example `pretrain`).
    pub stage: String,
}

/// Phase transition of a run or attempt: `started | completed | failed |
/// cancelled | budget_stopped | interrupted`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LifecyclePayload {
    /// Phase name (free text so that new phases remain readable).
    pub phase: String,
    /// Human-readable detail.
    pub message: Option<String>,
    /// SHA-256 of the resolved configuration.
    pub config_digest: Option<String>,
    /// Git revision the worker was built from.
    pub git_revision: Option<String>,
    /// Whether the working tree had uncommitted changes.
    pub git_dirty: Option<bool>,
    /// Base random seed of the attempt.
    pub seed: Option<u64>,
    /// Checkpoint lineage when the attempt resumed from a checkpoint.
    pub lineage: Option<Lineage>,
    /// Free-form provenance (tool versions, host, …).
    pub provenance: Option<serde_json::Value>,
}

impl LifecyclePayload {
    /// Lifecycle event carrying only a phase.
    pub fn new(phase: impl Into<String>) -> Self {
        Self {
            phase: phase.into(),
            message: None,
            config_digest: None,
            git_revision: None,
            git_dirty: None,
            seed: None,
            lineage: None,
            provenance: None,
        }
    }
}

/// One optimiser step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainStepPayload {
    /// Optimiser step index.
    pub optimizer_step: u64,
    /// Micro step (gradient accumulation) within the optimiser step.
    pub micro_step: Option<u64>,
    /// Number of recurrent iterations executed (`R`), fixed or sampled.
    pub loop_count: Option<u32>,
    /// Target tokens that contribute to the loss.
    pub valid_tokens: u64,
    /// Padding tokens in the batch.
    pub padded_tokens: u64,
    /// Non-padding tokens processed.
    pub processed_tokens: u64,
    /// Cumulative tokens processed by the attempt.
    pub total_tokens: u64,
    /// Training cross-entropy in nats per token,
    /// `−Σ log p(y_t | y_<t) / valid_tokens`.
    pub train_ce_nats: f64,
    /// Learning rate per optimiser group.
    pub lr: Vec<GroupValue>,
    /// Weight decay per optimiser group.
    pub weight_decay: Vec<GroupValue>,
    /// Global gradient L2 norm before clipping.
    pub grad_norm_before_clip: Option<f64>,
    /// Global gradient L2 norm after clipping.
    pub grad_norm_after_clip: Option<f64>,
    /// L2 norm of the parameter update of this step.
    pub update_norm: Option<f64>,
    /// Global L2 norm of all parameters.
    pub param_norm: Option<f64>,
    /// Valid loss-bearing tokens divided by full step wall seconds.
    pub tokens_per_s: Option<f64>,
    /// Wall-clock duration of the step.
    pub step_wall_ms: Option<u64>,
    /// Time spent in device kernels (model forward/backward, optimiser).
    pub compute_ms: Option<u64>,
    /// Time spent in the optimiser update.
    pub optimizer_ms: Option<u64>,
    /// Host time inside Muon orthogonalisation, a subset of optimiser time.
    pub muon_orthogonalization_ms: Option<u64>,
    /// Host critical-path data fetch, excluding the budget grant wait.
    pub data_ms: Option<u64>,
    /// Host critical-path forward/backward interval, not GPU kernel time.
    pub forward_backward_host_ms: Option<u64>,
    /// Host time for optional detached weight averaging.
    pub averaging_ms: Option<u64>,
    /// Remainder of step wall after data, forward/backward, optimiser and averaging host intervals.
    pub unclassified_step_ms: Option<u64>,
    /// Wall (whole-machine) electrical energy of the step.
    pub wall_joules: Option<u64>,
    /// Board (GPU) electrical energy of the step.
    pub gpu_joules: Option<u64>,
    /// Electricity cost of the step in micro-euros (1e-6 EUR), exact integer.
    pub cost_micro_eur: Option<u64>,
    /// Estimated FLOPs of the step under the documented assumptions.
    pub estimated_flops: Option<f64>,
    /// Fraction of dense peak FLOPs/s, absent without qualified device and precision.
    pub estimated_mfu: Option<f64>,
    /// Why an MFU estimate could not be calculated, absent for legacy steps.
    pub mfu_unavailable: Option<MfuUnavailableReason>,
    /// Dense reference peak in FLOPs/s used for the estimate.
    pub mfu_peak_flops_per_second: Option<u64>,
    /// Primary source for the precision-specific dense peak.
    pub mfu_peak_source: Option<String>,
    /// Whether the estimate exceeded the documented peak, not clamped.
    pub mfu_exceeds_peak: Option<bool>,
    /// Peak device memory allocated during the step.
    pub peak_vram_bytes: Option<u64>,
    /// Energy source used for this step (`measured`, `estimate`, …).
    pub elapsed_energy_source: Option<String>,
    /// Exact committed source exposure, absent for legacy or unattested sources.
    pub exposure: Option<TrainingExposure>,
}

/// Why a step lacks a model FLOP utilisation estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MfuUnavailableReason {
    /// No independently qualified dense hardware/precision peak.
    UnqualifiedPeak,
    /// No positive elapsed window.
    EmptyWindow,
    /// Invalid or absent model FLOP numerator.
    InvalidFlops,
}

/// Cumulative training source exposure. Raw positions exclude BOS and EOS.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingExposure {
    /// Digest of the eligible training shards.
    pub shards_sha256: String,
    /// Eligible source documents.
    pub eligible_documents: u64,
    /// Eligible raw next-token positions.
    pub eligible_raw_targets: u64,
    /// Eligible original UTF-8 bytes.
    pub eligible_raw_bytes: u64,
    /// Source documents entered at least once.
    pub distinct_documents: u64,
    /// Raw next-token positions counted once.
    pub unique_raw_targets: u64,
    /// Original bytes counted once.
    pub unique_raw_bytes: Option<u64>,
    /// Raw next-token positions counted across all passes.
    pub raw_target_exposures: u64,
    /// Original bytes counted across all passes.
    pub raw_byte_exposures: Option<u64>,
    /// Positions from passes after the first.
    pub repeated_raw_targets: u64,
    /// Raw target exposures divided by eligible raw targets.
    pub effective_token_epochs: f64,
    /// Zero-based epoch at the next cursor.
    pub epoch: usize,
    /// Raw positions already consumed in that epoch.
    pub epoch_raw_targets: u64,
    /// Documents entered so far in that epoch.
    pub epoch_documents: u64,
    /// Realised counts in train-only bucket order.
    pub buckets: Vec<ExposureBucket>,
    /// Number of curriculum buckets open at the next selection.
    pub open_buckets: Option<u8>,
    /// Whether curriculum selects uniformly from remaining documents.
    pub curriculum_uniform: Option<bool>,
}

/// Committed source coverage in one frozen difficulty bucket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExposureBucket {
    /// Document starts across counted passes.
    pub documents_started: u64,
    /// Raw next-token positions across counted passes.
    pub raw_targets: u64,
}

/// Aggregate over a window of consecutive optimiser steps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainAggregatePayload {
    /// Number of steps in the window.
    pub window_steps: u64,
    /// Arithmetic mean of `train_ce_nats` over the window.
    pub mean_ce_nats: f64,
    /// Mean gradient norm before clipping.
    pub mean_grad_norm: Option<f64>,
    /// Maximum gradient norm before clipping.
    pub max_grad_norm: Option<f64>,
    /// Mean throughput over the window.
    pub mean_tokens_per_s: Option<f64>,
    /// Steps with a non-finite loss or gradient.
    pub nonfinite_steps: u64,
    /// Steps whose gradient was clipped.
    pub clipped_steps: u64,
}

/// Denominator policy for a digest of raw bytes actually scored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ByteCoveragePolicy {
    /// Ordered, loss-selected natural target bytes. Synthetic controls are excluded.
    ScoredNaturalTargetsV1,
}

/// Proof of the exact raw byte coverage of one held-out observation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RawEvaluationCoverage {
    /// SHA-256 of the policy domain, immutable split identity and scored bytes.
    pub sha256: String,
    /// Policy applied to the held-out target stream.
    pub policy: ByteCoveragePolicy,
}

/// Cumulative committed training work at an in-run validation observation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvaluationTrainingProgress {
    /// Cumulative valid loss-bearing training tokens, excluding rolled-back work.
    pub valid_tokens: u64,
    /// Estimated model forward/backward FLOPs at the actual packed dimensions.
    pub estimated_model_flops: f64,
}

/// Whether one fixed-batch stress update reached the optimiser commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StressStatus {
    /// The update and its diagnostics are finite.
    Committed,
    /// Loss or logits are nonfinite; no update committed.
    NonfiniteLossOrLogits,
    /// Nonfinite gradient, parameter, optimiser state or update.
    NonfiniteGradientOrUpdate,
    /// EMA rejected the proposed update.
    AveragingFailed,
    /// A captured activation diagnostic did not yield valid numbers.
    InvalidActivationDiagnostics,
}

/// Fixed-batch stress evidence, including attempted but uncommitted updates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StressPayload {
    /// One-based candidate optimiser step.
    pub attempted_step: u64,
    /// Commit or failure result.
    pub status: StressStatus,
    /// Constant factor on scheduled LR.
    pub lr_multiplier: f64,
    /// Token-average loss in nats, if calculable.
    pub loss_nats: Option<f64>,
    /// Number of prior observations in the rolling comparison window.
    pub loss_reference_samples: usize,
    /// Median previous loss in nats, if the sample minimum is met.
    pub loss_median_nats: Option<f64>,
    /// Whether this loss exceeds the predeclared median ratio.
    pub loss_spike: Option<bool>,
    /// Cumulative count of committed losses crossing the threshold.
    pub loss_spikes: u64,
    /// Global pre-clip gradient L2 after normalisation by valid targets.
    pub gradient_norm: Option<f64>,
    /// Committed gradient norms in the bounded window.
    pub gradient_samples: usize,
    /// Cumulative count of committed updates subject to clipping.
    pub gradient_clipped: u64,
    /// Nearest-rank median, absent for small samples.
    pub gradient_p50: Option<f64>,
    /// Nearest-rank 95th percentile, absent for small samples.
    pub gradient_p95: Option<f64>,
    /// Maximum absolute sampled internal activation, if captured.
    pub max_abs_activation: Option<f64>,
    /// Maximum absolute sampled logit, if captured.
    pub max_abs_logit: Option<f64>,
    /// Number of sampled gate values.
    pub gate_samples: usize,
    /// Count of sampled gate values at or beyond the 1% and 99% thresholds.
    pub gate_saturated: usize,
    /// Saturated count divided by sample count, null when no gates were sampled.
    pub gate_saturation_fraction: Option<f64>,
}

/// Retention evaluation before or after an adaptation run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetentionPhase {
    /// Frozen starting checkpoint, before the first update.
    Unchanged,
    /// Policy after the committed adaptation updates.
    Trained,
}

/// Additional evidence for verifying a retention BPB cut.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetentionEvidence {
    /// Relative to the shared starting checkpoint.
    pub phase: RetentionPhase,
    /// Sum of natural-target NLLs in nats, excluding controls.
    pub text_sum_nll: Option<f64>,
    /// Declared inference repeats, absent for dense models.
    pub loop_count: Option<u32>,
}

/// Evaluation on one split at a given step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationPayload {
    /// Optimiser step the evaluation ran at.
    pub optimizer_step: u64,
    /// Split name (`validation`, `test`, …).
    pub split: String,
    /// Cross-entropy in nats per token.
    pub ce_nats: f64,
    /// `exp(ce_nats)`; `None` when it overflows or is undefined.
    pub perplexity: Option<f64>,
    /// Natural target NLL divided by `ln 2 × raw_bytes`, excluding synthetic controls.
    pub bpb: Option<f64>,
    /// Tokens that contribute to the loss.
    pub n_valid_tokens: u64,
    /// Raw UTF-8 bytes of the evaluated text.
    pub raw_bytes: Option<u64>,
    /// Proof of which natural target bytes contributed to BPB, absent in legacy logs.
    pub raw_coverage: Option<RawEvaluationCoverage>,
    /// Same-corpus retention evidence for supported adaptation stages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retention: Option<RetentionEvidence>,
    /// Committed training work at the evaluation, absent on standalone eval jobs.
    pub training_progress: Option<EvaluationTrainingProgress>,
    /// Committed training source exposure at this evaluation boundary.
    pub exposure: Option<TrainingExposure>,
    /// Number of evaluated documents.
    pub documents: Option<u64>,
    /// Share of the split that was evaluated, in percent.
    pub coverage_pct: Option<f64>,
    /// Evaluation throughput.
    pub samples_per_second: Option<f64>,
}

/// One generated text sample.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplePayload {
    /// Optimiser step the sample was generated at.
    pub optimizer_step: u64,
    /// Prompt text.
    pub prompt: String,
    /// Prompt token identifiers.
    pub prompt_token_ids: Vec<u32>,
    /// Generated text.
    pub generated: String,
    /// Generated token identifiers.
    pub generated_token_ids: Vec<u32>,
    /// Sampling seed.
    pub seed: u64,
    /// Sampling temperature.
    pub temperature: f64,
    /// Top-k cutoff.
    pub top_k: Option<u32>,
    /// Top-p (nucleus) cutoff.
    pub top_p: Option<f64>,
    /// Recurrent iterations used for generation.
    pub loop_count: Option<u32>,
    /// Why generation stopped (`eos`, `length`, `stop_sequence`, …).
    pub stop_reason: String,
    /// Mean token log-probability of the generated tokens.
    pub logprob_mean: Option<f64>,
}

/// Gradient statistics of one optimiser group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GradientSummaryPayload {
    /// Optimiser step the statistics describe.
    pub optimizer_step: u64,
    /// Optimiser group name.
    pub group: String,
    /// L2 norm of the group's gradients.
    pub grad_norm: Option<f64>,
    /// Largest absolute gradient.
    pub grad_max_abs: Option<f64>,
    /// Number of non-finite gradient entries.
    pub nonfinite_count: u64,
    /// Largest absolute activation in the group's outputs.
    pub activation_max_abs: Option<f64>,
    /// Gradient magnitude histogram.
    pub histogram: Option<Histogram>,
}

/// Checkpoint written to disk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointPayload {
    /// Identifier of the checkpoint directory.
    pub checkpoint_id: Uuid,
    /// Optimiser step captured.
    pub optimizer_step: u64,
    /// `initial | periodic | best | final | budget_stop`.
    pub kind: String,
    /// Digest of the checkpoint contents.
    pub path_digest: String,
    /// Total size on disk.
    pub bytes: u64,
    /// Time spent writing the checkpoint.
    pub duration_ms: u64,
    /// Whether the checkpoint was reloaded and verified after writing.
    pub resume_verified: bool,
}

/// Failure of a run, job or component.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FailurePayload {
    /// Whether the failure ends the run or job.
    pub fatal: bool,
    /// Stable machine-readable code (`OOM`, `CUDA_ERROR`, `DATA_CORRUPT`, …).
    pub code: String,
    /// Human-readable message.
    pub message: String,
    /// Documents involved, when the failure is data-related.
    pub document_ids: Option<Vec<String>>,
    /// Free-form detail (stack, stderr tail, …).
    pub detail: Option<serde_json::Value>,
}

/// Statistics of one post-training rollout group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RolloutSummaryPayload {
    /// Post-training method (`grpo`, `dpo`, …).
    pub method: String,
    /// Identifier of the prompt the group was generated for.
    pub prompt_id: String,
    /// Number of completions in the group.
    pub group_size: u32,
    /// Mean reward of the group.
    pub reward_mean: f64,
    /// Population standard deviation of the reward.
    pub reward_std: f64,
    /// Share of completions that reached the target.
    pub success_rate: f64,
    /// Mean completion length.
    pub mean_length_tokens: f64,
    /// Whether every completion had the same reward (no learning signal).
    pub zero_variance: bool,
    /// Completions rejected as invalid.
    pub invalid_completions: u32,
}

/// Throughput and energy benchmark of a fixed workload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkPayload {
    /// Benchmark name.
    pub name: String,
    /// Throughput.
    pub tokens_per_s: f64,
    /// Mean step duration.
    pub step_ms: f64,
    /// Micro batch size.
    pub micro_batch: u32,
    /// Sequence length.
    pub seq_len: u32,
    /// Peak device memory.
    pub peak_vram_bytes: Option<u64>,
    /// Board electrical energy of the benchmark.
    pub gpu_joules: Option<u64>,
    /// Wall electrical energy of the benchmark.
    pub wall_joules: Option<u64>,
    /// Board joules per million tokens.
    pub joules_per_million_tokens: Option<f64>,
    /// Device identifier.
    pub device: String,
    /// Numeric precision (`bf16`, `fp32`, …).
    pub precision: String,
}

/// Scalar post-training metrics at a step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostTrainMetricsPayload {
    /// Post-training method.
    pub method: String,
    /// Optimiser step the metrics describe.
    pub optimizer_step: u64,
    /// Named metrics (accuracy, KL, reward, …).
    pub metrics: Vec<GroupValue>,
}

/// State representation used to measure recurrent convergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConvergenceState {
    /// A single standard residual stream.
    Standard,
    /// The arithmetic mean of the widened residual branches.
    BranchMean,
}

/// Recurrent-iteration state convergence at a step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecurrenceDiagnosticsPayload {
    /// Optimiser step the diagnostics describe.
    pub optimizer_step: u64,
    /// Number of recurrent iterations executed (`R`).
    pub loop_count: u32,
    /// State representation, absent in legacy logs.
    pub state: Option<ConvergenceState>,
    /// One entry per iteration after the first, in iteration order.
    pub iterations: Vec<IterationDelta>,
}

/// Attempt resumed from a checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResumePayload {
    /// Checkpoint resumed from.
    pub from_checkpoint_id: Uuid,
    /// Optimiser step the checkpoint captures.
    pub optimizer_step: u64,
    /// Last sequence the new attempt considers committed from earlier
    /// segments (superseded tail records are ignored on replay).
    pub last_logged_sequence: u64,
    /// Log segments (attempt ids) whose uncommitted tail was superseded.
    pub segments_superseded: Vec<String>,
    /// Why the attempt was resumed (`worker restart`, `preemption`, …).
    pub reason: String,
}

/// Unit-of-work progress of a job (tokenisation, export, quantisation, …).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobProgressPayload {
    /// Job identifier.
    pub job_id: Uuid,
    /// Phase name.
    pub phase: String,
    /// Units completed so far.
    pub completed_units: Option<u64>,
    /// Total units, when known.
    pub total_units: Option<u64>,
    /// Human-readable detail.
    pub message: Option<String>,
}

/// Ad-hoc inspection summary (attention, activations, per-depth probe, …).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectPayload {
    /// Inspection kind.
    pub kind: String,
    /// Logical layer inspected, when applicable.
    pub logical_layer: Option<String>,
    /// Recurrent iteration inspected, when applicable.
    pub iteration: Option<u32>,
    /// Free-form summary.
    #[serde(deserialize_with = "serde_json::Value::deserialize")]
    pub summary: serde_json::Value,
}

/// Minimal valid `train_step` payload with every optional reading absent.
#[cfg(test)]
pub(crate) fn train_step_fixture(optimizer_step: u64) -> TrainStepPayload {
    TrainStepPayload {
        optimizer_step,
        micro_step: None,
        loop_count: None,
        valid_tokens: 1024,
        padded_tokens: 0,
        processed_tokens: 1024,
        total_tokens: 1024 * optimizer_step.max(1),
        train_ce_nats: 10.0 / (optimizer_step.max(1) as f64),
        lr: vec![],
        weight_decay: vec![],
        grad_norm_before_clip: None,
        grad_norm_after_clip: None,
        update_norm: None,
        param_norm: None,
        tokens_per_s: None,
        step_wall_ms: None,
        compute_ms: None,
        optimizer_ms: None,
        muon_orthogonalization_ms: None,
        data_ms: None,
        forward_backward_host_ms: None,
        averaging_ms: None,
        unclassified_step_ms: None,
        wall_joules: None,
        gpu_joules: None,
        cost_micro_eur: None,
        estimated_flops: None,
        estimated_mfu: None,
        mfu_unavailable: None,
        mfu_peak_flops_per_second: None,
        mfu_peak_source: None,
        mfu_exceeds_peak: None,
        peak_vram_bytes: None,
        elapsed_energy_source: None,
        exposure: None,
    }
}
