//! Estimated model FLOP utilisation and committed-work wall goodput (spec §8.1.2).

use std::time::Duration;

use lillm_data::units::TokenCount;
use serde::{Deserialize, Serialize};

/// NVIDIA Ampere GA102 whitepaper v2.1, Table 9, pp. 44–45.
pub const RTX_3090_PEAK_REFERENCE: &str =
    "https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf";

/// Proven execution mode, not the dtype requested in a recipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeMode {
    /// No theoretical CPU peak is assumed.
    Cpu,
    /// Kernel dtypes or device identity have not been independently qualified.
    Unqualified,
    /// Qualified full FP32 using the RTX 3090's CUDA cores, not TF32.
    Rtx3090Fp32,
    /// Qualified RTX 3090 dense tensor BF16 with FP32 accumulation.
    Rtx3090Bf16Fp32Accumulate,
}

/// Explicit reason a model FLOP utilisation estimate is unavailable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MfuUnavailable {
    /// A precision-specific peak cannot be assigned to this execution mode.
    UnqualifiedPeak,
    /// There is no positive elapsed measurement window.
    EmptyWindow,
    /// The estimate is absent, invalid or not representable.
    InvalidFlops,
}

/// MFU and its denominator. Values over 100% are flagged, not truncated.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Mfu {
    /// Both the model estimate and the hardware peak are available.
    Estimated {
        /// Estimated model FLOPs per wall second / theoretical peak FLOPs/s.
        fraction: f64,
        /// Dense hardware FLOPs/s at documented reference boost.
        peak_flops_per_second: u64,
        /// Precision and device used to choose the reference.
        compute_mode: ComputeMode,
        /// Source of the peak, not measurement evidence.
        peak_source: &'static str,
        /// More than one; inspect the work, clock or precision assumptions.
        exceeds_peak: bool,
    },
    /// No trustworthy estimate.
    Unavailable {
        /// Why the estimate is absent.
        reason: MfuUnavailable,
    },
}

/// Estimate `model_flops / (elapsed_seconds × dense_peak_flops_per_second)`.
/// Pass full step wall time or the active job window, not NVML busy time.
/// RTX 3090 FE peaks are boost-based and exclude the sparsity multiplier.
pub fn mfu(model_flops: Option<f64>, elapsed: Duration, mode: ComputeMode) -> Mfu {
    let peak = match mode {
        ComputeMode::Rtx3090Fp32 => 35_600_000_000_000,
        ComputeMode::Rtx3090Bf16Fp32Accumulate => 71_000_000_000_000,
        ComputeMode::Cpu | ComputeMode::Unqualified => {
            return Mfu::Unavailable {
                reason: MfuUnavailable::UnqualifiedPeak,
            };
        }
    };
    if elapsed.is_zero() {
        return Mfu::Unavailable {
            reason: MfuUnavailable::EmptyWindow,
        };
    }
    let Some(fraction) = model_flops
        .filter(|f| f.is_finite() && *f >= 0.0)
        .map(|flops| flops / (elapsed.as_secs_f64() * peak as f64))
        .filter(|f| f.is_finite())
    else {
        return Mfu::Unavailable {
            reason: MfuUnavailable::InvalidFlops,
        };
    };
    Mfu::Estimated {
        fraction,
        peak_flops_per_second: peak,
        compute_mode: mode,
        peak_source: RTX_3090_PEAK_REFERENCE,
        exceeds_peak: fraction > 1.0,
    }
}

/// Disjoint host intervals carried by pretraining progress. These measure
/// time on the host's training path, not GPU kernel execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingWallTime {
    /// Committed step at which timing began. Earlier productive time is unknown.
    pub measured_from_step: u64,
    /// Forward/backward and gradient accumulation for committed updates.
    pub forward_backward_ns: u64,
    /// Optimiser work for committed updates, including required finite checks.
    pub optimizer_ns: u64,
    /// Muon orthogonalisation within optimiser time, not an additive category.
    pub muon_orthogonalization_ns: u64,
    /// Fetching training data, excluding permission waits and held-out reads.
    pub data_ns: u64,
    /// EMA work on the committed training path.
    pub averaging_ns: u64,
    /// Held-out evaluation work, including its data reads but not permission waits.
    pub validation_ns: u64,
    /// Measured forward/backward work from an abandoned accumulation.
    pub discarded_ns: u64,
}

/// Timing cut atomically registered with a verified pretraining checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointWallTime {
    /// Timing saved with the trainer's committed state.
    pub training: TrainingWallTime,
    /// Cumulative worker setup and resume verification before the training loop.
    pub startup_recovery_ns: u64,
    /// Cumulative checkpoint writes and verification before registry publication.
    pub checkpoint_ns: u64,
}

impl CheckpointWallTime {
    /// Sum only known non-overlapping intervals, not a reconstruction of wall time.
    pub fn classified_ns(&self) -> Option<u64> {
        [
            self.training.forward_backward_ns,
            self.training.optimizer_ns,
            self.training.data_ns,
            self.training.averaging_ns,
            self.training.validation_ns,
            self.training.discarded_ns,
            self.startup_recovery_ns,
            self.checkpoint_ns,
        ]
        .into_iter()
        .try_fold(0, u64::checked_add)
    }
}

/// One attempt-local non-overlapping wall interval, classified by its final disposition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkClass {
    /// Committed forward/backward and gradient accumulation.
    ForwardBackward,
    /// Committed optimiser work, including required finite checks.
    Optimizer,
    /// Waiting for or preparing data on the critical path.
    Data,
    /// Frozen evaluation, including its data reads.
    Evaluation,
    /// Saving or verifying a checkpoint during training.
    Checkpoint,
    /// Weight EMA or finite averaging on the critical path.
    Averaging,
    /// Launch, model setup or restoration.
    StartupRecovery,
    /// Nonproductive failed, skipped or later rolled-back work.
    Discarded,
    /// Known wait such as the budget gate.
    Other,
    /// Explicit owner pause, outside the active denominator.
    Paused,
}

const CLASSES: usize = WorkClass::Paused as usize + 1;

/// An interval measured from this attempt's local monotonic origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// Inclusive start offset.
    pub start: Duration,
    /// Exclusive end offset.
    pub end: Duration,
    /// Mutually exclusive critical-path class. Do not pass overlapping GPU profiling spans.
    pub class: WorkClass,
}

/// Rejection of non-additive or unrepresentable wall evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TimingError {
    /// Invalid range, out-of-order interval or overlap within an attempt.
    #[error("timing intervals must be ordered, disjoint and inside the attempt")]
    Interval,
    /// The accumulated duration or token count overflowed.
    #[error("cumulative active duration or committed token count overflowed")]
    Overflow,
    /// Nonzero work was supplied without any active duration.
    #[error("committed tokens require an active attempt")]
    TokensWithoutWork,
}

/// Sums attempt-local timings without subtracting unrelated clocks.
#[derive(Clone, Debug, Default)]
pub struct JobTiming {
    durations: [Duration; CLASSES],
    unclassified: Duration,
    elapsed: Duration,
    committed_tokens: TokenCount,
}

impl JobTiming {
    /// Add disjoint spans within one attempt and count gaps as unclassified.
    /// No mutation on invalid input. Queue intervals are never supplied as attempts.
    pub fn add_attempt(
        &mut self,
        elapsed: Duration,
        spans: &[Span],
        tokens: TokenCount,
    ) -> Result<(), TimingError> {
        let mut next = self.clone();
        let mut end = Duration::ZERO;
        let mut paused = Duration::ZERO;
        for span in spans {
            if span.start < end || span.end < span.start || span.end > elapsed {
                return Err(TimingError::Interval);
            }
            add(&mut next.unclassified, span.start - end)?;
            let length = span.end - span.start;
            add(&mut next.durations[span.class as usize], length)?;
            if span.class == WorkClass::Paused {
                add(&mut paused, length)?;
            }
            end = span.end;
        }
        add(&mut next.unclassified, elapsed - end)?;
        let active = elapsed - paused;
        if active.is_zero() && tokens != TokenCount::ZERO {
            return Err(TimingError::TokensWithoutWork);
        }
        add(&mut next.elapsed, active)?;
        next.committed_tokens = next
            .committed_tokens
            .checked_add(tokens)
            .map_err(|_| TimingError::Overflow)?;
        *self = next;
        Ok(())
    }

    /// Wall time for one category across all attempts.
    pub fn classified(&self, class: WorkClass) -> Duration {
        self.durations[class as usize]
    }

    /// Time left unclassified by the instrumented critical path.
    pub fn unclassified(&self) -> Duration {
        self.unclassified
    }

    /// Active attempt seconds including failed work and gaps, excluding pause and queue.
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }

    /// `(committed forward/backward + optimiser) / active job wall time`.
    pub fn goodput(&self) -> Option<f64> {
        if self.elapsed.is_zero() {
            return None;
        }
        let productive =
            self.classified(WorkClass::ForwardBackward) + self.classified(WorkClass::Optimizer);
        Some(productive.as_secs_f64() / self.elapsed.as_secs_f64())
    }

    /// Committed valid tokens divided by total active time across attempts.
    pub fn valid_tokens_per_second(&self) -> Option<f64> {
        (!self.elapsed.is_zero())
            .then(|| self.committed_tokens.get() as f64 / self.elapsed.as_secs_f64())
    }
}

fn add(total: &mut Duration, delta: Duration) -> Result<(), TimingError> {
    *total = total.checked_add(delta).ok_or(TimingError::Overflow)?;
    Ok(())
}

#[cfg(test)]
mod tests;
