//! Bounded learning-rate stress probes over committed optimiser updates.

use std::collections::VecDeque;
use std::num::{NonZeroU16, NonZeroU64};

use lillm_core::model::{ForwardOutput, GateSummary};
use lillm_core::units::OptimizerStep;
use serde::{Deserialize, Serialize};

use crate::config::ConfigError;
use crate::stability::GradientStats;

const MAX_STRESS_STEPS: u64 = 4096;
const MAX_WINDOW: usize = 256;
// At least two observations occupy the upper 5% of the window. Below this,
// report raw clipping and spike counts rather than using a tail order statistic.
const MIN_GRADIENT_QUANTILE_SAMPLES: usize = 40;

/// Opt-in pilot policy, fixed for the lifetime of a registered recipe.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StressConfig {
    /// Positive factor on scheduled LR, with the weight-decay coefficient held fixed.
    pub lr_multiplier: f64,
    /// A loss spikes only when strictly greater than this factor times the prior median.
    pub loss_spike_ratio: f64,
    /// Number of recent committed updates to keep, at most 256.
    pub window: NonZeroU16,
    /// Minimum prior losses to calculate a reference median, at least three.
    pub min_loss_samples: NonZeroU16,
    /// Optional extra activation capture cadence, on the first micro-batch only.
    /// The probe also observes samples already taken by ordinary diagnostics.
    pub activation_every: Option<NonZeroU64>,
}

impl StressConfig {
    pub(crate) fn validate(self, max_steps: OptimizerStep) -> Result<(), ConfigError> {
        if !self.loss_spike_ratio.is_finite() || self.loss_spike_ratio <= 1.0 {
            return Err(ConfigError::Invalid(
                "loss spike ratio must be finite and > 1",
            ));
        }
        if self.min_loss_samples.get() < 3
            || self.min_loss_samples > self.window
            || self.window_len() > MAX_WINDOW
        {
            return Err(ConfigError::Invalid(
                "stress windows require 3 <= min_loss_samples <= window <= 256",
            ));
        }
        if max_steps.get() > MAX_STRESS_STEPS {
            return Err(ConfigError::Invalid(
                "stress pilots allow at most 4096 updates",
            ));
        }
        Ok(())
    }

    fn window_len(self) -> usize {
        usize::from(self.window.get())
    }
}

/// Whether a stress attempt reached the optimiser commit boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StressStatus {
    /// A finite update was committed.
    Committed,
    /// The training loss or logits were nonfinite; no update was committed.
    NonfiniteLossOrLogits,
    /// A gradient, parameter, optimiser state or update reduction was nonfinite.
    NonfiniteGradientOrUpdate,
    /// Detached weight averaging rejected the proposed update.
    AveragingFailed,
    /// A requested activation diagnostic could not supply finite observations.
    InvalidActivationDiagnostics,
}

/// One measured stress attempt. Unobserved measurements remain absent.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct StressReport {
    /// One-based candidate step, even when the update was rejected.
    pub attempted_step: OptimizerStep,
    /// The commit or failure result.
    pub status: StressStatus,
    /// The fixed stress factor, before the independent schedule is applied.
    pub lr_multiplier: f64,
    /// Token-average loss over the complete accumulation, if available and finite.
    pub loss: Option<f64>,
    /// Number of prior committed losses available for the rolling reference.
    pub loss_reference_samples: usize,
    /// Median of prior committed losses, absent until `min_loss_samples`.
    pub loss_median: Option<f64>,
    /// Classification of this finite loss, absent without a reference or loss.
    pub loss_spike: Option<bool>,
    /// Cumulative count of committed losses classified as spikes.
    pub loss_spikes: u64,
    /// Measured global L2 of the token-average gradient before clipping.
    pub gradient_norm: Option<f64>,
    /// Number of committed gradient norms in the current window.
    pub gradient_samples: usize,
    /// Cumulative count of committed updates with a clipping multiplier below one.
    pub gradient_clipped: u64,
    /// Nearest-rank median pre-clip norm, absent with fewer than 40 observations.
    pub gradient_p50: Option<f64>,
    /// Nearest-rank 95th-percentile pre-clip norm, absent with fewer than 40 observations.
    pub gradient_p95: Option<f64>,
    /// Maximum absolute post-gate activation from observed internal samples, if any.
    pub max_abs_activation: Option<f64>,
    /// Maximum absolute logit over the first 2 rows, 8 token positions and 16 vocabulary IDs at most.
    pub max_abs_logit: Option<f64>,
    /// Sampled gate values, including padding as in model diagnostics.
    pub gate_samples: usize,
    /// Gates at or beyond 1% and 99% of their full range, including the endpoints.
    pub gate_saturated: usize,
    /// Sample-weighted saturation fraction, absent when no gates were sampled.
    pub gate_saturation_fraction: Option<f64>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ActivationSample {
    pub(crate) max_abs_logit: Option<f64>,
    max_abs_activation: Option<f64>,
    samples: usize,
    saturated: usize,
}

impl ActivationSample {
    pub(crate) fn from_gates(output: &ForwardOutput) -> Self {
        let mut sample = Self::default();
        for layer in &output.gate_summaries {
            for gate in [&layer.attention, &layer.mlp] {
                sample.add(gate);
            }
        }
        for layer in &output.residual_gate_summaries {
            for branch in layer.attention.iter().chain(&layer.mlp) {
                for gate in [&branch.read, &branch.write] {
                    sample.add(gate);
                }
            }
        }
        sample
    }

    fn add(&mut self, gate: &GateSummary) {
        self.max_abs_activation = Some(
            self.max_abs_activation
                .map_or(gate.activation_max_abs, |max| {
                    max.max(gate.activation_max_abs)
                }),
        );
        self.samples += gate.samples;
        self.saturated += gate.saturated;
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    loss: f64,
    gradient_norm: f64,
}

/// Committed window and counts are part of exact resume, not reconstructed from logs.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StressState {
    samples: VecDeque<Sample>,
    loss_spikes: u64,
    gradient_clipped: u64,
}

impl StressState {
    pub(crate) fn new(config: StressConfig) -> Self {
        Self {
            samples: VecDeque::with_capacity(config.window_len()),
            loss_spikes: 0,
            gradient_clipped: 0,
        }
    }

    pub(crate) fn is_valid(&self, config: StressConfig, step: OptimizerStep) -> bool {
        self.samples.len() as u64 == step.get().min(u64::from(config.window.get()))
            && self.loss_spikes
                <= step
                    .get()
                    .saturating_sub(u64::from(config.min_loss_samples.get()))
            && self.gradient_clipped <= step.get()
            && self.samples.iter().all(|sample| {
                sample.loss.is_finite()
                    && sample.loss >= 0.0
                    && sample.gradient_norm.is_finite()
                    && sample.gradient_norm >= 0.0
            })
    }

    pub(crate) fn commit(
        &mut self,
        config: StressConfig,
        step: OptimizerStep,
        loss: f64,
        gradients: GradientStats,
        activation: ActivationSample,
    ) -> StressReport {
        let mut report = self.observe(
            config,
            step,
            StressStatus::Committed,
            Some(loss),
            activation,
        );
        if report.loss_spike == Some(true) {
            self.loss_spikes += 1;
        }
        if gradients.clip_factor < 1.0 {
            self.gradient_clipped += 1;
        }
        if self.samples.len() == config.window_len() {
            let _ = self.samples.pop_front();
        }
        self.samples.push_back(Sample {
            loss,
            gradient_norm: gradients.norm_before_clip,
        });
        report.loss_spikes = self.loss_spikes;
        report.gradient_norm = Some(gradients.norm_before_clip);
        self.fill_gradient_window(&mut report);
        report
    }

    pub(crate) fn fail(
        &self,
        config: StressConfig,
        step: OptimizerStep,
        status: StressStatus,
        loss: Option<f64>,
        activation: ActivationSample,
    ) -> StressReport {
        let mut report = self.observe(config, step, status, loss, activation);
        self.fill_gradient_window(&mut report);
        report
    }

    fn observe(
        &self,
        config: StressConfig,
        step: OptimizerStep,
        status: StressStatus,
        loss: Option<f64>,
        activation: ActivationSample,
    ) -> StressReport {
        let len = self.samples.len();
        let loss_median = (len >= usize::from(config.min_loss_samples.get())).then(|| {
            self.with_sorted_samples(
                |sample| sample.loss,
                |sorted| {
                    let left = sorted[(len - 1) / 2];
                    let right = sorted[len / 2];
                    left + (right - left) * 0.5
                },
            )
        });
        let loss_spike = loss
            .zip(loss_median)
            .map(|(loss, median)| loss > median * config.loss_spike_ratio);
        StressReport {
            attempted_step: step,
            status,
            lr_multiplier: config.lr_multiplier,
            loss,
            loss_reference_samples: len,
            loss_median,
            loss_spike,
            loss_spikes: self.loss_spikes,
            gradient_norm: None,
            gradient_samples: len,
            gradient_clipped: self.gradient_clipped,
            gradient_p50: None,
            gradient_p95: None,
            max_abs_activation: activation.max_abs_activation,
            max_abs_logit: activation.max_abs_logit,
            gate_samples: activation.samples,
            gate_saturated: activation.saturated,
            gate_saturation_fraction: (activation.samples != 0)
                .then(|| activation.saturated as f64 / activation.samples as f64),
        }
    }

    fn fill_gradient_window(&self, report: &mut StressReport) {
        let len = self.samples.len();
        report.gradient_samples = len;
        report.gradient_clipped = self.gradient_clipped;
        if len >= MIN_GRADIENT_QUANTILE_SAMPLES {
            (report.gradient_p50, report.gradient_p95) = self.with_sorted_samples(
                |sample| sample.gradient_norm,
                |sorted| {
                    let nearest_rank = |p: usize| sorted[(len * p).div_ceil(100) - 1];
                    (Some(nearest_rank(50)), Some(nearest_rank(95)))
                },
            );
        }
    }

    fn with_sorted_samples<T>(
        &self,
        field: impl Fn(&Sample) -> f64,
        measure: impl FnOnce(&[f64]) -> T,
    ) -> T {
        // Bounded scratch, re-used independently for the median and quantiles.
        let mut scratch = [0.0; MAX_WINDOW];
        let sorted = &mut scratch[..self.samples.len()];
        for (out, sample) in sorted.iter_mut().zip(&self.samples) {
            *out = field(sample);
        }
        sorted.sort_unstable_by(f64::total_cmp);
        measure(sorted)
    }
}

#[cfg(test)]
mod tests;
