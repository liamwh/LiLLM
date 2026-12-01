//! Learning-rate schedules indexed by committed optimiser updates.

use lillm_core::units::OptimizerStep;
use serde::{Deserialize, Serialize};

/// Shape of the decay after the plateau.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Decay {
    /// Interpolate linearly between peak and final multipliers.
    Linear,
    /// Interpolate with a half cosine, with zero slope at both ends.
    Cosine,
}

/// A schedule's fixed recipe. All step counts are relative to its origin.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Schedule {
    /// Use the peak learning rates on every update.
    Constant,
    /// Warm up, then decay without a plateau.
    Cosine {
        /// Number of warmup updates.
        warmup: OptimizerStep,
        /// Number of decay updates.
        decay: OptimizerStep,
        /// Multiplier on the first warmup update (for warmup of at least two).
        start_fraction: f64,
        /// Multiplier on the last decay update and thereafter.
        end_fraction: f64,
    },
    /// Warm up, hold the peak, then apply the chosen decay.
    Wsd {
        /// Number of warmup updates.
        warmup: OptimizerStep,
        /// Number of peak-rate plateau updates.
        stable: OptimizerStep,
        /// Number of decay updates.
        decay: OptimizerStep,
        /// Multiplier on the first warmup update (for warmup of at least two).
        start_fraction: f64,
        /// Multiplier on the last decay update and thereafter.
        end_fraction: f64,
        /// Decay curve.
        curve: Decay,
    },
}

/// A schedule with an invalid fraction, missing decay or overflowing horizon.
#[derive(Debug, thiserror::Error)]
#[error("schedule fractions must be in [0,1] and the positive decay horizon must fit in u64")]
pub struct ScheduleError;

/// Phase of the upcoming update, rather than the last committed update.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Constant or at the WSD plateau.
    Stable,
    /// Linear warmup.
    Warmup,
    /// Decay.
    Decay,
    /// At the final multiplier beyond the scheduled horizon.
    Finished,
}

/// Multiplier to apply to every group's peak rate for the upcoming update.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct ScheduledRate {
    /// Current phase.
    pub phase: Phase,
    /// Nonnegative rate multiplier.
    pub multiplier: f64,
}

impl Schedule {
    fn parts(self) -> Option<(u64, u64, u64, f64, f64, Decay)> {
        match self {
            Self::Constant => None,
            Self::Cosine {
                warmup,
                decay,
                start_fraction,
                end_fraction,
            } => Some((
                warmup.get(),
                0,
                decay.get(),
                start_fraction,
                end_fraction,
                Decay::Cosine,
            )),
            Self::Wsd {
                warmup,
                stable,
                decay,
                start_fraction,
                end_fraction,
                curve,
            } => Some((
                warmup.get(),
                stable.get(),
                decay.get(),
                start_fraction,
                end_fraction,
                curve,
            )),
        }
    }

    /// Check the fractions and total horizon before starting work.
    pub fn validate(self) -> Result<(), ScheduleError> {
        if let Some((warmup, stable, decay, start, end, _)) = self.parts()
            && (decay == 0
                || !(0.0..=1.0).contains(&start)
                || !(0.0..=1.0).contains(&end)
                || warmup
                    .checked_add(stable)
                    .and_then(|n| n.checked_add(decay))
                    .is_none())
        {
            return Err(ScheduleError);
        }
        Ok(())
    }

    /// Compute the rate of the next update after `completed` local updates.
    ///
    /// For warmup length `W >= 2`, interpolate at `i/(W-1)` for `i=0..W`;
    /// a one-update warmup uses the peak. For the `j`th decay update use
    /// `j/D` (`j=1..=D`), so the last update uses the exact end fraction.
    pub fn at(self, completed: OptimizerStep) -> Result<ScheduledRate, ScheduleError> {
        self.validate()?;
        let Some((warmup, stable, decay, start, end, curve)) = self.parts() else {
            return Ok(ScheduledRate {
                phase: Phase::Stable,
                multiplier: 1.0,
            });
        };
        let i = completed.get();
        let (phase, multiplier) = if i < warmup {
            let progress = if warmup == 1 {
                1.0
            } else {
                i as f64 / (warmup - 1) as f64
            };
            (Phase::Warmup, start + (1.0 - start) * progress)
        } else if i - warmup < stable {
            (Phase::Stable, 1.0)
        } else {
            let i = i - warmup - stable;
            if i >= decay {
                (Phase::Finished, end)
            } else {
                let progress = (i + 1) as f64 / decay as f64;
                let remaining = match curve {
                    Decay::Linear => 1.0 - progress,
                    Decay::Cosine => 0.5 * (1.0 + (std::f64::consts::PI * progress).cos()),
                };
                (Phase::Decay, end + (1.0 - end) * remaining)
            }
        };
        Ok(ScheduledRate { phase, multiplier })
    }
}
