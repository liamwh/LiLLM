use std::collections::BTreeMap;
use std::path::Path;

use lillm_core::config::TrainingLoops;
use lillm_core::units::OptimizerStep;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::checkpoint::{self, CheckpointError, Manifest, Stage};

/// What the selected checkpoint records about its actual training recurrence.
#[derive(Debug, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum DepthEvidence {
    /// A dense model does not reuse blocks by depth.
    NotApplicable,
    /// This stage does not persist an observed depth histogram.
    Unavailable {
        /// The checkpoint's stage, not an inferred parent stage.
        stage: Stage,
    },
    /// The immutable pretraining checkpoint records completed updates per depth.
    Recorded {
        /// The declared sampling policy, separate from observations.
        configured: TrainingLoops,
        /// Number of updates at the checkpoint boundary.
        optimizer_steps: OptimizerStep,
        /// Committed optimiser updates by actual sampled loop count.
        optimizer_steps_by_loop_count: BTreeMap<u32, OptimizerStep>,
    },
}

/// How one evaluated depth relates to the checkpoint's observed training depths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DepthSupport {
    /// A dense model has no inference loop count.
    NotApplicable,
    /// The selected checkpoint does not record observed depth.
    Unavailable,
    /// The checkpoint precedes the first committed update.
    NoCommittedUpdates,
    /// At least one committed update used exactly this loop count.
    Observed,
    /// The loop count was not sampled, and is not above the observed maximum.
    Unobserved,
    /// This loop count extrapolates beyond the maximum actually seen in training.
    BeyondObservedMaximum,
}

impl DepthEvidence {
    /// Compare a validated inference loop count with recorded depth evidence.
    pub fn support(&self, loop_count: Option<u32>) -> DepthSupport {
        match (self, loop_count) {
            (Self::NotApplicable, _) => DepthSupport::NotApplicable,
            (Self::Unavailable { .. }, _) | (_, None) => DepthSupport::Unavailable,
            (
                Self::Recorded {
                    optimizer_steps_by_loop_count: counts,
                    ..
                },
                Some(depth),
            ) => match counts.last_key_value() {
                None => DepthSupport::NoCommittedUpdates,
                Some((&maximum, _)) if depth > maximum => DepthSupport::BeyondObservedMaximum,
                Some(_) if counts.contains_key(&depth) => DepthSupport::Observed,
                Some(_) => DepthSupport::Unobserved,
            },
        }
    }
}

/// A recurrent pretraining checkpoint cannot be reported with invalid evidence.
#[derive(Debug, Error)]
pub enum ProvenanceError {
    /// The checkpoint state could not be read.
    #[error(transparent)]
    Checkpoint(#[from] CheckpointError),
    /// The recorded depth counts disagree with the immutable checkpoint boundary.
    #[error(
        "synthetic evaluation: recorded loop histogram disagrees with checkpoint step or training policy"
    )]
    InconsistentHistogram,
}

/// Read the pretraining histogram from the same immutable directory whose
/// manifest and payloads the caller verified when loading the native model.
/// Do not substitute configured depths or the last logged batch for observations.
pub fn recorded_depth(path: &Path, manifest: &Manifest) -> Result<DepthEvidence, ProvenanceError> {
    let info = &manifest.metadata;
    let Some(recurrence) = info.model.recurrence() else {
        return Ok(DepthEvidence::NotApplicable);
    };
    if info.stage != Stage::Pretrain {
        return Ok(DepthEvidence::Unavailable { stage: info.stage });
    }
    let snapshot: Snapshot = checkpoint::read_state(path)?;
    checked_histogram(snapshot.progress, info.step, recurrence.training_loops())
}

// A projection of the native pretraining state. Its remaining fields (model
// recipe, cursor and optimiser state) are not needed for inference reporting.
#[derive(Deserialize)]
struct Snapshot {
    progress: DepthProgress,
}

#[derive(Deserialize)]
struct DepthProgress {
    step: OptimizerStep,
    loop_histogram: BTreeMap<u32, OptimizerStep>,
}

fn checked_histogram(
    progress: DepthProgress,
    step: OptimizerStep,
    configured: TrainingLoops,
) -> Result<DepthEvidence, ProvenanceError> {
    let mut total = OptimizerStep::ZERO;
    for (&depth, &updates) in &progress.loop_histogram {
        let allowed = match configured {
            TrainingLoops::Fixed { train_loops } => depth == train_loops,
            TrainingLoops::Variable { variable_loops: v } => (v.min..=v.max).contains(&depth),
        };
        if !allowed || updates == OptimizerStep::ZERO {
            return Err(ProvenanceError::InconsistentHistogram);
        }
        total = total
            .checked_add(updates.get())
            .ok_or(ProvenanceError::InconsistentHistogram)?;
    }
    if total != step || progress.step != step {
        return Err(ProvenanceError::InconsistentHistogram);
    }
    Ok(DepthEvidence::Recorded {
        configured,
        optimizer_steps: step,
        optimizer_steps_by_loop_count: progress.loop_histogram,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]

    use lillm_core::config::{LoopDistribution, VariableLoops};

    use super::*;

    #[test]
    fn sampled_counts_are_not_the_configured_training_support() {
        let variable = TrainingLoops::Variable {
            variable_loops: VariableLoops {
                min: 1,
                max: 4,
                distribution: LoopDistribution::Uniform,
            },
        };
        let step = OptimizerStep::new(3);
        let progress = DepthProgress {
            step,
            loop_histogram: BTreeMap::from([
                (1, OptimizerStep::new(2)),
                (3, OptimizerStep::new(1)),
            ]),
        };
        let evidence =
            checked_histogram(progress, step, variable).expect("valid recorded histogram");
        assert_eq!(
            evidence.support(Some(1)),
            DepthSupport::Observed,
            "one was sampled",
        );
        assert_eq!(
            evidence.support(Some(2)),
            DepthSupport::Unobserved,
            "two was allowed but never sampled",
        );
        assert_eq!(
            evidence.support(Some(4)),
            DepthSupport::BeyondObservedMaximum,
            "the largest configured depth is not necessarily observed",
        );
    }

    #[test]
    fn refuses_counts_that_do_not_describe_the_checkpoint_update_boundary() {
        let fixed = TrainingLoops::Fixed { train_loops: 2 };
        let step = OptimizerStep::new(3);
        for (depth, count) in [(1, 3), (2, 0), (2, 2)] {
            let progress = DepthProgress {
                step,
                loop_histogram: BTreeMap::from([(depth, OptimizerStep::new(count))]),
            };
            assert!(
                checked_histogram(progress, step, fixed).is_err(),
                "invalid committed counts at depth {depth}: {count}"
            );
        }
    }
}
