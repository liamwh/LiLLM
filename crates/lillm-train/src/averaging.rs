//! Detached model-weight averages. Native EMA state is resumable with its raw
//! trainer checkpoint; derived weights are ordinary inference models only.

mod ema;
mod tail;

pub use self::ema::{EmaConfig, EmaDecay, EmaMetadata, EmaPosition, EmaStart, EmaState};
pub use self::tail::{average_checkpoints, average_checkpoints_with_permit};

use std::path::Path;

use burn::prelude::Device;
use lillm_core::model::Model;
use lillm_core::units::OptimizerStep;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::checkpoint::{CheckpointError, Lineage, Manifest, Stage};
use crate::config::{DataIdentity, Precision, Sha256Digest};

/// Averaging rejected a configuration, a state transition or a source.
#[derive(Debug, thiserror::Error)]
pub enum AveragingError {
    /// A model or averaging argument violated its contract.
    #[error("invalid weight average: {0}")]
    Invalid(&'static str),
    /// A source did not match the explicitly requested ordered set.
    #[error("incompatible averaging source {path}: {reason}")]
    Source {
        /// Native checkpoint directory.
        path: std::path::PathBuf,
        /// Which provenance or inventory constraint failed.
        reason: &'static str,
    },
    /// The caller stopped or could no longer authorise further source reads.
    #[error("checkpoint averaging permit: {0}")]
    Permit(#[source] crate::pretrain::CallbackError),
    /// Verification or model restoration rejected a native checkpoint.
    #[error(transparent)]
    Checkpoint(Box<CheckpointError>),
}

impl From<CheckpointError> for AveragingError {
    fn from(error: CheckpointError) -> Self {
        Self::Checkpoint(Box::new(error))
    }
}

/// Exact identity of one verified native checkpoint in an average.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointSource {
    /// Checkpoint ID assigned at publication.
    pub checkpoint_id: Uuid,
    /// SHA-256 of the checkpoint manifest, which also binds all payload hashes.
    pub manifest_sha256: Sha256Digest,
    /// Completed optimiser updates in this checkpoint.
    pub step: OptimizerStep,
    /// Run, job, attempt and parent provenance of this checkpoint.
    pub lineage: Lineage,
}

impl CheckpointSource {
    fn new(path: &Path, manifest: &Manifest) -> Result<Self, AveragingError> {
        let manifest_sha256 = path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.parse().ok())
            .ok_or_else(|| source_error(path, "missing published manifest identity"))?;
        let lineage = manifest.metadata.lineage;
        if lineage.parent.is_some_and(|parent| {
            parent.run_id == lineage.run_id || parent.checkpoint_id == manifest.checkpoint_id
        }) {
            return Err(source_error(path, "checkpoint is its own parent"));
        }
        Ok(Self {
            checkpoint_id: manifest.checkpoint_id,
            manifest_sha256,
            step: manifest.metadata.step,
            lineage,
        })
    }
}

/// One ordered input to a finite checkpoint average.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WeightedCheckpoint {
    /// Exact native source.
    pub checkpoint: CheckpointSource,
    /// Normalised coefficient actually used in accumulation.
    pub weight: f64,
}

/// Distinguishes the two averaging algorithms and records their exact inputs.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WeightVariant {
    /// Exponential moving average captured at a native checkpoint.
    Ema {
        /// Raw checkpoint that contains this EMA side state.
        source: CheckpointSource,
        /// Schedule, initialisation and cadence of the stored average.
        metadata: Box<EmaMetadata>,
    },
    /// Finite, ordered arithmetic average of raw checkpoint weights.
    Tail {
        /// Ordered source set and its normalised coefficients.
        sources: Vec<WeightedCheckpoint>,
    },
}

/// Immutable training identity to carry into a canonical, weights-only bundle.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DerivedProvenance {
    /// Digest of the exact native architecture, including its parameter aliases.
    pub architecture_sha256: String,
    /// Content identity of the training split and tokenizer.
    pub data: DataIdentity,
    /// Exact recipe digest, including seed and schedule.
    pub recipe_sha256: Sha256Digest,
    /// Compute precision of the native sources; weights are always FP32.
    pub precision: Precision,
    /// Objective that produced the sources.
    pub stage: Stage,
    /// The averaging algorithm and its inputs.
    pub variant: WeightVariant,
}

impl DerivedProvenance {
    fn new(manifest: &Manifest, variant: WeightVariant) -> Self {
        Self {
            architecture_sha256: manifest.architecture_digest.clone(),
            data: manifest.metadata.data,
            recipe_sha256: manifest.metadata.recipe_digest,
            precision: manifest.metadata.precision,
            stage: manifest.metadata.stage,
            variant,
        }
    }
}

/// An ordinary inference model plus provenance, with no optimiser or trainer state.
#[derive(Debug)]
pub struct DerivedWeights {
    /// Detached FP32 decoder for standard evaluation and canonical export.
    pub model: Model,
    /// Lineage for the immutable weights-only bundle.
    pub provenance: DerivedProvenance,
}

/// Load an activated, verified EMA as an ordinary inference model. Pending
/// and disabled EMA policies have no derived weights and are rejected.
pub fn ema_checkpoint(path: &Path, device: &Device) -> Result<DerivedWeights, AveragingError> {
    let device = device.clone().without_autodiff();
    let (manifest, metadata, model) = crate::checkpoint::load_ema(path, &device)?;
    if manifest.metadata.stage != Stage::Pretrain
        || manifest.metadata.precision != Precision::F32
        || manifest.metadata.model != *model.config()
        || metadata.last().step != manifest.metadata.step
        || !metadata.is_active()
        || model.device().is_autodiff()
    {
        return Err(source_error(path, "EMA does not match the raw checkpoint"));
    }
    let source = CheckpointSource::new(path, &manifest)?;
    Ok(DerivedWeights {
        model,
        provenance: DerivedProvenance::new(
            &manifest,
            WeightVariant::Ema {
                source,
                metadata: Box::new(metadata),
            },
        ),
    })
}

fn source_error(path: &Path, reason: &'static str) -> AveragingError {
    AveragingError::Source {
        path: path.to_owned(),
        reason,
    }
}

#[cfg(test)]
mod tests;
