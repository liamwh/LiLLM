//! Immutable, verified Burnpack checkpoints. Only a complete fsynced directory is published.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use burn::module::Module;
use burn::prelude::Device;
use burn::store::{ModuleRecord, RecordError};
use burn_pack::{DType, Reader};
use lillm_core::config::ModelConfig;
use lillm_core::model::{InitConfig, Model, ModelError};
use lillm_core::registry::parameter_layout;
use lillm_core::units::OptimizerStep;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::averaging::{EmaMetadata, EmaState};
use crate::config::{DataIdentity, Precision, Sha256Digest};
use crate::optim::{
    Assignment, Group, GroupedOptimizer, Membership, MuonParent, OptimError, OptimizerConfig,
};
use crate::pretrain::StopReason;

const FORMAT_VERSION: u32 = 1;
const BURN_VERSION: &str = "0.22.1";
const WEIGHTS: &str = "model.bpk";
const EMA_WEIGHTS: &str = "ema.bpk";
const ADAPTERS: &str = "adapters.bpk";
const OPTIMIZER: &str = "optimizer.bpk";
const STATE: &str = "state.json";
const MANIFEST: &str = "manifest.json";
const MAX_JSON_BYTES: u64 = 16 * 1024 * 1024;

/// Which training objective produced the checkpoint.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// Causal next-token pre-training.
    Pretrain,
    /// Full-weight supervised fine-tuning.
    Sft,
    /// Adapter-only supervised fine-tuning.
    Lora,
    /// Direct preference optimisation.
    Dpo,
    /// Group relative policy optimisation.
    Grpo,
    /// Teacher/student distillation.
    Distillation,
}

/// Why this immutable checkpoint was selected for publication.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CheckpointKind {
    /// Model state before the attempt's first update, possibly after a fork.
    Initial,
    /// Configured periodic save.
    Periodic,
    /// Lowest validation CE over the identical bounded validation coverage so far.
    Best,
    /// Last safe state for a completed or interrupted attempt.
    Terminal {
        /// Why the attempt stopped.
        reason: StopReason,
    },
}

/// Immutable checkpoint selected as a parent for a new run.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Parent {
    /// Parent run identifier.
    pub run_id: Uuid,
    /// Parent checkpoint identifier.
    pub checkpoint_id: Uuid,
}

/// Run, job, attempt and optional explicit fork provenance.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Lineage {
    /// Run identifier.
    pub run_id: Uuid,
    /// Job identifier for the executing attempt.
    pub job_id: Uuid,
    /// Monotonically increasing attempt number within the run.
    pub attempt: u32,
    /// Explicit source of a fork. A resume is still the same run.
    pub parent: Option<Parent>,
}

/// Metadata common to native checkpoints for different training objectives.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
    /// Training objective.
    pub stage: Stage,
    /// Save policy.
    pub kind: CheckpointKind,
    /// Job/run provenance.
    pub lineage: Lineage,
    /// Exact base model architecture.
    pub model: ModelConfig,
    /// Hash of the complete materialised recipe, including data and schedule.
    pub recipe_digest: Sha256Digest,
    /// Training data and tokenizer provenance.
    pub data: DataIdentity,
    /// Expected compute precision; current native masters and state are FP32.
    pub precision: Precision,
    /// Number of completed updates.
    pub step: OptimizerStep,
}

/// Checksums and lengths of every payload, including supplemental trainer state.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PayloadFiles {
    /// Native model Burnpack.
    pub model: FileFingerprint,
    /// Trainable adapter Burnpack, present only for adapter checkpoints.
    pub adapters: Option<FileFingerprint>,
    /// Native optimiser Burnpack.
    pub optimizer: FileFingerprint,
    /// Supplemental trainer JSON.
    pub state: FileFingerprint,
    /// Detached EMA weights once the committed activation threshold is reached.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ema: Option<FileFingerprint>,
}

/// A file's exact length and SHA-256 digest.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FileFingerprint {
    /// Byte length.
    pub bytes: u64,
    /// SHA-256 of precisely these bytes.
    pub sha256: Sha256Digest,
}

/// Manifest for a complete native training checkpoint.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// Schema identifier for this manifest/record contract.
    pub format_version: u32,
    /// LiLLM software version that wrote the checkpoint.
    pub software_version: String,
    /// Pinned native Burn/Burnpack library version.
    pub burn_version: String,
    /// Unique immutable checkpoint identifier.
    pub checkpoint_id: Uuid,
    /// Canonical hash of the materialised architecture.
    pub architecture_digest: String,
    /// Training metadata and provenance.
    pub metadata: Metadata,
    /// Checked unique FP32 parameter memberships and aliases.
    pub parameters: Vec<Membership>,
    /// Independent merged decoder inventory when `parameters` lists only adapters.
    pub merged_parameters: Option<Vec<Membership>>,
    /// Exact per-group hyperparameters used for the persisted state.
    pub optimizer: OptimizerConfig,
    /// Logical Muon slices keyed by their parent momentum/decay owner.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub muon_layout: Vec<MuonParent>,
    /// EMA update cursor. Present even before a configured EMA activates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ema: Option<EmaMetadata>,
    /// Integrity checks for all payloads.
    pub files: PayloadFiles,
}

/// A checkpoint that reached the atomic publish boundary.
#[derive(Clone, Debug)]
pub struct Published {
    /// Final directory, not the staging path.
    pub path: PathBuf,
    /// SHA-256 of the exact durable manifest bytes, also the directory name.
    pub digest: Sha256Digest,
    /// Verified versioned manifest.
    pub manifest: Manifest,
}

/// Complete, synced checkpoint that is still private until its final rename.
pub struct PendingCheckpoint {
    dir: tempfile::TempDir,
    published: Published,
    bytes: u64,
}

impl PendingCheckpoint {
    /// Final identity and manifest, for preparing a fenced registry write.
    #[must_use]
    pub fn publication(&self) -> &Published {
        &self.published
    }

    /// Combined length of the manifest and all payloads.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Commit by an atomic no-replace rename and parent-directory sync.
    /// Call inside the registry's live-claim publication fence.
    pub fn publish(self) -> io::Result<Published> {
        let Self { dir, published, .. } = self;
        rename_no_replace(dir.path(), &published.path)?;
        let root = published.path.parent().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "checkpoint has no parent directory",
            )
        })?;
        File::open(root)?.sync_all()?;
        Ok(published)
    }
}

/// Durable publication or validated restoration failed.
#[derive(Debug, thiserror::Error)]
pub enum CheckpointError {
    /// A filesystem operation failed.
    #[error("checkpoint I/O at {path}: {source}")]
    Io {
        /// Path involved in the operation.
        path: PathBuf,
        /// Underlying filesystem error.
        #[source]
        source: io::Error,
    },
    /// Invalid or incompatible manifest, payload, device or recipe.
    #[error("invalid checkpoint: {0}")]
    Invalid(&'static str),
    /// JSON serialization or syntax failed.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// Native Burn model record operation failed.
    #[error(transparent)]
    ModelRecord(#[from] RecordError),
    /// Native Burnpack validation failed.
    #[error(transparent)]
    Pack(#[from] burn_pack::Error),
    /// Model construction failed.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// Optimiser assignment or state validation failed.
    #[error(transparent)]
    Optimizer(#[from] OptimError),
}

fn at<T>(path: &Path, result: io::Result<T>) -> Result<T, CheckpointError> {
    result.map_err(|source| CheckpointError::Io {
        path: path.to_owned(),
        source,
    })
}

/// Write native model and optimiser records with supplemental typed state.
/// The already-existing root must be a private, worker-owned directory. A
/// single atomic no-replace rename publishes the checkpoint after validation.
#[tracing::instrument(level = "debug", skip_all, fields(run_id = %metadata.lineage.run_id, step = metadata.step.get()), err)]
pub fn publish<M: Module, S: Serialize>(
    root: &Path,
    metadata: Metadata,
    model: &M,
    optimizer: &GroupedOptimizer,
    state: &S,
) -> Result<Published, CheckpointError> {
    let pending = stage_model(root, metadata, model, optimizer, state)?;
    let path = pending.publication().path.clone();
    at(&path, pending.publish())
}

/// Prepare full native model and optimiser records without exposing them.
pub fn stage_model<M: Module, S: Serialize>(
    root: &Path,
    metadata: Metadata,
    model: &M,
    optimizer: &GroupedOptimizer,
    state: &S,
) -> Result<PendingCheckpoint, CheckpointError> {
    if metadata.stage == Stage::Lora {
        return Err(CheckpointError::Invalid(
            "LoRA requires separate adapter and merged decoder records",
        ));
    }
    stage_records(
        root,
        metadata,
        model.clone().into_record(),
        None,
        optimizer,
        state,
        None,
    )
}

/// Prepare the raw native state and optional EMA as one atomic commit.
/// The EMA is a separate record; it never replaces the raw resumable model.
pub(crate) fn publish_pretrain<S: Serialize>(
    root: &Path,
    metadata: Metadata,
    model: &Model,
    optimizer: &GroupedOptimizer,
    state: &S,
    ema: Option<&EmaState>,
) -> Result<Published, CheckpointError> {
    let pending = stage_records(
        root,
        metadata,
        model.clone().into_record(),
        None,
        optimizer,
        state,
        ema,
    )?;
    let path = pending.publication().path.clone();
    at(&path, pending.publish())
}

/// Prepare separate decoder and adapter records without exposing them.
pub(crate) fn stage_lora<M: Module, S: Serialize>(
    root: &Path,
    metadata: Metadata,
    merged: &Model,
    adapters: &M,
    optimizer: &GroupedOptimizer,
    state: &S,
) -> Result<PendingCheckpoint, CheckpointError> {
    if metadata.stage != Stage::Lora || metadata.model != *merged.config() {
        return Err(CheckpointError::Invalid(
            "LoRA stage or merged architecture mismatch",
        ));
    }
    let merged_parameters = decoder_membership(merged)?;
    stage_records(
        root,
        metadata,
        merged.clone().into_record(),
        Some((adapters.clone().into_record(), merged_parameters)),
        optimizer,
        state,
        None,
    )
}

fn stage_records<S: Serialize>(
    root: &Path,
    metadata: Metadata,
    model: ModuleRecord,
    adapters: Option<(ModuleRecord, Vec<Membership>)>,
    optimizer: &GroupedOptimizer,
    state: &S,
    ema: Option<&EmaState>,
) -> Result<PendingCheckpoint, CheckpointError> {
    if metadata.precision != Precision::F32 {
        return Err(CheckpointError::Invalid("unsupported checkpoint precision"));
    }
    let id = Uuid::now_v7();
    let stage = at(
        root,
        tempfile::Builder::new()
            .prefix(".pending-")
            .tempdir_in(root),
    )?;
    let dir = stage.path();
    model.save(dir.join(WEIGHTS))?;
    let (adapter_fingerprint, merged_parameters) = match adapters {
        Some((record, merged_parameters)) => {
            record.save(dir.join(ADAPTERS))?;
            validate_pack(&dir.join(ADAPTERS), optimizer.membership())?;
            (Some(sync_and_hash(dir, ADAPTERS)?), Some(merged_parameters))
        }
        None => (None, None),
    };
    optimizer.save_state(&dir.join(OPTIMIZER))?;
    write_json(&dir.join(STATE), state)?;
    let ema_file = ema
        .and_then(EmaState::weights)
        .map(|weights| {
            weights.clone().into_record().save(dir.join(EMA_WEIGHTS))?;
            validate_pack(&dir.join(EMA_WEIGHTS), optimizer.membership())?;
            sync_and_hash(dir, EMA_WEIGHTS)
        })
        .transpose()?;
    let files = PayloadFiles {
        model: sync_and_hash(dir, WEIGHTS)?,
        adapters: adapter_fingerprint,
        optimizer: sync_and_hash(dir, OPTIMIZER)?,
        state: fingerprint(&dir.join(STATE))?,
        ema: ema_file,
    };
    let manifest = Manifest {
        format_version: FORMAT_VERSION,
        software_version: env!("CARGO_PKG_VERSION").into(),
        burn_version: BURN_VERSION.into(),
        checkpoint_id: id,
        architecture_digest: metadata.model.digest(),
        metadata,
        parameters: optimizer.membership().to_vec(),
        merged_parameters,
        optimizer: optimizer.config(),
        muon_layout: optimizer.muon_layout().to_vec(),
        ema: ema.map(EmaState::metadata),
        files,
    };
    validate_pack(&dir.join(WEIGHTS), decoder_parameters(&manifest))?;
    write_json(&dir.join(MANIFEST), &manifest)?;
    let fingerprint = fingerprint(&dir.join(MANIFEST))?;
    let bytes = [
        files.model.bytes,
        files.optimizer.bytes,
        files.state.bytes,
        files.adapters.map_or(0, |file| file.bytes),
        files.ema.map_or(0, |file| file.bytes),
    ]
    .into_iter()
    .try_fold(fingerprint.bytes, u64::checked_add)
    .ok_or(CheckpointError::Invalid("checkpoint byte count overflow"))?;
    sync_dir(dir)?;
    Ok(PendingCheckpoint {
        dir: stage,
        published: Published {
            path: root.join(fingerprint.sha256.to_string()),
            digest: fingerprint.sha256,
            manifest,
        },
        bytes,
    })
}

/// Verify manifest compatibility and all payload checksums without loading a model.
pub fn verify(path: &Path) -> Result<Manifest, CheckpointError> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or(CheckpointError::Invalid("checkpoint path name"))?;
    let expected: Sha256Digest = name.parse().map_err(|_| {
        CheckpointError::Invalid("checkpoint directory is not a published manifest digest")
    })?;
    let manifest_path = path.join(MANIFEST);
    let (manifest, digest): (Manifest, _) = read_manifest(&manifest_path)?;
    if expected != digest {
        return Err(CheckpointError::Invalid("manifest checksum mismatch"));
    }
    if manifest.format_version != FORMAT_VERSION
        || manifest.burn_version != BURN_VERSION
        || manifest.software_version != env!("CARGO_PKG_VERSION")
        || manifest.architecture_digest != manifest.metadata.model.digest()
        || manifest.metadata.precision != Precision::F32
        || (manifest.metadata.stage == Stage::Lora) != manifest.files.adapters.is_some()
        || manifest.files.adapters.is_some() != manifest.merged_parameters.is_some()
        || (manifest.ema.is_some() && manifest.metadata.stage != Stage::Pretrain)
        || (manifest.ema.as_ref().is_some_and(EmaMetadata::is_active)
            != manifest.files.ema.is_some())
    {
        return Err(CheckpointError::Invalid(
            "manifest version, architecture digest or precision",
        ));
    }
    if let Some(ema) = manifest.ema {
        ema.validate(
            ema.config(),
            manifest.metadata.step,
            ema.last().valid_tokens,
        )
        .map_err(|_| {
            CheckpointError::Invalid("inconsistent EMA parameters or committed boundary")
        })?;
    }
    GroupedOptimizer::validate_checkpoint_layout(
        manifest.optimizer,
        &manifest.parameters,
        &manifest.muon_layout,
    )?;
    for (name, expected) in [
        (WEIGHTS, manifest.files.model),
        (OPTIMIZER, manifest.files.optimizer),
        (STATE, manifest.files.state),
    ] {
        if fingerprint(&path.join(name))? != expected {
            return Err(CheckpointError::Invalid(
                "payload checksum or length mismatch",
            ));
        }
    }
    if let Some(expected) = manifest.files.adapters
        && fingerprint(&path.join(ADAPTERS))? != expected
    {
        return Err(CheckpointError::Invalid(
            "adapter payload checksum or length mismatch",
        ));
    }
    if let Some(expected) = manifest.files.ema
        && fingerprint(&path.join(EMA_WEIGHTS))? != expected
    {
        return Err(CheckpointError::Invalid(
            "EMA payload checksum or length mismatch",
        ));
    }
    Ok(manifest)
}

/// Verify and load a decoder's native weights for export, inference or a new
/// stage. This is deliberately not an exact trainer resume mechanism.
#[tracing::instrument(level = "debug", skip_all, fields(path = %path.display()), err)]
pub fn load_model(path: &Path, device: &Device) -> Result<(Model, Manifest), CheckpointError> {
    let manifest = verify(path)?;
    validate_decoder_layout(&manifest)?;
    let model = Model::new(&manifest.metadata.model, &InitConfig::default(), device)?;
    let model = restore_model(path, model, &manifest)?;
    Ok((model, manifest))
}

/// Verify and load the detached EMA variant. This is inference/evaluation
/// state, not the live decoder used by optimiser resume.
pub fn load_ema(
    path: &Path,
    device: &Device,
) -> Result<(Manifest, EmaMetadata, Model), CheckpointError> {
    let manifest = verify(path)?;
    let metadata = manifest
        .ema
        .ok_or(CheckpointError::Invalid("checkpoint has no EMA state"))?;
    if manifest.files.ema.is_none() {
        return Err(CheckpointError::Invalid(
            "EMA has not activated at this checkpoint",
        ));
    }
    validate_decoder_layout(&manifest)?;
    let model = Model::new(&manifest.metadata.model, &InitConfig::default(), device)?;
    let weights = restore_ema(path, model, &manifest)?.ok_or(CheckpointError::Invalid(
        "EMA has not activated at this checkpoint",
    ))?;
    Ok((manifest, metadata, weights))
}

pub(crate) fn restore_ema(
    path: &Path,
    model: Model,
    manifest: &Manifest,
) -> Result<Option<Model>, CheckpointError> {
    manifest
        .files
        .ema
        .map(|_| {
            let record = path.join(EMA_WEIGHTS);
            validate_pack(&record, decoder_parameters(manifest))?;
            Ok(model.try_load_record(ModuleRecord::load(record)?)?)
        })
        .transpose()
}

/// Verified native restore for an objective-specific module and supplemental
/// state. Caller supplies an identically configured fresh autodiff module and
/// checks stage-specific recipe, data cursor and lineage before computing.
/// For LoRA the returned module is the adapter; use the original frozen
/// decoder, not the merged export, for any further objective updates.
pub fn load_native<M: Module, S: DeserializeOwned>(
    path: &Path,
    model: M,
    device: &Device,
    assignments: impl IntoIterator<Item = Assignment>,
) -> Result<(M, GroupedOptimizer, S, Manifest), CheckpointError> {
    let manifest = verify(path)?;
    let model = if manifest.files.adapters.is_some() {
        restore_adapter(path, model, &manifest)?
    } else {
        restore_model(path, model, &manifest)?
    };
    let mut optimizer = if manifest.muon_layout.is_empty() {
        GroupedOptimizer::new(&model, manifest.optimizer, assignments)?
    } else {
        GroupedOptimizer::new_with_muon_layout(
            &model,
            manifest.optimizer,
            assignments,
            manifest.muon_layout.clone(),
        )?
    };
    restore_optimizer(path, device, &mut optimizer, &manifest)?;
    let state = read_state(path)?;
    Ok((model, optimizer, state, manifest))
}

pub(crate) fn read_state<S: DeserializeOwned>(path: &Path) -> Result<S, CheckpointError> {
    read_json(&path.join(STATE))
}

pub(crate) fn restore_model<M: Module>(
    path: &Path,
    model: M,
    manifest: &Manifest,
) -> Result<M, CheckpointError> {
    validate_pack(&path.join(WEIGHTS), decoder_parameters(manifest))?;
    Ok(model.try_load_record(ModuleRecord::load(path.join(WEIGHTS))?)?)
}

pub(crate) fn restore_adapter<M: Module>(
    path: &Path,
    adapters: M,
    manifest: &Manifest,
) -> Result<M, CheckpointError> {
    let record = path.join(ADAPTERS);
    validate_pack(&record, &manifest.parameters)?;
    Ok(adapters.try_load_record(ModuleRecord::load(record)?)?)
}

pub(crate) fn restore_optimizer(
    path: &Path,
    device: &Device,
    optimizer: &mut GroupedOptimizer,
    manifest: &Manifest,
) -> Result<(), CheckpointError> {
    if optimizer.config() != manifest.optimizer
        || optimizer.membership() != manifest.parameters
        || !optimizer.matches_checkpoint_layout(&manifest.muon_layout)
    {
        return Err(CheckpointError::Invalid(
            "parameter identities, aliases, Muon layout or optimiser recipe mismatch",
        ));
    }
    optimizer.load_state(&path.join(OPTIMIZER), device, manifest.metadata.step)?;
    Ok(())
}

fn decoder_parameters(manifest: &Manifest) -> &[Membership] {
    manifest
        .merged_parameters
        .as_deref()
        .unwrap_or(&manifest.parameters)
}

fn decoder_membership(model: &Model) -> Result<Vec<Membership>, CheckpointError> {
    use std::collections::BTreeMap;
    let mut actual: BTreeMap<_, _> = model
        .parameter_paths()
        .into_iter()
        .map(|parameter| (parameter.path.clone(), parameter))
        .collect();
    let layout = parameter_layout(model.config()).map_err(ModelError::from)?;
    let layout = layout
        .into_iter()
        .map(|spec| {
            let parameter = actual
                .remove(&spec.name)
                .ok_or(CheckpointError::Invalid("merged tensor not found"))?;
            if parameter.dtype != DType::F32 || parameter.shape != spec.shape {
                return Err(CheckpointError::Invalid("merged tensor dtype or shape"));
            }
            Ok(Membership {
                id: parameter.id.val(),
                shape: parameter.shape,
                assignment: Assignment {
                    name: spec.name,
                    aliases: spec.aliases,
                    group: Group::Frozen,
                },
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if !actual.is_empty() {
        return Err(CheckpointError::Invalid("unexpected merged tensor"));
    }
    Ok(layout)
}

fn validate_decoder_layout(manifest: &Manifest) -> Result<(), CheckpointError> {
    use std::collections::BTreeMap;
    let parameters = decoder_parameters(manifest);
    let layout = parameter_layout(&manifest.metadata.model).map_err(ModelError::from)?;
    let indexed: BTreeMap<_, _> = parameters.iter().map(|p| (&p.assignment.name, p)).collect();
    if layout.len() != parameters.len()
        || layout.iter().any(|spec| {
            indexed
                .get(&spec.name)
                .is_none_or(|p| p.shape != spec.shape || p.assignment.aliases != spec.aliases)
        })
    {
        return Err(CheckpointError::Invalid(
            "decoder architecture does not match checkpoint tensor layout",
        ));
    }
    Ok(())
}

fn validate_pack(path: &Path, parameters: &[Membership]) -> Result<(), CheckpointError> {
    use std::collections::{BTreeMap, HashSet};
    let reader = Reader::from_file_exact(path)?;
    let mut tensors: BTreeMap<_, _> = reader
        .into_tensors()?
        .into_iter()
        .map(|t| (t.name.clone(), t))
        .collect();
    let mut ids = HashSet::new();
    let mut names = HashSet::new();
    for param in parameters {
        let name = &param.assignment.name;
        let t = tensors
            .remove(name)
            .ok_or(CheckpointError::Invalid("missing model tensor"))?;
        let (_, dtype, shape, id, bytes) = t.into_parts()?;
        if dtype != DType::F32
            || id != Some(param.id)
            || shape.as_slice() != param.shape
            || !ids.insert(param.id)
            || !names.insert(name)
            || param.assignment.aliases.iter().any(|a| !names.insert(a))
        {
            return Err(CheckpointError::Invalid(
                "model tensor dtype, shape, identity or alias",
            ));
        }
        let data = burn::tensor::TensorData::from_bytes(bytes, shape, dtype);
        if !data
            .as_slice::<f32>()
            .is_ok_and(|v| v.iter().all(|v| v.is_finite()))
        {
            return Err(CheckpointError::Invalid(
                "nonfinite or unaligned model tensor",
            ));
        }
    }
    if !tensors.is_empty() {
        return Err(CheckpointError::Invalid("unexpected model tensors"));
    }
    Ok(())
}

fn read_manifest(path: &Path) -> Result<(Manifest, Sha256Digest), CheckpointError> {
    let meta = at(path, fs::symlink_metadata(path))?;
    if !meta.is_file() || meta.len() > MAX_JSON_BYTES {
        return Err(CheckpointError::Invalid(
            "manifest is not a regular file or exceeds its size cap",
        ));
    }
    let mut bytes = Vec::new();
    at(
        path,
        at(path, File::open(path))?
            .take(MAX_JSON_BYTES + 1)
            .read_to_end(&mut bytes),
    )?;
    if bytes.len() as u64 != meta.len() {
        return Err(CheckpointError::Invalid("manifest changed while reading"));
    }
    Ok((serde_json::from_slice(&bytes)?, Sha256Digest::of(&bytes)))
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, CheckpointError> {
    let meta = at(path, fs::symlink_metadata(path))?;
    if !meta.is_file() || meta.len() > MAX_JSON_BYTES {
        return Err(CheckpointError::Invalid(
            "JSON is not a regular file or exceeds the checkpoint size cap",
        ));
    }
    let file = at(path, File::open(path))?;
    Ok(serde_json::from_reader(BufReader::new(
        file.take(MAX_JSON_BYTES + 1),
    ))?)
}

fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<(), CheckpointError> {
    let mut bytes = serde_json::to_vec(value)?;
    bytes.push(b'\n');
    if bytes.len() as u64 > MAX_JSON_BYTES {
        return Err(CheckpointError::Invalid("checkpoint JSON exceeds size cap"));
    }
    let mut file = at(
        path,
        OpenOptions::new().write(true).create_new(true).open(path),
    )?;
    at(path, file.write_all(&bytes))?;
    at(path, file.sync_all())
}

fn fingerprint(path: &Path) -> Result<FileFingerprint, CheckpointError> {
    let meta = at(path, fs::symlink_metadata(path))?;
    if !meta.is_file() || meta.len() > burn_pack::MAX_FILE_SIZE {
        return Err(CheckpointError::Invalid(
            "checkpoint payload not a supported regular file",
        ));
    }
    let mut file = at(path, File::open(path))?;
    let mut digest = Sha256::new();
    let mut buffer = [0; 32 * 1024];
    let mut bytes = 0u64;
    loop {
        let n = at(path, file.read(&mut buffer))?;
        if n == 0 {
            break;
        }
        bytes += n as u64;
        if bytes > meta.len() {
            return Err(CheckpointError::Invalid(
                "checkpoint payload grew while hashing",
            ));
        }
        digest.update(&buffer[..n]);
    }
    if bytes != meta.len() {
        return Err(CheckpointError::Invalid(
            "checkpoint payload changed while hashing",
        ));
    }
    let sha256 = hex::encode(digest.finalize())
        .parse()
        .map_err(|_| CheckpointError::Invalid("SHA-256 format"))?;
    Ok(FileFingerprint { bytes, sha256 })
}

fn sync_and_hash(dir: &Path, name: &str) -> Result<FileFingerprint, CheckpointError> {
    let path = dir.join(name);
    at(&path, at(&path, File::open(&path))?.sync_all())?;
    fingerprint(&path)
}

fn sync_dir(dir: &Path) -> Result<(), CheckpointError> {
    at(dir, at(dir, File::open(dir))?.sync_all())
}

#[cfg(target_os = "linux")]
fn rename_no_replace(from: &Path, to: &Path) -> io::Result<()> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};
    renameat_with(CWD, from, CWD, to, RenameFlags::NOREPLACE).map_err(io::Error::from)
}

#[cfg(not(target_os = "linux"))]
fn rename_no_replace(from: &Path, to: &Path) -> io::Result<()> {
    if to.symlink_metadata().is_ok() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "checkpoint destination already exists",
        ));
    }
    fs::rename(from, to)
}
