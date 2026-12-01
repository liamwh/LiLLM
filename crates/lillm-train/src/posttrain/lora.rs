use std::collections::BTreeMap;
use std::path::Path;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::optim::GradientsParams;
use burn::prelude::Tensor;
use burn::tensor::{DType, TensorData};
use lillm_core::model::{Model, lora::LoraAdapters};
use lillm_core::units::ParamCount;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};

use crate::checkpoint::{self, Manifest, Metadata, PendingCheckpoint, Stage};
use crate::config::Sha256Digest;
use crate::optim::{Assignment, Group, GroupedOptimizer};

use super::{
    LoraConfig, PosttrainError, ResponseBatch, SftStep, StageOptimisation, ce, read_metrics,
};

const ADAPTER_FORMAT: &str = "lillm.lora.v1";

/// Adapter metadata plus portable, bit-exact FP32 factors. No base weights or
/// optimiser moments are included; callers can serialise this artefact as JSON
/// or publish the adapter's native module and optimiser in a full checkpoint.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LoraArtifact {
    format: String,
    base_checkpoint: Sha256Digest,
    base_weights: Sha256Digest,
    architecture: String,
    config: LoraConfig,
    factors: BTreeMap<String, FactorRecord>,
    checksum: Sha256Digest,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct FactorRecord {
    shape: Vec<usize>,
    bits: Vec<u32>,
}

impl LoraArtifact {
    /// Checkpoint manifest SHA-256 this adapter was trained against.
    #[must_use]
    pub const fn base_checkpoint(&self) -> Sha256Digest {
        self.base_checkpoint
    }

    /// Rank, scale, seed and exact target mapping.
    #[must_use]
    pub fn config(&self) -> &LoraConfig {
        &self.config
    }

    fn checksum(&self) -> Result<Sha256Digest, PosttrainError> {
        let mut hash = Sha256::new();
        hash_string(&mut hash, &self.format);
        hash_string(&mut hash, &self.base_checkpoint.to_string());
        hash_string(&mut hash, &self.base_weights.to_string());
        hash_string(&mut hash, &self.architecture);
        let config = serde_json::to_vec(&self.config)
            .map_err(|_| PosttrainError::Artefact("invalid adapter recipe"))?;
        hash_size(&mut hash, config.len());
        hash.update(config);
        hash_size(&mut hash, self.factors.len());
        for (name, factor) in &self.factors {
            hash_string(&mut hash, name);
            hash_shape(&mut hash, &factor.shape);
            hash_size(&mut hash, factor.bits.len());
            for bits in &factor.bits {
                hash.update(bits.to_le_bytes());
            }
        }
        finish_hash(hash)
    }
}

/// LoRA SFT with the checkpoint base frozen and no optimiser membership for
/// its weights. Only the small A/B module is updated or serialised as an adapter.
pub struct LoraTrainer {
    base: Model,
    base_checkpoint: Sha256Digest,
    base_weights: Sha256Digest,
    adapters: LoraAdapters,
    optimizer: GroupedOptimizer,
    optimisation: StageOptimisation,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct NativeAdapterState<S> {
    base_checkpoint: Sha256Digest,
    base_weights: Sha256Digest,
    adapter: LoraConfig,
    trainer: S,
}

impl LoraTrainer {
    /// Create a branch from a verified checkpoint. Alongside the supplied
    /// checkpoint digest, hash the live base so a caller cannot reload an
    /// adapter on another model sharing the same architecture and claimed ID.
    pub fn new(
        base: Model,
        base_checkpoint: Sha256Digest,
        config: LoraConfig,
        optimisation: StageOptimisation,
    ) -> Result<Self, PosttrainError> {
        optimisation.check(&base)?;
        let base = base.freeze();
        let base_weights = model_fingerprint(&base)?;
        let adapters = LoraAdapters::new(&base, config)?;
        Self::from_parts(base, base_checkpoint, base_weights, adapters, optimisation)
    }

    /// Validate checksum, checkpoint digest, actual base contents, architecture
    /// and every named factor before attaching the adapter. This starts fresh
    /// AdamW state; use a native training checkpoint for optimiser resume.
    pub fn from_artifact(
        base: Model,
        base_checkpoint: Sha256Digest,
        artifact: LoraArtifact,
        optimisation: StageOptimisation,
    ) -> Result<Self, PosttrainError> {
        optimisation.check(&base)?;
        if artifact.format != ADAPTER_FORMAT
            || artifact.base_checkpoint != base_checkpoint
            || artifact.architecture != base.config().digest()
            || artifact.checksum()? != artifact.checksum
        {
            return Err(PosttrainError::Artefact(
                "wrong format, base checkpoint, architecture or checksum",
            ));
        }
        let base = base.freeze();
        let base_weights = model_fingerprint(&base)?;
        if base_weights != artifact.base_weights {
            return Err(PosttrainError::Artefact(
                "live base weights differ from the adapter base",
            ));
        }
        let adapters = LoraAdapters::new(&base, artifact.config)?;
        let mut loader = LoadFactors {
            path: ParamPath::default(),
            factors: artifact.factors,
            valid: true,
        };
        let adapters = adapters.map(&mut loader);
        if !loader.valid || !loader.factors.is_empty() {
            return Err(PosttrainError::Artefact(
                "unexpected, missing, non-finite or mis-shaped factor",
            ));
        }
        Self::from_parts(base, base_checkpoint, base_weights, adapters, optimisation)
    }

    fn from_parts(
        base: Model,
        base_checkpoint: Sha256Digest,
        base_weights: Sha256Digest,
        adapters: LoraAdapters,
        optimisation: StageOptimisation,
    ) -> Result<Self, PosttrainError> {
        let mut names = FactorNames::default();
        adapters.visit(&mut names);
        let optimizer =
            GroupedOptimizer::new(&adapters, optimisation.optimizer(), names.assignments)?;
        Ok(Self {
            base,
            base_checkpoint,
            base_weights,
            adapters,
            optimizer,
            optimisation,
        })
    }

    /// Base weights, with all gradient tracking disabled.
    #[must_use]
    pub fn base(&self) -> &Model {
        &self.base
    }

    /// Adapter-only module and membership for native checkpoints.
    #[must_use]
    pub fn adapters(&self) -> &LoraAdapters {
        &self.adapters
    }

    /// Adapter-only optimiser state, suitable for a native checkpoint.
    #[must_use]
    pub fn optimizer(&self) -> &GroupedOptimizer {
        &self.optimizer
    }

    /// Trainable scalar count and total unique scalar count (adapter plus base).
    pub fn counts(&self) -> Result<(ParamCount, ParamCount), PosttrainError> {
        let trainable = ParamCount::new(self.adapters.num_params() as u64);
        let total = trainable
            .checked_add(ParamCount::new(self.base.num_params() as u64))
            .ok_or(PosttrainError::Numeric("parameter count overflow"))?;
        Ok((trainable, total))
    }

    /// Compute current unmerged logits; useful for comparing to a merged export.
    pub fn logits(&self, batch: &ResponseBatch) -> Result<Tensor<3>, PosttrainError> {
        let device = self.base.device();
        Ok(self
            .base
            .forward_with_lora(
                batch.forward_on(&device, self.optimisation.loop_count),
                &self.adapters,
            )?
            .logits)
    }

    /// One scheduled AdamW update using the same response-only NLL as full SFT.
    pub fn step(&mut self, batch: &ResponseBatch, rate: f64) -> Result<SftStep, PosttrainError> {
        let loss = self.response_objective(batch)?;
        let [mean] = read_metrics([loss.loss])?;
        let grads = GradientsParams::from_grads(loss.sum_nll.backward(), &self.adapters);
        let (next, update) = self.optimizer.step(
            &self.adapters,
            grads,
            loss.n_valid,
            self.optimisation.max_grad_norm,
            rate,
        )?;
        self.adapters = next;
        Ok(SftStep {
            loss: mean,
            response_tokens: loss.n_valid,
            update,
        })
    }

    /// Masked response-only cross-entropy on the unmerged decoder.
    pub fn response_objective(
        &self,
        batch: &ResponseBatch,
    ) -> Result<lillm_core::loss::CeOutput, PosttrainError> {
        ce(self.logits(batch)?, batch)
    }

    /// Restore native factors and their AdamW moments onto this exact frozen
    /// base. The separately published merged decoder never enters training.
    pub fn restore_native<S: DeserializeOwned>(
        mut self,
        path: &Path,
    ) -> Result<(Self, S, Manifest), PosttrainError> {
        let device = self.base.device();
        let manifest = checkpoint::verify(path)?;
        if manifest.metadata.stage != Stage::Lora || &manifest.metadata.model != self.base.config()
        {
            return Err(PosttrainError::Artefact(
                "checkpoint is not a compatible LoRA state",
            ));
        }
        let state: NativeAdapterState<S> = checkpoint::read_state(path)?;
        if state.base_checkpoint != self.base_checkpoint
            || state.base_weights != self.base_weights
            || &state.adapter != self.adapters.config()
        {
            return Err(PosttrainError::Artefact(
                "native factors require their exact base and target mapping",
            ));
        }
        let adapters = checkpoint::restore_adapter(path, self.adapters, &manifest)?;
        let assignments = self
            .optimizer
            .membership()
            .iter()
            .map(|m| m.assignment.clone());
        let mut optimizer =
            GroupedOptimizer::new(&adapters, self.optimisation.optimizer(), assignments)?;
        checkpoint::restore_optimizer(path, &device, &mut optimizer, &manifest)?;
        self.adapters = adapters;
        self.optimizer = optimizer;
        Ok((self, state.trainer, manifest))
    }

    /// Stage a merged decoder for inference and independent factors plus
    /// optimiser state for exact resume against the unmodified base.
    pub fn stage_checkpoint<S: Serialize>(
        &self,
        root: &Path,
        metadata: Metadata,
        state: &S,
    ) -> Result<PendingCheckpoint, PosttrainError> {
        let state = NativeAdapterState {
            base_checkpoint: self.base_checkpoint,
            base_weights: self.base_weights,
            adapter: self.adapters.config().clone(),
            trainer: state,
        };
        Ok(checkpoint::stage_lora(
            root,
            metadata,
            &self.merged()?,
            &self.adapters,
            &self.optimizer,
            &state,
        )?)
    }

    /// A normal, non-autodiff decoder with `W + (alpha/r) B A` in its weights.
    /// Does not modify the adapter or frozen base. For comparison or export.
    pub fn merged(&self) -> Result<Model, PosttrainError> {
        Ok(self.base.valid().merge_lora(&self.adapters.valid())?)
    }

    /// Snapshot a portable adapter against its live and checkpoint base IDs.
    pub fn artifact(&self) -> Result<LoraArtifact, PosttrainError> {
        let mut collector = CollectFactors::default();
        self.adapters.visit(&mut collector);
        if collector.invalid {
            return Err(PosttrainError::Artefact("invalid FP32 factor"));
        }
        let mut artifact = LoraArtifact {
            format: ADAPTER_FORMAT.into(),
            base_checkpoint: self.base_checkpoint,
            base_weights: self.base_weights,
            architecture: self.base.config().digest(),
            config: self.adapters.config().clone(),
            factors: collector.factors,
            checksum: self.base_weights,
        };
        artifact.checksum = artifact.checksum()?;
        Ok(artifact)
    }
}

#[derive(Default)]
struct ParamPath(String);

impl ParamPath {
    fn enter(&mut self, name: &str) {
        if !self.0.is_empty() {
            self.0.push('.');
        }
        self.0.push_str(name);
    }

    fn exit(&mut self) {
        self.0.truncate(self.0.rfind('.').unwrap_or(0));
    }
}

#[derive(Default)]
struct FactorNames {
    path: ParamPath,
    assignments: Vec<Assignment>,
}

impl ModuleVisitor for FactorNames {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.enter(name);
    }
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.exit();
    }
    fn visit_float<const D: usize>(&mut self, _: &Param<Tensor<D>>) {
        self.assignments.push(Assignment {
            name: self.path.0.clone(),
            aliases: Vec::new(),
            group: Group::Adapter,
        });
    }
}

#[derive(Default)]
struct CollectFactors {
    path: ParamPath,
    factors: BTreeMap<String, FactorRecord>,
    invalid: bool,
}

impl ModuleVisitor for CollectFactors {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.enter(name);
    }
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.exit();
    }
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if self.invalid {
            return;
        }
        let data = param.val().into_data();
        let Ok(values) = data.as_slice::<f32>() else {
            self.invalid = true;
            return;
        };
        if D != 2 || values.iter().any(|value| !value.is_finite()) {
            self.invalid = true;
            return;
        }
        let record = FactorRecord {
            shape: data.shape().to_vec(),
            bits: values.iter().map(|value| value.to_bits()).collect(),
        };
        self.invalid = self.factors.insert(self.path.0.clone(), record).is_some();
    }
}

struct LoadFactors {
    path: ParamPath,
    factors: BTreeMap<String, FactorRecord>,
    valid: bool,
}

impl ModuleMapper for LoadFactors {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.enter(name);
    }
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.exit();
    }
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if !self.valid {
            return param;
        }
        let Some(record) = self.factors.remove(&self.path.0) else {
            self.valid = false;
            return param;
        };
        let value = param.val();
        let shape = value.dims();
        if record.shape != shape || record.bits.len() != shape.iter().product::<usize>() {
            self.valid = false;
            return param;
        }
        let values = record
            .bits
            .into_iter()
            .map(f32::from_bits)
            .collect::<Vec<_>>();
        if values.iter().any(|value| !value.is_finite()) {
            self.valid = false;
            return param;
        }
        param.map(|_| {
            Tensor::from_data(TensorData::new(values, shape), &value.device()).require_grad()
        })
    }
}

pub(super) fn model_fingerprint(model: &Model) -> Result<Sha256Digest, PosttrainError> {
    #[derive(Default)]
    struct Fingerprint {
        path: ParamPath,
        hash: Sha256,
        invalid: bool,
    }
    impl ModuleVisitor for Fingerprint {
        fn enter_module(&mut self, name: &str, _: &str) {
            self.path.enter(name);
        }
        fn exit_module(&mut self, _: &str, _: &str) {
            self.path.exit();
        }
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if self.invalid {
                return;
            }
            let value = param.val();
            if value.dtype() != DType::F32 {
                self.invalid = true;
                return;
            }
            let data = value.into_data();
            let Ok(values) = data.as_slice::<f32>() else {
                self.invalid = true;
                return;
            };
            hash_string(&mut self.hash, &self.path.0);
            hash_shape(&mut self.hash, data.shape());
            for value in values {
                self.hash.update(value.to_le_bytes());
            }
        }
    }
    let mut visitor = Fingerprint::default();
    hash_string(&mut visitor.hash, &model.config().digest());
    model.visit(&mut visitor);
    if visitor.invalid {
        return Err(PosttrainError::Artefact("base weights must be FP32"));
    }
    finish_hash(visitor.hash)
}

fn hash_shape(hash: &mut Sha256, shape: &[usize]) {
    hash_size(hash, shape.len());
    for &axis in shape {
        hash_size(hash, axis);
    }
}

fn hash_size(hash: &mut Sha256, value: usize) {
    hash.update((value as u64).to_le_bytes());
}

fn hash_string(hash: &mut Sha256, text: &str) {
    hash_size(hash, text.len());
    hash.update(text);
}

fn finish_hash(hash: Sha256) -> Result<Sha256Digest, PosttrainError> {
    hex::encode(hash.finalize())
        .parse()
        .map_err(|_| PosttrainError::Artefact("cannot encode digest"))
}
