//! Bounded local SFT, LoRA SFT, DPO, GRPO and knowledge distillation.
//!
//! Constructors take owned decoder branches; nothing mutates the source
//! checkpoint. A caller supplies the scheduled rate of each committed update,
//! and owns data lineage, checkpoint publication and energy accounting.

pub mod data;
pub mod grpo;
mod lora;
mod objectives;

pub use self::grpo::{GrpoConfig, GrpoTrainer};
pub use self::lora::{LoraArtifact, LoraTrainer};
pub use lillm_core::model::lora::{LoraConfig, Projection};

use std::path::Path;

use burn::module::Module;
use burn::optim::GradientsParams;
use burn::prelude::Tensor;
use lillm_core::loss::{CeOutput, LossError, masked_cross_entropy};
use lillm_core::model::{Model, ModelError, lora::LoraError};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::checkpoint::{self, CheckpointError, Manifest, Stage};
use crate::config::Sha256Digest;
use crate::optim::{
    AdamW, GroupedOptimizer, MatrixOptimizer, OptimError, OptimizerConfig, UpdateStats,
};

use self::data::{PreferenceBatch, ResponseBatch};
use self::objectives::{distillation, preference, sequence_scores};

/// Invalid input, objective, artefact or update. Failing a step does not
/// install that step's weights or optimiser state.
#[derive(Debug, thiserror::Error)]
pub enum PosttrainError {
    /// A recipe is incompatible with this stage or its models.
    #[error("invalid post-training recipe: {0}")]
    Config(&'static str),
    /// A sample cannot enter the specified objective.
    #[error("invalid post-training data: {0}")]
    Data(&'static str),
    /// Non-finite objective or invalid tensor readback.
    #[error("invalid numeric result: {0}")]
    Numeric(&'static str),
    /// The base or the saved adapter contents did not match.
    #[error("invalid adapter artefact: {0}")]
    Artefact(&'static str),
    /// Model validation or execution failure.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// Masked loss validation failure.
    #[error(transparent)]
    Loss(#[from] LossError),
    /// Invalid low-rank projection mapping.
    #[error(transparent)]
    Lora(#[from] LoraError),
    /// Optimiser validation or update failure.
    #[error(transparent)]
    Optimiser(#[from] OptimError),
    /// Native checkpoint verification, persistence or restore failure.
    #[error(transparent)]
    Checkpoint(#[from] CheckpointError),
}

/// Per-stage AdamW recipe, independent of the pretraining optimiser and state.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct StageOptimisation {
    /// AdamW parameters (including peak rate and decoupled weight decay).
    pub adamw: AdamW,
    /// Global gradient L2 clip bound, after the objective's normalisation.
    pub max_grad_norm: f64,
    /// Resolved recurrence for a Loop student or policy; absent for Dense/Qwen.
    pub loop_count: Option<u32>,
}

impl Default for StageOptimisation {
    fn default() -> Self {
        let mut adamw = AdamW::default();
        adamw.rate.peak_lr = 1e-4;
        Self {
            adamw,
            max_grad_norm: 1.0,
            loop_count: None,
        }
    }
}

impl StageOptimisation {
    fn check(&self, model: &Model) -> Result<(), PosttrainError> {
        if !model.device().is_autodiff() {
            return Err(PosttrainError::Config(
                "training model must be on an autodiff device",
            ));
        }
        self.validate()?;
        check_depth(model, self.loop_count)
    }

    /// Check the optimiser recipe without constructing a decoder.
    pub fn validate(self) -> Result<(), PosttrainError> {
        if !self.max_grad_norm.is_finite() || self.max_grad_norm <= 0.0 {
            return Err(PosttrainError::Config(
                "max_grad_norm must be finite and positive",
            ));
        }
        Ok(self.optimizer().validate()?)
    }

    fn optimizer(self) -> OptimizerConfig {
        OptimizerConfig {
            matrix: MatrixOptimizer::AdamW(self.adamw),
            embedding: self.adamw,
            scale: self.adamw,
            adapter: self.adamw,
        }
    }
}

fn check_depth(model: &Model, loops: Option<u32>) -> Result<(), PosttrainError> {
    match (model.config().recurrence(), loops) {
        (None, None) => Ok(()),
        (Some(r), Some(n)) if (1..=r.max_inference_loops).contains(&n) => Ok(()),
        _ => Err(ModelError::LoopCount.into()),
    }
}

/// Metrics for one committed response-only SFT update.
#[derive(Debug)]
pub struct SftStep {
    /// NLL per response target before the update.
    pub loss: f64,
    /// Number of response targets (including turn terminators).
    pub response_tokens: u64,
    /// Gradient, clipping and weight update diagnostics.
    pub update: UpdateStats,
}

/// The full-parameter masked CE (including EOS/SEP; excluding prompt and pad).
pub fn sft_objective(
    model: &Model,
    batch: &ResponseBatch,
    loop_count: Option<u32>,
) -> Result<CeOutput, PosttrainError> {
    let device = model.device();
    let logits = model.forward(batch.forward_on(&device, loop_count))?.logits;
    ce(logits, batch)
}

fn ce(logits: Tensor<3>, batch: &ResponseBatch) -> Result<CeOutput, PosttrainError> {
    let device = logits.device();
    Ok(masked_cross_entropy(
        logits,
        batch.targets.clone().to_device(&device),
        batch.mask.clone().to_device(&device),
    )?)
}

/// Full-parameter AdamW with response-only SFT.
pub struct FullTrainer {
    model: Model,
    optim: GroupedOptimizer,
    config: StageOptimisation,
}

impl FullTrainer {
    /// Build a fresh stage optimiser for an owned trainable model branch.
    pub fn new(model: Model, config: StageOptimisation) -> Result<Self, PosttrainError> {
        config.check(&model)?;
        let optim = GroupedOptimizer::for_model(&model, config.optimizer())?;
        Ok(Self {
            model,
            optim,
            config,
        })
    }

    /// Restore the full decoder and AdamW moments, not the pretraining optimiser.
    /// The caller checks the returned run lineage and objective-specific cursor.
    pub fn restore_native<S: DeserializeOwned>(
        path: &Path,
        model: Model,
        config: StageOptimisation,
    ) -> Result<(Self, S, Manifest), PosttrainError> {
        Self::restore_stage(path, model, config, Stage::Sft)
    }

    fn restore_stage<S: DeserializeOwned>(
        path: &Path,
        model: Model,
        config: StageOptimisation,
        stage: Stage,
    ) -> Result<(Self, S, Manifest), PosttrainError> {
        config.check(&model)?;
        let manifest = checkpoint::verify(path)?;
        if manifest.metadata.stage != stage || &manifest.metadata.model != model.config() {
            return Err(PosttrainError::Config(
                "checkpoint is not a compatible full-parameter state for this stage",
            ));
        }
        let model = checkpoint::restore_model(path, model, &manifest)?;
        let mut trainer = Self::new(model, config)?;
        checkpoint::restore_optimizer(
            path,
            &trainer.model.device(),
            &mut trainer.optim,
            &manifest,
        )?;
        let state = checkpoint::read_state(path)?;
        Ok((trainer, state, manifest))
    }

    /// Current policy/student weights, suitable for checkpointing.
    #[must_use]
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Live AdamW state, suitable for a native training checkpoint.
    #[must_use]
    pub fn optimizer(&self) -> &GroupedOptimizer {
        &self.optim
    }

    /// Apply one scheduled AdamW update using summed, masked next-token NLL.
    pub fn sft_step(
        &mut self,
        batch: &ResponseBatch,
        rate: f64,
    ) -> Result<SftStep, PosttrainError> {
        let loss = sft_objective(&self.model, batch, self.config.loop_count)?;
        let [mean] = read_metrics([loss.loss])?;
        let update = self.step(loss.sum_nll, loss.n_valid, rate)?;
        Ok(SftStep {
            loss: mean,
            response_tokens: loss.n_valid,
            update,
        })
    }

    fn step(
        &mut self,
        sum: Tensor<1>,
        normalizer: u64,
        rate: f64,
    ) -> Result<UpdateStats, PosttrainError> {
        let grads = GradientsParams::from_grads(sum.backward(), &self.model);
        let (next, update) = self.optim.step(
            &self.model,
            grads,
            normalizer,
            self.config.max_grad_norm,
            rate,
        )?;
        self.model = next;
        Ok(update)
    }
}

/// Pre-update DPO metrics. Sequence log probabilities are sums, never token
/// averages. Margin is the policy's chosen-minus-rejected log probability.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct DpoMetrics {
    /// Stable negative log-sigmoid, averaged over pairs.
    pub loss: f64,
    /// Mean policy margin (before subtracting the reference margin).
    pub margin: f64,
    /// Fraction of pairs where the reference-adjusted margin is positive.
    pub preference_accuracy: f64,
    /// Mean chosen sequence log probability.
    pub chosen_logp: f64,
    /// Mean rejected sequence log probability.
    pub rejected_logp: f64,
}

/// An independent branch from the common SFT checkpoint, with an immutable
/// reference on the inner (non-autodiff) device.
pub struct DpoTrainer {
    trainer: FullTrainer,
    reference: Model,
    beta: f64,
}

impl DpoTrainer {
    /// Start policy and reference from exactly the same weights. The reference
    /// is built internally and cannot be replaced or passed to the optimiser.
    pub fn new(model: Model, config: StageOptimisation, beta: f64) -> Result<Self, PosttrainError> {
        Self::validate_beta(beta)?;
        let reference = model.valid();
        Ok(Self {
            trainer: FullTrainer::new(model, config)?,
            reference,
            beta,
        })
    }

    /// Validate the recipe's DPO scale without loading checkpoint weights.
    pub fn validate_beta(beta: f64) -> Result<(), PosttrainError> {
        if !positive_f32(beta) {
            return Err(PosttrainError::Config(
                "DPO beta must be finite and positive in FP32",
            ));
        }
        Ok(())
    }

    /// Restore the live policy and AdamW while keeping the original SFT reference.
    /// Construct this trainer from the exact base before calling this method;
    /// the caller verifies the returned manifest's branch lineage and cursor.
    pub fn restore_native<S: DeserializeOwned>(
        mut self,
        path: &Path,
    ) -> Result<(Self, S, Manifest), PosttrainError> {
        let (trainer, state, manifest) =
            FullTrainer::restore_stage(path, self.trainer.model, self.trainer.config, Stage::Dpo)?;
        self.trainer = trainer;
        Ok((self, state, manifest))
    }

    /// Current policy and AdamW state.
    #[must_use]
    pub fn policy(&self) -> &FullTrainer {
        &self.trainer
    }

    /// Compute held-out metrics without changing policy, reference or AdamW state.
    pub fn evaluate(&self, batch: &PreferenceBatch) -> Result<DpoMetrics, PosttrainError> {
        let policy = self.trainer.model.valid();
        Ok(self.objective(&policy, batch)?.0)
    }

    /// Apply one scheduled DPO update, averaging over preference pairs.
    pub fn step(
        &mut self,
        batch: &PreferenceBatch,
        rate: f64,
    ) -> Result<(DpoMetrics, UpdateStats), PosttrainError> {
        let (metrics, sum, pairs) = self.objective(&self.trainer.model, batch)?;
        let update = self.trainer.step(sum, pairs, rate)?;
        Ok((metrics, update))
    }

    fn objective(
        &self,
        policy: &Model,
        batch: &PreferenceBatch,
    ) -> Result<(DpoMetrics, Tensor<1>, u64), PosttrainError> {
        let loops = self.trainer.config.loop_count;
        let device = policy.device();
        let chosen = sequence_scores(policy, &batch.chosen, loops)?;
        let rejected = sequence_scores(policy, &batch.rejected, loops)?;
        let reference_margin = (sequence_scores(&self.reference, &batch.chosen, loops)?
            - sequence_scores(&self.reference, &batch.rejected, loops)?)
        .to_device(&device);
        let pairs = chosen.dims()[0] as u64;
        let margin = chosen.clone() - rejected.clone();
        let relative = margin.clone() - reference_margin;
        let loss = preference(relative.clone(), self.beta);
        let [
            mean_loss,
            margin,
            preference_accuracy,
            chosen_logp,
            rejected_logp,
        ] = read_metrics([
            loss.clone().mean(),
            margin.mean(),
            relative.greater_elem(0.0).float().mean(),
            chosen.mean(),
            rejected.mean(),
        ])?;
        Ok((
            DpoMetrics {
                loss: mean_loss,
                margin,
                preference_accuracy,
                chosen_logp,
                rejected_logp,
            },
            loss.sum(),
            pairs,
        ))
    }
}

/// Knowledge distillation mixture and reference-depth configuration.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DistillConfig {
    /// Positive temperature applied to both teacher and student logits.
    pub temperature: f64,
    /// Weight on `T² KL(teacher || student)`; `1-alpha` is the hard-label weight.
    pub alpha: f64,
    /// Teacher's runtime Loop depth, or `None` for a non-Loop teacher.
    pub teacher_loop_count: Option<u32>,
}

impl DistillConfig {
    /// Validate the mixture without allocating student or teacher weights.
    pub fn validate(self) -> Result<(), PosttrainError> {
        if !positive_f32(self.temperature)
            || !positive_f32(self.temperature * self.temperature)
            || !(0.0..=1.0).contains(&self.alpha)
        {
            return Err(PosttrainError::Config(
                "distillation requires representable T, T² > 0 and alpha in [0,1]",
            ));
        }
        Ok(())
    }
}

/// Pre-update distillation diagnostics on exactly the same masked targets.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct DistillMetrics {
    /// Mixed objective per response token.
    pub loss: f64,
    /// Unscaled teacher-to-student KL per response token.
    pub kl: f64,
    /// Student hard-label NLL per response token.
    pub student_nll: f64,
    /// Teacher hard-label NLL per response token.
    pub teacher_nll: f64,
    /// Number of valid response targets.
    pub response_tokens: u64,
}

/// Online distillation from a separate, larger, frozen local model.
pub struct DistillTrainer {
    student: FullTrainer,
    teacher: Model,
    config: DistillConfig,
}

impl DistillTrainer {
    /// Build a fresh student stage. `tokenizers` are the verified checkpoint
    /// tokenizer IDs in `[student, teacher]` order; using one checked batch
    /// for both guarantees equal template, tokenisation and masks.
    pub fn new(
        student: Model,
        teacher: Model,
        optimisation: StageOptimisation,
        config: DistillConfig,
        tokenizers: [Sha256Digest; 2],
    ) -> Result<Self, PosttrainError> {
        if tokenizers[0] != tokenizers[1]
            || teacher.config().shape().vocab_size != student.config().shape().vocab_size
        {
            return Err(PosttrainError::Config(
                "teacher and student must share a tokenizer and vocabulary",
            ));
        }
        if teacher.num_params() <= student.num_params() {
            return Err(PosttrainError::Config(
                "teacher must have more parameters than the student",
            ));
        }
        config.validate()?;
        check_depth(&teacher, config.teacher_loop_count)?;
        Ok(Self {
            student: FullTrainer::new(student, optimisation)?,
            teacher: teacher.valid(),
            config,
        })
    }

    /// Current student weights and optimiser state.
    #[must_use]
    pub fn student(&self) -> &FullTrainer {
        &self.student
    }

    /// Restore the live student and AdamW without replacing the frozen teacher.
    /// The caller verifies the returned manifest's exact branch and data cursor.
    pub fn restore_native<S: DeserializeOwned>(
        mut self,
        path: &Path,
    ) -> Result<(Self, S, Manifest), PosttrainError> {
        let (student, state, manifest) = FullTrainer::restore_stage(
            path,
            self.student.model,
            self.student.config,
            Stage::Distillation,
        )?;
        self.student = student;
        Ok((self, state, manifest))
    }

    /// Score both frozen models over the same held-out targets. The two
    /// natural-text NLL sums are in `[student, teacher]` order and exclude the
    /// internal turn terminators; divide by the exact target bytes for BPB.
    pub fn evaluate(
        &self,
        batch: &ResponseBatch,
        terminators: [u16; 2],
    ) -> Result<(DistillMetrics, [f64; 2]), PosttrainError> {
        let policy = self.student.model.valid();
        let (student, teacher) = self.logits(&policy, batch)?;
        let device = policy.device();
        let targets = batch.targets.clone().to_device(&device);
        let natural = terminators
            .into_iter()
            .fold(batch.mask.clone().to_device(&device), |mask, id| {
                mask.bool_and(targets.clone().equal_elem(i32::from(id)).bool_not())
            });
        let student_text = masked_cross_entropy(student.clone(), targets.clone(), natural.clone())?;
        let teacher_text =
            masked_cross_entropy(teacher.clone().to_device(&device), targets, natural)?;
        let nll = read_metrics([student_text.sum_nll, teacher_text.sum_nll])?;
        let (metrics, _) = self.objective(batch, student, teacher)?;
        Ok((metrics, nll))
    }

    /// Apply one scheduled student update. The teacher never builds a graph.
    pub fn step(
        &mut self,
        batch: &ResponseBatch,
        rate: f64,
    ) -> Result<(DistillMetrics, UpdateStats), PosttrainError> {
        let (student, teacher) = self.logits(&self.student.model, batch)?;
        let (metrics, mixed) = self.objective(batch, student, teacher)?;
        let update = self.student.step(mixed, batch.valid, rate)?;
        Ok((metrics, update))
    }

    fn logits(
        &self,
        policy: &Model,
        batch: &ResponseBatch,
    ) -> Result<(Tensor<3>, Tensor<3>), PosttrainError> {
        let teacher = self
            .teacher
            .forward(batch.forward_on(&self.teacher.device(), self.config.teacher_loop_count))?
            .logits;
        let student = policy
            .forward(batch.forward_on(&policy.device(), self.student.config.loop_count))?
            .logits;
        Ok((student, teacher))
    }

    fn objective(
        &self,
        batch: &ResponseBatch,
        student: Tensor<3>,
        teacher: Tensor<3>,
    ) -> Result<(DistillMetrics, Tensor<1>), PosttrainError> {
        let device = student.device();
        let student_nll = ce(student.clone(), batch)?;
        let teacher_nll = ce(teacher.clone(), batch)?;
        let kl = distillation(
            student,
            teacher.to_device(&device),
            batch.mask.clone().to_device(&device),
            self.config.temperature,
        );
        let mixed = kl
            .clone()
            .mul_scalar(self.config.alpha * self.config.temperature.powi(2))
            + student_nll.sum_nll.mul_scalar(1.0 - self.config.alpha);
        let count = batch.valid as f64;
        let [loss, kl, student_nll, teacher_nll] = read_metrics([
            mixed.clone().div_scalar(count),
            kl.div_scalar(count),
            student_nll.loss,
            teacher_nll.loss.to_device(&device),
        ])?;
        let metrics = DistillMetrics {
            loss,
            kl,
            student_nll,
            teacher_nll,
            response_tokens: batch.valid,
        };
        Ok((metrics, mixed))
    }
}

fn positive_f32(value: f64) -> bool {
    let value = value as f32;
    value.is_normal() && value > 0.0
}

fn read_metrics<const N: usize>(scalars: [Tensor<1>; N]) -> Result<[f64; N], PosttrainError> {
    // Metrics should not extend the graph or cause N device synchronisations.
    let data = Tensor::cat(scalars.into_iter().map(|t| t.detach()).collect(), 0).into_data();
    let values: &[f32; N] = data
        .as_slice::<f32>()
        .ok()
        .and_then(|values| values.try_into().ok())
        .ok_or(PosttrainError::Numeric("expected FP32 scalars"))?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(PosttrainError::Numeric("non-finite objective or metric"));
    }
    Ok(values.map(f64::from))
}

#[cfg(test)]
mod tests;
