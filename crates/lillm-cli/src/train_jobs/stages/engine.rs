use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;

use burn::module::Module;
use lillm_core::model::Model;
use lillm_core::units::OptimizerStep;
use lillm_data::dataset::Split;
use lillm_data::tokenizer::BpeTokenizer;
use lillm_registry::JobKind;
use lillm_telemetry::events::{
    EventKind, GroupValue, LifecyclePayload, PostTrainMetricsPayload, RetentionEvidence,
    RetentionPhase, RolloutSummaryPayload,
};
use lillm_train::checkpoint::{self, Manifest, Metadata, PendingCheckpoint};
use lillm_train::evaluation::{self, EvaluationOptions, EvaluationOutcome};
use lillm_train::optim::UpdateStats;
use lillm_train::posttrain::grpo::{RolloutAudit, StoryPrompt};
use lillm_train::posttrain::{
    DistillTrainer, DpoTrainer, FullTrainer, GrpoTrainer, LoraTrainer, sft_objective,
};
use lillm_train::pretrain::TrainError;
use lillm_train::worker::WorkerError;
use serde_json::json;

use super::super::reporting::validation_payload;
use super::branch::{Branch, Sources};
use super::recipe::{Batches, HeldOutBatch, Recipe, Training};
use super::state::{HeldOut, ObjectiveScore, Score, State};
use super::{Attempt, Result, invalid};

pub(super) struct EvaluationCut {
    pub step: OptimizerStep,
    pub phase: RetentionPhase,
}

pub(super) enum Trainer {
    Full(FullTrainer),
    Lora(LoraTrainer),
    Dpo(DpoTrainer),
    Grpo(GrpoTrainer),
    Distill(DistillTrainer),
}

impl Trainer {
    pub fn new(
        recipe: &Recipe,
        base: Model,
        teacher: Option<Model>,
        branch: &Branch,
    ) -> Result<Self> {
        let optimisation = recipe.optimisation;
        Ok(
            match (
                &recipe.lora,
                recipe.dpo,
                recipe.grpo,
                recipe.distill,
                teacher,
            ) {
                (None, None, None, None, None) => Self::Full(FullTrainer::new(base, optimisation)?),
                (Some(config), None, None, None, None) => Self::Lora(LoraTrainer::new(
                    base,
                    branch.base_manifest,
                    config.clone(),
                    optimisation,
                )?),
                (None, Some(config), None, None, None) => {
                    Self::Dpo(DpoTrainer::new(base, optimisation, config.beta)?)
                }
                (None, None, Some(config), None, None) => {
                    Self::Grpo(GrpoTrainer::new(base, optimisation, config.rollout)?)
                }
                (None, None, None, Some(config), Some(teacher)) => {
                    Self::Distill(DistillTrainer::new(
                        base,
                        teacher,
                        optimisation,
                        config.config(),
                        [branch.data.train.tokenizer; 2],
                    )?)
                }
                _ => {
                    return Err(invalid(
                        "post-training recipe and verified sources do not match",
                    ));
                }
            },
        )
    }

    pub fn restore(
        recipe: &Recipe,
        base: Model,
        teacher: Option<Model>,
        branch: &Branch,
        path: &Path,
    ) -> Result<(Self, State, Manifest)> {
        // LoRA restores its native factors, never the derived merged weights.
        if matches!(recipe.stage(), checkpoint::Stage::Sft) {
            let (full, state, manifest) =
                FullTrainer::restore_native(path, base, recipe.optimisation)?;
            return Ok((Self::Full(full), state, manifest));
        }
        macro_rules! restore {
            ($trainer:ident, $kind:ident) => {{
                let (trainer, state, manifest) = $trainer.restore_native(path)?;
                (Self::$kind(trainer), state, manifest)
            }};
        }
        Ok(match Self::new(recipe, base, teacher, branch)? {
            Self::Lora(trainer) => restore!(trainer, Lora),
            Self::Dpo(trainer) => restore!(trainer, Dpo),
            Self::Grpo(trainer) => restore!(trainer, Grpo),
            Self::Distill(trainer) => restore!(trainer, Distill),
            Self::Full(_) => return Err(invalid("missing full SFT stage discriminator")),
        })
    }

    fn full(&self) -> Option<&FullTrainer> {
        match self {
            Self::Full(trainer) => Some(trainer),
            Self::Lora(_) => None,
            Self::Dpo(trainer) => Some(trainer.policy()),
            Self::Grpo(trainer) => Some(trainer.policy()),
            Self::Distill(trainer) => Some(trainer.student()),
        }
    }

    pub fn counts(&self) -> Result<(u64, u64)> {
        if let Self::Lora(trainer) = self {
            let (trainable, total) = trainer.counts()?;
            return Ok((trainable.get(), total.get()));
        }
        let model = self
            .full()
            .ok_or_else(|| invalid("missing full decoder"))?
            .model();
        let total = lillm_core::registry::count_unique_parameters(model.config())?.get();
        Ok((total, total))
    }

    pub fn stage(
        &self,
        root: &Path,
        metadata: Metadata,
        state: &State,
    ) -> Result<PendingCheckpoint> {
        if let Self::Lora(trainer) = self {
            return Ok(trainer.stage_checkpoint(root, metadata, state)?);
        }
        let trainer = self.full().ok_or_else(|| invalid("missing full decoder"))?;
        Ok(checkpoint::stage_model(
            root,
            metadata,
            trainer.model(),
            trainer.optimizer(),
            state,
        )?)
    }

    pub fn evaluate(
        &mut self,
        attempt: &mut Attempt,
        batches: &Batches,
        recipe: &Recipe,
        sources: &Sources,
        branch: &Branch,
        cut: EvaluationCut,
    ) -> Result<(HeldOut, Option<u64>)> {
        let depth = recipe.optimisation.loop_count;
        let tokenizer = &sources.tokenizer().model;
        let mut retention_sequence = None;
        let held_out = HeldOut::score(batches, |batch, split| {
            attempt.permit()?;
            let mut score = match self {
                Self::Distill(trainer) => {
                    let (metrics, [student, teacher]) = trainer
                        .evaluate(batch.response(), [tokenizer.sep_id(), tokenizer.eos_id()])?;
                    let denominator = std::f64::consts::LN_2 * batch.raw_bytes as f64;
                    Score {
                        ce_nats: metrics.student_nll,
                        response_tokens: metrics.response_tokens,
                        examples: batch.examples,
                        objective: Some(ObjectiveScore::Distill {
                            metrics,
                            raw_bytes: batch.raw_bytes,
                            student_bpb: student / denominator,
                            teacher_bpb: teacher / denominator,
                        }),
                        retention: None,
                    }
                }
                Self::Lora(trainer) => {
                    response_score(trainer.response_objective(batch.response())?, batch)
                }
                _ => {
                    let model = self
                        .full()
                        .ok_or_else(|| invalid("missing full decoder"))?
                        .model()
                        .valid();
                    response_score(sft_objective(&model, batch.response(), depth)?, batch)
                }
            };
            match self {
                Self::Dpo(trainer) => {
                    attempt.permit()?;
                    score.objective =
                        Some(ObjectiveScore::Dpo(trainer.evaluate(batch.preference()?)?));
                }
                Self::Grpo(trainer) => {
                    let seed = recipe.seed(sources.base.run.seed);
                    score.objective = Some(score_rollouts(
                        trainer,
                        attempt,
                        tokenizer,
                        &batch.rollouts,
                        split,
                        seed,
                        cut.phase == RetentionPhase::Unchanged,
                    )?);
                }
                _ => {}
            }
            if let Some((prepared, retention)) = sources.prepared().zip(branch.retention.as_ref()) {
                let model = self
                    .full()
                    .ok_or_else(|| invalid("retention requires a full decoder"))?
                    .model();
                let identity = if split == Split::Validation {
                    retention.validation
                } else {
                    retention.test
                };
                let mut source = prepared.source(
                    model.config(),
                    identity,
                    split,
                    NonZeroU64::MIN,
                    sources.base.run.seed,
                    NonZeroUsize::MIN,
                )?;
                let start = source.start();
                let options = EvaluationOptions {
                    max_batches: NonZeroU64::MIN,
                    max_rows: NonZeroU64::MIN,
                    loop_count: depth,
                };
                let report = evaluation::evaluate(
                    model,
                    &model.device(),
                    &mut source,
                    &start,
                    options,
                    || attempt.authorize_work().map_err(TrainError::Callback),
                )?;
                let EvaluationOutcome::Complete(report) = report else {
                    return Err(WorkerError::Stopped.into());
                };
                score.retention = Some(report);
            }
            if !score.ce_nats.is_finite()
                || score.response_tokens != batch.response().target_count()
            {
                return Err(invalid("held-out loss or response target count is invalid"));
            }
            if split == Split::Validation
                && let Some(report) = &score.retention
            {
                let mut payload = validation_payload(cut.step.get(), "validation", report);
                payload.retention = Some(RetentionEvidence {
                    phase: cut.phase,
                    text_sum_nll: report.text_sum_nll,
                    loop_count: report.loop_count,
                });
                retention_sequence = Some(attempt.seal_validation(&payload)?);
            }
            Ok(score)
        })?;
        Ok((held_out, retention_sequence))
    }

    pub fn update(&mut self, work: &mut Work<'_>, state: &mut State) -> Result<()> {
        if let (Self::Grpo(trainer), Training::Rollouts(prompts)) =
            (&mut *self, &work.batches.train)
        {
            return work.rollout(trainer, &prompts[state.next_example], state);
        }
        work.attempt.permit()?;
        let rate = work.recipe.schedule.at(state.step)?.multiplier;
        let index = state.next_example;
        let (tokens, update, metrics) = match (self, &work.batches.train) {
            (Self::Full(trainer), Training::Responses(batches)) => {
                let batch = &batches[index];
                let report = trainer.sft_step(batch, rate)?;
                check_tokens(report.response_tokens, batch.target_count())?;
                (
                    report.response_tokens,
                    report.update,
                    vec![metric("response_ce_nats", report.loss)],
                )
            }
            (Self::Lora(trainer), Training::Responses(batches)) => {
                let batch = &batches[index];
                let report = trainer.step(batch, rate)?;
                check_tokens(report.response_tokens, batch.target_count())?;
                (
                    report.response_tokens,
                    report.update,
                    vec![metric("response_ce_nats", report.loss)],
                )
            }
            (Self::Dpo(trainer), Training::Preferences(rows)) => {
                let row = &rows[index];
                let (report, update) = trainer.step(&row.batch, rate)?;
                (
                    row.response_tokens,
                    update,
                    vec![
                        metric("dpo_loss", report.loss),
                        metric("preference_accuracy", report.preference_accuracy),
                        metric("margin", report.margin),
                        metric("chosen_logp", report.chosen_logp),
                        metric("rejected_logp", report.rejected_logp),
                    ],
                )
            }
            (Self::Distill(trainer), Training::Responses(batches)) => {
                let batch = &batches[index];
                let (report, update) = trainer.step(batch, rate)?;
                check_tokens(report.response_tokens, batch.target_count())?;
                (
                    report.response_tokens,
                    update,
                    vec![
                        metric("distill_loss", report.loss),
                        metric("kl", report.kl),
                        metric("student_nll", report.student_nll),
                        metric("teacher_nll", report.teacher_nll),
                    ],
                )
            }
            _ => return Err(invalid("training batches do not match the objective")),
        };
        state.advance(work.batches, tokens)?;
        work.metrics(state, rate, tokens, Some(update), metrics)
    }
}

fn response_score(loss: lillm_core::loss::CeOutput, batch: &HeldOutBatch) -> Score {
    Score {
        ce_nats: loss.loss.into_scalar::<f64>(),
        response_tokens: loss.n_valid,
        examples: batch.examples,
        objective: None,
        retention: None,
    }
}

pub(super) fn score_base(
    attempt: &mut Attempt,
    batches: &Batches,
    base: &Model,
    depth: Option<u32>,
) -> Result<HeldOut> {
    let base = base.valid();
    HeldOut::score(batches, |batch, _| {
        attempt.permit()?;
        let score = response_score(sft_objective(&base, batch.response(), depth)?, batch);
        check_tokens(score.response_tokens, batch.response().target_count())?;
        if !score.ce_nats.is_finite() {
            return Err(invalid("non-finite unchanged response loss"));
        }
        Ok(score)
    })
}

fn check_tokens(actual: u64, expected: u64) -> Result<()> {
    if actual != expected {
        return Err(invalid("update did not use the exact response mask"));
    }
    Ok(())
}

pub(super) struct Work<'a> {
    pub attempt: &'a mut Attempt,
    pub recipe: &'a Recipe,
    pub batches: &'a Batches,
    pub tokenizer: &'a BpeTokenizer,
    pub kind: JobKind,
}

impl Work<'_> {
    fn rollout(
        &mut self,
        trainer: &mut GrpoTrainer,
        prompt: &StoryPrompt,
        state: &mut State,
    ) -> Result<()> {
        let config = self
            .recipe
            .grpo
            .ok_or_else(|| invalid("missing GRPO config"))?;
        let group = state.cadence();
        self.attempt.permit()?;
        let mut rollout = trainer.rollout(
            self.tokenizer,
            prompt,
            rollout_seed(config.seed, Split::Train, group),
        )?;
        let audit = rollout.audit();
        let tokens = audit.response_tokens;
        let zero = audit.zero_variance;
        let skip = zero && config.rollout.kl_coefficient == 0.0;
        let entropy = audit
            .completions
            .iter()
            .map(|row| row.behaviour_entropy)
            .sum::<f64>()
            / audit.completions.len() as f64;
        report_rollout(self.attempt, audit, Split::Train, "training", group)?;
        for epoch in 0..config.rollout.rollout_epochs {
            if state.step >= self.recipe.limit() {
                break;
            }
            self.attempt.permit()?;
            let rate = self.recipe.schedule.at(state.step)?.multiplier;
            let report = rollout.step(rate)?;
            if report.update.is_some() {
                state.advance_step()?;
            }
            let objective = report.metrics;
            self.metrics(
                state,
                rate,
                tokens,
                report.update,
                vec![
                    metric("rollout_index", group as f64),
                    metric("rollout_epoch", epoch as f64 + 1.0),
                    metric("grpo_loss", objective.loss),
                    metric("policy_loss", objective.policy_loss),
                    metric("kl", objective.kl),
                    metric("mean_ratio", objective.mean_ratio),
                    metric("clipping_fraction", objective.clipping_fraction),
                    metric("behaviour_entropy", entropy),
                    metric("update_seconds", objective.update_seconds),
                ],
            )?;
            if skip {
                break;
            }
        }
        state.finish_rollout(self.batches, tokens, zero)
    }

    fn metrics(
        &mut self,
        state: &State,
        rate: f64,
        tokens: u64,
        update: Option<UpdateStats>,
        mut metrics: Vec<GroupValue>,
    ) -> Result<()> {
        metrics.push(metric("response_tokens", tokens as f64));
        let committed = update.is_some();
        if let Some(update) = update {
            metrics.extend([
                metric("grad_norm", update.gradients.norm_before_clip),
                metric("clip_factor", update.gradients.clip_factor),
                metric("update_l2", update.update_l2),
                metric("update_rms", update.update_rms),
            ]);
        }
        if self.kind == JobKind::Grpo {
            metrics.push(metric("optimizer_updated", f64::from(u8::from(committed))));
        }
        metrics.push(metric("lr_multiplier", rate));
        self.attempt.event(
            EventKind::PostTrainMetrics,
            &PostTrainMetricsPayload {
                method: self.kind.as_str().into(),
                optimizer_step: state.step.get(),
                metrics,
            },
        )
    }
}

fn metric(name: &str, value: f64) -> GroupValue {
    GroupValue {
        group: name.into(),
        value,
    }
}

// A fresh RNG is addressed by split and group, so held-out sampling does not
// consume training entropy. The same held-out seeds compare both weights.
fn rollout_seed(seed: u64, split: Split, group: u64) -> u64 {
    let domain = match split {
        Split::Train => 0,
        Split::Validation => 1,
        Split::Test => 2,
    };
    seed.wrapping_add(group.wrapping_mul(4) | domain)
        .rotate_left(17)
}

fn score_rollouts(
    trainer: &mut GrpoTrainer,
    attempt: &mut Attempt,
    tokenizer: &BpeTokenizer,
    prompts: &[StoryPrompt],
    split: Split,
    seed: u64,
    baseline: bool,
) -> Result<ObjectiveScore> {
    let mut mean_reward = 0.0;
    let mut success_rate = 0.0;
    let mut invalid_completions = 0;
    let mut zero_variance_groups = 0;
    for (index, prompt) in prompts.iter().enumerate() {
        attempt.permit()?;
        let rollout =
            trainer.rollout(tokenizer, prompt, rollout_seed(seed, split, index as u64))?;
        let audit = rollout.audit();
        mean_reward += audit.reward_mean;
        success_rate += audit.success_rate;
        invalid_completions += audit.invalid_completions;
        zero_variance_groups += usize::from(audit.zero_variance);
        let weights = if baseline { "unchanged" } else { "trained" };
        report_rollout(attempt, audit, split, weights, index as u64)?;
    }
    Ok(ObjectiveScore::Grpo {
        prompts: prompts.len(),
        mean_reward: mean_reward / prompts.len() as f64,
        success_rate: success_rate / prompts.len() as f64,
        invalid_completions,
        zero_variance_groups,
    })
}

fn report_rollout(
    attempt: &mut Attempt,
    audit: &RolloutAudit,
    split: Split,
    weights: &str,
    index: u64,
) -> Result<()> {
    let mut event = LifecyclePayload::new("grpo_rollout");
    event.seed = Some(audit.seed);
    event.provenance =
        Some(json!({"split": split, "weights": weights, "rollout_index": index, "audit": audit}));
    attempt.event(EventKind::Lifecycle, &event)?;
    attempt.event(
        EventKind::RolloutSummary,
        &RolloutSummaryPayload {
            method: "grpo".into(),
            prompt_id: audit.prompt_id.clone(),
            group_size: u32::try_from(audit.completions.len())?,
            reward_mean: audit.reward_mean,
            reward_std: audit.reward_std,
            success_rate: audit.success_rate,
            mean_length_tokens: audit.mean_length,
            zero_variance: audit.zero_variance,
            invalid_completions: u32::try_from(audit.invalid_completions)?,
        },
    )
}
