use std::path::Path;
use std::time::Instant;

use jiff::Timestamp;
use lillm_core::units::OptimizerStep;
use lillm_data::dataset::Split;
use lillm_registry::CheckpointRecord;
use lillm_telemetry::events::{CheckpointPayload, EventKind, ResumePayload};
use lillm_train::checkpoint::{PendingCheckpoint, Stage};
use lillm_train::evaluation::EvaluationReport;
use lillm_train::posttrain::{DistillMetrics, DpoMetrics};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use super::super::inputs::{RegisteredCheckpoint, checkpoint_kind};
use super::super::reporting::Attempt;
use super::super::{Result, invalid};
use super::branch::Branch;
use super::recipe::{Batches, Recipe};

const STATE_VERSION: u32 = 1;

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Score {
    pub ce_nats: f64,
    pub response_tokens: u64,
    pub examples: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<ObjectiveScore>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retention: Option<EvaluationReport>,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub(super) enum ObjectiveScore {
    Dpo(DpoMetrics),
    Grpo {
        prompts: usize,
        mean_reward: f64,
        success_rate: f64,
        invalid_completions: usize,
        zero_variance_groups: usize,
    },
    Distill {
        metrics: DistillMetrics,
        raw_bytes: usize,
        student_bpb: f64,
        teacher_bpb: f64,
    },
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct HeldOut {
    pub validation: Score,
    pub test: Score,
}

impl HeldOut {
    pub fn score(
        batches: &Batches,
        mut score: impl FnMut(&super::recipe::HeldOutBatch, Split) -> Result<Score>,
    ) -> Result<Self> {
        Ok(Self {
            validation: score(&batches.validation, Split::Validation)?,
            test: score(&batches.test, Split::Test)?,
        })
    }

    fn matches(self, batches: &Batches, stage: Stage) -> bool {
        [
            (self.validation, &batches.validation),
            (self.test, &batches.test),
        ]
        .into_iter()
        .all(|(score, batch)| {
            let objective_matches = match (stage, score.objective) {
                (Stage::Sft | Stage::Lora, None) => true,
                (Stage::Dpo, Some(ObjectiveScore::Dpo(_))) => true,
                (Stage::Grpo, Some(ObjectiveScore::Grpo { prompts, .. })) => {
                    prompts == batch.rollouts.len()
                }
                (
                    Stage::Distillation,
                    Some(ObjectiveScore::Distill {
                        metrics, raw_bytes, ..
                    }),
                ) => {
                    raw_bytes == batch.raw_bytes && metrics.response_tokens == score.response_tokens
                }
                _ => false,
            };
            objective_matches
                && score.retention.is_some() == matches!(stage, Stage::Dpo | Stage::Grpo)
                && score.ce_nats.is_finite()
                && score.response_tokens == batch.response().target_count()
                && score.examples == batch.examples
        })
    }
}

#[derive(Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Rollouts {
    pub completed: u64,
    pub zero_variance: u64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct State {
    version: u32,
    pub step: OptimizerStep,
    pub next_example: usize,
    pub response_tokens: u64,
    pub unchanged: HeldOut,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rollouts: Option<Rollouts>,
}

impl State {
    pub fn start(unchanged: HeldOut, recipe: &Recipe) -> Self {
        Self {
            version: STATE_VERSION,
            step: OptimizerStep::ZERO,
            next_example: 0,
            response_tokens: 0,
            unchanged,
            rollouts: recipe.grpo.map(|_| Rollouts::default()),
        }
    }

    pub fn validate(&self, batches: &Batches, recipe: &Recipe, step: OptimizerStep) -> Result<()> {
        let progress_matches = match (&self.rollouts, recipe.grpo) {
            (None, None) => {
                self.next_example == batches.train.cursor(step.get())
                    && batches.train.target_count(step)? == Some(self.response_tokens)
            }
            (Some(cursor), Some(grpo)) => {
                let group = grpo.rollout.group_size as u64;
                let max_epochs = grpo.rollout.rollout_epochs as u64;
                let updated = if grpo.rollout.kl_coefficient == 0.0 {
                    cursor.completed.saturating_sub(cursor.zero_variance)
                } else {
                    cursor.completed
                };
                recipe
                    .rollout_limit()
                    .is_some_and(|limit| cursor.completed <= limit.get())
                    && cursor.zero_variance <= cursor.completed
                    && self.next_example == batches.train.cursor(cursor.completed)
                    && step.get() == updated.saturating_mul(max_epochs).min(recipe.limit().get())
                    && self.response_tokens >= cursor.completed.saturating_mul(group)
                    && self.response_tokens
                        <= cursor
                            .completed
                            .saturating_mul(group)
                            .saturating_mul(grpo.rollout.max_new_tokens as u64)
            }
            _ => false,
        };
        if self.version != STATE_VERSION
            || self.step != step
            || self.step > recipe.limit()
            || !progress_matches
            || !self.unchanged.matches(batches, recipe.stage())
        {
            return Err(invalid(
                "post-training checkpoint does not match the objective, step, cursor or held-out coverage",
            ));
        }
        Ok(())
    }

    pub fn advance(&mut self, batches: &Batches, response_tokens: u64) -> Result<()> {
        self.advance_step()?;
        self.next_example = batches.train.cursor(self.step.get());
        self.add_tokens(response_tokens)
    }

    pub fn advance_step(&mut self) -> Result<()> {
        self.step = self
            .step
            .checked_next()
            .ok_or_else(|| invalid("post-training step overflow"))?;
        Ok(())
    }

    pub fn finish_rollout(
        &mut self,
        batches: &Batches,
        tokens: u64,
        zero_variance: bool,
    ) -> Result<()> {
        let rollouts = self
            .rollouts
            .as_mut()
            .ok_or_else(|| invalid("missing GRPO cursor"))?;
        rollouts.completed += 1;
        rollouts.zero_variance += u64::from(zero_variance);
        self.next_example = batches.train.cursor(rollouts.completed);
        self.add_tokens(tokens)
    }

    fn add_tokens(&mut self, tokens: u64) -> Result<()> {
        self.response_tokens = self
            .response_tokens
            .checked_add(tokens)
            .ok_or_else(|| invalid("post-training response token count overflow"))?;
        Ok(())
    }

    pub fn cadence(&self) -> u64 {
        self.rollouts
            .as_ref()
            .map_or_else(|| self.step.get(), |groups| groups.completed)
    }
}

pub(super) fn record(
    attempt: &mut Attempt,
    branch: &Branch,
    head: &mut Option<Uuid>,
    root: &Path,
    retention_validation_sequence: Option<u64>,
    stage: impl FnOnce(&Path) -> Result<PendingCheckpoint>,
) -> Result<Uuid> {
    attempt.permit()?;
    let started = Instant::now();
    let staged = stage(root)?;
    let published = staged.publication();
    let meta = &published.manifest.metadata;
    let mut metrics = json!({"metrics_sequence": attempt.metrics_sequence()});
    if let Some(sequence) = retention_validation_sequence {
        metrics["retention_validation_sequence"] = json!(sequence);
    }
    let record = CheckpointRecord {
        id: published.manifest.checkpoint_id,
        run_id: meta.lineage.run_id,
        attempt_id: attempt.ctx.attempt_id(),
        job_id: meta.lineage.job_id,
        optimizer_step: meta.step.get(),
        kind: checkpoint_kind(meta.kind).into(),
        path_digest: published.digest.to_string(),
        bytes: staged.bytes(),
        metrics_json: metrics,
        parent_checkpoint_id: head.or(Some(branch.parent.checkpoint_id)),
        created_at: Timestamp::now(),
        verified: true,
    };
    let destination = published.path.clone();
    let registry = attempt.registry().for_attempt(attempt.ctx.claim());
    if !attempt
        .reactor
        .block_on(
            registry.publish_staged_run_checkpoint(&record, *head, &destination, || {
                staged.publish().map(|_| ())
            }),
        )?
    {
        return Err(invalid(
            "stage checkpoint publication rejected by the current head or attempt fence",
        ));
    }
    *head = Some(record.id);
    attempt.event(
        EventKind::Checkpoint,
        &CheckpointPayload {
            checkpoint_id: record.id,
            optimizer_step: record.optimizer_step,
            kind: record.kind,
            path_digest: record.path_digest,
            bytes: record.bytes,
            duration_ms: u64::try_from(started.elapsed().as_millis())?,
            resume_verified: false,
        },
    )?;
    Ok(record.id)
}

pub(super) fn report_resume(
    attempt: &mut Attempt,
    checkpoint: &RegisteredCheckpoint,
) -> Result<()> {
    let record = &checkpoint.record;
    attempt.event(
        EventKind::Resume,
        &ResumePayload {
            from_checkpoint_id: record.id,
            optimizer_step: record.optimizer_step,
            last_logged_sequence: record
                .metrics_json
                .get("metrics_sequence")
                .and_then(Value::as_u64)
                .ok_or_else(|| invalid("stage checkpoint is missing its metrics watermark"))?,
            segments_superseded: vec![record.attempt_id.to_string()],
            reason: "explicit post-training resume".into(),
        },
    )
}
