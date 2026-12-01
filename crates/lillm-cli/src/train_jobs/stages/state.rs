use std::path::Path;
use std::time::Instant;

use jiff::Timestamp;
use lillm_core::loss::CeOutput;
use lillm_core::units::OptimizerStep;
use lillm_registry::CheckpointRecord;
use lillm_telemetry::events::{CheckpointPayload, EventKind, ResumePayload};
use lillm_train::checkpoint::PendingCheckpoint;
use lillm_train::posttrain::data::ResponseBatch;
use lillm_train::posttrain::{PosttrainError, SftStep};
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
    response_tokens: u64,
    examples: usize,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct HeldOut {
    pub validation: Score,
    pub test: Score,
}

impl HeldOut {
    /// Mean NLL on assistant targets only, weighted by the number of targets.
    /// No held-out batch is passed to the trainer's update method.
    pub fn score(
        attempt: &mut Attempt,
        batches: &Batches,
        mut objective: impl FnMut(&ResponseBatch) -> std::result::Result<CeOutput, PosttrainError>,
    ) -> Result<Self> {
        let mut score = |batch: &ResponseBatch, examples| -> Result<_> {
            attempt.permit()?;
            let loss = objective(batch)?;
            let ce_nats = loss.loss.into_scalar::<f64>();
            if !ce_nats.is_finite() || loss.n_valid != batch.target_count() {
                return Err(invalid(
                    "held-out SFT loss or response target count is invalid",
                ));
            }
            Ok(Score {
                ce_nats,
                response_tokens: loss.n_valid,
                examples,
            })
        };
        Ok(Self {
            validation: score(&batches.validation, batches.validation_examples)?,
            test: score(&batches.test, batches.test_examples)?,
        })
    }

    fn matches(self, batches: &Batches) -> bool {
        [
            (
                self.validation,
                &batches.validation,
                batches.validation_examples,
            ),
            (self.test, &batches.test, batches.test_examples),
        ]
        .into_iter()
        .all(|(score, batch, examples)| {
            score.ce_nats.is_finite()
                && score.response_tokens == batch.target_count()
                && score.examples == examples
        })
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct State {
    version: u32,
    pub step: OptimizerStep,
    pub next_example: usize,
    pub response_tokens: u64,
    pub unchanged: HeldOut,
}

impl State {
    pub fn start(unchanged: HeldOut) -> Self {
        Self {
            version: STATE_VERSION,
            step: OptimizerStep::ZERO,
            next_example: 0,
            response_tokens: 0,
            unchanged,
        }
    }

    pub fn validate(&self, batches: &Batches, recipe: &Recipe, step: OptimizerStep) -> Result<()> {
        if self.version != STATE_VERSION
            || self.step != step
            || self.step > recipe.limit()
            || self.next_example != batches.cursor(step)
            || self.response_tokens != batches.target_count(step)?
            || !self.unchanged.matches(batches)
        {
            return Err(invalid(
                "SFT checkpoint does not match the exact step, data cursor or held-out coverage",
            ));
        }
        Ok(())
    }

    pub fn commit_update(&mut self, batches: &Batches, report: &SftStep) -> Result<()> {
        if report.response_tokens != batches.train[self.next_example].target_count() {
            return Err(invalid("SFT update did not use the exact response mask"));
        }
        self.step = self
            .step
            .checked_next()
            .ok_or_else(|| invalid("post-training step overflow"))?;
        self.next_example = batches.cursor(self.step);
        self.response_tokens = self
            .response_tokens
            .checked_add(report.response_tokens)
            .ok_or_else(|| invalid("post-training response token count overflow"))?;
        Ok(())
    }
}

pub(super) fn record(
    attempt: &mut Attempt,
    branch: &Branch,
    head: &mut Option<Uuid>,
    root: &Path,
    stage: impl FnOnce(&Path) -> Result<PendingCheckpoint>,
) -> Result<Uuid> {
    attempt.permit()?;
    let started = Instant::now();
    let staged = stage(root)?;
    let published = staged.publication();
    let meta = &published.manifest.metadata;
    let record = CheckpointRecord {
        id: published.manifest.checkpoint_id,
        run_id: meta.lineage.run_id,
        attempt_id: attempt.ctx.attempt_id(),
        job_id: meta.lineage.job_id,
        optimizer_step: meta.step.get(),
        kind: checkpoint_kind(meta.kind).into(),
        path_digest: published.digest.to_string(),
        bytes: staged.bytes(),
        metrics_json: json!({"metrics_sequence": attempt.metrics_sequence()}),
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
