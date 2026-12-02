mod branch;
mod engine;
mod recipe;
mod state;

use std::path::Path;
use std::time::Instant;

use burn::prelude::Device;
use lillm_core::units::OptimizerStep;
use lillm_registry::JobKind;
use lillm_registry::specs::DeviceSelection;
use lillm_telemetry::events::{
    EventKind, LifecyclePayload, Lineage as EventLineage, RetentionPhase,
};
use lillm_train::checkpoint::{self, CheckpointKind, Lineage, Metadata};
use lillm_train::config::Precision;
use lillm_train::pretrain::StopReason;
use serde::Deserialize;
use serde_json::json;
use uuid::Uuid;

pub(crate) use self::branch::create_stage_run;
use self::branch::{Branch, Sources};
use self::engine::{EvaluationCut, Trainer, Work};
use self::recipe::Recipe;
use self::state::State;
use super::inputs::{self, RegisteredCheckpoint};
use super::reporting::Attempt;
use super::{Result, invalid};

/// Validate stage syntax before CLI admission, without loading model weights.
pub(crate) fn validate_stage(text: &str, kind: JobKind, device: DeviceSelection) -> Result<()> {
    Recipe::parse(text, kind, device).map(|_| ())
}

pub(super) fn run_stage(
    attempt: &mut Attempt,
    run_id: Uuid,
    kind: JobKind,
    text: &str,
    resume_id: Option<Uuid>,
    device: DeviceSelection,
) -> Result<()> {
    attempt.check_scope(Some(run_id))?;
    let recipe = Recipe::parse(text, kind, device)?;
    let (run, sources, resume) = attempt.reactor.block_on(async {
        let registry = attempt.registry();
        let home = attempt.ctx.home();
        let run = inputs::get_run(&registry, run_id).await?;
        if run.config_toml != text || run.last_checkpoint_id != resume_id || run.attempt_count == 0
        {
            return Err(invalid(
                "stage requires its immutable registered recipe and exact resume head",
            ));
        }
        let checkpoint_id = run
            .base_checkpoint_id
            .ok_or_else(|| invalid("stage run has no base checkpoint"))?;
        let sources = Sources::lookup(home, &registry, checkpoint_id, &recipe).await?;
        let resume = match resume_id {
            Some(id) => Some(RegisteredCheckpoint::lookup(home, &registry, id).await?),
            None => None,
        };
        Ok::<_, super::Error>((run, sources, resume))
    })?;
    let started = Instant::now();
    attempt.permit()?;
    let device = Device::flex();
    let (base, manifest) =
        checkpoint::load_model(&sources.base.checkpoint.path, &device.clone().autodiff())?;
    let teacher = sources
        .teacher
        .as_ref()
        .map(|source| -> Result<_> {
            attempt.permit()?;
            Ok(checkpoint::load_model(&source.checkpoint.path, &device)?)
        })
        .transpose()?;
    let (branch, examples) = sources.bind(
        &manifest,
        teacher.as_ref().map(|(_, manifest)| manifest),
        &recipe,
    )?;
    let teacher = teacher.map(|(model, _)| model);
    let source = &sources.base;
    inputs::match_run(&run, kind, base.config(), recipe.seed(source.run.seed))?;
    if run.parent_run_id != Some(branch.parent.run_id)
        || run.dataset_id != source.run.dataset_id
        || run.tokenizer_id != source.run.tokenizer_id
        || Branch::deserialize(&run.lineage_json)? != branch
    {
        return Err(invalid(
            "registered stage lineage disagrees with the verified source or frozen data",
        ));
    }
    let batches = examples.batches(&device)?;
    batches.train.target_count(recipe.limit())?;
    let lineage = Lineage {
        run_id,
        job_id: attempt.ctx.job_id(),
        attempt: run.attempt_count,
        parent: Some(branch.parent),
    };
    let root = attempt.checkpoint_root()?;
    attempt.begin_publication(&run);
    let mut lifecycle = LifecyclePayload::new("post_training_recipe_verified");
    lifecycle.config_digest = Some(branch.recipe_digest.to_string());
    lifecycle.seed = Some(run.seed);
    lifecycle.lineage = Some(EventLineage {
        parent_run_id: branch.parent.run_id,
        checkpoint_id: branch.parent.checkpoint_id,
        stage: branch::kind(manifest.metadata.stage).as_str().into(),
    });
    lifecycle.provenance = Some(serde_json::to_value(&branch)?);
    attempt.event(EventKind::Lifecycle, &lifecycle)?;

    let (mut trainer, mut state, initial_retention) = if let Some(resume) = &resume {
        attempt.permit()?;
        let (trainer, state, manifest) =
            Trainer::restore(&recipe, base, teacher, &branch, &resume.path)?;
        resume.check(&manifest)?;
        let meta = &manifest.metadata;
        if meta.stage != recipe.stage()
            || meta.recipe_digest != branch.recipe_digest
            || meta.data != branch.data.train
            || meta.lineage.run_id != run_id
            || meta.lineage.attempt >= lineage.attempt
            || meta.lineage.parent != lineage.parent
        {
            return Err(invalid(
                "resume checkpoint is not an earlier attempt of this exact stage branch",
            ));
        }
        state.validate(&batches, &recipe, meta.step)?;
        state::report_resume(attempt, resume)?;
        (trainer, state, None)
    } else {
        let lora_control = if recipe.lora.is_some() {
            Some(engine::score_base(
                attempt,
                &batches,
                &base,
                recipe.optimisation.loop_count,
            )?)
        } else {
            None
        };
        let mut trainer = Trainer::new(&recipe, base, teacher, &branch)?;
        let (unchanged, retention) = match lora_control {
            Some(control) => (control, None),
            None => trainer.evaluate(
                attempt,
                &batches,
                &recipe,
                &sources,
                &branch,
                EvaluationCut {
                    step: OptimizerStep::ZERO,
                    phase: RetentionPhase::Unchanged,
                },
            )?,
        };
        (trainer, State::start(unchanged, &recipe), retention)
    };
    let (trainable, total) = trainer.counts()?;
    let checkpoint = |trainer: &Trainer, state: &State, root: &Path, kind| {
        let metadata = Metadata {
            stage: recipe.stage(),
            kind,
            lineage,
            model: manifest.metadata.model.clone(),
            recipe_digest: branch.recipe_digest,
            data: branch.data.train,
            precision: Precision::F32,
            step: state.step,
        };
        trainer.stage(root, metadata, state)
    };
    let mut head = resume_id;
    if head.is_none() {
        state::record(
            attempt,
            &branch,
            &mut head,
            &root,
            initial_retention,
            |root| checkpoint(&trainer, &state, root, CheckpointKind::Initial),
        )?;
    }

    let stop = |state: &State| {
        if state.step >= recipe.limit() {
            Some(StopReason::StepLimit)
        } else if recipe
            .rollout_limit()
            .is_some_and(|limit| state.cadence() >= limit.get())
        {
            Some(StopReason::DataExhausted)
        } else {
            None
        }
    };
    let stop_reason = loop {
        if let Some(reason) = stop(&state) {
            break reason;
        }
        trainer.update(
            &mut Work {
                attempt,
                recipe: &recipe,
                batches: &batches,
                tokenizer: &sources.tokenizer().model,
                kind,
            },
            &mut state,
        )?;
        // A GRPO group is the publication unit. If interrupted mid-group,
        // its actions and all its epochs replay from the previous checkpoint.
        if stop(&state).is_none()
            && recipe
                .checkpoint_every
                .is_some_and(|every| state.cadence().is_multiple_of(every.get()))
        {
            state::record(attempt, &branch, &mut head, &root, None, |root| {
                checkpoint(&trainer, &state, root, CheckpointKind::Periodic)
            })?;
        }
    };
    let (trained, final_retention) = trainer.evaluate(
        attempt,
        &batches,
        &recipe,
        &sources,
        &branch,
        EvaluationCut {
            step: state.step,
            phase: RetentionPhase::Trained,
        },
    )?;
    let checkpoint_id = state::record(
        attempt,
        &branch,
        &mut head,
        &root,
        final_retention,
        |root| {
            checkpoint(
                &trainer,
                &state,
                root,
                CheckpointKind::Terminal {
                    reason: stop_reason,
                },
            )
        },
    )?;
    let mut summary = json!({
        "stop_reason": stop_reason,
        "checkpoint_id": checkpoint_id,
        "branch": branch,
        "optimizer_steps": state.step,
        "response_tokens": state.response_tokens,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "unchanged": state.unchanged,
        "trained": trained,
        "elapsed_ms_this_attempt": u64::try_from(started.elapsed().as_millis())?,
        "peak_process_rss_bytes": peak_process_rss(),
        "accounting_job_id": attempt.ctx.job_id(),
    });
    if let Some(rollouts) = state.rollouts {
        summary["rollouts"] = serde_json::to_value(rollouts)?;
        summary["rollout_limit_reached"] = json!(stop_reason == StopReason::DataExhausted);
    }
    attempt.summary(summary)
}

fn peak_process_rss() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kib = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    kib.checked_mul(1024)
}
