mod branch;
mod recipe;
mod state;

use std::path::Path;
use std::time::Instant;

use burn::module::Module;
use burn::prelude::Device;
use lillm_core::model::Model;
use lillm_registry::JobKind;
use lillm_registry::specs::DeviceSelection;
use lillm_telemetry::events::{
    EventKind, GroupValue, LifecyclePayload, Lineage as EventLineage, PostTrainMetricsPayload,
};
use lillm_train::checkpoint::{
    self, CheckpointKind, Lineage, Manifest, Metadata, PendingCheckpoint,
};
use lillm_train::config::{Precision, Sha256Digest};
use lillm_train::posttrain::data::ResponseBatch;
use lillm_train::posttrain::{FullTrainer, LoraTrainer, SftStep, sft_objective};
use lillm_train::pretrain::StopReason;
use serde::Deserialize;
use serde_json::json;
use uuid::Uuid;

pub(crate) use self::branch::create_stage_run;
use self::branch::{Branch, Source};
use self::recipe::Recipe;
use self::state::{HeldOut, State};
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
    let (run, source, resume) = attempt.reactor.block_on(async {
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
        let source = Source::lookup(home, &registry, checkpoint_id).await?;
        let resume = match resume_id {
            Some(id) => Some(RegisteredCheckpoint::lookup(home, &registry, id).await?),
            None => None,
        };
        Ok::<_, super::Error>((run, source, resume))
    })?;
    let started = Instant::now();
    attempt.permit()?;
    let device = Device::flex();
    let (base, manifest) =
        checkpoint::load_model(&source.checkpoint.path, &device.clone().autodiff())?;
    let (branch, examples) = source.bind(&manifest, &recipe)?;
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
    batches.target_count(recipe.limit())?;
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
        stage: JobKind::Pretrain.as_str().into(),
    });
    lifecycle.provenance = Some(serde_json::to_value(&branch)?);
    attempt.event(EventKind::Lifecycle, &lifecycle)?;

    let optimisation = recipe.optimisation;
    let depth = optimisation.loop_count;
    let (mut trainer, mut state) = if let Some(resume) = &resume {
        attempt.permit()?;
        let (trainer, state, manifest) =
            Trainer::restore(&recipe, base, branch.base_manifest, &resume.path)?;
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
        (trainer, state)
    } else {
        let unchanged = {
            let frozen = base.valid();
            HeldOut::score(attempt, &batches, |batch| {
                sft_objective(&frozen, batch, depth)
            })?
        };
        (
            Trainer::new(&recipe, base, branch.base_manifest)?,
            State::start(unchanged),
        )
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
        state::record(attempt, &branch, &mut head, &root, |root| {
            checkpoint(&trainer, &state, root, CheckpointKind::Initial)
        })?;
    }

    while state.step < recipe.limit() {
        attempt.permit()?;
        let rate = recipe.schedule.at(state.step)?.multiplier;
        let report = trainer.step(&batches.train[state.next_example], rate)?;
        state.commit_update(&batches, &report)?;
        attempt.event(
            EventKind::PostTrainMetrics,
            &PostTrainMetricsPayload {
                method: kind.as_str().into(),
                optimizer_step: state.step.get(),
                metrics: [
                    ("response_ce_nats", report.loss),
                    ("response_tokens", report.response_tokens as f64),
                    ("grad_norm", report.update.gradients.norm_before_clip),
                    ("clip_factor", report.update.gradients.clip_factor),
                    ("update_l2", report.update.update_l2),
                    ("update_rms", report.update.update_rms),
                    ("lr_multiplier", rate),
                ]
                .into_iter()
                .map(|(name, value)| GroupValue {
                    group: name.into(),
                    value,
                })
                .collect(),
            },
        )?;
        if state.step < recipe.limit()
            && recipe
                .checkpoint_every
                .is_some_and(|every| state.step.get().is_multiple_of(every.get()))
        {
            state::record(attempt, &branch, &mut head, &root, |root| {
                checkpoint(&trainer, &state, root, CheckpointKind::Periodic)
            })?;
        }
    }

    let trained = match &trainer {
        Trainer::Full(trainer) => {
            let model = trainer.model().valid();
            HeldOut::score(attempt, &batches, |batch| {
                sft_objective(&model, batch, depth)
            })?
        }
        Trainer::Lora(trainer) => {
            HeldOut::score(attempt, &batches, |batch| trainer.response_objective(batch))?
        }
    };
    let checkpoint_id = state::record(attempt, &branch, &mut head, &root, |root| {
        checkpoint(
            &trainer,
            &state,
            root,
            CheckpointKind::Terminal {
                reason: StopReason::StepLimit,
            },
        )
    })?;
    attempt.summary(json!({
        "stop_reason": StopReason::StepLimit,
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
    }))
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

enum Trainer {
    Full(FullTrainer),
    Lora(LoraTrainer),
}

impl Trainer {
    fn new(recipe: &Recipe, base: Model, digest: Sha256Digest) -> Result<Self> {
        Ok(match &recipe.lora {
            None => Self::Full(FullTrainer::new(base, recipe.optimisation)?),
            Some(config) => Self::Lora(LoraTrainer::new(
                base,
                digest,
                config.clone(),
                recipe.optimisation,
            )?),
        })
    }

    fn restore(
        recipe: &Recipe,
        base: Model,
        digest: Sha256Digest,
        path: &Path,
    ) -> Result<(Self, State, Manifest)> {
        Ok(match &recipe.lora {
            None => {
                let (trainer, state, manifest) =
                    FullTrainer::restore_native(path, base, recipe.optimisation)?;
                (Self::Full(trainer), state, manifest)
            }
            Some(config) => {
                let trainer = LoraTrainer::new(base, digest, config.clone(), recipe.optimisation)?;
                let (trainer, state, manifest) = trainer.restore_native(path)?;
                (Self::Lora(trainer), state, manifest)
            }
        })
    }

    fn counts(&self) -> Result<(u64, u64)> {
        Ok(match self {
            Self::Full(trainer) => {
                let total =
                    lillm_core::registry::count_unique_parameters(trainer.model().config())?.get();
                (total, total)
            }
            Self::Lora(trainer) => {
                let (trainable, total) = trainer.counts()?;
                (trainable.get(), total.get())
            }
        })
    }

    fn step(&mut self, batch: &ResponseBatch, rate: f64) -> Result<SftStep> {
        Ok(match self {
            Self::Full(trainer) => trainer.sft_step(batch, rate)?,
            Self::Lora(trainer) => trainer.step(batch, rate)?,
        })
    }

    fn stage(&self, root: &Path, metadata: Metadata, state: &State) -> Result<PendingCheckpoint> {
        Ok(match self {
            Self::Full(trainer) => checkpoint::stage_model(
                root,
                metadata,
                trainer.model(),
                trainer.optimizer(),
                state,
            )?,
            Self::Lora(trainer) => trainer.stage_checkpoint(root, metadata, state)?,
        })
    }
}
