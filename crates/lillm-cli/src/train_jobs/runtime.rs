use std::num::{NonZeroU64, NonZeroUsize};

use lillm_core::config::ModelConfig;
use lillm_data::dataset::Split;
use lillm_inference::generation::{
    GenerationConfig, GenerationEvent, Generator, PrefixMode, StopReason as GenerationStop,
};
use lillm_inference::sampling::{Sampler, SamplingConfig, SamplingMode};
use lillm_registry::JobKind;
use lillm_registry::specs::{DeviceSelection, WeightSelection};
use lillm_telemetry::events::{
    EventKind, LifecyclePayload, Lineage as EventLineage, ResumePayload, SamplePayload,
};
use lillm_train::checkpoint::{self, Stage};
use lillm_train::config::{DataIdentity, DeviceConfig, Sha256Digest, TrainConfig};
use lillm_train::evaluation::{self, EvaluationOptions, EvaluationOutcome};
use lillm_train::pretrain::{TrainError, Trainer, Validation};
use lillm_train::worker::WorkerError;
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use super::inputs::{self, Prepared, RegisteredCheckpoint};
use super::reporting::{Attempt, validation_payload};
use super::{Result, invalid};
use crate::weight_selection::Sources;

pub(super) fn pretrain(
    attempt: &mut Attempt,
    run_id: Uuid,
    text: &str,
    resume_id: Option<Uuid>,
    device: DeviceSelection,
) -> Result<()> {
    attempt.start_pretrain_setup();
    attempt.check_scope(Some(run_id))?;
    let config = inputs::training_recipe(text, device)?;
    let digest = config.digest()?;
    let (run, lineage, prepared, restored) = attempt.reactor.block_on(async {
        let registry = attempt.registry();
        let home = attempt.ctx.home();
        let run = inputs::get_run(&registry, run_id).await?;
        inputs::match_run(&run, JobKind::Pretrain, &config.model, config.seeds.weights)?;
        if inputs::training_recipe(&run.config_toml, device)?.digest()? != digest {
            return Err(invalid(
                "training recipe digest differs from the immutable run recipe",
            ));
        }
        require_resume_head(run.last_checkpoint_id, resume_id)?;
        let lineage = inputs::lineage(&run, attempt.ctx.job_id())?;
        let prepared = Prepared::open(home, &registry, run.dataset_id, run.tokenizer_id).await?;
        let restored = match resume_id {
            Some(id) => Some(RegisteredCheckpoint::lookup(home, &registry, id).await?),
            None => None,
        };
        Ok::<_, super::Error>((run, lineage, prepared, restored))
    })?;
    let mut source = prepared.training_source(&config, training_epochs(&config)?)?;
    let mut validation_source = config
        .validation
        .map(|validation| {
            prepared.source(
                &config.model,
                validation.data,
                Split::Validation,
                config.micro_batch_rows,
                run.seed,
                NonZeroUsize::MIN,
            )
        })
        .transpose()?;
    let validation_start = validation_source.as_ref().map(|source| source.start());
    let validation = validation_source
        .as_mut()
        .zip(validation_start.as_ref())
        .map(|(source, start)| Validation { source, start });
    let root = attempt.checkpoint_root()?;
    attempt.begin_publication(&run);

    let mut lifecycle = LifecyclePayload::new("training_recipe_verified");
    lifecycle.config_digest = Some(digest.to_string());
    lifecycle.seed = Some(run.seed);
    let sampling = config.sampling;
    let previous_metrics = restored
        .as_ref()
        .map(|restore| &restore.record.metrics_json);
    let mut trainer = if let Some(restore) = restored.as_ref() {
        attempt.permit()?;
        let manifest = checkpoint::verify(&restore.path)?;
        restore.check(&manifest)?;
        let metadata = &manifest.metadata;
        if restore.record.run_id != run.id
            || metadata.stage != Stage::Pretrain
            || metadata.recipe_digest != digest
            || metadata.data != config.data
            || metadata.lineage.parent != lineage.parent
            || metadata.lineage.attempt >= lineage.attempt
        {
            return Err(invalid(
                "resume checkpoint is not an earlier attempt of this exact pretraining run",
            ));
        }
        let mut trainer = Trainer::resume(&restore.path, &config, &source, attempt)?;
        trainer.set_attempt(lineage)?;
        lifecycle.lineage = Some(EventLineage {
            parent_run_id: restore.record.run_id,
            checkpoint_id: restore.record.id,
            stage: JobKind::Pretrain.as_str().into(),
        });
        attempt.event(
            EventKind::Resume,
            &ResumePayload {
                from_checkpoint_id: restore.record.id,
                optimizer_step: trainer.progress().step.get(),
                last_logged_sequence: restore
                    .record
                    .metrics_json
                    .get("metrics_sequence")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                segments_superseded: vec![restore.record.attempt_id.to_string()],
                reason: "explicit resume".into(),
            },
        )?;
        trainer
    } else {
        let start = source.start();
        Trainer::new(config, lineage, &source, start, attempt)?
    };
    lifecycle.provenance = Some(json!({
        "sampling": sampling,
        "muon_layout": trainer.muon_layout(),
    }));
    attempt.event(EventKind::Lifecycle, &lifecycle)?;
    attempt.finish_pretrain_setup(previous_metrics)?;
    let outcome = trainer.run(&mut source, validation, &root, attempt)?;
    attempt.summary(json!({
        "stop_reason": outcome.reason,
        "checkpoint_id": outcome.checkpoint.manifest.checkpoint_id,
        "recipe_digest": digest,
        "progress": trainer.progress(),
        "exposure": trainer.cursor().exposure(),
        "last_validation": outcome.last_validation,
        "best_validation": outcome.best_validation,
    }))
}

fn require_resume_head(head: Option<Uuid>, requested: Option<Uuid>) -> Result<()> {
    if head != requested {
        return Err(invalid(
            "resume must explicitly select the current verified run checkpoint; a fresh start requires no checkpoint",
        ));
    }
    Ok(())
}

pub(super) fn training_epochs(config: &TrainConfig) -> Result<NonZeroUsize> {
    if let Some(epochs) = config.sampling.and_then(|sampling| sampling.max_epochs) {
        return Ok(epochs);
    }
    // Each nonempty epoch produces at least one batch. This many epochs lets
    // the recipe's step/token/time bounds stop training, not a hidden epoch cap.
    let batches = config
        .limits
        .max_steps
        .get()
        .checked_mul(config.accumulate_batches.get())
        .ok_or_else(|| invalid("training batch horizon overflows"))?;
    Ok(NonZeroUsize::try_from(usize::try_from(batches)?)?)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EvaluationRecipe {
    device: DeviceConfig,
    data: DataIdentity,
    split: Split,
    max_batches: NonZeroU64,
    micro_batch_rows: NonZeroU64,
    loop_count: Option<u32>,
    weights: Option<WeightSelection>,
    synthetic: Option<super::synthetic::Recipe>,
    #[serde(default)]
    samples: Vec<SampleRequest>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SampleRequest {
    prompt: String,
    max_new_tokens: NonZeroUsize,
    #[serde(default)]
    sampling: SamplingConfig,
}

impl EvaluationRecipe {
    fn parse(text: &str, device: DeviceSelection) -> Result<Self> {
        let config: Self = toml::from_str(text)?;
        inputs::check_device(config.device, device)?;
        if config.split == Split::Train || config.loop_count == Some(0) {
            return Err(invalid(
                "evaluation needs a held-out split and a positive loop count if specified",
            ));
        }
        if config.samples.len() > 16 {
            return Err(invalid("evaluation permits at most 16 samples"));
        }
        for sample in &config.samples {
            if sample.prompt.len() > 16_384 || sample.max_new_tokens.get() > 256 {
                return Err(invalid(
                    "evaluation sample prompt or completion exceeds its bound",
                ));
            }
            Sampler::new(sample.sampling)?;
        }
        if let Some(synthetic) = &config.synthetic {
            synthetic.validate()?;
            if config.weights.is_some() {
                return Err(invalid(
                    "synthetic sweeps require one native checkpoint, not averaged weights",
                ));
            }
            if config
                .loop_count
                .is_some_and(|depth| !synthetic.loop_counts().contains(&depth))
            {
                return Err(invalid(
                    "the evaluation loop_count must occur in the synthetic sweep",
                ));
            }
        }
        Ok(config)
    }

    fn summary(&self) -> Value {
        json!({"device": self.device, "data": self.data, "split": self.split,
            "max_batches": self.max_batches, "micro_batch_rows": self.micro_batch_rows,
            "loop_count": self.loop_count, "sample_count": self.samples.len(), "weights": self.weights,
            "synthetic": self.synthetic})
    }

    fn check_model(&self, model: &ModelConfig) -> Result<()> {
        match (model.recurrence(), self.loop_count) {
            (None, None) => {}
            (Some(rec), Some(loops)) if loops <= rec.max_inference_loops => {}
            _ => {
                return Err(invalid(
                    "evaluation loop count does not match checkpoint architecture",
                ));
            }
        }
        if self
            .micro_batch_rows
            .get()
            .checked_mul(model.shape().context_length as u64)
            .is_none_or(|positions| positions > i32::MAX as u64)
        {
            return Err(invalid(
                "evaluation batch exceeds the supported position count",
            ));
        }
        Ok(())
    }
}

/// Validate held-out evaluation syntax and bounds without opening any artefact.
pub(crate) fn validate_evaluation(text: &str, device: DeviceSelection) -> Result<Value> {
    Ok(EvaluationRecipe::parse(text, device)?.summary())
}

pub(super) fn evaluate(
    attempt: &mut Attempt,
    run_id: Option<Uuid>,
    checkpoint_id: Uuid,
    text: &str,
    device: DeviceSelection,
) -> Result<()> {
    attempt.check_scope(run_id)?;
    let recipe = EvaluationRecipe::parse(text, device)?;
    if let Some(weights) = &recipe.weights {
        weights.validate_for(checkpoint_id)?;
    }
    let (checkpoint, training_run, prepared, derived_sources) = attempt.reactor.block_on(async {
        let registry = attempt.registry();
        let home = attempt.ctx.home();
        let checkpoint = RegisteredCheckpoint::lookup(home, &registry, checkpoint_id).await?;
        let source = inputs::get_run(&registry, checkpoint.record.run_id).await?;
        if let Some(id) = run_id {
            let attached = inputs::get_run(&registry, id).await?;
            if attached.dataset_id != source.dataset_id || attached.tokenizer_id != source.tokenizer_id
                || attached.config_digest != source.config_digest
            {
                return Err(invalid("attached evaluation run does not match the checkpoint model, dataset and tokenizer"));
            }
        }
        let prepared = Prepared::open(home, &registry, source.dataset_id, source.tokenizer_id).await?;
        if recipe.data.tokenizer != prepared.tokenizer.digest {
            return Err(invalid("evaluation tokenizer digest does not match the run"));
        }
        let derived = if let Some(weights) = &recipe.weights {
            Some(Sources::resolve(home, &registry, &checkpoint.record, weights).await?)
        } else {
            None
        };
        Ok::<_, super::Error>((checkpoint, source, prepared, derived))
    })?;
    let averaging_started = derived_sources.as_ref().map(|_| std::time::Instant::now());
    let device = recipe.device.resolve()?;
    let (model, data, weight_average, manifest) = if let Some(sources) = derived_sources {
        let averaged = sources.load(&device, |_| attempt.permit())?;
        (
            averaged.model,
            averaged.provenance.data,
            Some(averaged.provenance),
            None,
        )
    } else {
        attempt.permit()?;
        let (model, manifest) = checkpoint::load_model(&checkpoint.path, &device)?;
        checkpoint.check(&manifest)?;
        (model, manifest.metadata.data, None, Some(manifest))
    };
    if training_run.config_digest != model.config().digest()
        || recipe.data.tokenizer != data.tokenizer
        || recipe.data.dataset == data.dataset
    {
        return Err(invalid(
            "evaluation requires the checkpoint architecture and tokenizer on a distinct held-out split",
        ));
    }
    recipe.check_model(model.config())?;
    if let Some(synthetic) = &recipe.synthetic {
        synthetic.check_model(model.config())?;
    }
    let mut source = prepared.source(
        model.config(),
        recipe.data,
        recipe.split,
        recipe.micro_batch_rows,
        training_run.seed,
        NonZeroUsize::MIN,
    )?;
    let start = source.start();
    let mut lifecycle = LifecyclePayload::new("evaluation_recipe_verified");
    lifecycle.provenance = Some(json!({
        "checkpoint_id": checkpoint_id,
        "recipe": recipe.summary(),
        "weight_average": weight_average,
        "averaging_ms": averaging_started.map(|start| u64::try_from(start.elapsed().as_millis())).transpose()?,
    }));
    attempt.event(EventKind::Lifecycle, &lifecycle)?;
    let options = EvaluationOptions {
        max_batches: recipe.max_batches,
        max_rows: recipe.micro_batch_rows,
        loop_count: recipe.loop_count,
    };
    let started = std::time::Instant::now();
    let report = evaluation::evaluate(&model, &device, &mut source, &start, options, || {
        attempt.authorize_work().map_err(TrainError::Callback)
    })?;
    let EvaluationOutcome::Complete(report) = report else {
        return Err(WorkerError::Stopped.into());
    };
    let elapsed_ms = u64::try_from(started.elapsed().as_millis())?;
    let step = checkpoint.record.optimizer_step;
    let split = match recipe.split {
        Split::Validation => "validation",
        Split::Test => "test",
        Split::Train => return Err(invalid("evaluation split must be held out")),
    };
    attempt.event(
        EventKind::Validation,
        &validation_payload(step, split, &report),
    )?;

    let tokenizer_digest = prepared.tokenizer.digest.to_string();
    let model_digest = match weight_average {
        Some(derived) => Sha256Digest::of(&serde_json::to_vec(&derived)?).to_string(),
        None => checkpoint.record.path_digest,
    };
    let generator = Generator {
        model: &model,
        tokenizer: &prepared.tokenizer.model,
        device: &device,
        model_digest: &model_digest,
        tokenizer_digest: &tokenizer_digest,
    };
    if let Some(synthetic) = &recipe.synthetic {
        let manifest = manifest
            .as_ref()
            .ok_or_else(|| invalid("synthetic sweep needs a native manifest"))?;
        let mut corpus = vec![TimedDepthEvaluation { report, elapsed_ms }];
        for &depth in synthetic.loop_counts() {
            if Some(depth) == recipe.loop_count {
                continue;
            }
            let started = std::time::Instant::now();
            let result = evaluation::evaluate(
                &model,
                &device,
                &mut source,
                &start,
                EvaluationOptions {
                    loop_count: Some(depth),
                    ..options
                },
                || attempt.authorize_work().map_err(TrainError::Callback),
            )?;
            let EvaluationOutcome::Complete(result) = result else {
                return Err(WorkerError::Stopped.into());
            };
            if (result.raw_coverage, result.raw_bytes, result.valid_tokens)
                != (report.raw_coverage, report.raw_bytes, report.valid_tokens)
            {
                return Err(invalid(
                    "corpus depth sweep did not score identical held-out targets",
                ));
            }
            corpus.push(TimedDepthEvaluation {
                report: result,
                elapsed_ms: u64::try_from(started.elapsed().as_millis())?,
            });
        }
        super::synthetic::run(attempt, &generator, &checkpoint.path, manifest, synthetic)?;
        corpus.sort_unstable_by_key(|row| row.report.loop_count);
        let mut event = LifecyclePayload::new("corpus_depth_sweep_completed");
        event.provenance =
            Some(json!({"checkpoint_id": checkpoint_id, "split": recipe.split, "depths": corpus}));
        attempt.event(EventKind::Lifecycle, &event)?;
    }
    for sample in recipe.samples {
        generate_sample(attempt, &generator, step, recipe.loop_count, sample)?;
    }
    Ok(())
}

#[derive(serde::Serialize)]
struct TimedDepthEvaluation {
    report: evaluation::EvaluationReport,
    elapsed_ms: u64,
}

fn generate_sample(
    attempt: &mut Attempt,
    generator: &Generator<'_>,
    step: u64,
    loop_count: Option<u32>,
    sample: SampleRequest,
) -> Result<()> {
    let prompt = generator.continuation_prompt(&sample.prompt);
    if prompt.len() >= generator.model.config().shape().context_length {
        return Err(invalid(
            "sample prompt must leave room for at least one generated token",
        ));
    }
    let config = GenerationConfig {
        max_new_tokens: sample.max_new_tokens.get(),
        report_candidates: 0,
        loop_count,
        prefix: PrefixMode::Full,
        sampling: sample.sampling,
    };
    let mut generated = String::new();
    let mut sum_logp = 0.0;
    let mut gate_error = None;
    let mut after_forward = false;
    let summary = generator.generate(
        &prompt,
        config,
        || {
            // Generator checks once before a forward and once after readback. The
            // permit covers compute and readback; no new permit is needed to emit.
            if std::mem::take(&mut after_forward) {
                return attempt.ctx.cancellation_token().is_cancelled();
            }
            match attempt.permit() {
                Ok(()) => {
                    after_forward = true;
                    false
                }
                Err(error) => {
                    gate_error = Some(error);
                    true
                }
            }
        },
        |event| {
            match event {
                GenerationEvent::Token {
                    text,
                    log_probability,
                    ..
                } => {
                    sum_logp += log_probability;
                    generated.push_str(text);
                }
                GenerationEvent::Flush(text) => generated.push_str(text),
            }
            Ok(())
        },
    );
    if let Some(error) = gate_error {
        return Err(error);
    }
    let summary = summary?;
    let stop = match summary.stop {
        GenerationStop::EndToken => "end_token",
        GenerationStop::ContextLimit => "context_limit",
        GenerationStop::TokenLimit => "token_limit",
        GenerationStop::Cancelled => return Err(WorkerError::Stopped.into()),
    };
    let (temperature, top_k, top_p) = match sample.sampling.selection {
        SamplingMode::Greedy => (0.0, None, None),
        SamplingMode::Stochastic {
            temperature,
            top_k,
            top_p,
        } => (
            f64::from(temperature),
            top_k.map(u32::try_from).transpose()?,
            top_p,
        ),
    };
    attempt.event(
        EventKind::Sample,
        &SamplePayload {
            optimizer_step: step,
            prompt: sample.prompt,
            prompt_token_ids: prompt.into_iter().map(u32::from).collect(),
            generated,
            generated_token_ids: summary.token_ids.iter().copied().map(u32::from).collect(),
            seed: summary.seed,
            temperature,
            top_k,
            top_p,
            loop_count,
            stop_reason: stop.into(),
            logprob_mean: (!summary.token_ids.is_empty())
                .then(|| sum_logp / summary.token_ids.len() as f64),
        },
    )
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;

    const EVAL: &str = r#"
        device = { kind = "cpu" }
        split = "validation"
        max_batches = 2
        micro_batch_rows = 1
        [data]
        dataset = "1111111111111111111111111111111111111111111111111111111111111111"
        tokenizer = "2222222222222222222222222222222222222222222222222222222222222222"
    "#;

    #[test]
    fn resume_cannot_replay_an_older_native_checkpoint_or_restart_over_a_head() {
        let head = Uuid::from_u128(2);
        let older = Uuid::from_u128(1);
        assert!(
            require_resume_head(Some(head), Some(older)).is_err(),
            "stale resumes must not supersede the verified head"
        );
        assert!(
            require_resume_head(Some(head), None).is_err(),
            "a fresh submission must not replace an existing run"
        );
    }

    #[test]
    fn evaluation_rejects_training_data_and_inconsistent_device() {
        let train = EVAL.replace("\"validation\"", "\"train\"");
        assert!(
            validate_evaluation(&train, DeviceSelection::Cpu).is_err(),
            "training data cannot be reported as held out"
        );
        assert!(
            validate_evaluation(EVAL, DeviceSelection::Cuda).is_err(),
            "the worker must not override its admitted device"
        );
        let summary =
            validate_evaluation(EVAL, DeviceSelection::Cpu).expect("valid held-out recipe");
        assert_eq!(
            summary["split"], "validation",
            "the validated recipe exposes the frozen split"
        );
    }

    #[test]
    fn synthetic_sweep_rejects_non_native_and_off_grid_eval() {
        let weights = format!("{EVAL}\n[synthetic]\n[weights]\nvariant = 'ema'\n");
        assert!(validate_evaluation(&weights, DeviceSelection::Cpu).is_err());
        let off_grid = format!("loop_count = 2\n{EVAL}\n[synthetic]\nloop_counts = [1,3]\n");
        assert!(validate_evaluation(&off_grid, DeviceSelection::Cpu).is_err());
        let on_grid = off_grid.replace("[1,3]", "[1,2,3]");
        assert_eq!(
            validate_evaluation(&on_grid, DeviceSelection::Cpu).unwrap()["synthetic"]["loop_counts"],
            json!([1, 2, 3])
        );
    }
}
