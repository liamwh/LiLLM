use std::io;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};

use burn::prelude::Device;
use jiff::Timestamp;
use lillm_data::dataset::Split;
use lillm_data::tokenizer::SpecialToken;
use lillm_data::units::TokenCount;
use lillm_registry::JobKind;
use lillm_registry::records::StatisticalModelRecord;
use lillm_registry::specs::{
    DeviceSelection, StatisticalFitLimits, StatisticalGenerationMode, StatisticalOrder,
    StatisticalSource, StatisticalSplit,
};
use lillm_telemetry::events::{EventKind, LifecyclePayload, SamplePayload};
use lillm_train::checkpoint;
use lillm_train::config::Sha256Digest;
use lillm_train::evaluation::{self, EvaluationOptions, EvaluationOutcome};
use lillm_train::pretrain::{BatchSource, TrainError};
use lillm_train::statistical::{
    self, FitLimits, FitStop, GenerationMode, GenerationOptions, GenerationStop, NgramConfig,
    NgramCounts, Order, ScoredOutcome,
};
use lillm_train::worker::WorkerError;
use serde::Serialize;
use serde_json::json;
use uuid::Uuid;

use super::inputs::{self, Prepared, RegisteredCheckpoint, Tokenizer, require_checkpoint_dir};
use super::reporting::{Attempt, validation_payload};
use super::{Result, invalid};

const MODELS: &str = "statistical-models";

pub(super) struct FitRequest {
    pub model_id: Uuid,
    pub dataset_id: Uuid,
    pub tokenizer_id: Uuid,
    pub source: StatisticalSource,
    pub order: StatisticalOrder,
    pub alpha: f64,
    pub limits: StatisticalFitLimits,
}

pub(super) fn fit(attempt: &mut Attempt, request: FitRequest) -> Result<()> {
    attempt.check_scope(None)?;
    attempt.permit()?;
    if let Some(record) = attempt
        .reactor
        .block_on(attempt.registry().get_statistical_model(request.model_id))?
    {
        if record.fit_job_id != attempt.ctx.job_id() {
            return Err(invalid("Statistical model ID belongs to another fit job"));
        }
        let counts = load_counts(attempt.ctx.home(), &record)?;
        return fit_event(attempt, &record, &counts);
    }
    let (prepared, comparator) = attempt.reactor.block_on(async {
        let registry = attempt.registry();
        let prepared = Prepared::open(attempt.ctx.home(), &registry, request.dataset_id, request.tokenizer_id).await?;
        let comparator = if let Some(id) = request.source.comparator_run_id {
            let run = inputs::get_run(&registry, id).await?;
            let recipe = inputs::training_recipe(&run.config_toml, DeviceSelection::Cpu)?;
            if run.kind != JobKind::Pretrain || run.dataset_id != request.dataset_id || run.tokenizer_id != request.tokenizer_id
                || request.source.rows != recipe.micro_batch_rows || request.source.seed != recipe.seeds.weights
                || request.source.epochs != recipe.training_epoch_limit()? {
                return Err(invalid("Statistical fit must use the exact comparator's corpus, tokenizer, batch rows, seed and epoch plan"));
            }
            Some(recipe)
        } else {
            None
        };
        Ok::<_, super::Error>((prepared, comparator))
    })?;
    let mut source = if let Some(recipe) = comparator.as_ref() {
        prepared.training_source(recipe, request.source.epochs)?
    } else {
        prepared.statistical_source(
            Split::Train,
            request.source.rows,
            request.source.seed,
            request.source.epochs,
        )?
    };
    let config = NgramConfig {
        model_id: request.model_id,
        order: match request.order {
            StatisticalOrder::Unigram => Order::Unigram,
            StatisticalOrder::Bigram => Order::Bigram,
            StatisticalOrder::Trigram => Order::Trigram,
        },
        alpha: request.alpha,
        vocab_size: NonZeroU32::try_from(u32::try_from(prepared.tokenizer.model.vocab_size())?)?,
        limits: FitLimits {
            max_valid_tokens: Some(TokenCount::new(request.limits.max_valid_tokens.get())),
            max_batches: Some(request.limits.max_batches),
            max_elapsed_ms: Some(request.limits.max_elapsed_ms),
            max_entries: Some(request.limits.max_entries),
            max_rows: request.source.rows,
        },
    };
    let start = source.start();
    let counts = NgramCounts::fit(&mut source, &start, &config, || attempt.authorize_work())?;
    if matches!(counts.facts().stop, FitStop::Stopped(_)) {
        return Err(WorkerError::Stopped.into());
    }
    attempt.permit()?;
    let root = attempt.ctx.home().join(MODELS);
    std::fs::create_dir_all(&root)?;
    require_checkpoint_dir(&root)?;
    let pending = counts.stage(&root)?;
    let publish = pending.publication();
    let path = publish.path.clone();
    let record = StatisticalModelRecord {
        id: request.model_id,
        format_version: publish.manifest.format_version,
        artifact_digest: publish.digest.to_string(),
        bytes: publish.bytes,
        dataset_id: request.dataset_id,
        tokenizer_id: request.tokenizer_id,
        source: request.source,
        fit_job_id: attempt.ctx.job_id(),
        facts: serde_json::to_value(counts.facts())?,
        created_at: Timestamp::now(),
    };
    attempt.permit()?;
    let registry = attempt.registry().for_attempt(attempt.ctx.claim());
    if !attempt
        .reactor
        .block_on(registry.publish_statistical_model(&record, &path, || {
            pending.publish().map(|_| ()).map_err(io::Error::other)
        }))?
    {
        return Err(invalid("Statistical publication lost its live fit claim"));
    }
    fit_event(attempt, &record, &counts)
}

fn fit_event(
    attempt: &mut Attempt,
    record: &StatisticalModelRecord,
    counts: &NgramCounts,
) -> Result<()> {
    provenance(
        attempt,
        "statistical_fit",
        &json!({"model_id": record.id, "artifact_digest": record.artifact_digest,
        "facts": record.facts, "count_table_bytes": counts.resident_bytes()}),
    )
}

pub(super) fn evaluate(
    attempt: &mut Attempt,
    model_id: Uuid,
    split: StatisticalSplit,
    max_batches: NonZeroU64,
    compare_checkpoint_id: Option<Uuid>,
) -> Result<()> {
    let (record, counts) = load(attempt, model_id)?;
    let split = match split {
        StatisticalSplit::Validation => Split::Validation,
        StatisticalSplit::Test => Split::Test,
    };
    attempt.permit()?;
    let (prepared, comparator) = attempt.reactor.block_on(async {
        let registry = attempt.registry();
        let home = attempt.ctx.home();
        let prepared = Prepared::open(home, &registry, record.dataset_id, record.tokenizer_id).await?;
        let comparator = if let Some(id) = compare_checkpoint_id {
            let checkpoint = RegisteredCheckpoint::lookup(home, &registry, id).await?;
            let run = inputs::get_run(&registry, checkpoint.record.run_id).await?;
            let recipe = inputs::training_recipe(&run.config_toml, DeviceSelection::Cpu)?;
            if run.kind != JobKind::Pretrain || run.dataset_id != record.dataset_id || run.tokenizer_id != record.tokenizer_id
                || record.source.comparator_run_id.is_some_and(|id| id != run.id) || recipe.data != counts.facts().data {
                return Err(invalid("Neural comparison must use the fitted corpus and tokenizer, and the declared comparator run"));
            }
            let validation = recipe.validation.ok_or_else(|| invalid("Comparator has no frozen validation depth and data policy"))?;
            Some((checkpoint, recipe, validation))
        } else {
            None
        };
        Ok::<_, super::Error>((prepared, comparator))
    })?;
    let (rows, seed) = comparator.as_ref().map_or(
        (record.source.rows, record.source.seed),
        |(_, recipe, _)| (recipe.micro_batch_rows, recipe.seeds.weights),
    );
    let mut source = prepared.statistical_source(split, rows, seed, NonZeroUsize::MIN)?;
    let start = source.start();
    let options = EvaluationOptions {
        max_batches,
        max_rows: rows,
        loop_count: None,
    };
    let scored = statistical::evaluate(&counts, &mut source, &start, options, || {
        attempt.authorize_work()
    })?;
    let ScoredOutcome::Complete(scored) = scored else {
        return Err(WorkerError::Stopped.into());
    };
    if scored.role != statistical::EvaluationRole::HeldOut || scored.report.raw_coverage.is_none() {
        return Err(invalid(
            "Statistical evaluation requires exact held-out text coverage",
        ));
    }
    let (comparison, training_prefix) = if let Some((checkpoint, recipe, validation)) = comparator {
        attempt.permit()?;
        let device = Device::flex();
        let (model, manifest) = checkpoint::load_model(&checkpoint.path, &device)?;
        checkpoint.check(&manifest)?;
        if manifest.metadata.data != counts.facts().data
            || model.config().digest() != recipe.model.digest()
            || (split == Split::Validation && source.identity() != validation.data)
        {
            return Err(invalid(
                "Verified neural checkpoint disagrees with fitted provenance or frozen validation inputs",
            ));
        }
        let neural = evaluation::evaluate(
            &model,
            &device,
            &mut source,
            &start,
            EvaluationOptions {
                loop_count: validation.loop_count,
                ..options
            },
            || attempt.authorize_work().map_err(TrainError::Callback),
        )?;
        let EvaluationOutcome::Complete(neural) = neural else {
            return Err(WorkerError::Stopped.into());
        };
        let target = checkpoint
            .record
            .metrics_json
            .get("committed_training")
            .filter(|value| !value.is_null())
            .map(|value| {
                serde_json::from_value::<lillm_train::screening::CommittedTraining>(value.clone())
            })
            .transpose()?
            .map(|progress| progress.valid_tokens);
        let counted = counts.facts().valid_targets;
        let matched = target
            .filter(|_| record.source.comparator_run_id == Some(checkpoint.record.run_id))
            .map(|target| target == counted);
        (
            Some(
                statistical::compare(&neural, &scored.report)
                    .map_err(|why| invalid(format!("Held-out coverage differs: {why:?}")))?,
            ),
            Some(
                json!({"committed_valid_tokens": target, "fitted_valid_tokens": counted, "matched": matched}),
            ),
        )
    } else {
        (None, None)
    };
    let split = if split == Split::Validation {
        "validation"
    } else {
        "test"
    };
    attempt.event(
        EventKind::Validation,
        &validation_payload(0, split, &scored.report),
    )?;
    provenance(
        attempt,
        "statistical_evaluation",
        &json!({"model_id": model_id, "split": split,
        "checkpoint_id": compare_checkpoint_id, "score": scored, "comparison": comparison,
        "training_prefix": training_prefix}),
    )
}

pub(super) fn generate(
    attempt: &mut Attempt,
    model_id: Uuid,
    prompt: String,
    mode: StatisticalGenerationMode,
    seed: u64,
    max_new_tokens: NonZeroUsize,
) -> Result<()> {
    let (record, counts) = load(attempt, model_id)?;
    attempt.permit()?;
    let tokenizer = attempt.reactor.block_on(Tokenizer::load(
        attempt.ctx.home(),
        &attempt.registry(),
        record.tokenizer_id,
    ))?;
    if tokenizer.digest != counts.facts().data.tokenizer {
        return Err(invalid(
            "Generation tokenizer differs from the verified fit",
        ));
    }
    let mut prefix = vec![SpecialToken::Bos.id()];
    prefix.extend(tokenizer.model.try_encode(&prompt)?);
    let sample = statistical::generate(
        &counts,
        &tokenizer.model,
        &prefix,
        GenerationOptions {
            mode: match mode {
                StatisticalGenerationMode::Greedy => GenerationMode::Greedy,
                StatisticalGenerationMode::Sample => GenerationMode::Sample,
            },
            seed,
            max_new_tokens,
        },
        || attempt.authorize_work(),
    )?;
    let stop = match sample.stop {
        GenerationStop::EndToken => "end_token",
        GenerationStop::TokenLimit => "length",
        GenerationStop::Stopped(_) => return Err(WorkerError::Stopped.into()),
    };
    let logprob_mean = (!sample.token_ids.is_empty())
        .then(|| sample.sum_log_probability / sample.token_ids.len() as f64);
    provenance(
        attempt,
        "statistical_generation",
        &json!({"model_id": model_id, "mode": mode,
        "elapsed": sample.elapsed, "tokens_per_second": sample.tokens_per_second}),
    )?;
    attempt.event(
        EventKind::Sample,
        &SamplePayload {
            optimizer_step: 0,
            prompt,
            prompt_token_ids: prefix.into_iter().map(u32::from).collect(),
            generated: sample.text,
            generated_token_ids: sample.token_ids.into_iter().map(u32::from).collect(),
            seed,
            temperature: 1.0,
            top_k: None,
            top_p: None,
            loop_count: None,
            stop_reason: stop.into(),
            logprob_mean,
        },
    )
}

fn load(attempt: &mut Attempt, model_id: Uuid) -> Result<(StatisticalModelRecord, NgramCounts)> {
    attempt.check_scope(None)?;
    attempt.permit()?;
    let record = attempt
        .reactor
        .block_on(attempt.registry().get_statistical_model(model_id))?
        .ok_or_else(|| invalid("Statistical model not found"))?;
    let counts = load_counts(attempt.ctx.home(), &record)?;
    Ok((record, counts))
}

fn load_counts(home: &std::path::Path, record: &StatisticalModelRecord) -> Result<NgramCounts> {
    let digest: Sha256Digest = record.artifact_digest.parse()?;
    let root = home.join(MODELS);
    let path = root.join(digest.to_string());
    require_checkpoint_dir(&root)?;
    require_checkpoint_dir(&path)?;
    let counts = NgramCounts::load(&path)?;
    if counts.facts().model_id != record.id || serde_json::to_value(counts.facts())? != record.facts
    {
        return Err(invalid(
            "Verified count artifact differs from its registry record",
        ));
    }
    Ok(counts)
}

fn provenance(attempt: &mut Attempt, phase: &'static str, facts: &impl Serialize) -> Result<()> {
    let mut payload = LifecyclePayload::new(phase);
    payload.provenance = Some(serde_json::to_value(facts)?);
    attempt.event(EventKind::Lifecycle, &payload)
}
