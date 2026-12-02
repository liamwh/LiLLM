//! Evaluation proposals freeze ordinary worker job inputs. They do not enqueue
//! jobs, reserve electricity, or give the caller a new allowance.

use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

use axum::{Json, extract::State, http::StatusCode};
use jiff::Timestamp;
use lillm_registry::specs::{
    DeviceSelection, JobEnvelope, JobSpec, StatisticalFitLimits, StatisticalOrder,
    StatisticalSource, StatisticalSplit, WeightSelection,
};
use lillm_registry::{
    CheckpointRecord, Db, ExperimentRecord, ExperimentStatus, JobKind, JobStatus,
};
use lillm_telemetry::ledger::Ledger;
use lillm_telemetry::units::MicroEuros;
use lillm_train::checkpoint::{Manifest, Stage};
use lillm_train::config::{DeviceConfig, Sha256Digest, TrainConfig, ValidationConfig};
use lillm_train::screening::CommittedTraining;
use serde::{Deserialize, Serialize};
use serde_json::json;
use utoipa::ToSchema;
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult, ErrorBody, Id, Input};
use crate::files::{Root, blocking};
use crate::resources::small_file;
use crate::wire::JobInput;

const MAX_ANCESTRY: usize = 4096;
const MAX_MANIFEST_BYTES: u64 = 16 << 20;

/// Draft a named comparison of native or statistical weights on frozen validation.
#[derive(Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct EvaluationPlanInput {
    name: String,
    objective: String,
    parent_id: Option<Uuid>,
    checkpoint_id: Uuid,
    #[schema(minimum = 1)]
    allocated_cost_micro_eur: i64,
    #[schema(minimum = 1)]
    evaluation_cost_cap_micro_eur: i64,
    protocol: EvaluationProtocol,
}

#[derive(Serialize, Deserialize, ToSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum EvaluationProtocol {
    WeightAveraging {
        earlier_checkpoints: Vec<Uuid>,
        weights: Option<Vec<f64>>,
    },
    StatisticalBaseline {
        alpha: f64,
        #[schema(minimum = 1)]
        fit_cost_cap_micro_eur: i64,
        #[schema(value_type = u64, minimum = 1, maximum = 900000)]
        max_fit_elapsed_ms: NonZeroU64,
        #[schema(value_type = u64, minimum = 1, maximum = 2000000)]
        max_fit_entries: NonZeroU64,
    },
}

/// Frozen comparison and executable CPU job proposals in dependency order.
#[derive(Serialize, Deserialize, ToSchema)]
pub struct EvaluationPlan {
    schema_version: u32,
    id: Uuid,
    version: u32,
    input: EvaluationPlanInput,
    validation: EvaluationCut,
    source: NativeCut,
    /// Additional raw ancestors in ascending step order for a tail average.
    earlier_cut: Vec<NativeCut>,
    /// A fit that stops before this target has unmatched training exposure.
    statistical_fit_target_valid_tokens: Option<u64>,
    jobs: Vec<PlannedJob>,
}

#[derive(Clone, Copy, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
enum Arm {
    Raw,
    Ema,
    Tail,
    Unigram,
    Bigram,
    Trigram,
}

#[derive(Serialize, Deserialize, ToSchema)]
struct PlannedJob {
    arm: Arm,
    /// Index of the fit whose publication this evaluation needs, if any.
    after: Option<usize>,
    #[schema(value_type = JobInput)]
    envelope: JobEnvelope,
}

#[derive(Serialize, Deserialize, ToSchema)]
struct NativeCut {
    run_id: Uuid,
    checkpoint_id: Uuid,
    manifest_sha256: String,
    optimizer_step: u64,
}

#[derive(Serialize, Deserialize, ToSchema)]
struct EvaluationCut {
    dataset_id: Uuid,
    tokenizer_id: Uuid,
    validation_shards_sha256: String,
    tokenizer_sha256: String,
    train_shards_sha256: String,
    recipe_sha256: String,
    max_batches: u64,
    micro_batch_rows: u64,
    loop_count: Option<u32>,
}

fn evidence(message: &'static str) -> ApiError {
    ApiError::conflict("evaluation_plan_evidence", message)
}

async fn validate(
    db: &Db,
    ledger: &Ledger,
    input: EvaluationPlanInput,
) -> ApiResult<(EvaluationPlan, Vec<CheckpointRecord>)> {
    let (allocation, version) = super::plan_metadata(
        db,
        ledger,
        &input.name,
        &input.objective,
        input.parent_id,
        input.allocated_cost_micro_eur,
    )
    .await?;
    let eval_cap = cap(input.evaluation_cost_cap_micro_eur)?;
    let fit_cap = match &input.protocol {
        EvaluationProtocol::WeightAveraging { .. } => MicroEuros::ZERO,
        EvaluationProtocol::StatisticalBaseline {
            fit_cost_cap_micro_eur,
            ..
        } => cap(*fit_cost_cap_micro_eur)?,
    };
    if 3 * (i128::from(eval_cap.get()) + i128::from(fit_cap.get())) > i128::from(allocation.get()) {
        return Err(ApiError::conflict(
            "budget_unavailable",
            "Plan job caps exceed the declared allocation",
        ));
    }
    let registry = db.registry();
    let checkpoint = crate::jobs::checkpoint(db, input.checkpoint_id).await?;
    let run = registry
        .get_run(checkpoint.run_id)
        .await?
        .ok_or_else(|| ApiError::missing("Checkpoint run not found"))?;
    if run.kind != JobKind::Pretrain {
        return Err(evidence("Select a native pretraining checkpoint"));
    }
    let recipe: TrainConfig = toml::from_str(&run.config_toml).map_err(ApiError::internal)?;
    let validation = recipe
        .validation
        .ok_or_else(|| evidence("Native pretraining source has no frozen validation policy"))?;
    if run.config_digest != recipe.model.digest()
        || recipe.data.tokenizer != validation.data.tokenizer
    {
        return Err(evidence(
            "Select a native pretraining checkpoint with matching recipe and tokenizer",
        ));
    }
    let id = Uuid::now_v7();
    let (jobs, cuts, fit_target) = match &input.protocol {
        EvaluationProtocol::WeightAveraging {
            earlier_checkpoints,
            weights,
        } => {
            let tail = WeightSelection::Tail {
                earlier_checkpoints: earlier_checkpoints.clone(),
                weights: weights.clone(),
            };
            tail.validate_for(checkpoint.id).map_err(|error| {
                ApiError::invalid("Invalid tail sources or coefficients")
                    .details(json!({"reason": error.to_string()}))
            })?;
            let cuts = ordered_ancestors(&registry, &checkpoint, earlier_checkpoints).await?;
            (
                weight_jobs(id, &checkpoint, &recipe, validation, tail, eval_cap)?,
                cuts,
                None,
            )
        }
        EvaluationProtocol::StatisticalBaseline {
            alpha,
            max_fit_elapsed_ms,
            max_fit_entries,
            ..
        } => {
            if run.last_checkpoint_id != Some(checkpoint.id)
                || run.status != JobStatus::Completed
                || checkpoint.kind != "final"
                || !matches!(recipe.device, DeviceConfig::Cpu)
            {
                return Err(evidence(
                    "Statistical plans require a completed CPU pretraining run at its terminal checkpoint",
                ));
            }
            let committed: CommittedTraining =
                serde_json::from_value(checkpoint.metrics_json["committed_training"].clone())
                    .map_err(|error| {
                        tracing::warn!(%error, "invalid committed training evidence");
                        evidence("Checkpoint has no committed training exposure")
                    })?;
            let tokens = nonzero(committed.valid_tokens.get())?;
            let batches = nonzero(
                checkpoint
                    .optimizer_step
                    .checked_mul(recipe.accumulate_batches.get())
                    .ok_or_else(|| ApiError::invalid("Fit batch horizon overflow"))?,
            )?;
            let source = StatisticalSource {
                rows: recipe.micro_batch_rows,
                seed: recipe.seeds.weights,
                epochs: recipe.training_epoch_limit().map_err(ApiError::internal)?,
                comparator_run_id: Some(run.id),
            };
            let limits = StatisticalFitLimits {
                max_valid_tokens: tokens,
                max_batches: batches,
                max_elapsed_ms: *max_fit_elapsed_ms,
                max_entries: *max_fit_entries,
            };
            let jobs = statistical_jobs(
                id,
                &run,
                checkpoint.id,
                validation.max_batches,
                source,
                limits,
                *alpha,
                [fit_cap, eval_cap],
            );
            (jobs, Vec::new(), Some(tokens.get()))
        }
    };
    for job in &jobs {
        job.envelope.validate().map_err(|error| {
            ApiError::invalid("Evaluation plan exceeds ordinary worker job bounds")
                .details(json!({"reason": error.to_string()}))
        })?;
    }
    let plan = EvaluationPlan {
        schema_version: 1,
        id,
        version,
        input,
        validation: EvaluationCut {
            dataset_id: run.dataset_id,
            tokenizer_id: run.tokenizer_id,
            validation_shards_sha256: validation.data.dataset.to_string(),
            tokenizer_sha256: validation.data.tokenizer.to_string(),
            train_shards_sha256: recipe.data.dataset.to_string(),
            recipe_sha256: recipe.digest().map_err(ApiError::internal)?.to_string(),
            max_batches: validation.max_batches.get(),
            micro_batch_rows: recipe.micro_batch_rows.get(),
            loop_count: validation.loop_count,
        },
        source: NativeCut::from_record(&checkpoint),
        earlier_cut: cuts.iter().map(NativeCut::from_record).collect(),
        statistical_fit_target_valid_tokens: fit_target,
        jobs,
    };
    let mut checkpoints = cuts;
    checkpoints.push(checkpoint);
    Ok((plan, checkpoints))
}

fn cap(value: i64) -> ApiResult<MicroEuros> {
    MicroEuros::new(value)
        .ok()
        .filter(|cost| cost.get() > 0)
        .ok_or_else(|| ApiError::invalid("Job caps must be positive micro-euros"))
}

fn nonzero(value: u64) -> ApiResult<NonZeroU64> {
    NonZeroU64::new(value)
        .ok_or_else(|| evidence("No committed training targets at this checkpoint"))
}

impl NativeCut {
    fn from_record(record: &CheckpointRecord) -> Self {
        Self {
            run_id: record.run_id,
            checkpoint_id: record.id,
            manifest_sha256: record.path_digest.clone(),
            optimizer_step: record.optimizer_step,
        }
    }
}

async fn ordered_ancestors(
    registry: &lillm_registry::Registry<'_>,
    anchor: &CheckpointRecord,
    earlier: &[Uuid],
) -> ApiResult<Vec<CheckpointRecord>> {
    let mut found = Vec::with_capacity(earlier.len());
    let mut next = anchor.parent_checkpoint_id;
    let mut upper = anchor.optimizer_step;
    let mut previous_step = upper;
    let mut remaining = MAX_ANCESTRY;
    for wanted in earlier.iter().rev() {
        let chosen = loop {
            let Some(id) = next.filter(|_| remaining != 0) else {
                return Err(evidence(
                    "Tail sources must be verified ancestors in ascending step order",
                ));
            };
            remaining -= 1;
            let record = registry
                .get_checkpoint(id)
                .await?
                .filter(|record| {
                    record.verified
                        && record.run_id == anchor.run_id
                        && record.optimizer_step <= previous_step
                })
                .ok_or_else(|| evidence("Incomplete or incompatible tail checkpoint lineage"))?;
            previous_step = record.optimizer_step;
            next = record.parent_checkpoint_id;
            if id == *wanted {
                if record.optimizer_step >= upper {
                    return Err(evidence("Tail sources must be at distinct optimizer steps"));
                }
                break record;
            }
        };
        upper = chosen.optimizer_step;
        found.push(chosen);
    }
    found.reverse();
    Ok(found)
}

fn manifests(root: &Root, plan: &EvaluationPlan, records: Vec<CheckpointRecord>) -> ApiResult<()> {
    let mut pins = records.into_iter().map(|record| {
        let digest: Sha256Digest = record.path_digest.parse().map_err(ApiError::internal)?;
        let path = PathBuf::from("checkpoints")
            .join(digest.to_string())
            .join("manifest.json");
        let bytes = small_file(root, &path, MAX_MANIFEST_BYTES)?;
        if Sha256Digest::of(&bytes) != digest {
            return Err(evidence(
                "Native manifest checksum differs from the verified checkpoint record",
            ));
        }
        let manifest: Manifest = serde_json::from_slice(&bytes).map_err(ApiError::internal)?;
        if manifest.checkpoint_id != record.id
            || manifest.metadata.lineage.run_id != record.run_id
            || manifest.metadata.lineage.job_id != record.job_id
            || manifest.metadata.step.get() != record.optimizer_step
            || manifest.metadata.stage != Stage::Pretrain
            || manifest.architecture_digest != manifest.metadata.model.digest()
        {
            return Err(evidence(
                "Native manifest does not describe the selected pretraining checkpoint",
            ));
        }
        Ok(manifest)
    });
    let anchor = pins
        .next_back()
        .transpose()?
        .ok_or_else(|| evidence("No native anchor checkpoint"))?;
    if anchor.metadata.data.tokenizer.to_string() != plan.validation.tokenizer_sha256
        || anchor.metadata.data.dataset.to_string() != plan.validation.train_shards_sha256
        || anchor.metadata.recipe_digest.to_string() != plan.validation.recipe_sha256
    {
        return Err(evidence(
            "Checkpoint manifest disagrees with the frozen recipe and data",
        ));
    }
    if matches!(
        plan.input.protocol,
        EvaluationProtocol::WeightAveraging { .. }
    ) && anchor.files.ema.is_none()
    {
        return Err(evidence(
            "The selected checkpoint has no active EMA snapshot",
        ));
    }
    for earlier in pins {
        let earlier = earlier?;
        if earlier.metadata.recipe_digest != anchor.metadata.recipe_digest
            || earlier.metadata.data != anchor.metadata.data
            || earlier.parameters != anchor.parameters
            || earlier.architecture_digest != anchor.architecture_digest
        {
            return Err(evidence(
                "Tail ancestors do not share the selected checkpoint's model, data and recipe",
            ));
        }
    }
    Ok(())
}

fn envelope(
    plan: Uuid,
    index: usize,
    arm: Arm,
    after: Option<usize>,
    spec: JobSpec,
    cap: MicroEuros,
) -> PlannedJob {
    PlannedJob {
        arm,
        after,
        envelope: JobEnvelope::new(spec, DeviceSelection::Cpu, Some(cap))
            .with_idempotency_key(format!("evaluation-plan-{plan}-{index}")),
    }
}

fn weight_jobs(
    id: Uuid,
    checkpoint: &CheckpointRecord,
    recipe: &TrainConfig,
    validation: ValidationConfig,
    tail: WeightSelection,
    cost: MicroEuros,
) -> ApiResult<Vec<PlannedJob>> {
    [
        (Arm::Raw, None),
        (Arm::Ema, Some(WeightSelection::Ema)),
        (Arm::Tail, Some(tail)),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (arm, weights))| {
        #[derive(Serialize)]
        struct Recipe {
            device: DeviceConfig,
            data: lillm_train::config::DataIdentity,
            split: StatisticalSplit,
            max_batches: NonZeroU64,
            micro_batch_rows: NonZeroU64,
            loop_count: Option<u32>,
            weights: Option<WeightSelection>,
        }
        let config_toml = toml::to_string(&Recipe {
            device: DeviceConfig::Cpu,
            data: validation.data,
            split: StatisticalSplit::Validation,
            max_batches: validation.max_batches,
            micro_batch_rows: recipe.micro_batch_rows,
            loop_count: validation.loop_count,
            weights,
        })
        .map_err(ApiError::internal)?;
        Ok(envelope(
            id,
            index,
            arm,
            None,
            JobSpec::Evaluate {
                run_id: None,
                checkpoint_id: checkpoint.id,
                config_toml,
            },
            cost,
        ))
    })
    .collect()
}

#[allow(clippy::too_many_arguments)]
fn statistical_jobs(
    id: Uuid,
    run: &lillm_registry::RunRecord,
    anchor: Uuid,
    max_batches: NonZeroU64,
    source: StatisticalSource,
    limits: StatisticalFitLimits,
    alpha: f64,
    [fit_cap, eval_cap]: [MicroEuros; 2],
) -> Vec<PlannedJob> {
    let mut jobs = Vec::with_capacity(6);
    for (arm, order) in [
        (Arm::Unigram, StatisticalOrder::Unigram),
        (Arm::Bigram, StatisticalOrder::Bigram),
        (Arm::Trigram, StatisticalOrder::Trigram),
    ] {
        let model_id = Uuid::now_v7();
        let index = jobs.len();
        jobs.push(envelope(
            id,
            index,
            arm,
            None,
            JobSpec::StatisticalFit {
                model_id,
                dataset_id: run.dataset_id,
                tokenizer_id: run.tokenizer_id,
                source,
                order,
                alpha,
                limits,
            },
            fit_cap,
        ));
        jobs.push(envelope(
            id,
            index + 1,
            arm,
            Some(index),
            JobSpec::StatisticalEvaluate {
                model_id,
                split: StatisticalSplit::Validation,
                max_batches,
                compare_checkpoint_id: Some(anchor),
            },
            eval_cap,
        ));
    }
    jobs
}

async fn persist(db: &Db, plan: &EvaluationPlan) -> ApiResult<()> {
    db.registry()
        .insert_experiment(&ExperimentRecord {
            id: plan.id,
            parent_id: plan.input.parent_id,
            version: plan.version,
            status: ExperimentStatus::Draft,
            created_at: Timestamp::now(),
            allocated_cost_micro_eur: cap(plan.input.allocated_cost_micro_eur)?,
            selection_rule: json!("lowest_validation_bits_per_byte"),
            config_json: serde_json::to_value(plan).map_err(ApiError::internal)?,
        })
        .await?;
    Ok(())
}

/// Validate locally or freeze a plan. Published weights are reverified by the ordinary
/// worker under its permits, not loaded into the API process.
pub async fn evaluation_plan(
    db: &Db,
    ledger: &Ledger,
    home: &Path,
    input: EvaluationPlanInput,
    dry_run: bool,
) -> ApiResult<EvaluationPlan> {
    let (plan, records) = validate(db, ledger, input).await?;
    let root = Root::open(home).map_err(ApiError::internal)?;
    manifests(&root, &plan, records)?;
    if !dry_run {
        persist(db, &plan).await?;
    }
    Ok(plan)
}

/// Replay a frozen plan, including its original per-job idempotency keys.
pub async fn load_evaluation_plan(db: &Db, id: Uuid) -> ApiResult<EvaluationPlan> {
    let record = db
        .registry()
        .get_experiment(id)
        .await?
        .ok_or_else(|| ApiError::missing("Experiment not found"))?;
    serde_json::from_value(record.config_json).map_err(|_| {
        ApiError::conflict(
            "not_evaluation_plan",
            "Experiment is not a named evaluation plan",
        )
    })
}

async fn plan_http(
    state: &crate::State,
    input: EvaluationPlanInput,
    dry_run: bool,
) -> ApiResult<Json<EvaluationPlan>> {
    let (plan, records) = validate(&state.db, &state.ledger, input).await?;
    let root = state.root.clone();
    let plan = blocking(state, move || {
        manifests(&root, &plan, records)?;
        Ok(plan)
    })
    .await?;
    if !dry_run {
        persist(&state.db, &plan).await?;
    }
    Ok(Json(plan))
}

#[utoipa::path(post, path = "/experiments/evaluation-plans", request_body = EvaluationPlanInput,
    responses((status = 201, body = EvaluationPlan), (status = 404, body = ErrorBody), (status = 409, body = ErrorBody),
    (status = 422, body = ErrorBody), (status = 503, body = ErrorBody)))]
pub(crate) async fn create(
    State(state): State<crate::State>,
    Input(input): Input<EvaluationPlanInput>,
) -> ApiResult<(StatusCode, Json<EvaluationPlan>)> {
    Ok((StatusCode::CREATED, plan_http(&state, input, false).await?))
}

#[utoipa::path(post, path = "/experiments/evaluation-plans/dry-run", request_body = EvaluationPlanInput,
    responses((status = 200, body = EvaluationPlan), (status = 404, body = ErrorBody), (status = 409, body = ErrorBody),
    (status = 422, body = ErrorBody), (status = 503, body = ErrorBody)))]
pub(crate) async fn preview(
    State(state): State<crate::State>,
    Input(input): Input<EvaluationPlanInput>,
) -> ApiResult<Json<EvaluationPlan>> {
    plan_http(&state, input, true).await
}

#[utoipa::path(get, path = "/experiments/evaluation-plans/{id}", params(("id" = Uuid, Path)),
    responses((status = 200, body = EvaluationPlan), (status = 404, body = ErrorBody), (status = 409, body = ErrorBody)))]
pub(crate) async fn get(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
) -> ApiResult<Json<EvaluationPlan>> {
    load_evaluation_plan(&state.db, id).await.map(Json)
}

/// Planned identities are reserved for the exact persisted envelope. A
/// preview, re-priced envelope or dependent job without its completed fit
/// cannot gain admission, even if an ordinary user could submit other work.
pub(crate) async fn validate_submission(
    db: &Db,
    key: &str,
    envelope: &JobEnvelope,
) -> ApiResult<()> {
    let Some(suffix) = key.strip_prefix("evaluation-plan-") else {
        return Ok(());
    };
    let (plan, index) = suffix.rsplit_once('-').ok_or_else(plan_submission_error)?;
    let id = Uuid::parse_str(plan).map_err(|_| plan_submission_error())?;
    let index: usize = index.parse().map_err(|_| plan_submission_error())?;
    let proposal = load_evaluation_plan(db, id).await.map_err(|error| {
        if error.status_code() == 404 {
            plan_submission_error()
        } else {
            error
        }
    })?;
    let selected = proposal
        .jobs
        .get(index)
        .filter(|job| &job.envelope == envelope)
        .ok_or_else(plan_submission_error)?;
    if let Some(after) = selected.after {
        let dependency = proposal
            .jobs
            .get(after)
            .and_then(|job| job.envelope.idempotency_key.as_deref())
            .ok_or_else(|| ApiError::internal("evaluation plan contains invalid dependency"))?;
        let completed = match db.registry().get_idempotency_key(dependency).await? {
            Some(binding) => {
                crate::jobs::job(db, binding.job_id).await?.status == JobStatus::Completed
            }
            None => false,
        };
        if !completed {
            return Err(ApiError::conflict(
                "evaluation_plan_dependency",
                "Complete the matching statistical fit before evaluating",
            ));
        }
    }
    Ok(())
}

fn plan_submission_error() -> ApiError {
    ApiError::conflict(
        "evaluation_plan_submission",
        "Use the exact envelope saved by a registered evaluation plan",
    )
}
