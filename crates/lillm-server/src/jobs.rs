use std::collections::BTreeSet;

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use jiff::Timestamp;
use lillm_core::config::ModelConfig;
use lillm_inference::generation::{GenerationConfig, PrefixMode};
use lillm_inference::sampling::Sampler;
use lillm_registry::specs::{ExportDtype, JobEnvelope, JobSpec};
use lillm_registry::{
    CheckpointRecord, Db, EnqueueOutcome, JobFilter, JobKind, JobRecord, JobStatus, NewJob, Page,
    RegistryError, ResourceStatus, SystemLiveness, Watchdog, WorkerLiveness, WorkerState,
};
use lillm_telemetry::ledger::Ledger;
use serde::de::IntoDeserializer;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use utoipa::{IntoParams, ToSchema};
use uuid::Uuid;

use crate::errors::{AdmissionError, ApiError, ApiResult, ErrorBody, Id, Input, Params};
use crate::guard::single;
use crate::statistical;
use crate::wire::{JobInput, JobState, Listing, Operation, Pagination, listing, redact};

#[derive(Serialize, ToSchema)]
pub(crate) struct Health {
    schema_version: u32,
    server_ready: bool,
    worker_ready: bool,
    cpu_available: bool,
    cuda_available: bool,
    measurement_approved: bool,
    /// Real-time source health is verified by the worker at admission to execution.
    measurement_healthy: Option<bool>,
    #[schema(value_type = Option<String>)]
    latest_heartbeat_at: Option<Timestamp>,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct Capabilities {
    schema_version: u32,
    health: Health,
    cpu_backend: Option<&'static str>,
    cuda_backend: Option<&'static str>,
    #[schema(value_type = Vec<Operation>)]
    cpu_job_kinds: Vec<JobKind>,
    #[schema(value_type = Vec<Operation>)]
    cuda_job_kinds: Vec<JobKind>,
    electricity_source: Option<&'static str>,
    owner_controls_enabled: bool,
    max_body_bytes: usize,
    max_generation_prompt_bytes: usize,
    max_generation_tokens: usize,
    max_list_items: u32,
}

struct Workers {
    heartbeat: Option<Timestamp>,
    cpu: Vec<JobKind>,
    cuda: Vec<JobKind>,
}

async fn workers(db: &Db, now: Timestamp) -> ApiResult<Workers> {
    let mut support = Workers {
        heartbeat: None,
        cpu: Vec::new(),
        cuda: Vec::new(),
    };
    let registry = db.registry();
    let mut offset = 0;
    loop {
        let rows = registry
            .list_workers(Page::new(Page::MAX_LIMIT, offset)?)
            .await?;
        let count = rows.len();
        for record in rows {
            if record.state != WorkerState::Online
                || record.last_heartbeat_at > now
                || now.duration_since(record.last_heartbeat_at).as_secs()
                    >= Watchdog::default().heartbeat_ttl.as_secs() as i64
                || !SystemLiveness.is_alive(&record.identity)
            {
                continue;
            }
            support.heartbeat = support.heartbeat.max(Some(record.last_heartbeat_at));
            if let Some(kinds) = record
                .identity
                .versions
                .get("job_kinds")
                .and_then(Value::as_array)
            {
                for kind in kinds
                    .iter()
                    .filter_map(Value::as_str)
                    .filter_map(|kind| parse_kind(kind).ok())
                {
                    if !support.cpu.contains(&kind) {
                        support.cpu.push(kind);
                    }
                    if record.identity.cuda
                        && !kind.is_statistical()
                        && !support.cuda.contains(&kind)
                    {
                        support.cuda.push(kind);
                    }
                }
            }
        }
        if count < Page::MAX_LIMIT as usize {
            break;
        }
        offset += u64::from(Page::MAX_LIMIT);
    }
    support.cpu.sort_unstable_by_key(|kind| kind.as_str());
    support.cuda.sort_unstable_by_key(|kind| kind.as_str());
    Ok(support)
}

fn parse_kind(kind: &str) -> Result<JobKind, serde::de::value::Error> {
    JobKind::deserialize(kind.into_deserializer())
}

async fn capability_state(state: &crate::State) -> ApiResult<Capabilities> {
    let now = Timestamp::now();
    let (workers, energy, approval) = tokio::try_join!(
        workers(&state.db, now),
        async { state.ledger.status().await.map_err(ApiError::from) },
        async {
            state
                .ledger
                .active_approval(now)
                .await
                .map_err(ApiError::from)
        },
    )?;
    let healthy_policy =
        approval.is_some() && !energy.migration_blocked && energy.pending_unreconciled == 0;
    let cpu = !workers.cpu.is_empty();
    let cuda = !workers.cuda.is_empty();
    Ok(Capabilities {
        schema_version: 1,
        health: Health {
            schema_version: 1,
            server_ready: true,
            worker_ready: cpu || cuda,
            cpu_available: cpu,
            cuda_available: cuda,
            measurement_approved: healthy_policy,
            measurement_healthy: None,
            latest_heartbeat_at: workers.heartbeat,
        },
        cpu_backend: cpu.then_some("burn_flex"),
        cuda_backend: cuda.then_some("burn_cuda"),
        cpu_job_kinds: workers.cpu,
        cuda_job_kinds: workers.cuda,
        electricity_source: approval
            .as_ref()
            .map(|record| record.terms.source_kind.as_str()),
        owner_controls_enabled: state.owner.is_some(),
        max_body_bytes: crate::guard::MAX_BODY,
        max_generation_prompt_bytes: MAX_PROMPT,
        max_generation_tokens: MAX_GENERATION,
        max_list_items: Page::MAX_LIMIT,
    })
}

#[utoipa::path(get, path = "/health", responses((status = 200, body = Health), (status = 503, body = Health)))]
pub(crate) async fn health(
    State(state): State<crate::State>,
) -> ApiResult<(StatusCode, Json<Health>)> {
    let health = capability_state(&state).await?.health;
    let status = if health.worker_ready && health.measurement_approved {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    Ok((status, Json(health)))
}

#[utoipa::path(get, path = "/capabilities", responses((status = 200, body = Capabilities)))]
pub(crate) async fn capabilities(
    State(state): State<crate::State>,
) -> ApiResult<Json<Capabilities>> {
    Ok(Json(capability_state(&state).await?))
}

#[derive(Serialize, ToSchema)]
pub(crate) struct JobView {
    id: Uuid,
    #[schema(value_type = Operation)]
    kind: JobKind,
    #[schema(value_type = JobState)]
    status: JobStatus,
    run_id: Option<Uuid>,
    priority: i32,
    max_cost_micro_eur: Option<i64>,
    #[schema(value_type = Option<String>)]
    created_at: Option<Timestamp>,
    #[schema(value_type = Option<String>)]
    started_at: Option<Timestamp>,
    #[schema(value_type = Option<String>)]
    finished_at: Option<Timestamp>,
    #[schema(value_type = Option<String>)]
    heartbeat_at: Option<Timestamp>,
    cancel_requested: bool,
    attempt: u32,
    progress_json: Value,
    result_json: Option<Value>,
    error_json: Option<Value>,
}

impl From<JobRecord> for JobView {
    fn from(job: JobRecord) -> Self {
        Self {
            id: job.id,
            kind: job.kind,
            status: job.status,
            run_id: job.run_id,
            priority: job.priority,
            max_cost_micro_eur: job.max_cost_micro_eur.map(|cost| cost.get()),
            created_at: job.created_at,
            started_at: job.started_at,
            finished_at: job.finished_at,
            heartbeat_at: job.heartbeat_at,
            cancel_requested: job.cancel_requested,
            attempt: job.attempt,
            progress_json: redact(job.progress_json),
            result_json: job.result_json.map(redact),
            error_json: job
                .error_json
                .map(|_| json!({"message": "Worker reported a failure; see local worker logs"})),
        }
    }
}

#[derive(Deserialize, IntoParams)]
#[into_params(parameter_in = Query)]
#[serde(deny_unknown_fields)]
pub(crate) struct JobQuery {
    limit: Option<u32>,
    offset: Option<u64>,
    run_id: Option<Uuid>,
    #[param(value_type = Option<Operation>)]
    kind: Option<JobKind>,
    #[param(value_type = Option<JobState>)]
    status: Option<JobStatus>,
}

#[utoipa::path(get, path = "/jobs", params(JobQuery), responses((status = 200, body = Listing<JobView>), (status = 400, body = ErrorBody)))]
pub(crate) async fn list_jobs(
    State(state): State<crate::State>,
    Params(query): Params<JobQuery>,
) -> ApiResult<Json<Listing<JobView>>> {
    let page = Pagination {
        limit: query.limit,
        offset: query.offset,
    }
    .page()?;
    let filter = JobFilter {
        kind: query.kind,
        status: query.status,
        run_id: query.run_id,
    };
    let rows = state.db.jobs().list(filter, page).await?;
    Ok(listing(page, rows.into_iter().map(Into::into).collect()))
}

#[utoipa::path(get, path = "/jobs/{id}", params(("id" = Uuid, Path)), responses((status = 200, body = JobView), (status = 404, body = ErrorBody)))]
pub(crate) async fn get_job(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
) -> ApiResult<Json<JobView>> {
    Ok(Json(job(&state.db, id).await?.into()))
}

pub(crate) async fn job(db: &Db, id: Uuid) -> ApiResult<JobRecord> {
    db.jobs()
        .get(id)
        .await?
        .ok_or_else(|| ApiError::missing("Job not found"))
}

#[derive(Serialize, ToSchema)]
pub(crate) struct Accepted {
    id: Uuid,
    #[schema(value_type = JobState)]
    status: JobStatus,
    status_url: String,
}

const MAX_GENERATION: usize = 512;
const MAX_PROMPT: usize = 16 * 1024;
const MAX_LOOPS: u32 = 64;
const MAX_KEY: usize = 128;

fn key_valid(key: &str) -> bool {
    !key.is_empty() && key.len() <= MAX_KEY && key.bytes().all(|b| b.is_ascii_graphic())
}

fn key_error() -> ApiError {
    ApiError::invalid("Idempotency-Key must contain 1 to 128 visible ASCII bytes")
}

fn replay(record: JobRecord, payload: &Value) -> ApiResult<JobRecord> {
    if &record.payload != payload {
        return Err(ApiError::conflict(
            "idempotency_conflict",
            "Idempotency key is already associated with a different submission",
        ));
    }
    if matches!(
        record.status,
        JobStatus::Failed
            | JobStatus::Cancelled
            | JobStatus::BudgetStopped
            | JobStatus::Interrupted
            | JobStatus::Reconciling
    ) {
        return Err(ApiError::conflict("job_not_successful", "The previous job did not complete successfully")
            .details(json!({"id": record.id, "status": record.status, "status_url": format!("/api/v1/jobs/{}", record.id)})));
    }
    Ok(record)
}

/// Validates a submission, checks current registry/ledger readiness and durably enqueues it.
/// The independent worker still owns reservation, claim and execution preflight.
/// A retried key with identical payload returns the original job, even while the worker is down.
#[tracing::instrument(skip_all, fields(kind = envelope.spec.kind_name()), err)]
pub async fn admit_job(
    db: &Db,
    ledger: &Ledger,
    envelope: JobEnvelope,
) -> Result<JobRecord, AdmissionError> {
    if let Err(error) = envelope.validate() {
        tracing::debug!(%error, "job envelope rejected");
        return Err(ApiError::invalid(
            "Job fields are out of range or inconsistent",
        ));
    }
    let key = envelope
        .idempotency_key
        .as_deref()
        .filter(|key| key_valid(key))
        .ok_or_else(key_error)?;
    let kind = parse_kind(envelope.spec.kind_name()).map_err(ApiError::internal)?;
    let payload = serde_json::to_value(&envelope).map_err(ApiError::internal)?;
    if serde_json::to_vec(&payload)
        .map_err(ApiError::internal)?
        .len()
        > crate::guard::MAX_BODY
    {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "body_limit",
            "Submission exceeds the allowed size",
        ));
    }
    if let Some(binding) = db.registry().get_idempotency_key(key).await? {
        return replay(job(db, binding.job_id).await?, &payload);
    }
    crate::records::evaluation_plan::validate_submission(db, key, &envelope).await?;
    if envelope.requires_cuda
        && matches!(
            &envelope.spec,
            JobSpec::ExportModel { .. } | JobSpec::ExportMetrics { .. } | JobSpec::Quantise { .. }
        )
    {
        return Err(ApiError::invalid(
            "Exports and quantisation require the CPU worker",
        ));
    }
    if envelope.requires_cuda && matches!(kind, JobKind::Benchmark | JobKind::Qualify) {
        return Err(ApiError::invalid(
            "Benchmark and qualification jobs are only supported on CPU",
        ));
    }
    let run_id = validate_spec(db, &envelope.spec, kind).await?;
    let time = Timestamp::now();
    let (support, energy, approval) = tokio::try_join!(
        workers(db, time),
        async { ledger.status().await.map_err(ApiError::from) },
        async { ledger.active_approval(time).await.map_err(ApiError::from) },
    )?;
    let available = if envelope.requires_cuda {
        support.cuda
    } else {
        support.cpu
    };
    if !available.contains(&kind) {
        return Err(ApiError::unavailable(
            "worker_unavailable",
            "No fresh worker advertises the requested operation on that device",
        ));
    }
    if approval.is_none() || energy.migration_blocked || energy.pending_unreconciled != 0 {
        return Err(ApiError::unavailable(
            "measurement_unavailable",
            "No active, reconciled electricity approval permits this job",
        ));
    }
    if envelope
        .max_cost_micro_eur
        .is_some_and(|cost| cost.get() <= 0)
    {
        return Err(ApiError::invalid("Maximum job cost must be positive"));
    }
    if envelope.requires_cuda && envelope.max_cost_micro_eur.is_none() {
        return Err(ApiError::invalid(
            "CUDA submissions require a positive owner-approved cost cap",
        ));
    }
    if energy.budget_remaining_micro_eur <= 0
        || envelope
            .max_cost_micro_eur
            .is_some_and(|cost| cost.get() > energy.budget_remaining_micro_eur)
    {
        return Err(ApiError::conflict(
            "budget_unavailable",
            "Job cost cap exceeds the unheld electricity budget",
        ));
    }
    let queue = db.jobs();
    match queue
        .enqueue(NewJob {
            kind,
            run_id,
            priority: envelope.priority,
            max_cost_micro_eur: envelope.max_cost_micro_eur,
            idempotency_key: envelope.idempotency_key,
            payload: payload.clone(),
        })
        .await
        .map_err(|error| match error {
            RegistryError::StatisticalFitConflict(_) => ApiError::conflict(
                "statistical_fit_conflict",
                "A live or published fit already owns this statistical model ID",
            ),
            other => ApiError::from(other),
        })? {
        EnqueueOutcome::Created(record) => Ok(record),
        EnqueueOutcome::Existing(record) => replay(record, &payload),
    }
}

pub(crate) async fn checkpoint(db: &Db, id: Uuid) -> ApiResult<CheckpointRecord> {
    let checkpoint = db
        .registry()
        .get_checkpoint(id)
        .await?
        .ok_or_else(|| ApiError::missing("Checkpoint not found"))?;
    if !checkpoint.verified {
        return Err(ApiError::conflict(
            "checkpoint_unverified",
            "Checkpoint has not passed verification",
        ));
    }
    Ok(checkpoint)
}

pub(crate) async fn checkpoint_model(
    db: &Db,
    checkpoint: &CheckpointRecord,
) -> ApiResult<ModelConfig> {
    let registry = db.registry();
    let run = registry
        .get_run(checkpoint.run_id)
        .await?
        .ok_or_else(|| ApiError::missing("Checkpoint source run not found"))?;
    let model = registry
        .get_model_config(&run.config_digest)
        .await?
        .ok_or_else(|| ApiError::missing("Checkpoint model configuration not found"))?;
    let config = ModelConfig::from_toml_str(&model.toml).map_err(ApiError::internal)?;
    if config.digest() != run.config_digest {
        return Err(ApiError::conflict(
            "config_integrity",
            "Model configuration does not match its registry digest",
        ));
    }
    Ok(config)
}

pub(crate) fn parse_config(text: &str) -> ApiResult<()> {
    let config = text.parse::<toml::Table>().map_err(|error| {
        tracing::debug!(span = ?error.span(), "invalid job TOML");
        ApiError::invalid("Configuration must be valid nonempty TOML")
    })?;
    if config.is_empty() {
        return Err(ApiError::invalid(
            "Configuration must be valid nonempty TOML",
        ));
    }
    Ok(())
}

fn uuid_field(value: &str) -> ApiResult<Uuid> {
    value
        .parse()
        .map_err(|_| ApiError::invalid("Dataset and tokenizer IDs must be registry UUIDs"))
}

async fn validate_spec(db: &Db, spec: &JobSpec, kind: JobKind) -> ApiResult<Option<Uuid>> {
    let registry = db.registry();
    let (dataset, tokenizer) = match spec {
        JobSpec::PrepareDataset {
            dataset_id,
            tokenizer_id,
            seq_len,
            max_doc_tokens,
            ..
        } => {
            if !(1..=4096).contains(seq_len)
                || !((*seq_len).max(3)..=32_768).contains(max_doc_tokens)
            {
                return Err(ApiError::invalid(
                    "Dataset token bounds exceeded or document bound below window size",
                ));
            }
            (
                Some(uuid_field(dataset_id)?),
                Some(uuid_field(tokenizer_id)?),
            )
        }
        JobSpec::Benchmark {
            run_id,
            config_toml,
        } => {
            if run_id.is_some() {
                return Err(ApiError::invalid(
                    "Benchmark is independent of registered runs",
                ));
            }
            parse_config(config_toml)?;
            let recipe = lillm_train::benchmark::BenchmarkRecipe::from_toml(config_toml).map_err(
                |error| {
                    ApiError::invalid("Invalid CPU benchmark recipe")
                        .details(json!({"reason": error.to_string()}))
                },
            )?;
            (Some(recipe.dataset_id), Some(recipe.tokenizer_id))
        }
        JobSpec::TrainTokenizer { dataset_id, .. } => (Some(uuid_field(dataset_id)?), None),
        JobSpec::StatisticalFit {
            dataset_id,
            tokenizer_id,
            ..
        } => (Some(*dataset_id), Some(*tokenizer_id)),
        _ => (None, None),
    };
    if let Some(id) = dataset {
        let dataset = registry
            .get_dataset(id)
            .await?
            .ok_or_else(|| ApiError::missing("Dataset not found"))?;
        if dataset.status != ResourceStatus::Ready {
            return Err(ApiError::conflict(
                "dataset_unavailable",
                "Dataset is not prepared for use",
            ));
        }
    }
    if let Some(id) = tokenizer {
        let tokenizer = registry
            .get_tokenizer(id)
            .await?
            .ok_or_else(|| ApiError::missing("Tokenizer not found"))?;
        if tokenizer.status != ResourceStatus::Ready {
            return Err(ApiError::conflict(
                "tokenizer_unavailable",
                "Tokenizer is not ready",
            ));
        }
    }
    if kind.is_statistical() {
        statistical::validate_sources(db, spec).await?;
        return Ok(None);
    }
    let run_id = match spec {
        JobSpec::Pretrain {
            run_id,
            config_toml,
            resume_checkpoint_id,
        }
        | JobSpec::Sft {
            run_id,
            config_toml,
            resume_checkpoint_id,
        }
        | JobSpec::Lora {
            run_id,
            config_toml,
            resume_checkpoint_id,
        }
        | JobSpec::Dpo {
            run_id,
            config_toml,
            resume_checkpoint_id,
        }
        | JobSpec::Grpo {
            run_id,
            config_toml,
            resume_checkpoint_id,
        }
        | JobSpec::Distill {
            run_id,
            config_toml,
            resume_checkpoint_id,
        } => {
            parse_config(config_toml)?;
            let run = registry
                .get_run(*run_id)
                .await?
                .ok_or_else(|| ApiError::missing("Register the run before submitting its job"))?;
            let status_is_valid = if let Some(id) = resume_checkpoint_id {
                let source = checkpoint(db, *id).await?;
                source.run_id == *run_id
                    && matches!(
                        source.kind.as_str(),
                        "initial" | "periodic" | "best" | "final"
                    )
                    && matches!(
                        run.status,
                        JobStatus::Cancelled
                            | JobStatus::BudgetStopped
                            | JobStatus::Failed
                            | JobStatus::Interrupted
                    )
            } else {
                run.status == JobStatus::Queued
            };
            if run.kind != kind
                || run.config_toml != *config_toml
                || run.last_checkpoint_id != *resume_checkpoint_id
                || !status_is_valid
            {
                return Err(ApiError::conflict(
                    "run_conflict",
                    "Submission does not match the registered configuration, lifecycle or resume checkpoint",
                ));
            }
            return Ok(Some(*run_id));
        }
        JobSpec::Evaluate {
            run_id,
            checkpoint_id,
            config_toml,
        } => {
            checkpoint(db, *checkpoint_id).await?;
            parse_config(config_toml)?;
            *run_id
        }
        JobSpec::Benchmark { .. } => None,
        JobSpec::Qualify { run_id, suites, .. } => {
            let probes = lillm_train::qualification::parse_suites(suites, run_id.is_some())
                .map_err(|error| {
                    ApiError::invalid("Invalid CPU qualification suite")
                        .details(json!({"reason": error.to_string()}))
                })?;
            if probes.contains(&lillm_train::qualification::Suite::Checkpoint) {
                let id =
                    run_id.ok_or_else(|| ApiError::invalid("Checkpoint suite requires a run"))?;
                let run = registry
                    .get_run(id)
                    .await?
                    .ok_or_else(|| ApiError::missing("Run not found"))?;
                if run.kind != JobKind::Pretrain || run.last_checkpoint_id.is_none() {
                    return Err(ApiError::invalid(
                        "Checkpoint suite needs a verified pretraining head",
                    ));
                }
            }
            *run_id
        }
        JobSpec::Generate {
            checkpoint_id,
            prompt,
            generation_json,
            loops,
            compare_with,
            ..
        } => {
            let config = generation_settings(generation_json)?;
            if prompt.len() > MAX_PROMPT || compare_with.len() > 3 || config.loop_count != *loops {
                return Err(ApiError::invalid(
                    "Generation prompt, comparison or requested depth is out of bounds",
                ));
            }
            for id in std::iter::once(checkpoint_id).chain(compare_with.iter()) {
                let record = checkpoint(db, *id).await?;
                let model = checkpoint_model(db, &record).await?;
                // Byte-level BPE can produce at most one token per input byte plus BOS.
                if prompt.len() + config.max_new_tokens + 1 > model.shape().context_length {
                    return Err(ApiError::invalid(
                        "Prompt byte bound plus completion can exceed the model context",
                    ));
                }
                match (model.recurrence(), config.loop_count) {
                    (Some(loop_cfg), Some(count)) if count <= loop_cfg.max_inference_loops => {}
                    (None, None) => {}
                    _ => {
                        return Err(ApiError::invalid(
                            "Requested loop count does not match the model architecture",
                        ));
                    }
                }
            }
            None
        }
        JobSpec::Inspect {
            checkpoint_id,
            request_json,
        } => {
            checkpoint(db, *checkpoint_id).await?;
            if !request_json.is_object() || request_json.to_string().len() > 8 * 1024 {
                return Err(ApiError::invalid(
                    "Inspect selection must be a bounded JSON object",
                ));
            }
            None
        }
        JobSpec::ExportModel {
            checkpoint_id,
            loops,
            dtype,
            ..
        } => {
            if *dtype != ExportDtype::F32 {
                return Err(ApiError::unavailable(
                    "export_runtime_unavailable",
                    "The worker cannot validate this export dtype",
                ));
            }
            checkpoint(db, *checkpoint_id).await?;
            if loops.is_some_and(|depth| depth == 0 || depth > MAX_LOOPS) {
                return Err(ApiError::invalid("Export loop depth is out of bounds"));
            }
            None
        }
        JobSpec::Quantise {
            checkpoint_id,
            bits,
            scheme,
            ..
        } => {
            checkpoint(db, *checkpoint_id).await?;
            if !matches!(
                (bits, scheme.as_str()),
                (8, "symmetric_int8") | (4, "symmetric_int4")
            ) {
                return Err(ApiError::invalid(
                    "Quantisation scheme and bit width disagree",
                ));
            }
            None
        }
        JobSpec::ExportMetrics { run_ids, .. } => {
            if run_ids.iter().collect::<BTreeSet<_>>().len() != run_ids.len() {
                return Err(ApiError::invalid("Duplicate source runs"));
            }
            for id in run_ids {
                registry
                    .get_run(*id)
                    .await?
                    .ok_or_else(|| ApiError::missing("Source run not found"))?;
            }
            None
        }
        _ => None,
    };
    if let Some(id) = run_id {
        registry
            .get_run(id)
            .await?
            .ok_or_else(|| ApiError::missing("Run not found"))?;
    }
    Ok(run_id)
}

fn generation_settings(value: &Value) -> ApiResult<GenerationConfig> {
    let config = GenerationConfig::deserialize(value)
        .map_err(|_| ApiError::invalid("Generation settings do not match the contract"))?;
    if !(1..=MAX_GENERATION).contains(&config.max_new_tokens)
        || config.report_candidates > 32
        || config
            .loop_count
            .is_some_and(|depth| depth == 0 || depth > MAX_LOOPS)
        || matches!(config.prefix, PrefixMode::Cached { max_cache_bytes } if !(1..=512 * 1024 * 1024).contains(&max_cache_bytes))
        || config.sampling.repetition_window > 16_384
    {
        return Err(ApiError::invalid("Generation limits exceeded"));
    }
    Sampler::new(config.sampling)
        .map_err(|_| ApiError::invalid("Invalid generation sampling settings"))?;
    Ok(config)
}

fn envelope_header(headers: &HeaderMap, mut envelope: JobEnvelope) -> ApiResult<JobEnvelope> {
    if let Some(key) = single(headers, "idempotency-key")? {
        if envelope
            .idempotency_key
            .as_deref()
            .is_some_and(|body| body != key)
        {
            return Err(key_error());
        }
        envelope.idempotency_key = Some(key.into());
    }
    Ok(envelope)
}

async fn submit(
    state: &crate::State,
    headers: HeaderMap,
    envelope: JobEnvelope,
    kind: Option<JobKind>,
) -> ApiResult<Response> {
    if kind.is_some_and(|kind| kind.as_str() != envelope.spec.kind_name()) {
        return Err(ApiError::invalid("Job kind does not match this route"));
    }
    let job = admit_job(
        &state.db,
        &state.ledger,
        envelope_header(&headers, envelope)?,
    )
    .await?;
    let url = format!("/api/v1/jobs/{}", job.id);
    Ok((
        StatusCode::ACCEPTED,
        [(header::LOCATION, url.clone())],
        Json(Accepted {
            id: job.id,
            status: job.status,
            status_url: url,
        }),
    )
        .into_response())
}

#[utoipa::path(post, path = "/jobs", request_body = JobInput,
    params(("Idempotency-Key" = Option<String>, Header, description = "Required unless supplied in JSON")),
    responses((status = 202, body = Accepted), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody),
        (status = 409, body = ErrorBody), (status = 413, body = ErrorBody), (status = 415, body = ErrorBody),
        (status = 422, body = ErrorBody), (status = 503, body = ErrorBody)))]
pub(crate) async fn submit_job(
    State(state): State<crate::State>,
    headers: HeaderMap,
    Input(envelope): Input<JobEnvelope>,
) -> ApiResult<Response> {
    submit(&state, headers, envelope, None).await
}

#[utoipa::path(post, path = "/generate", request_body = JobInput, params(("Idempotency-Key" = Option<String>, Header)),
    responses((status = 202, body = Accepted), (status = 422, body = ErrorBody), (status = 503, body = ErrorBody)))]
pub(crate) async fn submit_generate(
    State(state): State<crate::State>,
    headers: HeaderMap,
    Input(envelope): Input<JobEnvelope>,
) -> ApiResult<Response> {
    submit(&state, headers, envelope, Some(JobKind::Generate)).await
}

#[utoipa::path(post, path = "/inspect", request_body = JobInput, params(("Idempotency-Key" = Option<String>, Header)),
    responses((status = 202, body = Accepted), (status = 422, body = ErrorBody), (status = 503, body = ErrorBody)))]
pub(crate) async fn submit_inspect(
    State(state): State<crate::State>,
    headers: HeaderMap,
    Input(envelope): Input<JobEnvelope>,
) -> ApiResult<Response> {
    submit(&state, headers, envelope, Some(JobKind::Inspect)).await
}

#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Cancel {
    reason: Option<String>,
}

async fn cancel(db: &Db, id: Uuid, input: Cancel) -> ApiResult<Json<JobView>> {
    let reason = input
        .reason
        .as_deref()
        .unwrap_or("Requested by local operator");
    if reason.trim().is_empty() || reason.len() > 256 || reason.chars().any(char::is_control) {
        return Err(ApiError::invalid(
            "Cancellation reason must be 1 to 256 printable bytes",
        ));
    }
    db.jobs().request_cancel(id, reason).await?;
    Ok(Json(job(db, id).await?.into()))
}

#[utoipa::path(post, path = "/jobs/{id}/cancel", params(("id" = Uuid, Path)), request_body = Cancel,
    responses((status = 200, body = JobView), (status = 404, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn cancel_job(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
    Input(input): Input<Cancel>,
) -> ApiResult<Json<JobView>> {
    cancel(&state.db, id, input).await
}

#[utoipa::path(post, path = "/generate/{id}/cancel", params(("id" = Uuid, Path, description = "Generation job ID")), request_body = Cancel,
    responses((status = 200, body = JobView), (status = 404, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn cancel_generate(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
    Input(input): Input<Cancel>,
) -> ApiResult<Json<JobView>> {
    if job(&state.db, id).await?.kind != JobKind::Generate {
        return Err(ApiError::missing("Generation job not found"));
    }
    cancel(&state.db, id, input).await
}

#[utoipa::path(post, path = "/runs/{id}/cancel", params(("id" = Uuid, Path)), request_body = Cancel,
    responses((status = 200, body = JobView), (status = 404, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn cancel_run(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
    Input(input): Input<Cancel>,
) -> ApiResult<Json<JobView>> {
    let run = state
        .db
        .registry()
        .get_run(id)
        .await?
        .ok_or_else(|| ApiError::missing("Run not found"))?;
    let filter = JobFilter {
        kind: Some(run.kind),
        status: None,
        run_id: Some(id),
    };
    let jobs = state
        .db
        .jobs()
        .list(filter, Page::new(Page::MAX_LIMIT, 0)?)
        .await?;
    let id = jobs
        .last()
        .ok_or_else(|| ApiError::missing("No job has been submitted for this run"))?
        .id;
    cancel(&state.db, id, input).await
}
