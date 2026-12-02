pub(crate) mod evaluation_plan;
pub(crate) mod planning;
mod protocol;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use jiff::Timestamp;
use lillm_registry::{
    CheckpointRecord, DatasetRecord, Db, ExperimentRecord, ExperimentStatus, ExportKind,
    ExportRecord, ExportStatus, JobKind, JobStatus, ModelConfigRecord, ResourceStatus, RunRecord,
    TokenizerRecord,
};
use lillm_telemetry::ledger::Ledger;
use lillm_telemetry::units::MicroEuros;
use lillm_train::config::TrainConfig;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use utoipa::ToSchema;
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult, ErrorBody, Id, Input, Params};
use crate::wire::{
    Availability, ExperimentState, ExportCategory, ExportState, JobState, Listing, Operation,
    Pagination, digest, listing, redact,
};

// Only the mapped fields are public. Registry JSON and internal path digests
// are not transport contracts and new database columns do not leak into them.
macro_rules! view {
    ($dto:ident from $record:ident { $($(#[$attr:meta])* $name:ident: $type:ty $(=> $map:expr)?,)* }) => {
        #[derive(Serialize, ToSchema)]
        pub(crate) struct $dto { $($(#[$attr])* $name: $type,)* }
        impl From<$record> for $dto {
            fn from(record: $record) -> Self {
                Self { $($name: view!(@value record.$name $(=> $map)?),)* }
            }
        }
    };
    (@value $rec:ident.$name:ident => $map:expr) => { ($map)($rec.$name) };
    (@value $rec:ident.$name:ident) => { $rec.$name };
}

view!(DatasetView from DatasetRecord {
    id: Uuid,
    name: String,
    #[schema(value_type = Availability)]
    status: ResourceStatus,
    manifest_json: Value => redact,
    #[schema(value_type = String)]
    created_at: Timestamp,
});

view!(TokenizerView from TokenizerRecord {
    id: Uuid,
    name: String,
    dataset_id: Option<Uuid>,
    #[schema(value_type = Availability)]
    status: ResourceStatus,
    manifest_json: Value => redact,
    #[schema(value_type = String)]
    created_at: Timestamp,
});

view!(ConfigView from ModelConfigRecord {
    digest: String,
    config_json: Value => redact,
    parameter_count: u64,
    family: String,
    profile: String,
});

view!(ExperimentView from ExperimentRecord {
    id: Uuid,
    version: u32,
    parent_id: Option<Uuid>,
    #[schema(value_type = ExperimentState)]
    status: ExperimentStatus,
    allocated_cost_micro_eur: i64 => MicroEuros::get,
    config_json: Value => redact,
    selection_rule: Value => redact,
    #[schema(value_type = String)]
    created_at: Timestamp,
});

view!(RunView from RunRecord {
    id: Uuid,
    #[schema(value_type = Operation)]
    kind: JobKind,
    stage: String,
    experiment_id: Option<Uuid>,
    parent_run_id: Option<Uuid>,
    config_digest: String,
    dataset_id: Uuid,
    tokenizer_id: Uuid,
    base_checkpoint_id: Option<Uuid>,
    seed: String => |seed: u64| seed.to_string(),
    #[schema(value_type = JobState)]
    status: JobStatus,
    #[schema(value_type = String)]
    created_at: Timestamp,
    #[schema(value_type = Option<String>)]
    started_at: Option<Timestamp>,
    #[schema(value_type = Option<String>)]
    finished_at: Option<Timestamp>,
    attempt_count: u32,
    last_checkpoint_id: Option<Uuid>,
    summary_json: Option<Value> => |value: Option<Value>| value.map(redact),
    failure_json: Option<Value> => |value: Option<Value>| value.map(|_| serde_json::json!({"message":"Run reported a failure; see local worker logs"})),
    lineage_json: Value => redact,
});

view!(CheckpointView from CheckpointRecord {
    id: Uuid,
    run_id: Uuid,
    attempt_id: Uuid,
    job_id: Uuid,
    optimizer_step: u64,
    kind: String,
    bytes: u64,
    metrics_json: Value => redact,
    parent_checkpoint_id: Option<Uuid>,
    #[schema(value_type = String)]
    created_at: Timestamp,
    verified: bool,
});

view!(ExportView from ExportRecord {
    id: Uuid,
    #[schema(value_type = ExportCategory)]
    kind: ExportKind,
    format: String,
    source_checkpoint_id: Option<Uuid>,
    source_run_ids: Vec<Uuid>,
    request_json: Value => redact,
    #[schema(value_type = ExportState)]
    status: ExportStatus,
    validation_json: Option<Value> => |value: Option<Value>| value.map(redact),
    file_bytes: Option<u64>,
    runtime_versions_json: Value => redact,
    #[schema(value_type = String)]
    created_at: Timestamp,
    #[schema(value_type = Option<String>)]
    finished_at: Option<Timestamp>,
    reason: Option<&'static str> => |reason: Option<String>| reason.map(|_| "Worker reported an export issue; see local worker logs"),
});

macro_rules! list {
    ($handler:ident, $method:ident, $dto:ty, $route:literal) => {
        #[utoipa::path(get, path = $route, params(Pagination),
            responses((status = 200, body = Listing<$dto>), (status = 400, body = ErrorBody), (status = 422, body = ErrorBody)))]
        pub(crate) async fn $handler(State(state): State<crate::State>, Params(page): Params<Pagination>) -> ApiResult<Json<Listing<$dto>>> {
            let page = page.page()?;
            let rows = state.db.registry().$method(page).await?;
            Ok(listing(page, rows.into_iter().map(Into::into).collect()))
        }
    };
}

macro_rules! detail {
    ($handler:ident, $method:ident, $dto:ty, $route:literal, $resource:literal) => {
        #[utoipa::path(get, path = $route, params(("id" = Uuid, Path)),
            responses((status = 200, body = $dto), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody)))]
        pub(crate) async fn $handler(State(state): State<crate::State>, Id(id): Id<Uuid>) -> ApiResult<Json<$dto>> {
            let record = state.db.registry().$method(id).await?.ok_or_else(|| ApiError::missing(concat!($resource, " not found")))?;
            Ok(Json(record.into()))
        }
    };
}

list!(list_datasets, list_datasets, DatasetView, "/datasets");
detail!(
    get_dataset,
    get_dataset,
    DatasetView,
    "/datasets/{id}",
    "Dataset"
);
list!(
    list_tokenizers,
    list_tokenizers,
    TokenizerView,
    "/tokenizers"
);
detail!(
    get_tokenizer,
    get_tokenizer,
    TokenizerView,
    "/tokenizers/{id}",
    "Tokenizer"
);
list!(
    list_configs,
    list_model_configs,
    ConfigView,
    "/models/configs"
);
list!(
    list_experiments,
    list_experiments,
    ExperimentView,
    "/experiments"
);
detail!(
    get_experiment,
    get_experiment,
    ExperimentView,
    "/experiments/{id}",
    "Experiment"
);
list!(list_runs, list_runs, RunView, "/runs");
detail!(get_run, get_run, RunView, "/runs/{id}", "Run");
list!(
    list_checkpoints,
    list_checkpoints,
    CheckpointView,
    "/checkpoints"
);
detail!(
    get_checkpoint,
    get_checkpoint,
    CheckpointView,
    "/checkpoints/{id}",
    "Checkpoint"
);
list!(list_exports, list_exports, ExportView, "/exports");
detail!(
    get_export,
    get_export,
    ExportView,
    "/exports/{id}",
    "Export"
);

#[utoipa::path(get, path = "/models/configs/{digest}", params(("digest" = String, Path)),
    responses((status = 200, body = ConfigView), (status = 400, body = ErrorBody), (status = 404, body = ErrorBody)))]
pub(crate) async fn get_config(
    State(state): State<crate::State>,
    Id(id): Id<String>,
) -> ApiResult<Json<ConfigView>> {
    if !digest(&id) {
        return Err(ApiError::bad("Model digest must be lowercase SHA-256"));
    }
    let record = state
        .db
        .registry()
        .get_model_config(&id)
        .await?
        .ok_or_else(|| ApiError::missing("Model configuration not found"))?;
    Ok(Json(record.into()))
}

/// Versioned draft experiment request. Registering it does not schedule work.
#[derive(Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ExperimentInput {
    parent_id: Option<Uuid>,
    name: String,
    objective: String,
    pub(crate) allocated_cost_micro_eur: i64,
    selection_rule: SelectionRule,
    pub(crate) candidates: Vec<ExperimentCandidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    protocol: Option<protocol::TrainingProtocol>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fixed_tpp: Option<planning::FixedTpp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) screening: Option<crate::comparison::screening::ScreeningPolicy>,
}

impl ExperimentInput {
    pub(crate) fn energy_target(&self) -> Option<(u64, u64)> {
        self.protocol
            .and_then(protocol::TrainingProtocol::energy_target)
    }
}

#[derive(Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
enum SelectionRule {
    LowestValidationCrossEntropy,
    LowestValidationBitsPerByte,
}

#[derive(Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExperimentCandidate {
    model_config_digest: String,
    dataset_id: Uuid,
    tokenizer_id: Uuid,
    /// Decimal representation preserves the full seed in browser clients.
    seed: String,
    pub(crate) cost_cap_micro_eur: i64,
    /// Pin the exact trainer recipe, including independent variables beyond architecture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(max_length = 16384)]
    recipe_toml: Option<String>,
}

impl ExperimentCandidate {
    pub(crate) fn matches_run(&self, run: &RunRecord) -> bool {
        self.matches_recipe(
            &run.config_digest,
            run.dataset_id,
            run.tokenizer_id,
            run.seed,
            &run.config_toml,
        )
    }

    fn matches_recipe(
        &self,
        digest: &str,
        dataset: Uuid,
        tokenizer: Uuid,
        seed: u64,
        recipe: &str,
    ) -> bool {
        self.model_config_digest == digest
            && self.dataset_id == dataset
            && self.tokenizer_id == tokenizer
            && self.seed.parse::<u64>() == Ok(seed)
            && self
                .recipe_toml
                .as_deref()
                .is_none_or(|locked| locked == recipe)
    }

    fn checked_recipe(&self, seed: u64) -> ApiResult<Option<TrainConfig>> {
        let Some(text) = &self.recipe_toml else {
            return Ok(None);
        };
        if text.len() > 16_384 {
            return Err(ApiError::invalid("Candidate recipe exceeds 16 KiB"));
        }
        let recipe: TrainConfig = toml::from_str(text)
            .map_err(|_| ApiError::invalid("Candidate recipe is not valid pretraining TOML"))?;
        recipe.validate().map_err(|error| {
            ApiError::invalid("Invalid pretraining recipe")
                .details(serde_json::json!({"reason": error.to_string()}))
        })?;
        if recipe.model.digest() != self.model_config_digest || recipe.seeds.weights != seed {
            return Err(ApiError::invalid(
                "Locked recipe model digest and seed must match the candidate",
            ));
        }
        Ok(Some(recipe))
    }
}

async fn plan_metadata(
    db: &Db,
    ledger: &Ledger,
    name: &str,
    objective: &str,
    parent: Option<Uuid>,
    allocated_cost_micro_eur: i64,
) -> ApiResult<(MicroEuros, u32)> {
    if name.trim().is_empty()
        || name.len() > 160
        || objective.trim().is_empty()
        || objective.len() > 4096
        || allocated_cost_micro_eur <= 0
    {
        return Err(ApiError::invalid(
            "Invalid experiment description or allocation",
        ));
    }
    if allocated_cost_micro_eur > ledger.status().await?.budget_remaining_micro_eur {
        return Err(ApiError::conflict(
            "budget_unavailable",
            "Plan would exceed the available electricity budget",
        ));
    }
    let version = match parent {
        Some(id) => db
            .registry()
            .get_experiment(id)
            .await?
            .ok_or_else(|| ApiError::missing("Parent experiment not found"))?
            .version
            .checked_add(1)
            .ok_or_else(|| ApiError::invalid("Experiment version overflow"))?,
        None => 1,
    };
    Ok((
        MicroEuros::new(allocated_cost_micro_eur).map_err(ApiError::internal)?,
        version,
    ))
}

async fn validate_experiment(
    db: &Db,
    ledger: &Ledger,
    input: ExperimentInput,
) -> ApiResult<(ExperimentRecord, Vec<planning::CandidateTarget>)> {
    if !(1..=64).contains(&input.candidates.len()) {
        return Err(ApiError::invalid("A training plan needs 1..=64 candidates"));
    }
    let (allocation, version) = plan_metadata(
        db,
        ledger,
        &input.name,
        &input.objective,
        input.parent_id,
        input.allocated_cost_micro_eur,
    )
    .await?;
    let registry = db.registry();
    let mut total = 0i64;
    let mut identities = std::collections::BTreeSet::new();
    let mut targets = Vec::new();
    let mut fixed_controls = None;
    let pinned = input.candidates[0].recipe_toml.is_some();
    let mut recipes = input
        .protocol
        .map(|_| Vec::with_capacity(input.candidates.len()));
    let mut protocol_controls = None;
    if input.protocol.is_some()
        && (!pinned
            || !matches!(
                input.selection_rule,
                SelectionRule::LowestValidationBitsPerByte
            ))
    {
        return Err(ApiError::invalid(
            "Named protocols require exact candidate recipes and validation BPB",
        ));
    }
    for candidate in &input.candidates {
        let seed = candidate
            .seed
            .parse::<u64>()
            .map_err(|_| ApiError::invalid("Invalid decimal seed"))?;
        if !digest(&candidate.model_config_digest) || candidate.cost_cap_micro_eur <= 0 {
            return Err(ApiError::invalid(
                "Invalid candidate model digest or cost cap",
            ));
        }
        if candidate.recipe_toml.is_some() != pinned {
            return Err(ApiError::invalid(
                "Pin recipes for either every candidate or none",
            ));
        }
        total = total
            .checked_add(candidate.cost_cap_micro_eur)
            .ok_or_else(|| ApiError::invalid("Candidate cost overflow"))?;
        if !identities.insert((
            &candidate.model_config_digest,
            candidate.dataset_id,
            candidate.tokenizer_id,
            seed,
            candidate.recipe_toml.as_deref(),
        )) {
            return Err(ApiError::invalid("Duplicate experiment candidate"));
        }
        let recipe = candidate.checked_recipe(seed)?;
        let dataset = registry
            .get_dataset(candidate.dataset_id)
            .await?
            .ok_or_else(|| ApiError::missing("Candidate dataset not found"))?;
        let tokenizer = registry
            .get_tokenizer(candidate.tokenizer_id)
            .await?
            .ok_or_else(|| ApiError::missing("Candidate tokenizer not found"))?;
        if dataset.status != ResourceStatus::Ready
            || tokenizer.status != ResourceStatus::Ready
            || tokenizer.dataset_id != Some(dataset.id)
        {
            return Err(ApiError::conflict(
                "candidate_provenance",
                "Candidate tokenizer and dataset must be ready and agree on training provenance",
            ));
        }
        let registered = if recipe.is_none() {
            Some(
                registry
                    .get_model_config(&candidate.model_config_digest)
                    .await?
                    .ok_or_else(|| ApiError::missing("Candidate model configuration not found"))?,
            )
        } else {
            None
        };
        if let Some(plan) = input.fixed_tpp {
            let (target, context) = if let Some(recipe) = &recipe {
                (
                    plan.verify_recipe(recipe)?,
                    recipe.model.shape().context_length,
                )
            } else {
                let registered = registered
                    .ok_or_else(|| ApiError::missing("Candidate model configuration not found"))?;
                let model = lillm_core::config::ModelConfig::from_toml_str(&registered.toml)
                    .map_err(ApiError::internal)?;
                (plan.project(&model)?, model.shape().context_length)
            };
            let controls = (dataset.id, tokenizer.id, context);
            if fixed_controls
                .replace(controls)
                .is_some_and(|earlier| earlier != controls)
            {
                return Err(ApiError::invalid(
                    "Fixed TPP candidates must share corpus, tokenizer and context length",
                ));
            }
            targets.push(planning::CandidateTarget::new(
                candidate.model_config_digest.clone(),
                candidate.seed.clone(),
                target,
            ));
        }
        if let Some(recipes) = recipes.as_mut() {
            let controls = (dataset.id, tokenizer.id, candidate.cost_cap_micro_eur);
            if protocol_controls
                .replace(controls)
                .is_some_and(|earlier| earlier != controls)
            {
                return Err(ApiError::invalid(
                    "Named protocols require one corpus/tokenizer pair and equal arm caps",
                ));
            }
            recipes.push(recipe.ok_or_else(|| {
                ApiError::invalid("Named protocols require exact candidate recipes")
            })?);
        }
    }
    if let Some((protocol, recipes)) = input.protocol.zip(recipes) {
        protocol.validate(recipes, input.fixed_tpp.is_some())?;
    }
    if total > allocation.get() {
        return Err(ApiError::conflict(
            "budget_unavailable",
            "Plan would exceed the available electricity budget",
        ));
    }
    if let Some(policy) = input.screening {
        let cap = input.candidates[0].cost_cap_micro_eur;
        if !matches!(
            input.selection_rule,
            SelectionRule::LowestValidationBitsPerByte
        ) || input
            .candidates
            .iter()
            .any(|candidate| candidate.cost_cap_micro_eur != cap)
        {
            return Err(ApiError::invalid(
                "Screening requires equal candidate cost caps and validation BPB",
            ));
        }
        policy.resolve(cap, input.candidates.len(), allocation)?;
    }
    let experiment = ExperimentRecord {
        id: Uuid::now_v7(),
        parent_id: input.parent_id,
        version,
        status: ExperimentStatus::Draft,
        allocated_cost_micro_eur: allocation,
        selection_rule: serde_json::to_value(&input.selection_rule).map_err(ApiError::internal)?,
        config_json: serde_json::to_value(input).map_err(ApiError::internal)?,
        created_at: Timestamp::now(),
    };
    Ok((experiment, targets))
}

#[utoipa::path(post, path = "/experiments", request_body = ExperimentInput,
    responses((status = 201, body = ExperimentView), (status = 409, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn create_experiment(
    State(state): State<crate::State>,
    Input(input): Input<ExperimentInput>,
) -> ApiResult<(StatusCode, Json<ExperimentView>)> {
    let plan = register_experiment(&state.db, &state.ledger, input).await?;
    Ok((StatusCode::CREATED, Json(plan.into())))
}

/// Register one validated immutable plan; never enqueue or fund its arms.
pub async fn register_experiment(
    db: &Db,
    ledger: &Ledger,
    input: ExperimentInput,
) -> ApiResult<ExperimentRecord> {
    let (plan, _) = validate_experiment(db, ledger, input).await?;
    db.registry().insert_experiment(&plan).await?;
    Ok(plan)
}

/// Validation-only projection of an experiment draft.
#[derive(Serialize, ToSchema)]
pub struct PlanCheck {
    version: u32,
    candidates: usize,
    allocated_cost_micro_eur: i64,
    protocol: Option<protocol::TrainingProtocol>,
    fixed_tpp_targets: Vec<planning::CandidateTarget>,
}

#[utoipa::path(post, path = "/experiments/dry-run", request_body = ExperimentInput,
    responses((status = 200, body = PlanCheck), (status = 409, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn dry_run_experiment(
    State(state): State<crate::State>,
    Input(input): Input<ExperimentInput>,
) -> ApiResult<Json<PlanCheck>> {
    Ok(Json(
        preview_experiment(&state.db, &state.ledger, input).await?,
    ))
}

/// Validate a draft against registered provenance and current budget; write no state.
pub async fn preview_experiment(
    db: &Db,
    ledger: &Ledger,
    input: ExperimentInput,
) -> ApiResult<PlanCheck> {
    let candidates = input.candidates.len();
    let protocol = input.protocol;
    let (plan, fixed_tpp_targets) = validate_experiment(db, ledger, input).await?;
    Ok(PlanCheck {
        version: plan.version,
        candidates,
        allocated_cost_micro_eur: plan.allocated_cost_micro_eur.get(),
        protocol,
        fixed_tpp_targets,
    })
}
