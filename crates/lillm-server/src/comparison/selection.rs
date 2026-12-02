//! Record a deliberate choice from pinned screening evidence. This route
//! cannot create a job, change a plan or approve electricity.

use std::path::Path;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use lillm_registry::manual_selections::ManualSelectionRecord;
use lillm_registry::{Db, Page};
use lillm_telemetry::ledger::Owner;
use lillm_train::config::Sha256Digest;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use utoipa::ToSchema;
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult, ErrorBody, Id, Input, Params};
use crate::files::Root;
use crate::wire::{Listing, Pagination, listing};

use super::screening::{self, ScreeningSelection};

/// Pin one candidate run and its checkpoint when it has one.
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct CandidateCut {
    run_id: Uuid,
    checkpoint_id: Option<Uuid>,
}

/// An owner choice based on the frozen validation policy, not a request to train.
#[derive(Debug, Deserialize, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ManualSelectionInput {
    /// A client-generated UUID; retries must reuse it with identical inputs.
    id: Uuid,
    selected_run_id: Uuid,
    /// Exact checkpoint for each started arm. A never-started arm may be listed with null.
    runs: Vec<CandidateCut>,
    /// Why the selected arm should advance, including disagreement with screening if relevant.
    #[schema(min_length = 1, max_length = 4096)]
    rationale: String,
}

/// An immutable decision and the validation evidence available when it was made.
#[derive(Serialize, ToSchema)]
pub struct ManualDecision {
    id: Uuid,
    experiment_id: Uuid,
    owner: String,
    input: ManualSelectionInput,
    evidence: DecisionEvidence,
    created_at: String,
}

#[derive(Serialize, Deserialize, ToSchema)]
struct DecisionEvidence {
    plan_sha256: String,
    report_sha256: String,
    #[schema(value_type = screening::ScreeningReport)]
    screening: Value,
}

impl TryFrom<ManualSelectionRecord> for ManualDecision {
    type Error = serde_json::Error;

    fn try_from(record: ManualSelectionRecord) -> Result<Self, Self::Error> {
        Ok(Self {
            id: record.id,
            experiment_id: record.experiment_id,
            owner: record.owner,
            input: serde_json::from_value(record.input_json)?,
            evidence: serde_json::from_value(record.evidence_json)?,
            created_at: record.created_at.to_string(),
        })
    }
}

fn reuse_conflict() -> ApiError {
    ApiError::conflict(
        "selection_conflict",
        "Selection request ID already belongs to a different decision",
    )
}

/// Record the decision locally using the same checkpoint proof as the HTTP API.
pub async fn record_manual_selection(
    db: &Db,
    home: &Path,
    experiment: Uuid,
    owner: &Owner,
    input: ManualSelectionInput,
) -> ApiResult<ManualDecision> {
    choose(
        db,
        Root::open(home).map_err(ApiError::internal)?,
        experiment,
        owner,
        input,
        None,
    )
    .await
}

async fn choose(
    db: &Db,
    root: Root,
    experiment: Uuid,
    owner: &Owner,
    mut input: ManualSelectionInput,
    slot: Option<tokio::sync::OwnedSemaphorePermit>,
) -> ApiResult<ManualDecision> {
    if owner.as_str().chars().count() > 120 {
        return Err(ApiError::invalid(
            "Owner identity must be at most 120 characters",
        ));
    }
    if !(1..=64).contains(&input.runs.len())
        || input.rationale.trim().is_empty()
        || input.rationale.len() > 4096
    {
        return Err(ApiError::invalid(
            "A manual choice requires 1..=64 run cuts and a nonempty rationale of at most 4096 bytes",
        ));
    }
    let id = input.id;
    let selected_id = input.selected_run_id;
    input.runs.sort_unstable_by_key(|cut| cut.run_id);
    if input
        .runs
        .windows(2)
        .any(|pair| pair[0].run_id == pair[1].run_id)
        || !input
            .runs
            .iter()
            .any(|cut| cut.run_id == selected_id && cut.checkpoint_id.is_some())
    {
        return Err(ApiError::invalid(
            "Supply distinct run cuts and a pinned checkpoint for the selected run",
        ));
    }
    let request = serde_json::to_value(&input).map_err(ApiError::internal)?;
    if let Some(record) = db.manual_selection(id).await? {
        if !record.matches_request(experiment, owner, &request) {
            return Err(reuse_conflict());
        }
        return ManualDecision::try_from(record).map_err(ApiError::internal);
    }
    let plan = db
        .registry()
        .get_experiment(experiment)
        .await?
        .ok_or_else(|| ApiError::missing("Experiment not found"))?;
    let plan_sha256 =
        Sha256Digest::of(&serde_json::to_vec(&plan.config_json).map_err(ApiError::internal)?);
    let runs = input
        .runs
        .iter()
        .map(|cut| ScreeningSelection {
            run_id: cut.run_id,
            checkpoint_id: cut.checkpoint_id,
        })
        .collect();
    let report = screening::report(db, root, experiment, runs, slot).await?;
    report.check_selection(
        selected_id,
        input.runs.iter().map(|cut| (cut.run_id, cut.checkpoint_id)),
    )?;
    let screening = serde_json::to_value(&report).map_err(ApiError::internal)?;
    let report_sha256 =
        Sha256Digest::of(&serde_json::to_vec(&screening).map_err(ApiError::internal)?);
    let evidence = serde_json::to_value(DecisionEvidence {
        plan_sha256: plan_sha256.to_string(),
        report_sha256: report_sha256.to_string(),
        screening,
    })
    .map_err(ApiError::internal)?;
    let saved = db
        .append_manual_selection(id, experiment, owner, &request, &evidence)
        .await?
        .ok_or_else(reuse_conflict)?;
    ManualDecision::try_from(saved).map_err(ApiError::internal)
}

/// Return historical decisions without rereading mutable heads or recomputing screening.
pub async fn list_manual_selections(
    db: &Db,
    experiment: Uuid,
    page: Page,
) -> ApiResult<Vec<ManualDecision>> {
    if db.registry().get_experiment(experiment).await?.is_none() {
        return Err(ApiError::missing("Experiment not found"));
    }
    db.manual_selections(experiment, page)
        .await?
        .into_iter()
        .map(|record| ManualDecision::try_from(record).map_err(ApiError::internal))
        .collect()
}

#[utoipa::path(post, path = "/experiments/{id}/screening/selections", params(("id" = Uuid, Path)), request_body = ManualSelectionInput,
    responses((status = 200, body = ManualDecision), (status = 403, body = ErrorBody), (status = 404, body = ErrorBody),
        (status = 409, body = ErrorBody), (status = 422, body = ErrorBody), (status = 503, body = ErrorBody)))]
pub(crate) async fn select(
    State(state): State<crate::State>,
    Id(experiment): Id<Uuid>,
    Input(input): Input<ManualSelectionInput>,
) -> ApiResult<Json<ManualDecision>> {
    let owner = state.owner.as_ref().ok_or_else(|| {
        ApiError::new(
            StatusCode::FORBIDDEN,
            "owner_required",
            "Owner access is not configured for HTTP",
        )
    })?;
    let slot = state.io.clone().try_acquire_owned().map_err(|_| {
        ApiError::unavailable("comparison_busy", "Too many concurrent storage reads")
    })?;
    choose(
        &state.db,
        state.root.clone(),
        experiment,
        owner,
        input,
        Some(slot),
    )
    .await
    .map(Json)
}

#[utoipa::path(get, path = "/experiments/{id}/screening/selections", params(("id" = Uuid, Path), Pagination),
    responses((status = 200, body = Listing<ManualDecision>), (status = 404, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn selections(
    State(state): State<crate::State>,
    Id(experiment): Id<Uuid>,
    Params(pagination): Params<Pagination>,
) -> ApiResult<Json<Listing<ManualDecision>>> {
    let page = pagination.page()?;
    Ok(listing(
        page,
        list_manual_selections(&state.db, experiment, page).await?,
    ))
}
