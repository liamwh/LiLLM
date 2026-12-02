use axum::Json;
use axum::extract::State;
use jiff::Timestamp;
use lillm_registry::records::StatisticalModelRecord;
use lillm_registry::specs::{JobSpec, StatisticalSource};
use lillm_registry::{Db, JobKind, ResourceStatus};
use serde::Serialize;
use serde_json::Value;
use utoipa::ToSchema;
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult, ErrorBody, Id, Params};
use crate::jobs::checkpoint;
use crate::wire::{Listing, Pagination, StatisticalSourceBody, listing, redact};

#[derive(Serialize, ToSchema)]
pub(crate) struct StatisticalModelView {
    id: Uuid,
    format_version: u32,
    #[schema(pattern = "^[a-f0-9]{64}$")]
    artifact_digest: String,
    bytes: u64,
    dataset_id: Uuid,
    tokenizer_id: Uuid,
    #[schema(value_type = StatisticalSourceBody)]
    source: StatisticalSource,
    fit_job_id: Uuid,
    /// Verified fit facts in this counts format, including the split identity and exposure.
    facts: Value,
    #[schema(value_type = String)]
    created_at: Timestamp,
}

impl From<StatisticalModelRecord> for StatisticalModelView {
    fn from(record: StatisticalModelRecord) -> Self {
        Self {
            id: record.id,
            format_version: record.format_version,
            artifact_digest: record.artifact_digest,
            bytes: record.bytes,
            dataset_id: record.dataset_id,
            tokenizer_id: record.tokenizer_id,
            source: record.source,
            fit_job_id: record.fit_job_id,
            facts: redact(record.facts),
            created_at: record.created_at,
        }
    }
}

#[utoipa::path(get, path = "/statistical-models", params(Pagination),
    responses((status = 200, body = Listing<StatisticalModelView>), (status = 400, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn list_models(
    State(state): State<crate::State>,
    Params(page): Params<Pagination>,
) -> ApiResult<Json<Listing<StatisticalModelView>>> {
    let page = page.page()?;
    let records = state.db.registry().list_statistical_models(page).await?;
    Ok(listing(page, records.into_iter().map(Into::into).collect()))
}

#[utoipa::path(get, path = "/statistical-models/{id}", params(("id" = Uuid, Path)),
    responses((status = 200, body = StatisticalModelView), (status = 404, body = ErrorBody)))]
pub(crate) async fn get_model(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
) -> ApiResult<Json<StatisticalModelView>> {
    Ok(Json(model(&state.db, id).await?.into()))
}

async fn model(db: &Db, id: Uuid) -> ApiResult<StatisticalModelRecord> {
    db.registry()
        .get_statistical_model(id)
        .await?
        .ok_or_else(|| ApiError::missing("Published statistical model not found"))
}

pub(crate) async fn validate_sources(db: &Db, spec: &JobSpec) -> ApiResult<()> {
    let registry = db.registry();
    match spec {
        JobSpec::StatisticalFit {
            dataset_id,
            tokenizer_id,
            source:
                StatisticalSource {
                    comparator_run_id: Some(run_id),
                    ..
                },
            ..
        } => {
            let run = registry
                .get_run(*run_id)
                .await?
                .ok_or_else(|| ApiError::missing("Statistical comparator run not found"))?;
            if run.kind != JobKind::Pretrain
                || run.dataset_id != *dataset_id
                || run.tokenizer_id != *tokenizer_id
            {
                return Err(ApiError::conflict(
                    "statistical_source_mismatch",
                    "Select a pretraining comparator with the same corpus and tokenizer",
                ));
            }
        }
        JobSpec::StatisticalEvaluate { model_id, .. }
        | JobSpec::StatisticalGenerate { model_id, .. } => {
            let model = model(db, *model_id).await?;
            let tokenizer_ready = registry
                .get_tokenizer(model.tokenizer_id)
                .await?
                .is_some_and(|record| record.status == ResourceStatus::Ready);
            if !tokenizer_ready {
                return Err(ApiError::conflict(
                    "tokenizer_unavailable",
                    "The fitted tokenizer is not ready",
                ));
            }
            if let JobSpec::StatisticalEvaluate {
                compare_checkpoint_id,
                ..
            } = spec
            {
                let dataset_ready = registry
                    .get_dataset(model.dataset_id)
                    .await?
                    .is_some_and(|record| record.status == ResourceStatus::Ready);
                if !dataset_ready {
                    return Err(ApiError::conflict(
                        "dataset_unavailable",
                        "The held-out corpus is not ready",
                    ));
                }
                if let Some(id) = compare_checkpoint_id {
                    let source = checkpoint(db, *id).await?;
                    let run = registry
                        .get_run(source.run_id)
                        .await?
                        .ok_or_else(|| ApiError::missing("Checkpoint source run not found"))?;
                    if run.dataset_id != model.dataset_id || run.tokenizer_id != model.tokenizer_id
                    {
                        return Err(ApiError::conflict(
                            "statistical_source_mismatch",
                            "The comparison checkpoint must use the fitted corpus and tokenizer",
                        ));
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}
