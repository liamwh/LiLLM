use std::num::NonZeroU64;

use axum::Json;
use axum::extract::State;
use lillm_core::config::ModelConfig;
use lillm_registry::{Db, JobKind, Registry};
use lillm_train::config::{Sha256Digest, TrainConfig};
use lillm_train::screening::{ParameterBasis, TppPlan, TppTarget};
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult, ErrorBody, Id};

use super::ExperimentInput;

#[derive(Clone, Copy, Deserialize, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
enum Denominator {
    UniqueActive,
    TotalTrainable,
}

/// Frozen controls and rational exposure target for a fixed-TPP experiment.
#[derive(Clone, Copy, Deserialize, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct FixedTpp {
    #[schema(value_type = u64, minimum = 1)]
    numerator: NonZeroU64,
    #[schema(value_type = u64, minimum = 1)]
    denominator: NonZeroU64,
    parameter_basis: Denominator,
    #[schema(value_type = String)]
    train_shards_sha256: Sha256Digest,
    #[schema(value_type = String)]
    validation_shards_sha256: Sha256Digest,
    #[schema(value_type = u64, minimum = 1)]
    validation_max_batches: NonZeroU64,
    #[schema(value_type = u64, minimum = 1)]
    micro_batch_rows: NonZeroU64,
}

impl FixedTpp {
    pub(super) fn project(self, model: &ModelConfig) -> ApiResult<TppTarget> {
        TppPlan {
            numerator: self.numerator,
            denominator: self.denominator,
            basis: match self.parameter_basis {
                Denominator::UniqueActive => ParameterBasis::UniqueActive,
                Denominator::TotalTrainable => ParameterBasis::TotalTrainable,
            },
        }
        .project(model)
        .map_err(|error| {
            ApiError::invalid("Invalid fixed TPP projection")
                .details(serde_json::json!({"reason": error.to_string()}))
        })
    }

    pub(super) fn verify_recipe(self, recipe: &TrainConfig) -> ApiResult<TppTarget> {
        let target = self.project(&recipe.model)?;
        if recipe.limits.max_valid_tokens != Some(target.target_valid_tokens)
            || recipe.data.dataset != self.train_shards_sha256
            || recipe.micro_batch_rows != self.micro_batch_rows
            || recipe.validation.is_none_or(|v| {
                v.data.dataset != self.validation_shards_sha256
                    || v.max_batches != self.validation_max_batches
            })
        {
            return Err(ApiError::invalid(
                "Recipe must use the exact projected token cap and the frozen train and validation inputs",
            ));
        }
        Ok(target)
    }
}

#[derive(Serialize, ToSchema)]
pub(super) struct CandidateTarget {
    model_config_digest: String,
    seed: String,
    unique_trainable: u64,
    unique_active: Option<u64>,
    target_valid_tokens: u64,
    physical_layers: u32,
    maximum_logical_depth: u32,
}

impl CandidateTarget {
    pub(super) fn new(model_config_digest: String, seed: String, target: TppTarget) -> Self {
        Self {
            model_config_digest,
            seed,
            unique_trainable: target.unique_trainable.get(),
            unique_active: target.unique_active.map(lillm_core::units::ParamCount::get),
            target_valid_tokens: target.target_valid_tokens.get(),
            physical_layers: target.physical_layers,
            maximum_logical_depth: target.maximum_logical_depth,
        }
    }
}

pub(crate) async fn stored_plan(registry: &Registry<'_>, id: Uuid) -> ApiResult<ExperimentInput> {
    let experiment = registry
        .get_experiment(id)
        .await?
        .ok_or_else(|| ApiError::missing("Experiment not found"))?;
    if experiment.config_json.get("jobs").is_some() {
        return Err(ApiError::conflict(
            "not_training_plan",
            "The experiment does not contain pretraining candidates",
        ));
    }
    serde_json::from_value(experiment.config_json).map_err(ApiError::internal)
}

/// Check that a new draft run belongs to a frozen experiment candidate. This
/// registers no work and confers no electricity approval.
pub async fn verify_experiment_candidate(
    registry: &Registry<'_>,
    experiment: Uuid,
    dataset: Uuid,
    tokenizer: Uuid,
    recipe: &TrainConfig,
    recipe_toml: &str,
) -> ApiResult<()> {
    let input = stored_plan(registry, experiment).await?;
    let digest = recipe.model.digest();
    if !input.candidates.iter().any(|c| {
        c.matches_recipe(
            &digest,
            dataset,
            tokenizer,
            recipe.seeds.weights,
            recipe_toml,
        )
    }) {
        return Err(ApiError::conflict(
            "candidate_provenance",
            "The recipe does not match a frozen experiment candidate",
        ));
    }
    if let Some(plan) = input.fixed_tpp {
        plan.verify_recipe(recipe)?;
    }
    Ok(())
}

/// Committed progress alone can match a fixed-TPP target. Queued work has
/// no progress and no observed TPP.
#[derive(Serialize, ToSchema)]
pub struct FixedTppReport {
    run_id: Uuid,
    experiment_id: Uuid,
    checkpoint_id: Option<Uuid>,
    parameter_basis: Denominator,
    target: CandidateTarget,
    observation: Option<TppObservation>,
}

#[derive(Serialize, ToSchema)]
struct TppObservation {
    valid_tokens: u64,
    tokens_per_parameter: f64,
    matched: bool,
    estimated_model_flops: f64,
    mean_logical_depth_per_update: Option<f64>,
}

/// Read the fixed-TPP result at a verified checkpoint (latest when omitted).
pub async fn fixed_tpp_report(
    db: &Db,
    run_id: Uuid,
    checkpoint_id: Option<Uuid>,
) -> ApiResult<FixedTppReport> {
    let registry = db.registry();
    let run = registry
        .get_run(run_id)
        .await?
        .ok_or_else(|| ApiError::missing("Run not found"))?;
    let experiment_id = run
        .experiment_id
        .filter(|_| run.kind == JobKind::Pretrain)
        .ok_or_else(|| {
            ApiError::conflict(
                "not_fixed_tpp",
                "Run is not attached to a pretraining experiment",
            )
        })?;
    let plan = stored_plan(&registry, experiment_id)
        .await?
        .fixed_tpp
        .ok_or_else(|| {
            ApiError::conflict("not_fixed_tpp", "Experiment did not predeclare fixed TPP")
        })?;
    let recipe: TrainConfig = toml::from_str(&run.config_toml).map_err(ApiError::internal)?;
    let target = plan.verify_recipe(&recipe)?;
    let checkpoint_id = checkpoint_id.or(run.last_checkpoint_id);
    let observation = if let Some(id) = checkpoint_id {
        let checkpoint = registry
            .get_checkpoint(id)
            .await?
            .ok_or_else(|| ApiError::missing("Checkpoint not found"))?;
        if checkpoint.run_id != run_id || !checkpoint.verified {
            return Err(ApiError::conflict(
                "tpp_evidence",
                "Checkpoint is not verified for the requested run",
            ));
        }
        let encoded = checkpoint
            .metrics_json
            .get("committed_training")
            .filter(|value| !value.is_null())
            .ok_or_else(|| {
                ApiError::conflict(
                    "tpp_evidence",
                    "Checkpoint predates committed exposure reporting",
                )
            })?;
        let progress: lillm_train::screening::CommittedTraining =
            serde_json::from_value(encoded.clone()).map_err(ApiError::internal)?;
        let observed = target.observe(progress.valid_tokens);
        Some(TppObservation {
            valid_tokens: observed.valid_tokens.get(),
            tokens_per_parameter: observed.tokens_per_parameter,
            matched: observed.matched,
            estimated_model_flops: progress.estimated_model_flops,
            mean_logical_depth_per_update: if let Some(r) = recipe.model.recurrence() {
                progress.mean_loop_count.map(|passes| {
                    f64::from(r.prelude_layers + r.coda_layers) + f64::from(r.core_layers) * passes
                })
            } else {
                (checkpoint.optimizer_step != 0).then_some(f64::from(target.physical_layers))
            },
        })
    } else {
        None
    };
    Ok(FixedTppReport {
        run_id,
        experiment_id,
        checkpoint_id,
        parameter_basis: plan.parameter_basis,
        target: CandidateTarget::new(run.config_digest, run.seed.to_string(), target),
        observation,
    })
}

#[derive(Deserialize, utoipa::IntoParams)]
#[serde(deny_unknown_fields)]
#[into_params(parameter_in = Query)]
pub(crate) struct TppQuery {
    checkpoint: Option<Uuid>,
}

#[utoipa::path(get, path = "/experiments/fixed-tpp/{run_id}", params(("run_id" = Uuid, Path), TppQuery),
    responses((status = 200, body = FixedTppReport), (status = 404, body = ErrorBody), (status = 409, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn get_fixed_tpp(
    State(state): State<crate::State>,
    Id(run_id): Id<Uuid>,
    crate::errors::Params(query): crate::errors::Params<TppQuery>,
) -> ApiResult<Json<FixedTppReport>> {
    fixed_tpp_report(&state.db, run_id, query.checkpoint)
        .await
        .map(Json)
}
