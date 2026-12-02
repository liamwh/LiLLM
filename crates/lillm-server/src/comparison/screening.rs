use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::path::Path;

use axum::{Json, extract::State};
use lillm_registry::{Db, JobKind, RunRecord};
use lillm_telemetry::units::{Joules, MicroEuros};
use lillm_train::config::Sha256Digest;
use lillm_train::screening::{
    Disposition, Inconclusive, ScreeningAxis, ScreeningObservation, ScreeningPlan,
};
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult, ErrorBody, Id, Input};
use crate::files::Root;
use crate::records::planning::stored_plan;

use super::wire::{EvaluationId, RunEvidence};
use super::{MAX_TOTAL_BYTES, Manifest, manifest, read_curve};

#[derive(Clone, Copy, Deserialize, Serialize, ToSchema)]
#[serde(tag = "axis", rename_all = "snake_case", deny_unknown_fields)]
enum ResourcePolicy {
    ValidTokens {
        #[schema(value_type = String)]
        tokenizer_sha256: Sha256Digest,
    },
    /// A comparable charged whole-host bound, not a physical meter reading.
    WallJoules {
        #[schema(minimum = 1)]
        bound_watts_milli: u64,
    },
}

/// Frozen validation-only elimination policy. Amounts are allocations, not approvals.
#[derive(Clone, Copy, Deserialize, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ScreeningPolicy {
    resource: ResourcePolicy,
    #[schema(value_type = u64, minimum = 1)]
    target: NonZeroU64,
    tolerance: u64,
    warmup_steps: u64,
    #[schema(value_type = u64, minimum = 1)]
    stable_steps: NonZeroU64,
    #[schema(value_type = String)]
    validation_sha256: Sha256Digest,
    #[schema(value_type = u64, minimum = 1)]
    survivors: NonZeroU64,
    tie_margin_bpb: f64,
    #[schema(minimum = 1)]
    confirmation_budget_micro_eur: i64,
}

impl ScreeningPolicy {
    pub(crate) fn resolve(
        self,
        candidate_cap: i64,
        candidates: usize,
        available: MicroEuros,
    ) -> ApiResult<ScreeningPlan> {
        let (axis, resource_sha256) = match self.resource {
            ResourcePolicy::ValidTokens { tokenizer_sha256 } => {
                (ScreeningAxis::ValidTokens, tokenizer_sha256)
            }
            ResourcePolicy::WallJoules { bound_watts_milli } if bound_watts_milli != 0 => (
                ScreeningAxis::WallJoules,
                super::wire::bound_energy_policy(bound_watts_milli),
            ),
            ResourcePolicy::WallJoules { .. } => {
                return Err(ApiError::invalid(
                    "A conservative bound must use positive watts",
                ));
            }
        };
        let plan = ScreeningPlan {
            axis,
            target: self.target,
            tolerance: self.tolerance,
            warmup_steps: self.warmup_steps,
            stable_steps: self.stable_steps,
            validation_sha256: self.validation_sha256,
            resource_sha256,
            survivors: self.survivors,
            tie_margin_bpb: self.tie_margin_bpb,
            candidate_cap: MicroEuros::new(candidate_cap)
                .map_err(|_| ApiError::invalid("Invalid candidate cap"))?,
            confirmation_budget: MicroEuros::new(self.confirmation_budget_micro_eur)
                .map_err(|_| ApiError::invalid("Invalid confirmation cap"))?,
        };
        plan.validate(candidates, available).map_err(invalid_plan)?;
        Ok(plan)
    }
}

fn invalid_plan(error: lillm_train::screening::PlanError) -> ApiError {
    ApiError::invalid("Invalid screening policy")
        .details(serde_json::json!({"reason": error.to_string()}))
}

/// Pick one registered run per plan candidate, optionally pinning its checkpoint.
#[derive(Debug, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ScreeningSelection {
    /// Registered run attached to this experiment version.
    pub run_id: Uuid,
    /// Read a specific verified checkpoint rather than the current head.
    pub checkpoint_id: Option<Uuid>,
}

#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ScreeningRequest {
    runs: Vec<ScreeningSelection>,
}

/// Proposed dispositions from checkpoint-committed validation. No job is scheduled.
#[derive(Serialize, ToSchema)]
pub struct ScreeningReport {
    experiment_id: Uuid,
    policy: ScreeningPolicy,
    candidates: Vec<ScreenedCandidate>,
}

impl ScreeningReport {
    pub(super) fn check_selection(
        &self,
        selected: Uuid,
        pins: impl Iterator<Item = (Uuid, Option<Uuid>)>,
    ) -> ApiResult<()> {
        let validation_sha256 = self.policy.validation_sha256.to_string();
        let valid_provenance = |evidence: &RunEvidence| {
            evidence.raw_coverage_sha256 == validation_sha256
                && match self.policy.resource {
                    ResourcePolicy::ValidTokens { tokenizer_sha256 } => {
                        evidence.tokenizer_sha256 == tokenizer_sha256.to_string()
                    }
                    ResourcePolicy::WallJoules { bound_watts_milli } => {
                        evidence.conservative_bound.is_some_and(|bound| {
                            bound.energy_policy()
                                == super::wire::bound_energy_policy(bound_watts_milli)
                        })
                    }
                }
        };
        for (candidate, (run, checkpoint)) in self.candidates.iter().zip(pins) {
            if candidate.run_id != run || candidate.checkpoint_id != checkpoint {
                return Err(ApiError::conflict(
                    "selection_checkpoint",
                    "Pin every started arm to its exact checkpoint; null is for a run without a checkpoint",
                ));
            }
            if run == selected
                && (candidate.evaluation.is_none()
                    || candidate.validation_bpb.is_none()
                    || !candidate.evidence.as_ref().is_some_and(valid_provenance)
                    || matches!(
                        candidate.disposition,
                        ScreeningDisposition::Inconclusive {
                            reason: ScreeningReason::Incomparable
                        }
                    ))
            {
                return Err(ApiError::conflict(
                    "selection_evidence",
                    "The selected arm needs a comparable checkpoint-committed validation score",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Serialize, ToSchema)]
struct ScreenedCandidate {
    run_id: Uuid,
    checkpoint_id: Option<Uuid>,
    evidence: Option<RunEvidence>,
    evaluation: Option<EvaluationId>,
    optimizer_step: Option<u64>,
    resource: Option<u64>,
    validation_bpb: Option<f64>,
    disposition: ScreeningDisposition,
}

#[derive(Serialize, ToSchema)]
#[serde(tag = "status", rename_all = "snake_case")]
enum ScreeningDisposition {
    Retain {
        observed_bpb: f64,
    },
    Eliminate {
        observed_bpb: f64,
        cutoff_bpb: f64,
        margin_bpb: f64,
    },
    Inconclusive {
        reason: ScreeningReason,
    },
}

#[derive(Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
enum ScreeningReason {
    BeforeHorizon,
    MissingEvidence,
    Incomparable,
}

impl From<Disposition> for ScreeningDisposition {
    fn from(value: Disposition) -> Self {
        match value {
            Disposition::Retain { observed_bpb } => Self::Retain { observed_bpb },
            Disposition::Eliminate {
                observed_bpb,
                cutoff_bpb,
                margin_bpb,
            } => Self::Eliminate {
                observed_bpb,
                cutoff_bpb,
                margin_bpb,
            },
            Disposition::Inconclusive { reason } => Self::Inconclusive {
                reason: match reason {
                    Inconclusive::BeforeHorizon => ScreeningReason::BeforeHorizon,
                    Inconclusive::MissingEvidence => ScreeningReason::MissingEvidence,
                    Inconclusive::Incomparable => ScreeningReason::Incomparable,
                },
            },
        }
    }
}

#[utoipa::path(post, path = "/experiments/{id}/screening", params(("id" = Uuid, Path)), request_body = ScreeningRequest,
    responses((status = 200, body = ScreeningReport), (status = 404, body = ErrorBody), (status = 409, body = ErrorBody),
        (status = 422, body = ErrorBody), (status = 503, body = ErrorBody)))]
pub(crate) async fn screen(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
    Input(query): Input<ScreeningRequest>,
) -> ApiResult<Json<ScreeningReport>> {
    let slot = state.io.clone().try_acquire_owned().map_err(|_| {
        ApiError::unavailable("comparison_busy", "Too many concurrent storage reads")
    })?;
    report(&state.db, state.root.clone(), id, query.runs, Some(slot))
        .await
        .map(Json)
}

/// Read the same pinned candidate dispositions as the HTTP API.
pub async fn screening_report(
    db: &Db,
    home: &Path,
    id: Uuid,
    runs: Vec<ScreeningSelection>,
) -> ApiResult<ScreeningReport> {
    report(
        db,
        Root::open(home).map_err(ApiError::internal)?,
        id,
        runs,
        None,
    )
    .await
}

pub(super) async fn report(
    db: &Db,
    root: Root,
    id: Uuid,
    runs: Vec<ScreeningSelection>,
    slot: Option<tokio::sync::OwnedSemaphorePermit>,
) -> ApiResult<ScreeningReport> {
    let registry = db.registry();
    let frozen = stored_plan(&registry, id).await?;
    let policy = frozen.screening.ok_or_else(|| {
        ApiError::conflict(
            "not_screening",
            "Experiment has no predeclared screening policy",
        )
    })?;
    if runs.len() != frozen.candidates.len() {
        return Err(ApiError::invalid(
            "Select exactly one run for every frozen candidate",
        ));
    }
    let allocation =
        MicroEuros::new(frozen.allocated_cost_micro_eur).map_err(ApiError::internal)?;
    let plan = policy.resolve(
        frozen.candidates[0].cost_cap_micro_eur,
        runs.len(),
        allocation,
    )?;
    let mut matched = BTreeSet::new();
    let mut inputs = Vec::with_capacity(runs.len());
    for selection in runs {
        let run = registry
            .get_run(selection.run_id)
            .await?
            .ok_or_else(|| ApiError::missing("Candidate run not found"))?;
        let candidate = frozen
            .candidates
            .iter()
            .position(|candidate| candidate.matches_run(&run));
        if run.kind != JobKind::Pretrain
            || run.experiment_id != Some(id)
            || candidate.is_none_or(|index| !matched.insert(index))
        {
            return Err(ApiError::conflict(
                "candidate_provenance",
                "Screening requires distinct runs matching the frozen candidates",
            ));
        }
        inputs.push(source(db, run, selection.checkpoint_id).await?);
    }
    tokio::task::spawn_blocking(move || {
        let _slot = slot;
        let mut budget = MAX_TOTAL_BYTES;
        let mut candidates = Vec::with_capacity(inputs.len());
        let mut observations = Vec::with_capacity(inputs.len());
        for (run_id, head, source) in inputs {
            let mut candidate = ScreenedCandidate {
                run_id,
                checkpoint_id: head,
                evidence: None,
                evaluation: None,
                optimizer_step: None,
                resource: None,
                validation_bpb: None,
                disposition: ScreeningDisposition::Inconclusive {
                    reason: ScreeningReason::MissingEvidence,
                },
            };
            let mut observed = ScreeningObservation {
                run_id,
                step: plan.horizon().map_err(invalid_plan)?,
                resource: None,
                validation_bpb: None,
                validation_sha256: plan.validation_sha256,
                resource_sha256: plan.resource_sha256,
            };
            if let Some(source) = source {
                match read_curve(&root, source, &mut budget) {
                    Ok(curve) => {
                        observed.validation_sha256 = curve.basis.raw_coverage;
                        let (policy, resource): (
                            _,
                            fn(&lillm_train::matched_quality::Resources) -> Option<u64>,
                        ) = match plan.axis {
                            ScreeningAxis::ValidTokens => (Some(curve.basis.tokenizer), |r| {
                                r.valid_tokens.map(lillm_data::units::TokenCount::get)
                            }),
                            ScreeningAxis::WallJoules => {
                                (curve.basis.wall_energy, |r| r.wall_joules.map(Joules::get))
                            }
                        };
                        let horizon = observed.step;
                        // Prefer the declared window, then post-horizon points, then distance.
                        // Equal choices use the earlier row of the verified lineage.
                        if let Some((point, amount)) = curve
                            .observations
                            .iter()
                            .filter_map(|row| resource(&row.resources).map(|amount| (row, amount)))
                            .min_by_key(|(row, amount)| {
                                let distance = amount.abs_diff(plan.target.get());
                                (distance > plan.tolerance, row.step < horizon, distance)
                            })
                        {
                            candidate.evaluation = Some(point.id.into());
                            candidate.optimizer_step = Some(point.step.get());
                            candidate.resource = Some(amount);
                            candidate.validation_bpb = point.bpb;
                            observed.step = point.step;
                            observed.resource = Some(amount);
                            observed.validation_bpb = point.bpb;
                            if let Some(policy) = policy {
                                observed.resource_sha256 = policy;
                            }
                        }
                        candidate.evidence = Some(curve.evidence);
                    }
                    Err(error) if error.code() == "comparison_unscored" => {}
                    Err(error) => return Err(error),
                }
            }
            observations.push(observed);
            candidates.push(candidate);
        }
        let decisions = plan
            .decide(&observations, allocation)
            .map_err(invalid_plan)?;
        for (candidate, (_, disposition)) in candidates.iter_mut().zip(decisions) {
            candidate.disposition = disposition.into();
        }
        Ok(ScreeningReport {
            experiment_id: id,
            policy,
            candidates,
        })
    })
    .await
    .map_err(ApiError::internal)?
}

async fn source(
    db: &Db,
    run: RunRecord,
    requested: Option<Uuid>,
) -> ApiResult<(Uuid, Option<Uuid>, Option<Manifest>)> {
    let head = requested.or(run.last_checkpoint_id);
    let source = if let Some(checkpoint_id) = head {
        let source = manifest(db, run.id, Some(checkpoint_id)).await?;
        Some(source)
    } else {
        None
    };
    Ok((run.id, head, source))
}
