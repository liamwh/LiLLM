//! Endpoint energy comparison for the frozen dense/Loop intervention.
//! Booked bounds and early checkpoints are never measured matches.

use std::path::Path;

use axum::{Json, extract::State};
use lillm_core::registry::{count_unique_parameters, logical_depth};
use lillm_registry::{Db, JobKind};
use lillm_telemetry::ledger::MeteredRunCut;
use lillm_train::config::TrainConfig;
use lillm_train::matched_quality::Basis;
use lillm_train::screening::CommittedTraining;
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult, ErrorBody, Id, Input};
use crate::files::{Root, blocking};
use crate::records::planning::stored_plan;

use super::wire::{EvaluationId, RunEvidence};
use super::{MAX_TOTAL_BYTES, Manifest, comparison_run, pretrain_manifest, read_curve};

/// Pin one run per ordered plan arm, optionally replaying an explicit checkpoint.
#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct EnergyMatchInput {
    baseline: Uuid,
    candidate: Uuid,
    baseline_checkpoint: Option<Uuid>,
    candidate_checkpoint: Option<Uuid>,
}

/// A read-only comparison of both terminal quality and settled measured energy.
#[derive(Serialize, ToSchema)]
pub struct EnergyMatchReport {
    experiment_id: Uuid,
    target_wall_joules: u64,
    tolerance_joules: u64,
    outcome: EnergyMatchOutcome,
    arms: [EnergyMatchArm; 2],
}

#[derive(Serialize, ToSchema)]
#[serde(tag = "status", rename_all = "snake_case")]
enum EnergyMatchOutcome {
    Matched { absolute_difference_joules: u64 },
    Unmatched { reason: EnergyMatchReason },
}

#[derive(Debug, PartialEq, Eq, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
enum EnergyMatchReason {
    NoTerminalCheckpoint,
    NoTerminalValidation,
    DifferentValidationTargets,
    NoSettledWallMeasurement,
    DifferentMeterApprovals,
    OutsideDeclaredTolerance,
}

#[derive(Serialize, ToSchema)]
struct EnergyMatchArm {
    run_id: Uuid,
    checkpoint_id: Option<Uuid>,
    terminal: bool,
    optimizer_step: Option<u64>,
    unique_parameters: u64,
    logical_validation_depth: u32,
    committed_valid_tokens: Option<u64>,
    estimated_model_flops: Option<f64>,
    validation_bpb: Option<f64>,
    validation_event: Option<EvaluationId>,
    verification: Option<RunEvidence>,
    wall: Option<WallCut>,
}

#[derive(Clone, Copy, Serialize, ToSchema)]
struct WallCut {
    approval_id: Uuid,
    endpoint_reservation_id: Uuid,
    final_charge_entry_id: Uuid,
    wall_joules: u64,
    cost_micro_eur: i64,
}

impl From<MeteredRunCut> for WallCut {
    fn from(value: MeteredRunCut) -> Self {
        Self {
            approval_id: value.approval_id,
            endpoint_reservation_id: value.endpoint_reservation_id,
            final_charge_entry_id: value.final_charge_entry_id,
            wall_joules: value.wall_joules.get(),
            cost_micro_eur: value.cost_micro_eur.get(),
        }
    }
}

struct Inputs {
    experiment_id: Uuid,
    target: u64,
    tolerance: u64,
    arms: [EnergyMatchArm; 2],
    manifests: [Option<Manifest>; 2],
}

async fn inputs(db: &Db, experiment_id: Uuid, query: EnergyMatchInput) -> ApiResult<Inputs> {
    let registry = db.registry();
    let plan = stored_plan(&registry, experiment_id).await?;
    let (target, tolerance) = plan.energy_target().ok_or_else(|| {
        ApiError::conflict(
            "not_energy_matched",
            "Experiment has no frozen measured-energy target",
        )
    })?;
    let [baseline, candidate] = plan.candidates.as_slice() else {
        return Err(ApiError::internal(
            "frozen energy match is not a two-arm plan",
        ));
    };
    if query.baseline == query.candidate {
        return Err(ApiError::invalid(
            "Select distinct baseline and candidate runs",
        ));
    }
    let mut arms = Vec::with_capacity(2);
    let mut manifests = Vec::with_capacity(2);
    for (run_id, chosen, candidate) in [
        (query.baseline, query.baseline_checkpoint, baseline),
        (query.candidate, query.candidate_checkpoint, candidate),
    ] {
        let run = comparison_run(db, run_id).await?;
        if run.kind != JobKind::Pretrain
            || run.experiment_id != Some(experiment_id)
            || !candidate.matches_run(&run)
        {
            return Err(ApiError::conflict(
                "candidate_provenance",
                "Select one enrolled run from each ordered energy-match arm",
            ));
        }
        let recipe: TrainConfig = toml::from_str(&run.config_toml).map_err(ApiError::internal)?;
        let unique_parameters = count_unique_parameters(&recipe.model)
            .map_err(ApiError::internal)?
            .get();
        let logical_validation_depth = logical_depth(&recipe.model);
        let checkpoint_id = chosen.or(run.last_checkpoint_id);
        let mut arm = EnergyMatchArm {
            run_id,
            checkpoint_id,
            unique_parameters,
            logical_validation_depth,
            terminal: false,
            optimizer_step: None,
            committed_valid_tokens: None,
            estimated_model_flops: None,
            validation_bpb: None,
            validation_event: None,
            verification: None,
            wall: None,
        };
        let manifest = if let Some(id) = checkpoint_id {
            let checkpoint = crate::jobs::checkpoint(db, id).await?;
            if checkpoint.run_id != run_id {
                return Err(ApiError::conflict(
                    "comparison_evidence",
                    "Checkpoint does not belong to this energy-match arm",
                ));
            }
            arm.optimizer_step = Some(checkpoint.optimizer_step);
            let committed = checkpoint
                .metrics_json
                .get("committed_training")
                .filter(|value| !value.is_null())
                .map(|value| serde_json::from_value::<CommittedTraining>(value.clone()))
                .transpose()
                .map_err(ApiError::internal)?;
            if let Some(progress) = committed {
                arm.committed_valid_tokens = Some(progress.valid_tokens.get());
                arm.estimated_model_flops = Some(progress.estimated_model_flops);
            }
            let proof = pretrain_manifest(db, run, Some(id)).await?;
            arm.terminal = checkpoint.kind == "final";
            if arm.terminal {
                arm.wall = db
                    .terminal_pretrain_wall_cut(run_id, checkpoint.job_id, checkpoint.attempt_id)
                    .await
                    .map_err(ApiError::internal)?
                    .map(WallCut::from);
            }
            Some(proof)
        } else {
            None
        };
        arms.push(arm);
        manifests.push(manifest);
    }
    let arms = arms
        .try_into()
        .map_err(|_| ApiError::internal("invalid frozen energy arm count"))?;
    let manifests = manifests
        .try_into()
        .map_err(|_| ApiError::internal("invalid frozen energy manifest count"))?;
    Ok(Inputs {
        experiment_id,
        target,
        tolerance,
        arms,
        manifests,
    })
}

fn report(root: &Root, input: Inputs) -> ApiResult<EnergyMatchReport> {
    let Inputs {
        experiment_id,
        target,
        tolerance,
        mut arms,
        manifests,
    } = input;
    let mut bytes_remaining = MAX_TOTAL_BYTES;
    let mut bases = [None; 2];
    for ((arm, manifest), basis) in arms.iter_mut().zip(manifests).zip(&mut bases) {
        let Some(manifest) = manifest else {
            continue;
        };
        let curve = match read_curve(root, manifest, &mut bytes_remaining) {
            Ok(curve) => curve,
            Err(error) if error.code() == "comparison_unscored" => continue,
            Err(error) => return Err(error),
        };
        if let Some(row) = curve.observations.last().filter(|row| {
            Some(row.step.get()) == arm.optimizer_step
                && row.bpb.is_some_and(|bpb| bpb.is_finite() && bpb >= 0.0)
        }) {
            arm.validation_event = Some(row.id.into());
            arm.validation_bpb = row.bpb;
            *basis = Some(curve.basis);
        }
        arm.verification = Some(curve.evidence);
    }
    let outcome = match decide(target, tolerance, &arms, bases) {
        Ok(absolute_difference_joules) => EnergyMatchOutcome::Matched {
            absolute_difference_joules,
        },
        Err(reason) => EnergyMatchOutcome::Unmatched { reason },
    };
    Ok(EnergyMatchReport {
        experiment_id,
        target_wall_joules: target,
        tolerance_joules: tolerance,
        outcome,
        arms,
    })
}

fn decide(
    target: u64,
    tolerance: u64,
    arms: &[EnergyMatchArm; 2],
    bases: [Option<Basis>; 2],
) -> Result<u64, EnergyMatchReason> {
    if !arms.iter().all(|arm| arm.terminal) {
        return Err(EnergyMatchReason::NoTerminalCheckpoint);
    }
    let [Some(a), Some(b)] = bases else {
        return Err(EnergyMatchReason::NoTerminalValidation);
    };
    if (a.raw_coverage, a.evaluation_policy, a.tokenizer)
        != (b.raw_coverage, b.evaluation_policy, b.tokenizer)
    {
        return Err(EnergyMatchReason::DifferentValidationTargets);
    }
    let [Some(a), Some(b)] = arms.each_ref().map(|arm| arm.wall) else {
        return Err(EnergyMatchReason::NoSettledWallMeasurement);
    };
    if a.approval_id != b.approval_id {
        return Err(EnergyMatchReason::DifferentMeterApprovals);
    }
    let difference = a.wall_joules.abs_diff(b.wall_joules);
    if difference > tolerance
        || a.wall_joules.abs_diff(target) > tolerance
        || b.wall_joules.abs_diff(target) > tolerance
    {
        return Err(EnergyMatchReason::OutsideDeclaredTolerance);
    }
    Ok(difference)
}

/// Read the same pinned metered comparison used by the HTTP API.
pub async fn energy_match_report(
    db: &Db,
    home: &Path,
    id: Uuid,
    query: EnergyMatchInput,
) -> ApiResult<EnergyMatchReport> {
    let root = Root::open(home).map_err(ApiError::internal)?;
    report(&root, inputs(db, id, query).await?)
}

#[utoipa::path(post, path = "/experiments/{id}/energy-match", params(("id" = Uuid, Path)), request_body = EnergyMatchInput,
    responses((status = 200, body = EnergyMatchReport), (status = 409, body = ErrorBody), (status = 404, body = ErrorBody),
        (status = 422, body = ErrorBody), (status = 503, body = ErrorBody)))]
pub(crate) async fn energy_match(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
    Input(query): Input<EnergyMatchInput>,
) -> ApiResult<Json<EnergyMatchReport>> {
    let input = inputs(&state.db, id, query).await?;
    let root = state.root.clone();
    blocking(&state, move || report(&root, input))
        .await
        .map(Json)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lillm_train::config::Sha256Digest;

    fn arm(approval_id: Uuid, wall_joules: u64) -> EnergyMatchArm {
        EnergyMatchArm {
            run_id: Uuid::now_v7(),
            checkpoint_id: Some(Uuid::now_v7()),
            terminal: true,
            optimizer_step: Some(50),
            unique_parameters: 100,
            logical_validation_depth: 4,
            committed_valid_tokens: Some(200),
            estimated_model_flops: Some(120_000.0),
            validation_bpb: Some(3.0),
            validation_event: None,
            verification: None,
            wall: Some(WallCut {
                approval_id,
                endpoint_reservation_id: Uuid::now_v7(),
                final_charge_entry_id: Uuid::now_v7(),
                wall_joules,
                cost_micro_eur: 10,
            }),
        }
    }

    #[test]
    fn measured_endpoints_need_common_coverage_approval_and_budget() {
        let approval = Uuid::now_v7();
        let mut arms = [arm(approval, 1000), arm(approval, 1020)];
        let data = Sha256Digest::of(b"same ordered validation bytes");
        let basis = Basis {
            raw_coverage: data,
            evaluation_policy: data,
            starting_checkpoint: None,
            tokenizer: data,
            wall_energy: None,
            charged_cost: None,
        };
        let same = [Some(basis); 2];
        assert_eq!(
            decide(1000, 20, &arms, same),
            Ok(20),
            "both cuts meet the inclusive tolerance"
        );
        assert_eq!(
            decide(1000, 19, &arms, same),
            Err(EnergyMatchReason::OutsideDeclaredTolerance),
            "equal money caps cannot replace a measured endpoint"
        );
        assert_eq!(
            decide(900, 30, &arms, same),
            Err(EnergyMatchReason::OutsideDeclaredTolerance),
            "matching each other does not match the predeclared target"
        );
        let other = Basis {
            raw_coverage: Sha256Digest::of(b"not the same bytes"),
            ..basis
        };
        assert_eq!(
            decide(1000, 20, &arms, [Some(basis), Some(other)]),
            Err(EnergyMatchReason::DifferentValidationTargets),
            "matching energy is not comparable without matching evaluation targets"
        );
        assert_eq!(
            decide(1000, 20, &arms, [Some(basis), None]),
            Err(EnergyMatchReason::NoTerminalValidation),
            "an older validation score cannot be labelled terminal"
        );
        arms[1].wall = arm(Uuid::now_v7(), 1020).wall;
        assert_eq!(
            decide(1000, 20, &arms, same),
            Err(EnergyMatchReason::DifferentMeterApprovals),
            "different meter approval identities are not comparable"
        );
        arms[1].wall = None;
        assert_eq!(
            decide(1000, 20, &arms, same),
            Err(EnergyMatchReason::NoSettledWallMeasurement),
            "missing measurement remains unavailable"
        );
        arms[1].terminal = false;
        assert_eq!(
            decide(1000, 20, &arms, same),
            Err(EnergyMatchReason::NoTerminalCheckpoint),
            "a nonterminal cut cannot claim settlement"
        );
    }
}
