//! Run-wide pretraining goodput from verified checkpoint cuts and terminal supervisor clocks.

use std::time::Duration;

use axum::{Json, extract::State};
use lillm_registry::{CheckpointRecord, Db, JobKind};
use lillm_train::efficiency::{self, CheckpointWallTime, ComputeMode, Mfu};
use lillm_train::screening::CommittedTraining;
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult, ErrorBody, Id};

/// The same run-wide evidence and ratios returned by the API and CLI.
#[derive(Debug, Serialize, ToSchema)]
pub struct GoodputReport {
    run_id: Uuid,
    checkpoint_id: Option<Uuid>,
    optimizer_step: u64,
    valid_tokens: Option<u64>,
    estimated_model_flops: Option<f64>,
    /// Reserved pretrain attempts, including failed attempts. Queue time does not count.
    reservations: u64,
    /// Reservations with an immutable terminal supervisor timing record.
    timed_reservations: u64,
    /// Sum over terminal records even when some attempts are missing.
    known_active_ns: u64,
    /// Full supervisor window, excluding queue and time between attempts. Null when incomplete.
    active_ns: Option<u64>,
    /// None when the head predates instrumentation or no checkpoint was published.
    timing: Option<WallBreakdown>,
    classified_ns: u64,
    /// Active time not explained by classified spans. Never assigned to a category by inference.
    unclassified_ns: Option<u64>,
    attribution_coverage: Option<f64>,
    /// Committed forward/backward plus optimiser time divided by total active time.
    goodput: Option<f64>,
    goodput_unavailable: Option<GoodputUnavailable>,
    valid_tokens_per_second: Option<f64>,
    /// Model FLOPs over the complete active window. CPU has no qualified hardware peak.
    #[schema(value_type = Object)]
    mfu: Mfu,
}

/// Non-overlapping host intervals. Asynchronous device kernel timings are not inferred.
#[derive(Debug, Serialize, ToSchema)]
struct WallBreakdown {
    /// Earlier committed updates, if any, lack timing evidence.
    measured_from_step: u64,
    forward_backward_ns: u64,
    optimizer_ns: u64,
    /// Included in `optimizer_ns`; not additive.
    muon_orthogonalization_ns: u64,
    data_ns: u64,
    averaging_ns: u64,
    validation_ns: u64,
    startup_recovery_ns: u64,
    checkpoint_ns: u64,
    /// Proven abandoned forward/backward. Failed work without evidence stays unclassified.
    discarded_ns: u64,
}

impl From<CheckpointWallTime> for WallBreakdown {
    fn from(wall: CheckpointWallTime) -> Self {
        let t = wall.training;
        Self {
            measured_from_step: t.measured_from_step,
            forward_backward_ns: t.forward_backward_ns,
            optimizer_ns: t.optimizer_ns,
            muon_orthogonalization_ns: t.muon_orthogonalization_ns,
            data_ns: t.data_ns,
            averaging_ns: t.averaging_ns,
            validation_ns: t.validation_ns,
            startup_recovery_ns: wall.startup_recovery_ns,
            checkpoint_ns: wall.checkpoint_ns,
            discarded_ns: t.discarded_ns,
        }
    }
}

#[derive(Debug, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
enum GoodputUnavailable {
    #[serde(rename = "missing_attempt_time")]
    UnverifiedAttempts,
    #[serde(rename = "no_active_time")]
    NoActivity,
    #[serde(rename = "missing_productive_time")]
    UnverifiedProductiveWork,
}

#[utoipa::path(get, path = "/runs/{id}/goodput", params(("id" = Uuid, Path)),
    responses((status = 200, body = GoodputReport), (status = 400, body = ErrorBody),
        (status = 404, body = ErrorBody), (status = 409, body = ErrorBody),
        (status = 422, body = ErrorBody)))]
pub(crate) async fn run_goodput(
    State(state): State<crate::State>,
    Id(id): Id<Uuid>,
) -> ApiResult<Json<GoodputReport>> {
    pretrain_goodput(&state.db, id).await.map(Json)
}

/// Read the pretraining report used by both the HTTP handler and CLI.
pub async fn pretrain_goodput(
    db: &Db,
    run_id: Uuid,
) -> Result<GoodputReport, crate::AdmissionError> {
    let (kind, head, reservations, timed_reservations, known_active_ns, complete) = db
        .pretrain_timing_snapshot(run_id)
        .await?
        .ok_or_else(|| ApiError::missing("Run not found"))?;
    if kind != JobKind::Pretrain {
        return Err(ApiError::invalid(
            "Goodput is available only for pretraining runs",
        ));
    }
    let (checkpoint_id, optimizer_step, valid_tokens, estimated_model_flops, timing) = match head {
        Some(head) => checkpoint_cut(run_id, head)?,
        // No checkpoint means there is no durable productive work in this run.
        None => (None, 0, Some(0), Some(0.0), None),
    };
    let classified_ns = timing
        .as_ref()
        .map_or(Some(0), CheckpointWallTime::classified_ns)
        .ok_or_else(timing_conflict)?;
    let active_ns = complete.then_some(known_active_ns);
    let unclassified_ns = active_ns
        .map(|active| {
            active
                .checked_sub(classified_ns)
                .ok_or_else(timing_conflict)
        })
        .transpose()?;
    let productive_ns = if optimizer_step == 0 {
        Some(0)
    } else {
        timing
            .filter(|wall| wall.training.measured_from_step == 0)
            .map(|wall| wall.training.forward_backward_ns + wall.training.optimizer_ns)
    };
    let (goodput, goodput_unavailable) = match (active_ns, productive_ns) {
        (None, _) => (None, Some(GoodputUnavailable::UnverifiedAttempts)),
        (Some(0), _) => (None, Some(GoodputUnavailable::NoActivity)),
        (Some(_), None) => (None, Some(GoodputUnavailable::UnverifiedProductiveWork)),
        (Some(active), Some(productive)) => (Some(productive as f64 / active as f64), None),
    };
    let positive_window = active_ns.filter(|&active| active > 0);
    let attribution_coverage = positive_window.map(|active| classified_ns as f64 / active as f64);
    let valid_tokens_per_second = positive_window
        .zip(valid_tokens)
        .map(|(active, tokens)| tokens as f64 / Duration::from_nanos(active).as_secs_f64());
    // The pretrain worker currently admits CPU only. Requested GPU dtype is not evidence.
    let mfu = efficiency::mfu(
        estimated_model_flops,
        Duration::from_nanos(active_ns.unwrap_or_default()),
        ComputeMode::Cpu,
    );
    Ok(GoodputReport {
        run_id,
        checkpoint_id,
        optimizer_step,
        valid_tokens,
        estimated_model_flops,
        reservations,
        timed_reservations,
        known_active_ns,
        active_ns,
        timing: timing.map(WallBreakdown::from),
        classified_ns,
        unclassified_ns,
        attribution_coverage,
        goodput,
        goodput_unavailable,
        valid_tokens_per_second,
        mfu,
    })
}

type CheckpointCut = (
    Option<Uuid>,
    u64,
    Option<u64>,
    Option<f64>,
    Option<CheckpointWallTime>,
);

fn checkpoint_cut(run_id: Uuid, head: CheckpointRecord) -> ApiResult<CheckpointCut> {
    if !head.verified || head.run_id != run_id {
        return Err(ApiError::conflict(
            "unverified_checkpoint",
            "The current run checkpoint is not verified for this run",
        ));
    }
    let step = head.optimizer_step;
    let work = head
        .metrics_json
        .get("committed_training")
        .filter(|value| !value.is_null())
        .map(CommittedTraining::deserialize)
        .transpose()
        .map_err(|_| timing_conflict())?;
    let timing = head
        .metrics_json
        .get("goodput_timing")
        .map(CheckpointWallTime::deserialize)
        .transpose()
        .map_err(|_| timing_conflict())?;
    if work.is_some_and(|work| {
        work.valid_tokens.get() < step
            || (step == 0 && work.valid_tokens.get() != 0)
            || !work.estimated_model_flops.is_finite()
            || work.estimated_model_flops < 0.0
    }) || timing.is_some_and(|wall| {
        let t = wall.training;
        t.measured_from_step > step
            || (t.measured_from_step == step && (t.forward_backward_ns != 0 || t.optimizer_ns != 0))
            || t.muon_orthogonalization_ns > t.optimizer_ns
    }) {
        return Err(timing_conflict());
    }
    let tokens = work
        .map(|work| work.valid_tokens.get())
        .or((step == 0).then_some(0));
    let flops = work
        .map(|work| work.estimated_model_flops)
        .or((step == 0).then_some(0.0));
    Ok((Some(head.id), step, tokens, flops, timing))
}

fn timing_conflict() -> ApiError {
    ApiError::conflict(
        "inconsistent_goodput_evidence",
        "Checkpoint progress and supervised run timing cannot be reconciled",
    )
}
