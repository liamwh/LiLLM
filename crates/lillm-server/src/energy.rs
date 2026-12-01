use std::io::{self, Write};

use axum::Json;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use jiff::Timestamp;
use lillm_telemetry::energy::EnergySourceKind;
use lillm_telemetry::ledger::{
    Approval, EntryReason, ExternalAmount, ExternalEntry, LedgerEntry, LedgerError, LedgerStatus,
    NewApproval, Owner, Page, ReconciliationStatus,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use utoipa::{IntoParams, ToSchema};
use uuid::Uuid;

use crate::errors::{ApiError, ApiResult, ErrorBody, Input, Params};
use crate::wire::redact;

#[derive(Serialize, ToSchema)]
pub(crate) struct EnergyStatus {
    schema_version: u32,
    cap_micro_eur: i64,
    planned_micro_eur: i64,
    charged_micro_eur: i64,
    held_micro_eur: i64,
    locked_reserve_micro_eur: i64,
    budget_remaining_micro_eur: i64,
    pending_unreconciled: u64,
    revision: u32,
    migration_blocked: bool,
    is_fixture: bool,
    approval: Option<ApprovalView>,
    /// A worker has to verify a live source before executing; approval alone does not establish health.
    source_healthy: Option<bool>,
    owner_controls_enabled: bool,
}

#[utoipa::path(get, path = "/energy", responses((status = 200, body = EnergyStatus)))]
pub(crate) async fn status(State(state): State<crate::State>) -> ApiResult<Json<EnergyStatus>> {
    let LedgerStatus {
        cap_micro_eur,
        planned_micro_eur,
        charged_micro_eur,
        held_micro_eur,
        locked_reserve_micro_eur,
        budget_remaining_micro_eur,
        pending_unreconciled,
        revision,
        migration_blocked,
        is_fixture,
    } = state.ledger.status().await?;
    Ok(Json(EnergyStatus {
        schema_version: 1,
        cap_micro_eur,
        planned_micro_eur,
        charged_micro_eur,
        held_micro_eur,
        locked_reserve_micro_eur,
        budget_remaining_micro_eur,
        pending_unreconciled,
        revision,
        migration_blocked,
        is_fixture,
        approval: state
            .ledger
            .active_approval(Timestamp::now())
            .await?
            .map(Into::into),
        source_healthy: None,
        owner_controls_enabled: state.owner.is_some(),
    }))
}

#[derive(Deserialize, IntoParams)]
#[into_params(parameter_in = Query)]
#[serde(deny_unknown_fields)]
pub(crate) struct LedgerQuery {
    after: Option<i64>,
    limit: Option<u32>,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct LedgerPage {
    items: Vec<LedgerItem>,
    next_after: Option<i64>,
    limit: u32,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct LedgerItem {
    sequence: i64,
    id: Uuid,
    job_id: Option<Uuid>,
    run_id: Option<Uuid>,
    reservation_id: Option<Uuid>,
    source_kind: Option<String>,
    #[schema(value_type = String)]
    start_utc: Timestamp,
    #[schema(value_type = String)]
    end_utc: Timestamp,
    elapsed_ms: u64,
    energy_joules: Option<u64>,
    cost_micro_eur: i64,
    tariff_micro_eur_per_kwh: Option<i64>,
    is_estimate: bool,
    is_bound: bool,
    #[schema(value_type = LedgerReason)]
    reason: EntryReason,
    provenance: Value,
    #[schema(value_type = Reconciliation)]
    reconciliation_status: ReconciliationStatus,
    fixture: bool,
}

#[derive(ToSchema)]
#[serde(rename_all = "snake_case")]
#[allow(dead_code)]
enum LedgerReason {
    Reservation,
    Charge,
    Release,
    Correction,
    OwnerExternal,
    Reconcile,
    ReserveRelease,
    Migration,
}

#[derive(ToSchema)]
#[serde(rename_all = "snake_case")]
#[allow(dead_code)]
enum Reconciliation {
    Ok,
    Pending,
    Reconciled,
}

impl From<LedgerEntry> for LedgerItem {
    fn from(entry: LedgerEntry) -> Self {
        Self {
            sequence: entry.sequence,
            id: entry.id,
            job_id: entry.job_id,
            run_id: entry.run_id,
            reservation_id: entry.reservation_id,
            source_kind: entry.source_kind,
            start_utc: entry.start_utc,
            end_utc: entry.end_utc,
            elapsed_ms: entry.elapsed_ms,
            energy_joules: entry.energy_joules,
            cost_micro_eur: entry.cost_micro_eur,
            tariff_micro_eur_per_kwh: entry.tariff_micro_eur_per_kwh,
            is_estimate: entry.is_estimate,
            is_bound: entry.is_bound,
            reason: entry.reason,
            provenance: redact(entry.provenance),
            reconciliation_status: entry.reconciliation_status,
            fixture: entry.fixture,
        }
    }
}

#[utoipa::path(get, path = "/energy/ledger", params(LedgerQuery),
    responses((status = 200, body = LedgerPage), (status = 422, body = ErrorBody)))]
pub(crate) async fn history(
    State(state): State<crate::State>,
    Params(query): Params<LedgerQuery>,
) -> ApiResult<Json<LedgerPage>> {
    let limit = query.limit.unwrap_or(100);
    if !(1..=500).contains(&limit) {
        return Err(ApiError::invalid(
            "Ledger page limit must be within 1 to 500",
        ));
    }
    let items = state
        .ledger
        .history(Page {
            after: query.after.unwrap_or(0),
            limit,
        })
        .await?;
    let next_after = items.last().map(|entry| entry.sequence);
    Ok(Json(LedgerPage {
        items: items.into_iter().map(Into::into).collect(),
        next_after,
        limit,
    }))
}

// The full operator CSV includes evidence deliberately omitted from public read DTOs.
// Restrict it to explicit owner access, and cap work and output independently of history length.
struct CsvBuffer(Vec<u8>);
impl Write for CsvBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.0.len() + bytes.len() > 2 * 1024 * 1024 {
            return Err(io::Error::from(io::ErrorKind::FileTooLarge));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[utoipa::path(get, path = "/energy/ledger.csv", responses(
    (status = 200, content_type = "text/csv", description = "Owner's bounded audit snapshot"),
    (status = 403, body = ErrorBody), (status = 409, body = ErrorBody)))]
pub(crate) async fn csv(State(state): State<crate::State>) -> ApiResult<Response> {
    owner(&state)?;
    let mut buffer = CsvBuffer(Vec::new());
    if let Err(error) = state.ledger.export_csv(&mut buffer).await {
        let too_large = match &error {
            LedgerError::Io(error) => error.kind() == io::ErrorKind::FileTooLarge,
            LedgerError::Csv(error) => {
                matches!(error.kind(), ::csv::ErrorKind::Io(error) if error.kind() == io::ErrorKind::FileTooLarge)
            }
            _ => false,
        };
        if too_large {
            return Err(ApiError::conflict(
                "csv_limit",
                "CSV exceeds the 2 MiB HTTP export limit; use the local ledger export",
            ));
        }
        return Err(error.into());
    }
    Ok((
        [
            (header::CONTENT_TYPE, "text/csv; charset=utf-8"),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=\"ledger.csv\"",
            ),
        ],
        buffer.0,
    )
        .into_response())
}

fn owner(state: &crate::State) -> ApiResult<Owner> {
    state.owner.clone().ok_or_else(|| {
        ApiError::new(
            StatusCode::FORBIDDEN,
            "owner_required",
            "Owner access is not configured for HTTP",
        )
    })
}

#[derive(Serialize, Deserialize, ToSchema, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum SourceKind {
    WallMeterFeed,
    ConservativeBound,
    FixtureFake,
    Unavailable,
}

impl From<EnergySourceKind> for SourceKind {
    fn from(source: EnergySourceKind) -> Self {
        match source {
            EnergySourceKind::WallMeterFeed => Self::WallMeterFeed,
            EnergySourceKind::ConservativeBound => Self::ConservativeBound,
            EnergySourceKind::FixtureFake => Self::FixtureFake,
            EnergySourceKind::Unavailable => Self::Unavailable,
        }
    }
}

#[derive(Serialize, ToSchema)]
pub(crate) struct ApprovalView {
    id: Uuid,
    source_kind: SourceKind,
    tariff_micro_eur_per_kwh: i64,
    bound_watts_milli: Option<u64>,
    #[schema(value_type = String)]
    valid_from: Timestamp,
    #[schema(value_type = String)]
    valid_until: Timestamp,
    allow_reserve: bool,
    is_fixture: bool,
}

impl From<Approval> for ApprovalView {
    fn from(approval: Approval) -> Self {
        let terms = approval.terms;
        Self {
            id: approval.id,
            source_kind: terms.source_kind.into(),
            tariff_micro_eur_per_kwh: terms.tariff_micro_eur_per_kwh,
            bound_watts_milli: terms.bound_watts_milli,
            valid_from: terms.valid_from,
            valid_until: terms.valid_until,
            allow_reserve: terms.allow_reserve,
            is_fixture: terms.is_fixture,
        }
    }
}

#[utoipa::path(get, path = "/energy/approval", responses((status = 200, body = Option<ApprovalView>)))]
pub(crate) async fn approval(
    State(state): State<crate::State>,
) -> ApiResult<Json<Option<ApprovalView>>> {
    Ok(Json(
        state
            .ledger
            .active_approval(Timestamp::now())
            .await?
            .map(Into::into),
    ))
}

#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Approve {
    source_kind: SourceKind,
    tariff_micro_eur_per_kwh: i64,
    bound_watts_milli: Option<u64>,
    #[schema(value_type = String)]
    valid_from: Timestamp,
    #[schema(value_type = String)]
    valid_until: Timestamp,
    allow_reserve: bool,
    provenance: Value,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct Created {
    id: Uuid,
}

#[utoipa::path(post, path = "/energy/approval", request_body = Approve,
    responses((status = 201, body = Created), (status = 403, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn approve(
    State(state): State<crate::State>,
    Input(input): Input<Approve>,
) -> ApiResult<(StatusCode, Json<Created>)> {
    let approved_by = owner(&state)?;
    let source_kind = match input.source_kind {
        SourceKind::WallMeterFeed => EnergySourceKind::WallMeterFeed,
        SourceKind::ConservativeBound => EnergySourceKind::ConservativeBound,
        _ => {
            return Err(ApiError::invalid(
                "Only wall meter and conservative bound approvals are allowed through HTTP",
            ));
        }
    };
    let id = state
        .ledger
        .record_approval(NewApproval {
            source_kind,
            tariff_micro_eur_per_kwh: input.tariff_micro_eur_per_kwh,
            bound_watts_milli: input.bound_watts_milli,
            approved_by,
            provenance: input.provenance,
            valid_from: input.valid_from,
            valid_until: input.valid_until,
            allow_reserve: input.allow_reserve,
            is_fixture: false,
        })
        .await?;
    Ok((StatusCode::CREATED, Json(Created { id })))
}

#[derive(Deserialize, ToSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Amount {
    Cost {
        cost_micro_eur: i64,
    },
    Energy {
        joules: u64,
        tariff_micro_eur_per_kwh: i64,
    },
}

#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct External {
    #[schema(value_type = String)]
    start_utc: Timestamp,
    #[schema(value_type = String)]
    end_utc: Timestamp,
    elapsed_ms: u64,
    amount: Amount,
    is_estimate: bool,
    provenance: Value,
}

#[utoipa::path(post, path = "/energy/external", request_body = External,
    responses((status = 201, body = Created), (status = 403, body = ErrorBody), (status = 409, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn external(
    State(state): State<crate::State>,
    Input(input): Input<External>,
) -> ApiResult<(StatusCode, Json<Created>)> {
    let by = owner(&state)?;
    let amount = match input.amount {
        Amount::Cost { cost_micro_eur } => ExternalAmount::Cost(cost_micro_eur),
        Amount::Energy {
            joules,
            tariff_micro_eur_per_kwh,
        } => ExternalAmount::Energy {
            joules,
            tariff_micro_eur_per_kwh,
        },
    };
    let id = state
        .ledger
        .add_external_entry(ExternalEntry {
            by,
            start_utc: input.start_utc,
            end_utc: input.end_utc,
            elapsed_ms: input.elapsed_ms,
            amount,
            is_estimate: input.is_estimate,
            provenance: input.provenance,
        })
        .await?;
    Ok((StatusCode::CREATED, Json(Created { id })))
}

#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct Release {
    amount_micro_eur: i64,
    reason: String,
    confirm: bool,
}

#[derive(Serialize, ToSchema)]
pub(crate) struct Released {
    id: Uuid,
    entry_id: Uuid,
    amount_micro_eur: i64,
    #[schema(value_type = String)]
    released_at: Timestamp,
}

#[utoipa::path(post, path = "/energy/reserve/release", request_body = Release,
    responses((status = 201, body = Released), (status = 403, body = ErrorBody), (status = 409, body = ErrorBody), (status = 422, body = ErrorBody)))]
pub(crate) async fn release(
    State(state): State<crate::State>,
    Input(input): Input<Release>,
) -> ApiResult<(StatusCode, Json<Released>)> {
    let by = owner(&state)?;
    if !input.confirm || input.reason.len() > 1024 {
        return Err(ApiError::invalid(
            "Explicit confirmation and a bounded rationale are required",
        ));
    }
    let decision = state
        .ledger
        .release_reserve(input.amount_micro_eur, &input.reason, by)
        .await?;
    Ok((
        StatusCode::CREATED,
        Json(Released {
            id: decision.id,
            entry_id: decision.entry_id,
            amount_micro_eur: decision.amount_micro_eur,
            released_at: decision.released_at,
        }),
    ))
}
