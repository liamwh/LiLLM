use jiff::Timestamp;
use serde_json::Value;
use sqlx::{Row, SqliteConnection, sqlite::SqliteRow};
use uuid::Uuid;

use super::types::*;
use crate::energy::EnergySourceKind;

pub(super) async fn status(conn: &mut SqliteConnection) -> Result<LedgerStatus, LedgerError> {
    let row = sqlx::query!(
        "SELECT cap_micro_eur, planned_micro_eur, charged_micro_eur, held_micro_eur,
         locked_micro_eur, pending_unreconciled, revision, migration_blocked, fixture,
         locked_reserve_micro_eur FROM energy_config JOIN energy_state USING (id) WHERE id = 1",
    )
    .fetch_one(conn)
    .await?;
    let mut state = LedgerStatus {
        cap_micro_eur: row.cap_micro_eur,
        planned_micro_eur: row.planned_micro_eur,
        charged_micro_eur: row.charged_micro_eur,
        held_micro_eur: row.held_micro_eur,
        locked_reserve_micro_eur: row.locked_micro_eur,
        pending_unreconciled: unsigned(row.pending_unreconciled)?,
        revision: u32::try_from(row.revision).map_err(|_| LedgerError::CorruptState)?,
        migration_blocked: row.migration_blocked != 0,
        is_fixture: row.fixture != 0,
        budget_remaining_micro_eur: 0,
    };
    if !state.migration_blocked {
        let (cap, planned, locked) = match state.revision {
            1 => (10_000_000, 8_000_000, 2_000_000),
            2 => (
                PROJECT_CAP_MICRO_EUR,
                PLANNED_MICRO_EUR,
                LOCKED_RESERVE_MICRO_EUR,
            ),
            _ => return Err(LedgerError::CorruptState),
        };
        let free = i128::from(cap)
            - i128::from(state.charged_micro_eur)
            - i128::from(state.held_micro_eur)
            - i128::from(state.locked_reserve_micro_eur);
        if free < 0
            || state.cap_micro_eur != cap
            || row.locked_reserve_micro_eur != locked
            || row.planned_micro_eur != planned
            || state.locked_reserve_micro_eur > locked
        {
            return Err(LedgerError::CorruptState);
        }
        state.planned_micro_eur = cap - state.locked_reserve_micro_eur;
        state.budget_remaining_micro_eur =
            i64::try_from(free).map_err(|_| LedgerError::CorruptState)?;
    }
    Ok(state)
}

pub(super) fn timestamp(row: &SqliteRow, column: &str) -> Result<Timestamp, LedgerError> {
    parse(row.try_get(column)?)
}

fn parse<T: std::str::FromStr>(value: &str) -> Result<T, LedgerError> {
    value.parse().map_err(|_| LedgerError::CorruptState)
}

fn optional<T: std::str::FromStr>(row: &SqliteRow, column: &str) -> Result<Option<T>, LedgerError> {
    row.try_get::<Option<&str>, _>(column)?
        .map(parse)
        .transpose()
}

pub(super) fn read_approval(row: &SqliteRow) -> Result<Approval, LedgerError> {
    let kind = match row.try_get::<&str, _>("source_kind")? {
        "wall_meter_feed" => EnergySourceKind::WallMeterFeed,
        "conservative_bound" => EnergySourceKind::ConservativeBound,
        "fixture_fake" => EnergySourceKind::FixtureFake,
        _ => return Err(LedgerError::CorruptState),
    };
    Ok(Approval {
        id: parse(row.try_get("id")?)?,
        terms: NewApproval {
            source_kind: kind,
            tariff_micro_eur_per_kwh: row.try_get("tariff_micro_eur_per_kwh")?,
            bound_watts_milli: row
                .try_get::<Option<i64>, _>("bound_watts_milli")?
                .map(unsigned)
                .transpose()?,
            approved_by: Owner::new(row.try_get::<String, _>("approved_by")?)?,
            provenance: parse(row.try_get("provenance")?)?,
            valid_from: timestamp(row, "valid_from")?,
            valid_until: timestamp(row, "valid_until")?,
            allow_reserve: row.try_get("allow_reserve")?,
            is_fixture: row.try_get("fixture")?,
        },
        revoked_at: optional(row, "revoked_at")?,
    })
}

pub(super) async fn approval(
    conn: &mut SqliteConnection,
    id: ApprovalId,
) -> Result<Option<Approval>, LedgerError> {
    let row = sqlx::query("SELECT * FROM energy_approvals WHERE id = ?1")
        .bind(id.to_string())
        .fetch_optional(conn)
        .await?;
    row.as_ref().map(read_approval).transpose()
}

pub(super) fn check_fixture(state: &LedgerStatus, fixture: bool) -> Result<(), LedgerError> {
    if state.is_fixture != fixture {
        return Err(LedgerError::FixtureIsolation);
    }
    Ok(())
}

pub(super) async fn reservation(
    conn: &mut SqliteConnection,
    id: ReservationId,
) -> Result<Reservation, LedgerError> {
    let row = sqlx::query("SELECT * FROM energy_reservations WHERE id = ?1")
        .bind(id.to_string())
        .fetch_optional(&mut *conn)
        .await?
        .ok_or(LedgerError::ReservationNotFound(id))?;
    let approval = approval(conn, parse(row.try_get("approval_id")?)?)
        .await?
        .ok_or(LedgerError::CorruptState)?;
    if row.try_get::<bool, _>("fixture")? != approval.terms.is_fixture {
        return Err(LedgerError::FixtureIsolation);
    }
    let status = match row.try_get::<&str, _>("status")? {
        "held" => ReservationStatus::Held,
        "reconciling" => ReservationStatus::Reconciling,
        "released" => ReservationStatus::Released,
        _ => return Err(LedgerError::CorruptState),
    };
    Ok(Reservation {
        id,
        job_id: parse(row.try_get("job_id")?)?,
        run_id: optional(&row, "run_id")?,
        approval,
        reserved_at: timestamp(&row, "reserved_at")?,
        max_micro_eur: row.try_get("max_micro_eur")?,
        remaining_micro_eur: row.try_get("remaining_micro_eur")?,
        shutdown_margin_micro_eur: row.try_get("shutdown_margin_micro_eur")?,
        status,
        last_end_utc: optional(&row, "last_end_utc")?,
        finalized: row.try_get("finalized")?,
        baseline_joules: row
            .try_get::<Option<i64>, _>("baseline_joules")?
            .map(unsigned)
            .transpose()?,
        unbooked_micro_eur: row.try_get("unbooked_micro_eur")?,
        released_micro_eur: row.try_get("released_micro_eur")?,
    })
}

pub(super) async fn reservation_for_job(
    conn: &mut SqliteConnection,
    job_id: Uuid,
) -> Result<Reservation, LedgerError> {
    let id: String = sqlx::query_scalar("SELECT id FROM energy_reservations WHERE job_id = ?1")
        .bind(job_id.to_string())
        .fetch_optional(&mut *conn)
        .await?
        .ok_or(LedgerError::ReservationNotFound(job_id))?;
    reservation(conn, parse(&id)?).await
}

impl EntryReason {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Reservation => "reservation",
            Self::Charge => "charge",
            Self::Release => "release",
            Self::Correction => "correction",
            Self::OwnerExternal => "owner_external",
            Self::Reconcile => "reconcile",
            Self::ReserveRelease => "reserve_release",
            Self::Migration => "migration",
        }
    }
}

impl ReconciliationStatus {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Pending => "pending",
            Self::Reconciled => "reconciled",
        }
    }
}

pub(super) fn read_entry(row: &SqliteRow) -> Result<LedgerEntry, LedgerError> {
    let reason = match row.try_get::<&str, _>("reason")? {
        "reservation" => EntryReason::Reservation,
        "charge" => EntryReason::Charge,
        "release" => EntryReason::Release,
        "correction" => EntryReason::Correction,
        "owner_external" => EntryReason::OwnerExternal,
        "reconcile" => EntryReason::Reconcile,
        "reserve_release" => EntryReason::ReserveRelease,
        "migration" => EntryReason::Migration,
        _ => return Err(LedgerError::CorruptState),
    };
    let reconciliation_status = match row.try_get::<&str, _>("reconciliation_status")? {
        "ok" => ReconciliationStatus::Ok,
        "pending" => ReconciliationStatus::Pending,
        "reconciled" => ReconciliationStatus::Reconciled,
        _ => return Err(LedgerError::CorruptState),
    };
    Ok(LedgerEntry {
        sequence: row.try_get("seq")?,
        id: parse(row.try_get("id")?)?,
        job_id: optional(row, "job_id")?,
        run_id: optional(row, "run_id")?,
        reservation_id: optional(row, "reservation_id")?,
        source_kind: row.try_get("source_kind")?,
        start_utc: timestamp(row, "start_utc")?,
        end_utc: timestamp(row, "end_utc")?,
        elapsed_ms: unsigned(row.try_get("elapsed_ms")?)?,
        energy_joules: row
            .try_get::<Option<i64>, _>("energy_joules")?
            .map(unsigned)
            .transpose()?,
        cost_micro_eur: row.try_get("cost_micro_eur")?,
        tariff_micro_eur_per_kwh: row.try_get("tariff_micro_eur_per_kwh")?,
        is_estimate: row.try_get("is_estimate")?,
        is_bound: row.try_get("is_bound")?,
        reason,
        provenance: parse::<Value>(row.try_get("provenance")?)?,
        reconciliation_status,
        fixture: row.try_get("fixture")?,
    })
}

pub(super) fn point_entry(
    reason: EntryReason,
    at: Timestamp,
    reservation: Option<&Reservation>,
    fixture: bool,
    provenance: Value,
) -> LedgerEntry {
    LedgerEntry {
        sequence: 0,
        id: Uuid::now_v7(),
        job_id: reservation.map(|r| r.job_id),
        run_id: reservation.and_then(|r| r.run_id),
        reservation_id: reservation.map(|r| r.id),
        source_kind: reservation.map(|r| r.approval.terms.source_kind.as_str().to_owned()),
        start_utc: at,
        end_utc: at,
        elapsed_ms: 0,
        energy_joules: None,
        cost_micro_eur: 0,
        tariff_micro_eur_per_kwh: reservation.map(|r| r.approval.terms.tariff_micro_eur_per_kwh),
        is_estimate: false,
        is_bound: false,
        reason,
        provenance,
        reconciliation_status: ReconciliationStatus::Ok,
        fixture,
    }
}

pub(super) async fn append(
    conn: &mut SqliteConnection,
    entry: &LedgerEntry,
) -> Result<EntryId, LedgerError> {
    sqlx::query!(
        "INSERT INTO energy_entries (id, job_id, run_id, reservation_id, source_kind,
         start_utc, end_utc, elapsed_ms, energy_joules, cost_micro_eur, tariff_micro_eur_per_kwh,
         is_estimate, is_bound, reason, provenance, reconciliation_status, fixture)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)",
        entry.id.to_string(),
        entry.job_id.map(|id| id.to_string()),
        entry.run_id.map(|id| id.to_string()),
        entry.reservation_id.map(|id| id.to_string()),
        entry.source_kind.as_deref(),
        entry.start_utc.to_string(),
        entry.end_utc.to_string(),
        sqlite_u64(entry.elapsed_ms)?,
        entry.energy_joules.map(sqlite_u64).transpose()?,
        entry.cost_micro_eur,
        entry.tariff_micro_eur_per_kwh,
        entry.is_estimate,
        entry.is_bound,
        entry.reason.as_str(),
        entry.provenance.to_string(),
        entry.reconciliation_status.as_str(),
        entry.fixture,
    )
    .execute(conn)
    .await?;
    Ok(entry.id)
}

pub(super) fn sqlite_u64(value: u64) -> Result<i64, LedgerError> {
    i64::try_from(value).map_err(|_| LedgerError::Invalid("value exceeds SQLite integer range"))
}

fn unsigned(value: i64) -> Result<u64, LedgerError> {
    u64::try_from(value).map_err(|_| LedgerError::CorruptState)
}
