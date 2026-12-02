use std::time::Duration;

use sqlx::{Sqlite, SqlitePool, Transaction};
use uuid::Uuid;

use super::{EntryId, Ledger, LedgerError, ReservationId, sqlite_u64};

/// The exact canonical validation event acknowledged by the supervisor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidationBoundary {
    /// Inclusive position within this attempt's metrics stream.
    pub sequence: u64,
    /// Completed optimiser updates at this boundary.
    pub optimizer_step: u64,
    /// SHA-256 of the entire canonical event line, including the newline.
    pub event_sha256: [u8; 32],
}

/// Cumulative booked resources under one verified whole-host bound and tariff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedBound {
    /// Owner-approved power bound in milliwatts.
    pub watts_milli: u64,
    /// Applicable tariff in micro-euros per kWh.
    pub tariff_micro_eur_per_kwh: i64,
    /// Whole-host joules charged as a bound, not a physical measurement.
    pub joules: u64,
    /// Exact booked cost, without allocating fractions of larger charges.
    pub cost_micro_eur: i64,
}

/// A durable supervisor cut, pinned to a canonical validation event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidationReceipt {
    /// Validated metrics boundary (sequence, optimiser step, raw event digest).
    pub boundary: ValidationBoundary,
    /// Job to which the supervisor's reservation belonged.
    pub job_id: Uuid,
    /// Reservation that owns the cut.
    pub reservation_id: ReservationId,
    /// Contemporaneous ledger charge, only for compatible whole-host bounds.
    pub charge_entry_id: Option<EntryId>,
    /// Monotonic active time across this and previous attempts; absent for gaps.
    pub elapsed_ms: Option<u64>,
    /// Fully covered and consistently bounded charged resources, if present.
    pub bound: Option<VerifiedBound>,
}

impl Ledger {
    /// Persist the whole attempt's monotonic active time after proving shutdown.
    /// Do not call for a recovered attempt whose original stop cut is unknown.
    pub async fn record_attempt_time(
        &self,
        id: ReservationId,
        attempt: Uuid,
        active: Duration,
    ) -> Result<(), LedgerError> {
        let active = duration_ns(active)?;
        let (mut tx, _) = self.begin_write().await?;
        let id = id.to_string();
        let attempt = attempt.to_string();
        let old: Option<(String, i64)> = sqlx::query_as(
            "SELECT attempt_id, active_ns FROM energy_attempt_times WHERE reservation_id = ?1",
        )
        .bind(&id)
        .fetch_optional(&mut *tx)
        .await?;
        match old {
            Some((old_attempt, value)) if old_attempt == attempt && value == active => {}
            Some(_) => return Err(LedgerError::Invalid("attempt time changed on retry")),
            None => {
                sqlx::query(
                    "INSERT INTO energy_attempt_times (reservation_id, attempt_id, active_ns)
                     VALUES (?1, ?2, ?3)",
                )
                .bind(&id)
                .bind(attempt)
                .bind(active)
                .execute(&mut *tx)
                .await?;
            }
        }
        tx.commit().await?;
        Ok(())
    }

    /// Seal a boundary while the supervised child is paused. The optional
    /// charge must be the one sampled and booked at this cut, not another
    /// entry selected by a timestamp. The receipt pins any prior-attempt
    /// totals seen here, so later shutdown, resumes and reconciliation cannot
    /// rewrite an older crossing.
    pub async fn record_validation_receipt(
        &self,
        reservation: ReservationId,
        attempt: Uuid,
        boundary: ValidationBoundary,
        active: Duration,
        bound_charge: Option<EntryId>,
    ) -> Result<(), LedgerError> {
        let active = duration_ns(active)?;
        let (mut tx, _) = self.begin_write().await?;
        let reservation = reservation.to_string();
        let attempt = attempt.to_string();
        let run: String = sqlx::query_scalar(
            "SELECT r.run_id FROM energy_reservations r JOIN jobs j ON j.id = r.job_id
             WHERE r.id = ?1 AND r.run_id = j.run_id AND j.kind IN ('pretrain', 'dpo', 'grpo')
               AND j.status IN ('running', 'cancel_requested')
               AND json_extract(j.progress_json, '$.attempt_id') = ?2",
        )
        .bind(&reservation)
        .bind(&attempt)
        .fetch_optional(&mut *tx)
        .await?
        .ok_or(LedgerError::Invalid(
            "validation receipt does not belong to a live comparable training attempt",
        ))?;
        let sequence = sqlite_u64(boundary.sequence)?;
        let step = sqlite_u64(boundary.optimizer_step)?;
        let existing: Option<(i64, Vec<u8>, String)> = sqlx::query_as(
            "SELECT optimizer_step, event_sha256, reservation_id FROM energy_validation_receipts
             WHERE run_id = ?1 AND attempt_id = ?2 AND sequence = ?3",
        )
        .bind(&run)
        .bind(&attempt)
        .bind(sequence)
        .fetch_optional(&mut *tx)
        .await?;
        if let Some((old_step, old_digest, old_reservation)) = existing {
            if old_step != step
                || old_digest != boundary.event_sha256
                || old_reservation != reservation
            {
                return Err(LedgerError::Invalid("validation receipt changed on retry"));
            }
            tx.commit().await?;
            return Ok(());
        }
        let elapsed_ms = elapsed_ms(&mut tx, &run, &reservation, active).await?;
        let charge = bound_charge.map(|id| id.to_string());
        let bound = match &charge {
            Some(charge) => bound_totals(&mut tx, &run, &reservation, charge).await?,
            None => None,
        };
        sqlx::query(
            "INSERT INTO energy_validation_receipts
             (run_id, attempt_id, sequence, optimizer_step, event_sha256, reservation_id,
              elapsed_ms, charge_entry_id, bound_watts_milli, tariff_micro_eur_per_kwh,
              wall_joules, cost_micro_eur)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        )
        .bind(run)
        .bind(attempt)
        .bind(sequence)
        .bind(step)
        .bind(boundary.event_sha256.as_slice())
        .bind(reservation)
        .bind(elapsed_ms)
        .bind(charge.filter(|_| bound.is_some()))
        .bind(bound.map(|(watts, _, _, _)| watts))
        .bind(bound.map(|(_, tariff, _, _)| tariff))
        .bind(bound.map(|(_, _, joules, _)| joules))
        .bind(bound.map(|(_, _, _, cost)| cost))
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }
}

// Reservation admission order is ledger sequence, never IDs or UTC. Include
// failed attempts outside the surviving checkpoint chain. Jobs with no
// reservation never received permission to launch and contribute nothing.
macro_rules! run_reservations {
    ($tail:literal) => {
        concat!(
            "WITH origin AS (
                SELECT e.seq, j.kind FROM energy_entries e
                JOIN energy_reservations r ON r.id = e.reservation_id
                JOIN jobs j ON j.id = r.job_id
                WHERE e.reservation_id = ?2 AND e.reason = 'reservation'
             ), previous AS (
                SELECT r.id, r.status, r.finalized FROM energy_reservations r
                JOIN jobs j ON j.id = r.job_id
                JOIN energy_entries e ON e.reservation_id = r.id AND e.reason = 'reservation'
                WHERE r.run_id = ?1 AND j.kind = (SELECT kind FROM origin) AND e.seq < (SELECT seq FROM origin)
             )",
            $tail
        )
    };
}

async fn elapsed_ms(
    tx: &mut Transaction<'_, Sqlite>,
    run: &str,
    reservation: &str,
    active: i64,
) -> Result<Option<i64>, LedgerError> {
    let (missing, prior): (bool, i64) = sqlx::query_as(run_reservations!(
        "
         SELECT count(p.id) != count(t.active_ns), coalesce(sum(t.active_ns), 0)
         FROM previous p LEFT JOIN energy_attempt_times t ON t.reservation_id = p.id"
    ))
    .bind(run)
    .bind(reservation)
    .fetch_one(&mut **tx)
    .await?;
    if missing {
        return Ok(None);
    }
    let ns = u64::try_from(prior.checked_add(active).ok_or(LedgerError::CorruptState)?)
        .map_err(|_| LedgerError::CorruptState)?;
    Ok(Some(sqlite_u64(ns.div_ceil(1_000_000))?))
}

async fn bound_totals(
    tx: &mut Transaction<'_, Sqlite>,
    run: &str,
    reservation: &str,
    charge: &str,
) -> Result<Option<(i64, i64, i64, i64)>, LedgerError> {
    let totals: Option<(i64, i64, i64, i64)> = sqlx::query_as(run_reservations!(
        ", cut AS (
             SELECT e.seq, a.bound_watts_milli AS watts, e.tariff_micro_eur_per_kwh AS tariff
             FROM energy_entries e JOIN energy_reservations r ON r.id = e.reservation_id
             JOIN energy_approvals a ON r.approval_id = a.id
             WHERE e.id = ?3 AND r.id = ?2 AND a.bound_watts_milli IS NOT NULL
               AND e.reason = 'charge' AND e.is_bound = 1 AND e.fixture = 0
               AND json_extract(e.provenance, '$.final_interval') = 0
               AND json_extract(e.provenance, '$.measurement.source_kind') = 'conservative_bound'
         ), spending AS (
             SELECT a.bound_watts_milli AS watts, e.*
             FROM energy_entries e JOIN energy_reservations r ON r.id = e.reservation_id
             JOIN energy_approvals a ON r.approval_id = a.id
             WHERE (e.reservation_id = ?2 OR e.reservation_id IN (SELECT id FROM previous))
               AND e.seq <= (SELECT seq FROM cut)
               AND (e.reason = 'charge' OR (e.reason IN ('reconcile', 'correction')
                    AND (e.energy_joules IS NOT NULL OR e.cost_micro_eur != 0)))
         )
         SELECT c.watts, c.tariff, sum(s.energy_joules), sum(s.cost_micro_eur)
         FROM cut c CROSS JOIN spending s
         WHERE NOT EXISTS (
             SELECT 1 FROM previous p WHERE p.status != 'released' OR p.finalized != 1
               OR NOT EXISTS (SELECT 1 FROM spending f WHERE f.reservation_id = p.id
                   AND json_extract(f.provenance, '$.final_interval') = 1)
         )
         GROUP BY c.watts, c.tariff
         HAVING count(*) = count(CASE WHEN s.reason = 'charge' AND s.fixture = 0
             AND s.is_bound = 1 AND s.source_kind = 'conservative_bound'
             AND s.reconciliation_status = 'ok' AND s.energy_joules > 0
             AND s.cost_micro_eur = json_extract(s.provenance, '$.requested_cost_micro_eur')
             AND json_extract(s.provenance, '$.measurement.source_kind') = 'conservative_bound'
             AND s.watts = c.watts AND s.tariff_micro_eur_per_kwh = c.tariff THEN 1 END)"
    ))
    .bind(run)
    .bind(reservation)
    .bind(charge)
    .fetch_optional(&mut **tx)
    .await?;
    Ok(totals)
}

/// Read sealed receipts through the checkpoint's inclusive stream watermark
/// using the shared ledger database. No ledger state is changed by the query.
pub async fn validation_receipts(
    pool: &SqlitePool,
    run: Uuid,
    attempt: Uuid,
    watermark: u64,
    limit: u32,
) -> Result<Vec<ValidationReceipt>, LedgerError> {
    #[derive(sqlx::FromRow)]
    struct Row {
        sequence: i64,
        optimizer_step: i64,
        event_sha256: Vec<u8>,
        job_id: String,
        reservation_id: String,
        elapsed_ms: Option<i64>,
        charge_entry_id: Option<String>,
        bound_watts_milli: Option<i64>,
        tariff_micro_eur_per_kwh: Option<i64>,
        wall_joules: Option<i64>,
        cost_micro_eur: Option<i64>,
    }
    let rows = sqlx::query_as::<_, Row>(
        "SELECT v.*, r.job_id FROM energy_validation_receipts v
         JOIN energy_reservations r ON r.id = v.reservation_id
         WHERE v.run_id = ?1 AND v.attempt_id = ?2 AND v.sequence <= ?3
         ORDER BY v.sequence LIMIT ?4",
    )
    .bind(run.to_string())
    .bind(attempt.to_string())
    .bind(sqlite_u64(watermark)?)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    let unsigned = |value| u64::try_from(value).map_err(|_| LedgerError::CorruptState);
    let uuid = |value: &str| Uuid::parse_str(value).map_err(|_| LedgerError::CorruptState);
    rows.into_iter()
        .map(|r| {
            let bound = match (
                r.bound_watts_milli,
                r.tariff_micro_eur_per_kwh,
                r.wall_joules,
                r.cost_micro_eur,
            ) {
                (Some(watts), Some(tariff), Some(joules), Some(cost)) => Some(VerifiedBound {
                    watts_milli: unsigned(watts)?,
                    tariff_micro_eur_per_kwh: tariff,
                    joules: unsigned(joules)?,
                    cost_micro_eur: cost,
                }),
                (None, None, None, None) => None,
                _ => return Err(LedgerError::CorruptState),
            };
            Ok(ValidationReceipt {
                boundary: ValidationBoundary {
                    sequence: unsigned(r.sequence)?,
                    optimizer_step: unsigned(r.optimizer_step)?,
                    event_sha256: r
                        .event_sha256
                        .try_into()
                        .map_err(|_| LedgerError::CorruptState)?,
                },
                job_id: uuid(&r.job_id)?,
                reservation_id: uuid(&r.reservation_id)?,
                elapsed_ms: r.elapsed_ms.map(unsigned).transpose()?,
                charge_entry_id: r.charge_entry_id.as_deref().map(uuid).transpose()?,
                bound,
            })
        })
        .collect()
}

fn duration_ns(active: Duration) -> Result<i64, LedgerError> {
    i64::try_from(active.as_nanos())
        .map_err(|_| LedgerError::Invalid("active duration out of range"))
}
