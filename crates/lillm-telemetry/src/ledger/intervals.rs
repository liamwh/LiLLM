use jiff::Timestamp;
use serde_json::{Value, json};
use sqlx::{Sqlite, Transaction};
use uuid::Uuid;

use super::{
    Ledger, commit_checked, insert_reserve_release,
    storage::{self, append, check_fixture, point_entry},
    types::*,
};
use crate::energy::EnergySourceKind;

impl Ledger {
    // Anchors a session before execution and makes a pre-first-tick crash
    // recoverable without pretending the reservation itself read the meter.
    pub(crate) async fn record_baseline(
        &self,
        id: ReservationId,
        at: Timestamp,
        joules: u64,
    ) -> Result<(), LedgerError> {
        let (mut tx, state) = self.begin_write().await?;
        let r = storage::reservation(&mut tx, id).await?;
        check_fixture(&state, r.approval.terms.is_fixture)?;
        if r.status != ReservationStatus::Held || r.finalized {
            return Err(LedgerError::ReservationState);
        }
        if let Some(last) = r.last_end_utc {
            if last != at || r.baseline_joules != Some(joules) {
                return Err(LedgerError::Invalid(
                    "reservation already has an accounting cursor",
                ));
            }
        } else {
            sqlx::query!("UPDATE energy_reservations SET last_end_utc = ?2, baseline_joules = ?3 WHERE id = ?1",
                id.to_string(), at.to_string(), storage::sqlite_u64(joules)?,
            ).execute(&mut *tx).await?;
        }
        tx.commit().await?;
        Ok(())
    }

    /// Charges the next contiguous interval. Replaying the identical last interval
    /// returns its original entry without spending twice.
    pub async fn charge(
        &self,
        id: ReservationId,
        measurement: IntervalMeasurement,
    ) -> Result<ChargeOutcome, LedgerError> {
        let (mut tx, state) = self.begin_write().await?;
        let mut reservation = storage::reservation(&mut tx, id).await?;
        check_fixture(&state, reservation.approval.terms.is_fixture)?;
        let energy = PricedInterval::new(&reservation, measurement, None)?;
        if let Some(existing) = replay(&mut tx, &reservation, &energy, EntryReason::Charge).await? {
            tx.commit().await?;
            return Ok(energy.outcome(
                existing.id,
                existing.cost_micro_eur,
                &reservation,
                state.budget_remaining_micro_eur,
            ));
        }
        if reservation.status != ReservationStatus::Held || reservation.finalized {
            return Err(LedgerError::ReservationState);
        }
        energy.require_contiguous(&reservation)?;
        let (entry, booked) =
            book_interval(&mut tx, &state, &mut reservation, &energy, false).await?;
        let outcome = energy.outcome(
            entry,
            booked,
            &reservation,
            state.budget_remaining_micro_eur,
        );
        commit_checked(tx).await?;
        Ok(outcome)
    }

    /// Idempotently releases a job only after verified final accounting.
    pub async fn release(
        &self,
        id: ReservationId,
        reason: ReleaseReason,
        by: Actor,
    ) -> Result<ReleaseOutcome, LedgerError> {
        nonempty(by.identity(), "release actor")?;
        if let ReleaseReason::OwnerForced { reason } = &reason {
            if !matches!(&by, Actor::Owner(_)) {
                return Err(LedgerError::OwnerRequired);
            }
            nonempty(reason, "forced release reason")?;
        }
        let (mut tx, state) = self.begin_write().await?;
        let reservation = storage::reservation(&mut tx, id).await?;
        check_fixture(&state, reservation.approval.terms.is_fixture)?;
        let outcome = release_tx(&mut tx, &reservation, &reason, &by).await?;
        commit_checked(tx).await?;
        Ok(outcome)
    }

    /// Records a worker outage without releasing any reservation funds.
    pub async fn hold_for_reconciliation(
        &self,
        job_id: Uuid,
        note: &str,
    ) -> Result<(), LedgerError> {
        nonempty(note, "reconciliation note")?;
        let (mut tx, state) = self.begin_write().await?;
        let reservation = storage::reservation_for_job(&mut tx, job_id).await?;
        check_fixture(&state, reservation.approval.terms.is_fixture)?;
        if reservation.status != ReservationStatus::Held {
            tx.commit().await?;
            return Ok(());
        }
        sqlx::query!(
            "UPDATE energy_reservations SET status = 'reconciling' WHERE id = ?1",
            reservation.id.to_string()
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query!(
            "UPDATE energy_state SET pending_unreconciled = pending_unreconciled + 1 WHERE id = 1"
        )
        .execute(&mut *tx)
        .await?;
        let mut audit = point_entry(
            EntryReason::Correction,
            Timestamp::now(),
            Some(&reservation),
            state.is_fixture,
            json!({ "kind": "worker_outage", "note": note, "uncovered_since": reservation.reconciliation_start() }),
        );
        audit.reconciliation_status = ReconciliationStatus::Pending;
        append(&mut tx, &audit).await?;
        commit_checked(tx).await
    }

    /// Reconciles an outage through shutdown, then releases verified unspent funds.
    /// Bound-mode callers can omit joules; the original approved bound covers the
    /// entire elapsed gap. An unfundable overshoot remains recorded and blocks work.
    pub async fn reconcile(
        &self,
        id: ReservationId,
        measurement: IntervalMeasurement,
        provenance: Value,
    ) -> Result<(), LedgerError> {
        require_provenance(&provenance)?;
        let (mut tx, state) = self.begin_write().await?;
        let mut reservation = storage::reservation(&mut tx, id).await?;
        check_fixture(&state, reservation.approval.terms.is_fixture)?;
        let energy = PricedInterval::new(&reservation, measurement, Some(provenance))?;
        let replayed = replay(&mut tx, &reservation, &energy, EntryReason::Reconcile)
            .await?
            .is_some();
        if reservation.status == ReservationStatus::Released && replayed {
            tx.commit().await?;
            return Ok(());
        }
        if reservation.status != ReservationStatus::Reconciling {
            return Err(LedgerError::ReservationState);
        }
        if !replayed {
            if reservation.finalized {
                return Err(LedgerError::ReservationState);
            }
            energy.require_contiguous(&reservation)?;
            book_interval(&mut tx, &state, &mut reservation, &energy, true).await?;
        }
        if reservation.unbooked_micro_eur != 0 {
            settle_debt(&mut tx, &mut reservation).await?;
        }
        if reservation.unbooked_micro_eur == 0 {
            release_tx(
                &mut tx,
                &reservation,
                &ReleaseReason::Reconciled,
                &Actor::Worker("reconciler".to_owned()),
            )
            .await?;
        }
        commit_checked(tx).await?;
        if reservation.unbooked_micro_eur != 0 {
            return Err(LedgerError::OutstandingOvershoot(
                reservation.unbooked_micro_eur,
            ));
        }
        Ok(())
    }

    /// Resolves a hold for which the final interval was already persisted
    /// before the worker died, including any final-charge overshoot.
    pub async fn reconcile_finalized(
        &self,
        id: ReservationId,
        provenance: Value,
    ) -> Result<(), LedgerError> {
        require_provenance(&provenance)?;
        let (mut tx, state) = self.begin_write().await?;
        let mut r = storage::reservation(&mut tx, id).await?;
        check_fixture(&state, r.approval.terms.is_fixture)?;
        if r.status == ReservationStatus::Released {
            return Ok(());
        }
        if r.status != ReservationStatus::Reconciling || !r.finalized {
            return Err(LedgerError::ReservationState);
        }
        settle_debt(&mut tx, &mut r).await?;
        if r.unbooked_micro_eur == 0 {
            let mut entry = point_entry(
                EntryReason::Reconcile,
                Timestamp::now(),
                Some(&r),
                state.is_fixture,
                json!({ "kind": "already_finalized", "evidence": provenance }),
            );
            entry.reconciliation_status = ReconciliationStatus::Reconciled;
            append(&mut tx, &entry).await?;
            release_tx(
                &mut tx,
                &r,
                &ReleaseReason::Reconciled,
                &Actor::Worker("reconciler".to_owned()),
            )
            .await?;
        }
        commit_checked(tx).await?;
        if r.unbooked_micro_eur != 0 {
            return Err(LedgerError::OutstandingOvershoot(r.unbooked_micro_eur));
        }
        Ok(())
    }
}

struct PricedInterval {
    start: Timestamp,
    end: Timestamp,
    elapsed_ms: u64,
    energy_joules: u64,
    cost_micro_eur: i64,
    is_estimate: bool,
    is_bound: bool,
    final_interval: bool,
    evidence: Value,
}

impl PricedInterval {
    fn new(
        r: &Reservation,
        m: IntervalMeasurement,
        reconciliation: Option<Value>,
    ) -> Result<Self, LedgerError> {
        require_provenance(&m.provenance)?;
        let reconciling = reconciliation.is_some();
        if m.start_utc >= m.end_utc || m.end_utc < r.reserved_at || m.elapsed_ms == 0 {
            return Err(LedgerError::Invalid(
                "measurement interval is empty or outside its reservation",
            ));
        }
        let is_bound = r.approval.terms.source_kind == EnergySourceKind::ConservativeBound;
        let energy_joules = if is_bound {
            if reconciling {
                let utc_ns = m.end_utc.as_nanosecond() - m.start_utc.as_nanosecond();
                if u128::from(m.elapsed_ms) < (utc_ns as u128).div_ceil(1_000_000) {
                    return Err(LedgerError::Invalid(
                        "elapsed bound does not cover the full outage",
                    ));
                }
            }
            let watts = r
                .approval
                .terms
                .bound_watts_milli
                .ok_or(LedgerError::CorruptState)?;
            bound_joules(watts, m.elapsed_ms)?.max(m.energy_joules.unwrap_or(0))
        } else {
            if r.approval.terms.source_kind == EnergySourceKind::WallMeterFeed
                && m.is_estimate
                && !reconciling
            {
                return Err(LedgerError::Invalid(
                    "estimated energy is not approved for this wall-meter interval",
                ));
            }
            m.energy_joules
                .ok_or(LedgerError::Invalid("missing measured interval energy"))?
        };
        if energy_joules == 0 {
            return Err(LedgerError::Invalid(
                "zero interval energy does not verify expenditure",
            ));
        }
        let cost_micro_eur =
            cost_micro_eur(energy_joules, r.approval.terms.tariff_micro_eur_per_kwh)?;
        let final_interval = reconciling || m.final_interval;
        let mut evidence = json!({ "measurement": m.provenance, "final_interval": final_interval,
            "requested_cost_micro_eur": cost_micro_eur });
        if let Some(provenance) = reconciliation {
            evidence["reconciliation"] = provenance;
        }
        Ok(Self {
            start: m.start_utc,
            end: m.end_utc,
            elapsed_ms: m.elapsed_ms,
            energy_joules,
            cost_micro_eur,
            is_estimate: is_bound
                || m.is_estimate
                || r.approval.terms.source_kind == EnergySourceKind::FixtureFake,
            is_bound,
            final_interval,
            evidence,
        })
    }

    fn require_contiguous(&self, r: &Reservation) -> Result<(), LedgerError> {
        match r.last_end_utc {
            Some(last) if last != self.start => Err(LedgerError::Invalid(
                "interval overlaps or skips the last charge",
            )),
            None if self.start > r.reserved_at => Err(LedgerError::Invalid(
                "interval excludes the beginning of the reservation",
            )),
            _ => Ok(()),
        }
    }

    fn outcome(&self, entry_id: EntryId, booked: i64, r: &Reservation, free: i64) -> ChargeOutcome {
        ChargeOutcome {
            entry_id,
            cost_micro_eur: booked,
            remaining_micro_eur: r.remaining_micro_eur,
            budget_remaining_micro_eur: free,
            overshoot: booked < self.cost_micro_eur,
            energy_joules: self.energy_joules,
            is_estimate: self.is_estimate,
        }
    }
}

async fn replay(
    tx: &mut Transaction<'_, Sqlite>,
    r: &Reservation,
    interval: &PricedInterval,
    reason: EntryReason,
) -> Result<Option<LedgerEntry>, LedgerError> {
    if Some(interval.end) != r.last_end_utc {
        return Ok(None);
    }
    let row = sqlx::query(
        "SELECT * FROM energy_entries WHERE reservation_id = ?1 AND reason = ?2 AND end_utc = ?3",
    )
    .bind(r.id.to_string())
    .bind(reason.as_str())
    .bind(interval.end.to_string())
    .fetch_optional(&mut **tx)
    .await?;
    let Some(entry) = row.as_ref().map(storage::read_entry).transpose()? else {
        return Ok(None);
    };
    if entry.start_utc != interval.start
        || entry.elapsed_ms != interval.elapsed_ms
        || entry.energy_joules != Some(interval.energy_joules)
        || entry.is_estimate != interval.is_estimate
        || entry.provenance != interval.evidence
    {
        return Err(LedgerError::Invalid("retry differs from original interval"));
    }
    Ok(Some(entry))
}

async fn book_interval(
    tx: &mut Transaction<'_, Sqlite>,
    state: &LedgerStatus,
    r: &mut Reservation,
    interval: &PricedInterval,
    reconciling: bool,
) -> Result<(EntryId, i64), LedgerError> {
    // Live jobs cannot take another job's hold or use unsubscribed budget to
    // extend work. Recovery can book already-spent electricity using free funds.
    let free = if reconciling {
        state.budget_remaining_micro_eur
    } else {
        0
    };
    let booked = interval.cost_micro_eur.min(r.remaining_micro_eur + free);
    let from_hold = booked.min(r.remaining_micro_eur);
    let overshoot = interval.cost_micro_eur - booked;
    r.unbooked_micro_eur = r
        .unbooked_micro_eur
        .checked_add(overshoot)
        .ok_or(LedgerError::Invalid("unbooked cost out of range"))?;
    let enter_pending = overshoot > 0 && r.status == ReservationStatus::Held;
    if enter_pending {
        r.status = ReservationStatus::Reconciling;
    }
    r.remaining_micro_eur -= from_hold;
    r.last_end_utc = Some(interval.end);
    r.finalized = interval.final_interval;
    sqlx::query!(
        "UPDATE energy_reservations SET remaining_micro_eur = ?2, last_end_utc = ?3,
         finalized = ?4, unbooked_micro_eur = ?5,
         status = CASE WHEN ?6 THEN 'reconciling' ELSE status END WHERE id = ?1",
        r.id.to_string(),
        r.remaining_micro_eur,
        interval.end.to_string(),
        r.finalized,
        r.unbooked_micro_eur,
        enter_pending,
    )
    .execute(&mut **tx)
    .await?;
    sqlx::query!("UPDATE energy_state SET held_micro_eur = held_micro_eur - ?1,
         charged_micro_eur = charged_micro_eur + ?2, pending_unreconciled = pending_unreconciled + ?3 WHERE id = 1",
         from_hold, booked, enter_pending,
    ).execute(&mut **tx).await?;
    let reason = if reconciling {
        EntryReason::Reconcile
    } else {
        EntryReason::Charge
    };
    let mut entry = point_entry(
        reason,
        interval.end,
        Some(r),
        state.is_fixture,
        interval.evidence.clone(),
    );
    entry.start_utc = interval.start;
    entry.elapsed_ms = interval.elapsed_ms;
    entry.energy_joules = Some(interval.energy_joules);
    entry.cost_micro_eur = booked;
    entry.is_estimate = interval.is_estimate;
    entry.is_bound = interval.is_bound;
    entry.reconciliation_status = if r.unbooked_micro_eur > 0 {
        ReconciliationStatus::Pending
    } else if reconciling {
        ReconciliationStatus::Reconciled
    } else {
        ReconciliationStatus::Ok
    };
    let id = append(tx, &entry).await?;
    if overshoot > 0 {
        let mut correction = point_entry(
            EntryReason::Correction,
            interval.end,
            Some(r),
            state.is_fixture,
            json!({
                "kind": "overshoot", "charge_entry_id": id, "booked_micro_eur": booked, "unbooked_micro_eur": overshoot,
            }),
        );
        correction.reconciliation_status = ReconciliationStatus::Pending;
        append(tx, &correction).await?;
    }
    Ok((id, booked))
}

async fn settle_debt(
    tx: &mut Transaction<'_, Sqlite>,
    r: &mut Reservation,
) -> Result<(), LedgerError> {
    let state = storage::status(tx).await?;
    let booked = r
        .unbooked_micro_eur
        .min(r.remaining_micro_eur + state.budget_remaining_micro_eur);
    if booked == 0 {
        return Ok(());
    }
    let from_hold = booked.min(r.remaining_micro_eur);
    r.remaining_micro_eur -= from_hold;
    r.unbooked_micro_eur -= booked;
    sqlx::query!("UPDATE energy_reservations SET remaining_micro_eur = ?2, unbooked_micro_eur = ?3 WHERE id = ?1",
        r.id.to_string(), r.remaining_micro_eur, r.unbooked_micro_eur,
    ).execute(&mut **tx).await?;
    sqlx::query!("UPDATE energy_state SET held_micro_eur = held_micro_eur - ?1, charged_micro_eur = charged_micro_eur + ?2 WHERE id = 1",
        from_hold, booked,
    ).execute(&mut **tx).await?;
    let mut correction = point_entry(
        EntryReason::Correction,
        Timestamp::now(),
        Some(r),
        state.is_fixture,
        json!({ "kind": "overshoot_settlement", "unbooked_micro_eur": r.unbooked_micro_eur }),
    );
    correction.cost_micro_eur = booked;
    correction.reconciliation_status = if r.unbooked_micro_eur == 0 {
        ReconciliationStatus::Reconciled
    } else {
        ReconciliationStatus::Pending
    };
    append(tx, &correction).await?;
    Ok(())
}

async fn release_tx(
    tx: &mut Transaction<'_, Sqlite>,
    r: &Reservation,
    reason: &ReleaseReason,
    by: &Actor,
) -> Result<ReleaseOutcome, LedgerError> {
    if r.status == ReservationStatus::Released {
        return Ok(ReleaseOutcome {
            released_micro_eur: r.released_micro_eur,
            already_released: true,
        });
    }
    let reconciling = r.status == ReservationStatus::Reconciling;
    if r.unbooked_micro_eur != 0 || (reconciling && *reason != ReleaseReason::Reconciled) {
        return Err(LedgerError::PendingReconciliation);
    }
    if !r.finalized {
        return Err(LedgerError::FinalChargeRequired);
    }
    let at = Timestamp::now();
    let mut audit = point_entry(
        EntryReason::Release,
        at,
        Some(r),
        r.approval.terms.is_fixture,
        json!({
            "release_reason": reason.as_str(), "actor": by.identity(), "role": by.role(),
            "released_micro_eur": r.remaining_micro_eur,
        }),
    );
    if reconciling {
        audit.reconciliation_status = ReconciliationStatus::Reconciled;
    }
    let entry_id = append(tx, &audit).await?;
    if let (ReleaseReason::OwnerForced { reason }, Actor::Owner(owner)) = (reason, by) {
        let forced = point_entry(
            EntryReason::ReserveRelease,
            at,
            Some(r),
            r.approval.terms.is_fixture,
            json!({ "release_entry_id": entry_id, "reason": reason, "owner": owner.as_str(),
                "released_micro_eur": r.remaining_micro_eur }),
        );
        let decision = ReserveRelease {
            id: Uuid::now_v7(),
            entry_id: append(tx, &forced).await?,
            amount_micro_eur: r.remaining_micro_eur,
            reason: reason.clone(),
            by: owner.clone(),
            released_at: at,
        };
        insert_reserve_release(tx, &decision, Some(r.id)).await?;
    }
    sqlx::query!(
        "UPDATE energy_reservations SET status = 'released', remaining_micro_eur = 0,
         released_micro_eur = ?2, release_reason = ?3 WHERE id = ?1",
        r.id.to_string(),
        r.remaining_micro_eur,
        reason.as_str(),
    )
    .execute(&mut **tx)
    .await?;
    sqlx::query!(
        "UPDATE energy_state SET held_micro_eur = held_micro_eur - ?1,
         pending_unreconciled = pending_unreconciled - ?2 WHERE id = 1",
        r.remaining_micro_eur,
        reconciling,
    )
    .execute(&mut **tx)
    .await?;
    Ok(ReleaseOutcome {
        released_micro_eur: r.remaining_micro_eur,
        already_released: false,
    })
}
