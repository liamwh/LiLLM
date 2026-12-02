use std::time::{Duration, Instant};

use serde_json::json;
use tokio_util::sync::CancellationToken;

use super::{
    EnergyError, EnergyReading, EnergyReferenceEvent, EnergySource, EnergySourceKind, Quality,
    SourceHealth,
};
use crate::ledger::{
    Actor, EntryId, IntervalMeasurement, Ledger, ReleaseOutcome, ReleaseReason, Reservation,
};

/// Reservation-scoped worker accounting. Call `run_step` or obtain a true
/// `check_budget` result before each bounded unit of work. Call `tick` even
/// after a failed step. Once shutdown is complete, call `finish`; if the
/// measurement cannot be verified, call `abandon` and reconcile before reuse.
/// Dropping a session never releases a hold. Crash recovery must mark that
/// hold for reconciliation after confirming the worker no longer runs.
#[must_use = "finish the session or explicitly hold it for reconciliation"]
pub struct AccountingSession<'a> {
    ledger: &'a Ledger,
    reservation: Reservation,
    source: Box<dyn EnergySource + 'a>,
    origin: Option<Instant>,
    last: Option<EnergyReading>,
    pending: Option<PendingCharge>,
    baseline_recorded: bool,
    step_unaccounted: bool,
    wall_reading_not_before: Option<jiff::Timestamp>,
    shutdown_at: Option<jiff::Timestamp>,
    cancellation: CancellationToken,
    final_accounted: bool,
}

struct PendingCharge {
    reading: EnergyReading,
    measurement: IntervalMeasurement,
}

impl<'a> AccountingSession<'a> {
    /// Captures the pre-work baseline. An unavailable source can be represented
    /// here, but cannot authorise work or emit a charge.
    pub fn new(
        ledger: &'a Ledger,
        reservation: Reservation,
        source: Box<dyn EnergySource + 'a>,
    ) -> Result<Self, EnergyError> {
        let kind = source.kind();
        let terms = &reservation.approval.terms;
        if (kind != EnergySourceKind::Unavailable
            && (kind != terms.source_kind || source.is_fixture() != terms.is_fixture))
            || (kind == EnergySourceKind::ConservativeBound
                && source.approval_id() != Some(reservation.approval.id))
        {
            return Err(EnergyError::ApprovalRequired);
        }
        let last = source.read().ok();
        Ok(Self {
            ledger,
            reservation,
            source,
            origin: last.map(|reading| reading.monotonic),
            last,
            pending: None,
            baseline_recorded: false,
            step_unaccounted: false,
            cancellation: CancellationToken::new(),
            wall_reading_not_before: None,
            shutdown_at: None,
            final_accounted: false,
        })
    }

    /// Stop signal for the worker or supervisor. Cancellation forbids more
    /// steps but does not suppress accounting for the shutdown interval.
    pub fn cancellation_token(&self) -> CancellationToken {
        self.cancellation.clone()
    }

    /// Authorises one bounded step only when source health, approval,
    /// reservation remainder and shutdown margin all allow it. The caller
    /// must settle that step before requesting another permit.
    pub async fn check_budget(&mut self, worst_case_micro_eur: i64) -> bool {
        if self.cancellation.is_cancelled()
            || self.step_unaccounted
            || self.pending.is_some()
            || self.last.is_none()
        {
            return false;
        }
        if self.source.health() != SourceHealth::Ok || self.record_baseline().await.is_err() {
            self.cancellation.cancel();
            return false;
        }
        self.step_unaccounted = self
            .ledger
            .check_budget(self.reservation.id, worst_case_micro_eur)
            .await
            .unwrap_or(false);
        self.step_unaccounted &= !self.cancellation.is_cancelled();
        self.step_unaccounted
    }

    /// Runs one synchronous work unit only after obtaining its accounting
    /// permit. Call `tick` afterwards whether or not the work succeeds.
    pub async fn run_step<T>(
        &mut self,
        worst_case_micro_eur: i64,
        work: impl FnOnce() -> T,
    ) -> Result<T, EnergyError> {
        if !self.check_budget(worst_case_micro_eur).await {
            return Err(EnergyError::BudgetStopped);
        }
        Ok(work())
    }

    /// Charges the interval since the last verified reading. Missing, stale,
    /// reset and unchanged readings never create zero-cost ledger entries.
    pub async fn tick(&mut self) -> Result<EnergyReferenceEvent, EnergyError> {
        self.tick_with_entry().await.map(|(event, _, _)| event)
    }

    /// Settles a completed unit and returns the immutable charge identity and
    /// local monotonic cut. A delayed wall feed does not sample at the request.
    pub async fn tick_with_entry(
        &mut self,
    ) -> Result<(EnergyReferenceEvent, EntryId, Instant), EnergyError> {
        if self.final_accounted {
            return Err(EnergyError::BudgetStopped);
        }
        if self.step_unaccounted && self.source.kind() == EnergySourceKind::WallMeterFeed {
            self.wall_reading_not_before
                .get_or_insert_with(jiff::Timestamp::now);
        }
        let result = self.book(false).await;
        if !matches!(&result, Ok(_) | Err(EnergyError::NoNewReading)) {
            self.cancellation.cancel();
        }
        result
    }

    /// Accounts through completed shutdown and idempotently releases the
    /// remainder. On an accounting error, the hold is not released.
    pub async fn finish(
        &mut self,
        reason: ReleaseReason,
        by: Actor,
    ) -> Result<ReleaseOutcome, EnergyError> {
        self.cancellation.cancel();
        if !self.final_accounted {
            self.shutdown_at.get_or_insert_with(jiff::Timestamp::now);
            if self
                .pending
                .as_ref()
                .is_some_and(|p| !p.measurement.final_interval)
            {
                self.book(false).await?;
            }
            self.book(true).await?;
        }
        Ok(self.ledger.release(self.reservation.id, reason, by).await?)
    }

    /// Stops authorising work and retains the hold for a supervised recovery.
    pub async fn abandon(&mut self, note: &str) -> Result<(), EnergyError> {
        self.cancellation.cancel();
        Ok(self
            .ledger
            .hold_for_reconciliation(self.reservation.job_id, note)
            .await?)
    }

    async fn record_baseline(&mut self) -> Result<(), EnergyError> {
        if self.baseline_recorded {
            return Ok(());
        }
        let reading = self
            .last
            .ok_or_else(|| EnergyError::Unavailable("no verified pre-work baseline".to_owned()))?;
        self.ledger
            .record_baseline(self.reservation.id, reading.utc, reading.cumulative_joules)
            .await?;
        self.baseline_recorded = true;
        Ok(())
    }

    async fn book(
        &mut self,
        final_interval: bool,
    ) -> Result<(EnergyReferenceEvent, EntryId, Instant), EnergyError> {
        let kind = self.source.kind();
        if self.pending.is_none() {
            let reading = self.source.read()?;
            if kind == EnergySourceKind::WallMeterFeed {
                let minimum = if final_interval {
                    self.shutdown_at
                } else {
                    self.wall_reading_not_before
                };
                if minimum.is_some_and(|minimum| reading.utc < minimum) {
                    return Err(EnergyError::NoNewReading);
                }
            }
            self.record_baseline().await?;
            let last = self.last.ok_or_else(|| {
                EnergyError::Unavailable("no verified pre-work baseline".to_owned())
            })?;
            let elapsed = reading
                .monotonic
                .checked_duration_since(last.monotonic)
                .ok_or_else(|| {
                    EnergyError::Invalid("monotonic clock moved backwards".to_owned())
                })?;
            if reading.utc < last.utc {
                return Err(EnergyError::Invalid(
                    "source UTC moved backwards".to_owned(),
                ));
            }
            if elapsed.is_zero() || reading.utc == last.utc {
                return Err(EnergyError::NoNewReading);
            }
            let elapsed_ms = milliseconds(elapsed)?;
            let energy_joules = if kind == EnergySourceKind::ConservativeBound {
                None
            } else {
                let delta = self.source.interval_joules(last, reading)?;
                if delta == 0 {
                    return Err(EnergyError::NoNewReading);
                }
                Some(delta)
            };
            if reading.quality == Quality::Unavailable || last.quality == Quality::Unavailable {
                return Err(EnergyError::Unavailable(
                    "source reported unavailable quality".to_owned(),
                ));
            }
            let measurement = IntervalMeasurement {
                start_utc: last.utc,
                end_utc: reading.utc,
                elapsed_ms,
                energy_joules,
                is_estimate: reading.quality == Quality::Estimated,
                provenance: json!({ "source_kind": kind, "start_cumulative_joules": last.cumulative_joules,
                    "end_cumulative_joules": reading.cumulative_joules }),
                final_interval,
            };
            self.pending = Some(PendingCharge {
                reading,
                measurement,
            });
        }
        let pending = self
            .pending
            .as_ref()
            .ok_or_else(|| EnergyError::Invalid("missing pending measurement".to_owned()))?;
        let outcome = self
            .ledger
            .charge(self.reservation.id, pending.measurement.clone())
            .await?;
        let reading = pending.reading;
        let interval_ms = pending.measurement.elapsed_ms;
        self.final_accounted = pending.measurement.final_interval;
        self.last = Some(reading);
        self.step_unaccounted = false;
        self.wall_reading_not_before = None;
        self.pending = None;
        if outcome.overshoot {
            self.cancellation.cancel();
            return Err(EnergyError::Overshoot);
        }
        let origin = self
            .origin
            .ok_or_else(|| EnergyError::Unavailable("no verified pre-work baseline".to_owned()))?;
        let elapsed_ms = milliseconds(
            reading
                .monotonic
                .checked_duration_since(origin)
                .ok_or_else(|| {
                    EnergyError::Invalid("monotonic clock moved backwards".to_owned())
                })?,
        )?;
        let event = EnergyReferenceEvent {
            ts: reading.utc,
            elapsed_ms,
            source_kind: kind,
            interval_joules: outcome.energy_joules,
            interval_ms,
            cumulative_joules: reading.cumulative_joules,
            cost_micro_eur: outcome.cost_micro_eur,
            is_estimate: outcome.is_estimate,
            reservation_micro_eur: self.reservation.max_micro_eur,
            remaining_micro_eur: outcome.remaining_micro_eur,
            budget_remaining_micro_eur: outcome.budget_remaining_micro_eur,
            quality: if outcome.is_estimate {
                Quality::Estimated
            } else {
                Quality::Measured
            },
        };
        Ok((event, outcome.entry_id, reading.monotonic))
    }
}

impl Drop for AccountingSession<'_> {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

fn milliseconds(duration: Duration) -> Result<u64, EnergyError> {
    u64::try_from(duration.as_nanos().div_ceil(1_000_000))
        .map_err(|_| EnergyError::Invalid("elapsed time out of range".to_owned()))
}
