use std::path::PathBuf;
use std::time::Duration;

use jiff::Timestamp;
use lillm_telemetry::energy::{
    AccountingSession, ConservativeBoundSource, EnergyError, EnergySource, EnergySourceKind,
    FileFeedSource, SourceHealth,
};
use lillm_telemetry::ledger::{
    Actor, Approval, Ledger, ReleaseReason, ReserveRequest, ValidationBoundary, bound_joules,
    cost_micro_eur,
};
use serde::Deserialize;
use tokio::time::{Instant, sleep, timeout_at};
use uuid::Uuid;

use super::{WorkerError, WorkerTiming};

// A wall meter measures past consumption; budgeting the next unit also needs
// an owner-approved whole-host stop bound. Both are pinned to this approval's
// audit provenance, never supplied by a job or taken from NVML.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WallPolicy {
    path: PathBuf,
    max_age_ms: u64,
    bound_watts_milli: u64,
}

pub(super) struct Plan {
    approval: Approval,
    source: Box<dyn EnergySource>,
    observer: Option<FileFeedSource>,
    pub slot: i64,
    margin: i64,
    max: i64,
    admission_window: Duration,
}

impl Plan {
    pub fn new(approval: Approval, timing: WorkerTiming) -> Result<Self, WorkerError> {
        if approval.terms.is_fixture && !cfg!(test) {
            return Err(WorkerError::Configuration(
                "fixture ledger cannot run production jobs",
            ));
        }
        let (source, observer, watts, age): (Box<dyn EnergySource>, _, _, _) =
            match approval.terms.source_kind {
                EnergySourceKind::ConservativeBound => {
                    let watts =
                        approval
                            .terms
                            .bound_watts_milli
                            .ok_or(WorkerError::Configuration(
                                "owner approval lacks a whole-host power bound",
                            ))?;
                    (
                        Box::new(ConservativeBoundSource::new(&approval)?),
                        None,
                        watts,
                        Duration::ZERO,
                    )
                }
                EnergySourceKind::WallMeterFeed => {
                    let wall: WallPolicy = approval
                        .terms
                        .provenance
                        .get("worker_wall_meter")
                        .cloned()
                        .and_then(|value| serde_json::from_value(value).ok())
                        .ok_or(WorkerError::Configuration(
                            "owner approval lacks worker_wall_meter settings",
                        ))?;
                    let age = Duration::from_millis(wall.max_age_ms);
                    if !wall.path.is_absolute()
                        || age.is_zero()
                        || age > timing.shutdown
                        || wall.bound_watts_milli == 0
                    {
                        return Err(WorkerError::Configuration(
                            "invalid approved wall-meter path, freshness or stop bound",
                        ));
                    }
                    if !std::fs::metadata(&wall.path)?.is_file() {
                        return Err(WorkerError::Configuration(
                            "wall meter feed must be a regular file",
                        ));
                    }
                    let observer = FileFeedSource::new(&wall.path, age)?;
                    (
                        Box::new(FileFeedSource::new(wall.path, age)?),
                        Some(observer),
                        wall.bound_watts_milli,
                        age,
                    )
                }
                _ => {
                    return Err(WorkerError::Configuration(
                        "approval is not for a metered source supported by this worker",
                    ));
                }
            };
        let price = |elapsed: Duration| -> Result<i64, WorkerError> {
            let ms = u64::try_from(elapsed.as_nanos().div_ceil(1_000_000))
                .map_err(|_| WorkerError::Configuration("electricity interval out of range"))?;
            Ok(cost_micro_eur(
                bound_joules(watts, ms)?,
                approval.terms.tariff_micro_eur_per_kwh,
            )?)
        };
        // Slot includes time to detect a stalled supervisor and a lagging meter.
        // Shutdown is retained separately and covers kill/reap and final sampling.
        let admission_window = timing.max_step + timing.silence() + age * 2;
        let margin = price(timing.shutdown + timing.silence() + age * 2)?;
        let slot = price(admission_window)?;
        let max = price(timing.max_runtime + timing.silence() + age * 2)?
            .checked_add(margin)
            .ok_or(WorkerError::Configuration(
                "electricity reservation out of range",
            ))?;
        Ok(Self {
            approval,
            source,
            observer,
            slot,
            margin,
            max,
            admission_window,
        })
    }

    pub fn healthy(&self) -> bool {
        self.source.health() == SourceHealth::Ok
            && enough_approval_time(self.approval.terms.valid_until, self.admission_window)
    }

    pub async fn reserve<'a>(
        self,
        ledger: &'a Ledger,
        job: Uuid,
        run: Option<Uuid>,
        cap: Option<i64>,
    ) -> Result<Trial<'a>, WorkerError> {
        let max = cap.map_or(self.max, |cap| cap.min(self.max));
        if max
            .checked_sub(self.margin)
            .is_none_or(|left| left < self.slot)
        {
            return Err(WorkerError::Stopped);
        }
        let reservation = ledger
            .reserve(ReserveRequest {
                job_id: job,
                run_id: run,
                approval_id: self.approval.id,
                max_micro_eur: max,
                shutdown_margin_micro_eur: self.margin,
            })
            .await?;
        let id = reservation.id;
        let approval = reservation.approval.id;
        let valid_until = reservation.approval.terms.valid_until;
        let is_bound = reservation.approval.terms.source_kind
            == EnergySourceKind::ConservativeBound
            && !reservation.approval.terms.is_fixture;
        let session = match AccountingSession::new(ledger, reservation, self.source) {
            Ok(session) => session,
            Err(cause) => {
                if let Err(error) = ledger
                    .hold_for_reconciliation(job, "could not open accounting after reservation")
                    .await
                {
                    tracing::error!(%job, %error, "could not mark reservation for reconciliation");
                }
                return Err(cause.into());
            }
        };
        Ok(Trial {
            session,
            ledger,
            id,
            approval,
            valid_until,
            slot: self.slot,
            observer: self.observer,
            admission_window: self.admission_window,
            is_bound,
        })
    }
}

pub(super) struct Trial<'a> {
    pub session: AccountingSession<'a>,
    ledger: &'a Ledger,
    pub id: Uuid,
    pub approval: Uuid,
    valid_until: Timestamp,
    pub slot: i64,
    observer: Option<FileFeedSource>,
    admission_window: Duration,
    is_bound: bool,
}

impl Trial<'_> {
    pub async fn authorize(&mut self) -> bool {
        enough_approval_time(self.valid_until, self.admission_window)
            && self.session.check_budget(self.slot).await
    }

    pub async fn still_verified(&self) -> Result<bool, WorkerError> {
        Ok(self
            .observer
            .as_ref()
            .is_none_or(|meter| meter.health() == SourceHealth::Ok)
            && self.ledger.check_budget(self.id, 1).await?)
    }

    pub async fn record_validation(
        &mut self,
        attempt: Uuid,
        boundary: ValidationBoundary,
        started: Instant,
    ) -> Result<(), WorkerError> {
        // The wall feed confirms a later meter interval, never this event's
        // cut. Only the local bound samples synchronously without waiting.
        let mut cut = Instant::now().into_std();
        let charge = if self.is_bound {
            match self.session.tick_with_entry().await {
                Ok((_, charge, sampled)) => {
                    cut = sampled;
                    Some(charge)
                }
                Err(EnergyError::NoNewReading | EnergyError::Overshoot) => None,
                Err(error) => return Err(error.into()),
            }
        } else {
            None
        };
        let active = cut
            .checked_duration_since(started.into_std())
            .ok_or(WorkerError::Protocol("validation cut precedes attempt"))?;
        self.ledger
            .record_validation_receipt(self.id, attempt, boundary, active, charge)
            .await?;
        Ok(())
    }

    pub async fn record_attempt_time(
        &self,
        attempt: Uuid,
        active: Duration,
    ) -> Result<(), WorkerError> {
        self.ledger
            .record_attempt_time(self.id, attempt, active)
            .await?;
        Ok(())
    }

    pub async fn finish(
        &mut self,
        reason: ReleaseReason,
        worker: &str,
        timing: WorkerTiming,
    ) -> Result<(), WorkerError> {
        let deadline = Instant::now() + timing.shutdown + timing.silence();
        loop {
            match timeout_at(
                deadline,
                self.session
                    .finish(reason.clone(), Actor::Worker(worker.to_owned())),
            )
            .await
            {
                Ok(Ok(_)) => return Ok(()),
                Ok(Err(EnergyError::NoNewReading)) if Instant::now() + timing.poll < deadline => {
                    sleep(timing.poll).await
                }
                Ok(Err(error)) => return Err(error.into()),
                Err(_) => {
                    return Err(WorkerError::Watchdog(
                        "could not finish accounting after child exit",
                    ));
                }
            }
        }
    }
}

fn enough_approval_time(valid_until: Timestamp, window: Duration) -> bool {
    valid_until.as_nanosecond() - Timestamp::now().as_nanosecond() > window.as_nanos() as i128
}
