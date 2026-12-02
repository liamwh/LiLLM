use std::io;
use std::os::unix::process::ExitStatusExt;
use std::process::ExitStatus;
use std::time::Duration;

use jiff::Timestamp;
use lillm_registry::specs::JobEnvelope;
use lillm_registry::{
    ClaimedJob, Db, JobEvent, JobFilter, JobKind, JobQueue, JobRecord, JobStatus, Page,
    RegistryError, SystemLiveness, Watchdog, WorkerIdentity,
};
use lillm_telemetry::energy::EnergyError;
use lillm_telemetry::ledger::{Ledger, LedgerError, ReleaseReason, ValidationBoundary};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::process::Child;
use tokio::time::{Instant, interval, sleep, sleep_until, timeout_at};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::accounting::{Plan, Trial};
use super::group::Group;
use super::process::{
    self, DONE, GPU_BUSY, GRANT, HEARTBEAT, Launch, NEXT, READY, RECEIPT, VALIDATION,
    ValidationFrame,
};
use super::{WorkerConfig, WorkerError, WorkerTiming};

fn seals_validation(kind: JobKind) -> bool {
    matches!(kind, JobKind::Pretrain | JobKind::Dpo | JobKind::Grpo)
}

/// Own the project worker lifecycle until shutdown. Only a configured child
/// can compute, after a durable claim and an approved electricity reservation.
/// No approval, unavailable measurements or unresolved accounting keeps jobs
/// queued. A dead attempt is reconciled or held, never retried here.
#[tracing::instrument(skip_all, err)]
pub async fn supervise(
    db: &Db,
    ledger: &Ledger,
    mut config: WorkerConfig,
    shutdown: CancellationToken,
) -> Result<(), WorkerError> {
    if !config.timing.valid() || (config.cuda && !cfg!(feature = "cuda")) {
        return Err(WorkerError::Configuration(
            "invalid deadlines or unsupported CUDA",
        ));
    }
    if ledger.status().await?.is_fixture && (config.cuda || !cfg!(test)) {
        return Err(WorkerError::Configuration(
            "fixture accounting cannot launch this worker",
        ));
    }
    config.home = config.home.canonicalize()?;
    config.database_path = config.database_path.canonicalize()?;
    let locks = config.home.join("locks");
    std::fs::create_dir_all(&locks)?;
    let _supervisor = process::try_lock(&locks.join("worker-supervisor.lock"))?
        .ok_or(WorkerError::AlreadyRunning)?;
    let queue = db.jobs().with_watchdog(Watchdog {
        heartbeat_ttl: config.timing.heartbeat_ttl,
        max_step_duration: config.timing.max_step,
    });
    let mut worker = WorkerIdentity::current(
        config.cuda,
        json!({
            "worker": env!("CARGO_PKG_VERSION"), "job_kinds": config.kinds,
        }),
    );
    let boot_id = worker.boot_id.clone().ok_or(WorkerError::Configuration(
        "cannot establish Linux boot identity",
    ))?;
    if worker.process_start_time_ticks.is_none() {
        return Err(WorkerError::Configuration(
            "cannot establish Linux process start time",
        ));
    }

    let mut previous_group = Group::load(&locks)?;
    let mut scan_artefacts = true;
    let mut last_bad_approval = None;
    loop {
        if shutdown.is_cancelled() {
            return Ok(());
        }
        queue.heartbeat_worker(&worker).await?;
        let executor = process::try_lock(&locks.join("worker-executor.lock"))?;
        if let Some(executor) = executor
            && match &previous_group {
                Some(group) if group.live(&boot_id)? => false,
                Some(_) => {
                    Group::remove(&locks)?;
                    previous_group = None;
                    true
                }
                None => true,
            }
        {
            let recovered = recover(&queue, ledger).await?;
            if recovered.quiescent {
                if scan_artefacts || recovered.interrupted {
                    db.registry()
                        .reconcile_filesystem(
                            config.home.join("checkpoints"),
                            config.home.join("exports"),
                        )
                        .await?;
                    scan_artefacts = false;
                }
                drop(executor);
                let state = ledger.status().await?;
                if !config.kinds.is_empty()
                    && !state.migration_blocked
                    && state.pending_unreconciled == 0
                    && let Some(approval) = ledger.active_approval(Timestamp::now()).await?
                {
                    let id = approval.id;
                    match Plan::new(approval, config.timing) {
                        Ok(plan) if plan.healthy() => {
                            last_bad_approval = None;
                            worker.versions["energy_approval_id"] = json!(id);
                            if let Some(claim) =
                                queue.claim_next_with_kinds(&worker, &config.kinds).await?
                            {
                                run_attempt(
                                    &queue,
                                    ledger,
                                    &worker,
                                    &mut config,
                                    &shutdown,
                                    claim,
                                    plan,
                                )
                                .await?;
                                continue;
                            }
                        }
                        outcome => {
                            if last_bad_approval != Some(id) {
                                tracing::warn!(approval_id = %id, error = ?outcome.err(), "approved electricity source cannot currently authorise work");
                                last_bad_approval = Some(id);
                            }
                        }
                    }
                }
            }
        }
        // Availability is proved per reservation. Never retain a previous
        // approval claim on an idle worker after the source becomes invalid.
        worker.versions["energy_approval_id"] = Value::Null;
        tokio::select! {
            () = shutdown.cancelled() => return Ok(()),
            () = sleep(config.timing.poll) => {}
        }
    }
}

struct Recovery {
    quiescent: bool,
    interrupted: bool,
}

async fn recover(queue: &JobQueue<'_>, ledger: &Ledger) -> Result<Recovery, WorkerError> {
    let report = queue.recover(&SystemLiveness).await?;
    // The caller holds the supervisor and executor locks and has ruled out a
    // live journaled process group. Staleness alone doesn't prove death: also
    // check for recent or still-live claims before admitting new work.
    for status in [
        JobStatus::Running,
        JobStatus::CancelRequested,
        JobStatus::Stopping,
    ] {
        if !jobs_in(queue, status, 1).await?.is_empty() {
            return Ok(Recovery {
                quiescent: false,
                interrupted: !report.interrupted_jobs.is_empty(),
            });
        }
    }
    let mut interrupted = false;
    loop {
        let jobs = jobs_in(queue, JobStatus::Interrupted, Page::MAX_LIMIT).await?;
        if jobs.is_empty() {
            break;
        }
        interrupted = true;
        for job in jobs {
            match ledger.reservation_for_job(job.id).await {
                Ok(reservation) => {
                    ledger
                        .hold_for_reconciliation(
                            job.id,
                            "worker and child are gone; reconcile through last verified shutdown",
                        )
                        .await?;
                    // A final charge might have committed just before a crash.
                    // Without that evidence an owner must supply the missing
                    // interval; elapsed downtime is not a verified power sample.
                    match ledger
                        .reconcile_finalized(
                            reservation.id,
                            json!({"job_id": job.id, "verified_local_exit": true}),
                        )
                        .await
                    {
                        Ok(())
                        | Err(
                            LedgerError::ReservationState | LedgerError::OutstandingOvershoot(_),
                        ) => {}
                        Err(error) => return Err(error.into()),
                    }
                }
                Err(LedgerError::ReservationNotFound(_)) => {}
                Err(error) => return Err(error.into()),
            }
            queue.begin_reconciliation(job.id).await?;
        }
    }
    Ok(Recovery {
        quiescent: true,
        interrupted,
    })
}

async fn jobs_in(
    queue: &JobQueue<'_>,
    status: JobStatus,
    limit: u32,
) -> Result<Vec<JobRecord>, WorkerError> {
    Ok(queue
        .list(
            JobFilter {
                status: Some(status),
                ..JobFilter::default()
            },
            Page::new(limit, 0)?,
        )
        .await?)
}

pub(super) fn checked_envelope(record: &JobRecord) -> Result<JobEnvelope, WorkerError> {
    let envelope: JobEnvelope = serde_json::from_value(record.payload.clone())
        .map_err(|_| WorkerError::Protocol("invalid job envelope"))?;
    envelope
        .validate()
        .map_err(|_| WorkerError::Protocol("job envelope failed validation"))?;
    if envelope.spec.kind_name() != record.kind.as_str()
        || envelope.max_cost_micro_eur != record.max_cost_micro_eur
    {
        return Err(WorkerError::Protocol(
            "job envelope disagrees with durable admission",
        ));
    }
    Ok(envelope)
}

struct Attempt<'a> {
    queue: &'a JobQueue<'a>,
    worker: &'a WorkerIdentity,
    claim: ClaimedJob,
    id: Uuid,
    timing: WorkerTiming,
    shutdown: &'a CancellationToken,
}

#[tracing::instrument(skip_all, fields(job_id = %claim.record.id, fence = claim.fence), err)]
async fn run_attempt(
    queue: &JobQueue<'_>,
    ledger: &Ledger,
    worker: &WorkerIdentity,
    config: &mut WorkerConfig,
    shutdown: &CancellationToken,
    claim: ClaimedJob,
    plan: Plan,
) -> Result<(), WorkerError> {
    let a = Attempt {
        queue,
        worker,
        claim,
        id: Uuid::now_v7(),
        timing: config.timing,
        shutdown,
    };
    let job = &a.claim.record;
    if let Err(error) = checked_envelope(job) {
        tracing::warn!(%error, "rejecting invalid durable job");
        // Record which admission check failed so the durable failure is actionable.
        let reason = match &error {
            WorkerError::Protocol("job envelope disagrees with durable admission") => {
                "invalid_job_admission_mismatch"
            }
            WorkerError::Protocol("job envelope failed validation") => "invalid_job_validation",
            WorkerError::Protocol(_) => "invalid_job_envelope",
            _ => "invalid_job",
        };
        return a.terminal(End::Failed(reason), None).await;
    }
    if let Some(end) = a.fence().await? {
        return a.terminal(end, None).await;
    }
    let mut trial = match plan
        .reserve(
            ledger,
            job.id,
            job.run_id,
            job.max_cost_micro_eur.map(|cap| cap.get()),
        )
        .await
    {
        Ok(trial) => trial,
        Err(
            WorkerError::Stopped
            | WorkerError::Ledger(
                LedgerError::NoActiveApproval
                | LedgerError::InsufficientBudget
                | LedgerError::ExceedsPlanned
                | LedgerError::PendingReconciliation
                | LedgerError::ShutdownMargin,
            ),
        ) => {
            return a.terminal(End::Budget("reservation_denied"), None).await;
        }
        Err(error) => {
            if let Err(secondary) = a.terminal(End::Failed("reservation_error"), None).await {
                tracing::error!(%secondary, "could not record reservation failure");
            }
            return Err(error);
        }
    };

    let result = if trial.authorize().await {
        let launch = Launch {
            home: config.home.clone(),
            database: config.database_path.clone(),
            job: job.id,
            attempt: a.id,
            fence: a.claim.fence,
            worker: worker.worker_id,
            approval: trial.approval,
            reservation: trial.id,
            slot_cost: trial.slot,
            timing: a.timing,
        };
        a.execute(config, &mut trial, &launch).await
    } else {
        Ok((End::Budget("initial_permit_denied"), None, Duration::ZERO))
    };
    match result {
        Ok((end, status, active)) => {
            if seals_validation(job.kind)
                && let Err(error) = trial.record_attempt_time(a.id, active).await
            {
                tracing::error!(%error, "could not seal the attempt's active duration");
            }
            a.settle(&mut trial, end, status).await
        }
        Err(error) => {
            if let Err(secondary) = trial
                .session
                .abandon("could not establish child shutdown")
                .await
            {
                tracing::error!(%secondary, "could not hold an unverified reservation");
            }
            // Leave this attempt active until a future supervisor can prove
            // process death. It must not be reported as a verified stop.
            Err(error)
        }
    }
}

#[derive(Clone, Copy)]
enum End {
    Complete,
    Cancelled,
    Budget(&'static str),
    Failed(&'static str),
}

impl End {
    fn exited(status: ExitStatus, done: bool) -> Self {
        if status.success() {
            if done {
                Self::Complete
            } else {
                Self::Failed("child_exited_without_completion")
            }
        } else if status.code() == Some(125) {
            Self::Failed("child_watchdog")
        } else {
            Self::Failed("child_exit")
        }
    }

    fn release(self) -> ReleaseReason {
        match self {
            Self::Complete => ReleaseReason::JobCompleted,
            Self::Cancelled => ReleaseReason::Cancelled,
            Self::Budget(_) => ReleaseReason::BudgetStopped,
            Self::Failed(_) => ReleaseReason::JobFailed,
        }
    }
}

enum Control {
    Reaped(ExitStatus, bool),
    Stop(End),
}

impl Attempt<'_> {
    async fn fence(&self) -> Result<Option<End>, WorkerError> {
        self.queue.heartbeat_worker(self.worker).await?;
        let job = self.claim.record.id;
        if !self
            .queue
            .heartbeat(
                job,
                &self.claim.worker_id,
                self.claim.fence,
                json!({"attempt_id": self.id}),
            )
            .await?
        {
            if self.queue.stop_requested(job).await? {
                return Ok(Some(End::Cancelled));
            }
            return Err(RegistryError::StaleFence(job).into());
        }
        if self.shutdown.is_cancelled() {
            return Ok(Some(End::Cancelled));
        }
        Ok(None)
    }

    async fn execute(
        &self,
        config: &mut WorkerConfig,
        trial: &mut Trial<'_>,
        launch: &Launch,
    ) -> Result<(End, Option<ExitStatus>, Duration), WorkerError> {
        if let Some(end) = self.fence().await? {
            return Ok((end, None, Duration::ZERO));
        }
        let started = Instant::now();
        let work_deadline = started + self.timing.max_runtime;
        let (mut child, listener) = match process::spawn(&mut config.command) {
            Ok(process) => process,
            Err(error) => {
                tracing::error!(%error, "could not launch worker child");
                return Ok((End::Failed("spawn_failed"), None, Duration::ZERO));
            }
        };
        let locks = launch.home.join("locks");
        let boot_id = self
            .worker
            .boot_id
            .as_deref()
            .ok_or(WorkerError::Configuration(
                "cannot establish Linux boot identity",
            ))?;
        let pgid = child
            .id()
            .ok_or(WorkerError::Protocol("spawned child has no PID"))?;
        // A crash before this commit cannot orphan authorised work: only
        // drive() can grant the first permit.
        let group = Group::publish(&locks, pgid, boot_id)?;
        let mut socket = None;
        let driven = self
            .drive(&mut child, listener, &mut socket, trial, launch, started)
            .await
            .unwrap_or_else(|error| {
                tracing::error!(%error, "stopping child after a supervision failure");
                Control::Stop(End::Failed("supervision_failed"))
            });
        let (end, exit) = match driven {
            Control::Reaped(status, done) => (End::exited(status, done), status),
            Control::Stop(end) => {
                let exit = process::stop(
                    &mut child,
                    socket.as_mut(),
                    self.timing,
                    work_deadline + self.timing.shutdown,
                )
                .await?;
                (end, exit)
            }
        };
        // Reaping the leader doesn't prove its helpers are gone. Leave the
        // journal and hold funds if the entire group cannot be verified dead.
        let deadline = (Instant::now() + self.timing.silence())
            .min(work_deadline + self.timing.shutdown + self.timing.silence());
        group.wait_empty(boot_id, self.timing, deadline).await?;
        let active = started.elapsed();
        Group::remove(&locks)?;
        Ok((end, Some(exit), active))
    }

    async fn drive(
        &self,
        child: &mut Child,
        listener: UnixListener,
        socket: &mut Option<UnixStream>,
        trial: &mut Trial<'_>,
        launch: &Launch,
        started: Instant,
    ) -> Result<Control, WorkerError> {
        let work_deadline = started + self.timing.max_runtime;
        let child_pid = child
            .id()
            .ok_or(WorkerError::Protocol("spawned child has no PID"))?;
        let launch_deadline = (Instant::now() + self.timing.max_step).min(work_deadline);
        let ready = async {
            let channel = socket.insert(process::accept(listener, child_pid).await?);
            process::send_launch(channel, launch).await?;
            Ok::<_, WorkerError>(channel.read_u8().await?)
        };
        let message = tokio::select! {
            status = child.wait() => return Ok(Control::Reaped(status?, false)),
            () = self.shutdown.cancelled() => return Ok(Control::Stop(End::Cancelled)),
            ready = timeout_at(launch_deadline, ready) => ready.map_err(|_| WorkerError::Watchdog("child startup timed out"))??,
        };
        if message == GPU_BUSY {
            return Ok(Control::Stop(End::Failed("gpu_lease_busy")));
        }
        if message != READY {
            return Err(WorkerError::Protocol("child did not acknowledge launch"));
        }
        let channel = socket.as_mut().ok_or(WorkerError::Protocol(
            "child has no connected control stream",
        ))?;
        if let Some(end) = self.verify(trial).await? {
            return Ok(Control::Stop(end));
        }
        self.send(channel, GRANT).await?;
        let mut step_deadline = Some(Instant::now() + self.timing.max_step);
        let mut sealed = false;
        let mut last_boundary = None;
        let mut poll = interval(self.timing.poll);
        poll.reset();
        loop {
            tokio::select! {
                biased;
                () = self.shutdown.cancelled() => return Ok(Control::Stop(End::Cancelled)),
                () = sleep_until(step_deadline.unwrap_or(work_deadline).min(work_deadline)) => {
                    return Ok(Control::Stop(End::Budget("work_deadline")));
                }
                message = channel.read_u8() => match message {
                    Ok(NEXT) if step_deadline.is_some() || sealed => {
                        step_deadline = None;
                        sealed = false;
                    }
                    Ok(VALIDATION) if step_deadline.is_some() && seals_validation(self.claim.record.kind) => {
                        let deadline = step_deadline.ok_or(WorkerError::Protocol("validation without permit"))?
                            .min(work_deadline)
                            .min(Instant::now() + self.timing.poll);
                        let frame = timeout_at(deadline, ValidationFrame::receive(channel))
                            .await
                            .map_err(|_| WorkerError::Watchdog("validation request was incomplete"))??;
                        if frame.sequence == 0 || last_boundary.is_some_and(|(sequence, step)| {
                            frame.sequence <= sequence || frame.step < step
                        }) {
                            return Err(WorkerError::Protocol("validation boundaries are not ordered"));
                        }
                        last_boundary = Some((frame.sequence, frame.step));
                        step_deadline = None;
                        let deadline = work_deadline.min(Instant::now() + self.timing.poll);
                        timeout_at(deadline, async {
                            trial.record_validation(launch.attempt, ValidationBoundary {
                                sequence: frame.sequence,
                                optimizer_step: frame.step,
                                event_sha256: frame.event_sha256,
                            }, started).await?;
                            self.send(channel, RECEIPT).await
                        }).await.map_err(|_| WorkerError::Watchdog("could not seal validation boundary"))??;
                        sealed = true;
                        poll.reset();
                        // The ACK never asks the ledger to authorise new work.
                        continue;
                    }
                    Ok(DONE) if step_deadline.is_some() || sealed => {
                        let deadline = Instant::now() + self.timing.shutdown;
                        let status = timeout_at(deadline, child.wait()).await
                            .map_err(|_| WorkerError::Watchdog("child did not exit after completion"))??;
                        return Ok(Control::Reaped(status, true));
                    }
                    Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                        let status = timeout_at(Instant::now() + self.timing.poll, child.wait()).await
                            .map_err(|_| WorkerError::Protocol("child disconnected before exiting"))??;
                        return Ok(Control::Reaped(status, false));
                    }
                    Err(error) => return Err(error.into()),
                    _ => return Err(WorkerError::Protocol("unexpected step request")),
                },
                _ = poll.tick() => {}
            }

            // NEXT and the periodic poll use the same path. Do not idle between
            // units when the previous interval can already be verified.
            let deadline = step_deadline.unwrap_or(work_deadline).min(work_deadline);
            let pulse = async {
                if let Some(end) = self.verify(trial).await? {
                    return Ok(Some(end));
                }
                if step_deadline.is_none() && !sealed {
                    match timeout_at(Instant::now() + self.timing.poll, trial.session.tick()).await
                    {
                        Ok(Ok(_)) => {
                            if !timeout_at(Instant::now() + self.timing.poll, trial.authorize())
                                .await
                                .unwrap_or(false)
                                || Instant::now() + self.timing.max_step > work_deadline
                            {
                                return Ok(Some(End::Budget("next_permit_denied")));
                            }
                            self.send(channel, GRANT).await?;
                            step_deadline = Some(Instant::now() + self.timing.max_step);
                            return Ok(None);
                        }
                        Ok(Err(EnergyError::NoNewReading)) => {}
                        Ok(Err(error)) => return Err(error.into()),
                        Err(_) => return Err(WorkerError::Watchdog("energy settlement timed out")),
                    }
                }
                self.send(channel, HEARTBEAT).await?;
                Ok(None)
            };
            let update = tokio::select! {
                biased;
                () = self.shutdown.cancelled() => return Ok(Control::Stop(End::Cancelled)),
                () = sleep_until(deadline) => return Ok(Control::Stop(End::Budget("work_deadline"))),
                result = pulse => result?,
            };
            if let Some(end) = update {
                return Ok(Control::Stop(end));
            }
            // Both a grant and a heartbeat renew the child's contact deadline.
            // With no new meter reading, retry on the next poll, not in a loop.
            poll.reset();
        }
    }

    async fn verify(&self, trial: &mut Trial<'_>) -> Result<Option<End>, WorkerError> {
        timeout_at(Instant::now() + self.timing.poll, async {
            if let Some(end) = self.fence().await? {
                return Ok(Some(end));
            }
            Ok((!trial.still_verified().await?).then_some(End::Budget("electricity_unverified")))
        })
        .await
        .map_err(|_| WorkerError::Watchdog("heartbeat or budget verification timed out"))?
    }

    async fn send(&self, socket: &mut UnixStream, message: u8) -> Result<(), WorkerError> {
        timeout_at(Instant::now() + self.timing.poll, socket.write_u8(message))
            .await
            .map_err(|_| WorkerError::Watchdog("control stream blocked"))??;
        Ok(())
    }

    async fn settle(
        &self,
        trial: &mut Trial<'_>,
        end: End,
        status: Option<ExitStatus>,
    ) -> Result<(), WorkerError> {
        let end = if self.queue.stop_requested(self.claim.record.id).await? {
            End::Cancelled
        } else {
            end
        };
        if let Err(error) = trial
            .finish(end.release(), &self.claim.worker_id, self.timing)
            .await
        {
            tracing::error!(%error, "verified shutdown lacks final electricity accounting");
            trial
                .session
                .abandon("child reaped but shutdown electricity could not be verified")
                .await?;
            return self
                .terminal(End::Budget("accounting_pending"), status)
                .await;
        }
        self.terminal(end, status).await
    }

    async fn terminal(&self, end: End, status: Option<ExitStatus>) -> Result<(), WorkerError> {
        let id = self.claim.record.id;
        let worker = &self.claim.worker_id;
        let fence = self.claim.fence;
        let evidence = |reason| {
            json!({
                "attempt_id": self.id, "reason": reason,
                "exit_code": status.and_then(|status| status.code()),
                "exit_signal": status.and_then(|status| status.signal()),
            })
        };
        match end {
            End::Complete => {
                match self
                    .queue
                    .complete(id, worker, fence, evidence("completed"))
                    .await
                {
                    Err(RegistryError::InvalidTransition {
                        from: JobStatus::CancelRequested,
                        event: JobEvent::Complete,
                    }) => {
                        self.queue.finish_cancelled(id, worker, fence).await?;
                    }
                    other => other?,
                }
            }
            End::Cancelled => {
                self.queue.begin_stopping(id, worker, fence).await?;
                self.queue.finish_cancelled(id, worker, fence).await?;
            }
            End::Budget(reason) => {
                self.queue
                    .budget_stop(id, worker, fence, evidence(reason))
                    .await?
            }
            End::Failed(reason) => self.queue.fail(id, worker, fence, evidence(reason)).await?,
        }
        Ok(())
    }
}
