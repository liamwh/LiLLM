use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use lillm_registry::specs::JobEnvelope;
use lillm_registry::{
    ClaimedJob, Db, GpuLock, JobStatus, LockError, SystemLiveness, WorkerIdentity, WorkerLiveness,
    WorkerState,
};
use lillm_telemetry::ledger::Ledger;
use tokio::io::AsyncWriteExt;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::WorkerError;
use super::process::{
    self, DONE, GPU_BUSY, GRANT, HEARTBEAT, Launch, NEXT, READY, RECEIPT, STOP, ValidationFrame,
};

/// The verified job, attempt fence and step gate for a single child process.
///
/// A handler is called with one initial permit already granted. Before starting
/// another bounded unit, wait for `authorize_step`. Include GPU synchronisation
/// or I/O completion in the unit. Only pinned, synchronously reaped helpers
/// that remain in the original group may run. A stop permits cleanup only
/// shutdown grace; keep the last complete checkpoint if time runs out.
pub struct ChildContext {
    launch: Launch,
    claim: ClaimedJob,
    envelope: JobEnvelope,
    socket: UnixStream,
    control: Arc<Control>,
    permits: mpsc::Receiver<u8>,
    boundary_sealed: bool,
}

impl ChildContext {
    /// Local project home for managed artefacts.
    pub fn home(&self) -> &Path {
        &self.launch.home
    }

    /// Validated operation and device selection from the durable queue.
    pub fn envelope(&self) -> &JobEnvelope {
        &self.envelope
    }

    /// The exact claim to use with `Registry::for_attempt` for fenced publication.
    pub fn claim(&self) -> &ClaimedJob {
        &self.claim
    }

    /// Durable job ID.
    pub fn job_id(&self) -> Uuid {
        self.launch.job
    }

    /// Associated run when the job has one.
    pub fn run_id(&self) -> Option<Uuid> {
        self.claim.record.run_id
    }

    /// Attempt ID for logs and artefact staging (unique even on an explicit retry).
    pub fn attempt_id(&self) -> Uuid {
        self.launch.attempt
    }

    /// Parent worker incarnation ID as stored in the queue.
    pub fn worker_id(&self) -> &str {
        &self.claim.worker_id
    }

    /// Current attempt's registry fencing token.
    pub fn fence(&self) -> u64 {
        self.launch.fence
    }

    /// Exact owner approval used for this attempt.
    pub fn approval_id(&self) -> Uuid {
        self.launch.approval
    }

    /// Held electricity reservation for this job.
    pub fn reservation_id(&self) -> Uuid {
        self.launch.reservation
    }

    /// Signals that no more compute may begin. Cleanup is separately bounded.
    pub fn cancellation_token(&self) -> CancellationToken {
        self.control.cancel.clone()
    }

    /// End the current unit and wait for measured accounting and authority for
    /// another. This is a blocking call intended for synchronous dispatch hooks.
    pub fn authorize_step(&mut self) -> Result<(), WorkerError> {
        if self.control.cancel.is_cancelled() {
            return Err(WorkerError::Stopped);
        }
        if !std::mem::take(&mut self.boundary_sealed)
            && !self.control.active.swap(false, Ordering::AcqRel)
        {
            return Err(WorkerError::Protocol("no active compute permit"));
        }
        self.socket.write_all(&[NEXT])?;
        self.wait_for_grant()
    }

    /// Seal a completed validation's canonical metrics line with the supervisor.
    ///
    /// Call immediately after flushing the line, including its trailing newline
    /// in `event_sha256`. This ends the current permit and waits for durable
    /// acknowledgement, not permission to start new work. Call
    /// [`Self::authorize_step`] before the next unit. If stopped before the
    /// acknowledgement, keep the line: the supervisor may already have sealed it.
    pub fn record_validation_boundary(
        &mut self,
        step: u64,
        sequence: u64,
        event_sha256: [u8; 32],
    ) -> Result<(), WorkerError> {
        if self.control.cancel.is_cancelled() {
            return Err(WorkerError::Stopped);
        }
        if !self.control.active.swap(false, Ordering::AcqRel) {
            return Err(WorkerError::Protocol("no active validation permit"));
        }
        ValidationFrame {
            step,
            sequence,
            event_sha256,
        }
        .send(&mut self.socket)?;
        self.wait_for(RECEIPT)?;
        self.boundary_sealed = true;
        Ok(())
    }

    fn wait_for_grant(&self) -> Result<(), WorkerError> {
        self.wait_for(GRANT)?;
        if self.control.cancel.is_cancelled() {
            return Err(WorkerError::Stopped);
        }
        Ok(())
    }

    fn wait_for(&self, expected: u8) -> Result<(), WorkerError> {
        let response = self.permits.recv().map_err(|_| WorkerError::Stopped)?;
        if response == expected {
            Ok(())
        } else {
            Err(WorkerError::Protocol(
                "unexpected supervisor acknowledgement",
            ))
        }
    }
}

struct Control {
    cancel: CancellationToken,
    active: AtomicBool,
}

/// Entry point for the hidden CLI child command. Direct invocation has no
/// authenticated supervisor, claim or budget permit and cannot call `execute`.
/// Run once in a dedicated process, which must exit when this returns. Dispatch
/// must return only once the work and any threads it started have ended.
#[tracing::instrument(skip_all, err)]
pub async fn run_child<F, Fut>(execute: F) -> Result<(), WorkerError>
where
    F: FnOnce(ChildContext) -> Fut,
    Fut: Future<Output = Result<(), Box<dyn std::error::Error + Send + Sync>>>,
{
    let (mut socket, parent) = process::connect()?;
    super::group::require_leader()?;
    let launch = timeout(
        Duration::from_secs(30),
        process::receive_launch(&mut socket),
    )
    .await
    .map_err(|_| WorkerError::Watchdog("launch frame not received"))??;
    if !launch.timing.valid() || launch.slot_cost <= 0 {
        return Err(WorkerError::Protocol("invalid child deadlines or budget"));
    }

    let locks = launch.home.join("locks");
    let executor = process::try_lock(&locks.join("worker-executor.lock"))?.ok_or(
        WorkerError::Protocol("previous executor still owns the project lease"),
    )?;
    let (claim, envelope) = verify(&launch, parent).await?;
    let gpu = if envelope.requires_cuda {
        let mut holder = WorkerIdentity::current(true, serde_json::Value::Null);
        holder.worker_id = launch.worker;
        match GpuLock::try_acquire(&locks, holder) {
            Ok(lock) => Some(lock),
            Err(LockError::AlreadyHeld { .. }) => {
                socket.write_u8(GPU_BUSY).await?;
                return Err(WorkerError::Protocol("GPU lease unavailable"));
            }
            Err(error) => return Err(io::Error::other(error).into()),
        }
    } else {
        None
    };

    let socket = socket.into_std()?;
    socket.set_nonblocking(false)?;
    socket.set_write_timeout(Some(launch.timing.poll))?;
    let mut requests = socket.try_clone()?;
    let mut completion = requests.try_clone()?;
    let (sender, permits) = mpsc::sync_channel(1);
    let control = Arc::new(Control {
        cancel: CancellationToken::new(),
        active: AtomicBool::new(false),
    });
    let watchdog = Arc::clone(&control);
    let timing = launch.timing;
    std::thread::Builder::new()
        .name("lillm-child-watchdog".into())
        .spawn(move || {
            // Hold both leases through process exit, including native runtime
            // shutdown. Kernel close, not handler return, releases them.
            let _leases = (executor, gpu);
            guard(socket, timing, &watchdog, sender);
        })?;
    requests.write_all(&[READY])?;
    let context = ChildContext {
        launch,
        claim,
        envelope,
        boundary_sealed: false,
        socket: requests,
        control: Arc::clone(&control),
        permits,
    };
    context.wait_for_grant()?;
    execute(context).await.map_err(WorkerError::Handler)?;
    control.active.store(false, Ordering::Release);
    completion.write_all(&[DONE])?;
    Ok(())
}

async fn verify(launch: &Launch, parent: u32) -> Result<(ClaimedJob, JobEnvelope), WorkerError> {
    let db = Db::open(&launch.database).await?;
    let owner = db
        .registry()
        .get_worker(launch.worker)
        .await?
        .ok_or(WorkerError::Protocol("supervisor is not registered"))?;
    if owner.state != WorkerState::Online
        || owner.identity.pid != parent
        || owner.identity.process_start_time_ticks.is_none()
        || owner.identity.boot_id.is_none()
        || !SystemLiveness.is_alive(&owner.identity)
    {
        return Err(WorkerError::Protocol(
            "supervisor process identity does not match",
        ));
    }
    let worker_id = launch.worker.to_string();
    let record = db
        .jobs()
        .get(launch.job)
        .await?
        .ok_or(WorkerError::Protocol("missing claimed job"))?;
    if record.status != JobStatus::Running
        || record.claimed_by.as_deref() != Some(worker_id.as_str())
        || record.fence != Some(launch.fence)
        || record
            .progress_json
            .get("attempt_id")
            .and_then(serde_json::Value::as_str)
            .and_then(|id| Uuid::parse_str(id).ok())
            != Some(launch.attempt)
    {
        return Err(WorkerError::Protocol(
            "job attempt no longer belongs to supervisor",
        ));
    }
    let envelope = super::supervisor::checked_envelope(&record)?;
    if envelope.requires_cuda && (!owner.identity.cuda || !cfg!(feature = "cuda")) {
        return Err(WorkerError::Protocol(
            "child does not support requested CUDA",
        ));
    }
    let ledger = Ledger::open(&launch.database).await?;
    let reservation = ledger.reservation_for_job(launch.job).await?;
    if reservation.id != launch.reservation
        || reservation.approval.id != launch.approval
        || reservation.run_id != record.run_id
        || (reservation.approval.terms.is_fixture && (!cfg!(test) || envelope.requires_cuda))
        || !ledger
            .check_budget(reservation.id, launch.slot_cost)
            .await?
    {
        return Err(WorkerError::Protocol(
            "no valid held reservation for this job",
        ));
    }
    Ok((
        ClaimedJob {
            record,
            worker_id,
            fence: launch.fence,
        },
        envelope,
    ))
}

// Runs outside the executor runtime. A blocking kernel, SQL wait or wedged
// executor task cannot delay it. EOF is an unclean stop, not a shutdown permit.
fn guard(
    mut socket: UnixStream,
    timing: super::WorkerTiming,
    control: &Control,
    grants: mpsc::SyncSender<u8>,
) {
    let lifetime = Instant::now() + timing.max_runtime + timing.shutdown;
    let mut contact = Instant::now() + timing.silence();
    let mut step = None;
    let mut grant = Some(grants);
    let mut byte = [0];
    loop {
        let active = control.active.load(Ordering::Acquire);
        let deadline = if active {
            step.unwrap_or(lifetime)
        } else {
            lifetime
        }
        .min(contact)
        .min(lifetime);
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero()
            || socket
                .set_read_timeout(Some(remaining.min(timing.poll)))
                .is_err()
        {
            break;
        }
        match socket.read_exact(&mut byte) {
            Ok(()) => match byte[0] {
                HEARTBEAT if grant.is_some() => contact = Instant::now() + timing.silence(),
                GRANT if !control.active.load(Ordering::Acquire) => {
                    let Some(sender) = &grant else { break };
                    step = Some(Instant::now() + timing.max_step);
                    contact = Instant::now() + timing.silence();
                    control.active.store(true, Ordering::Release);
                    if sender.try_send(GRANT).is_err() {
                        break;
                    }
                }
                RECEIPT if !control.active.load(Ordering::Acquire) => {
                    let Some(sender) = &grant else { break };
                    contact = Instant::now() + timing.silence();
                    if sender.try_send(RECEIPT).is_err() {
                        break;
                    }
                }
                STOP if grant.is_some() => {
                    control.cancel.cancel();
                    control.active.store(false, Ordering::Release);
                    grant = None;
                    contact = Instant::now() + timing.shutdown;
                }
                _ => break,
            },
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) => {}
            Err(_) => break,
        }
    }
    super::group::kill_self();
}
