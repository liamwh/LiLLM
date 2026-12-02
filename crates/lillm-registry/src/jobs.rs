//! Atomic queue claims, state transitions, cancellation and stale-worker recovery.

use std::collections::BTreeMap;

use jiff::Timestamp;
use lillm_telemetry::units::MicroEuros;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::sqlite::{SqliteConnection, SqliteRow};
use sqlx::{Row, types::Json};
use uuid::Uuid;

use crate::db::{Column, text_enum, timestamp_text};
use crate::specs::{JobEnvelope, JobSpec};
use crate::workers::heartbeat_worker;
use crate::{Db, Page, RegistryError, Watchdog, WorkerIdentity, WorkerLiveness};

text_enum! {
    /// Work that the control plane can submit to a worker.
    pub enum JobKind {
        /// Download a dataset.
        DownloadDataset => "download_dataset",
        /// Prepare dataset shards.
        PrepareDataset => "prepare_dataset",
        /// Fit a tokenizer.
        TrainTokenizer => "train_tokenizer",
        /// Pre-train a model.
        Pretrain => "pretrain",
        /// Supervised fine-tuning.
        Sft => "sft",
        /// Train low-rank adapters.
        Lora => "lora",
        /// Direct preference optimisation.
        Dpo => "dpo",
        /// Group-relative policy optimisation.
        Grpo => "grpo",
        /// Distil a teacher model.
        Distill => "distill",
        /// Evaluate a model or run.
        Evaluate => "evaluate",
        /// Measure model or runtime performance.
        Benchmark => "benchmark",
        /// Run a qualification check.
        Qualify => "qualify",
        /// Generate tokens from a model.
        Generate => "generate",
        /// Export a model artefact.
        ExportModel => "export_model",
        /// Export a derived metrics artefact.
        ExportMetrics => "export_metrics",
        /// Quantise model weights.
        Quantise => "quantise",
        /// Inspect a model or artefact.
        Inspect => "inspect",
        /// Fit sparse statistical counts on the CPU.
        StatisticalFit => "statistical_fit",
        /// Evaluate published statistical counts on the CPU.
        StatisticalEvaluate => "statistical_evaluate",
        /// Generate a continuation from statistical counts on the CPU.
        StatisticalGenerate => "statistical_generate",
    }
}

impl JobKind {
    /// Whether this kind belongs to the CPU-only statistical baseline.
    #[must_use]
    pub const fn is_statistical(self) -> bool {
        matches!(
            self,
            Self::StatisticalFit | Self::StatisticalEvaluate | Self::StatisticalGenerate
        )
    }

    fn is_training(self) -> bool {
        matches!(
            self,
            Self::Pretrain | Self::Sft | Self::Lora | Self::Dpo | Self::Grpo | Self::Distill
        )
    }
}

text_enum! {
    /// Durable state of a job.
    pub enum JobStatus {
        /// Waiting for an eligible worker.
        Queued => "queued",
        /// Checking execution prerequisites.
        Validating => "validating",
        /// Prerequisites met and resources reserved.
        Reserved => "reserved",
        /// Claimed by a worker.
        Running => "running",
        /// Cancellation recorded; the worker must stop at a step boundary.
        CancelRequested => "cancel_requested",
        /// Finishing safe shutdown work.
        Stopping => "stopping",
        /// Ended successfully.
        Completed => "completed",
        /// Ended with a failure.
        Failed => "failed",
        /// Ended by cancellation.
        Cancelled => "cancelled",
        /// Ended at the budget limit.
        BudgetStopped => "budget_stopped",
        /// Owner died before ending the attempt.
        Interrupted => "interrupted",
        /// Supervisor is reconciling a dead attempt before any retry.
        Reconciling => "reconciling",
    }
}

impl JobStatus {
    /// Whether this job has ended without requiring recovery or reconciliation.
    pub fn is_finished(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Cancelled | Self::BudgetStopped
        )
    }
}

/// Event evaluated against a job's current state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobEvent {
    /// Start prerequisite validation.
    Validate,
    /// Record that resources are reserved.
    Reserve,
    /// Claim the job for execution.
    Claim,
    /// Request cancellation (idempotent).
    RequestCancel,
    /// Begin a safe shutdown.
    BeginStopping,
    /// Finish successfully.
    Complete,
    /// Record a failure.
    Fail,
    /// Acknowledge cancellation.
    Cancel,
    /// Stop at a budget limit.
    BudgetStop,
    /// Confirm the job owner is dead.
    Interrupt,
    /// Start reconciling the interrupted attempt.
    BeginReconciliation,
    /// Make the reconciled job available again.
    Requeue,
}

/// State machine for spec §9.1. An undefined pair is an invalid transition.
/// Repeated cancellation is a no-op once stopping or after an attempt ends.
pub fn transition(from: JobStatus, event: JobEvent) -> Option<JobStatus> {
    use JobEvent as E;
    use JobStatus as S;
    Some(match (from, event) {
        (S::Queued, E::Validate) => S::Validating,
        (S::Validating, E::Reserve) => S::Reserved,
        (S::Queued | S::Reserved, E::Claim) => S::Running,
        (S::Queued, E::RequestCancel) => S::Cancelled,
        (S::Validating | S::Reserved | S::Running, E::RequestCancel) => S::CancelRequested,
        (_, E::RequestCancel) => from,
        (S::Running | S::CancelRequested, E::BeginStopping) => S::Stopping,
        (S::Running, E::Complete) => S::Completed,
        (S::Validating | S::Reserved | S::Running | S::CancelRequested | S::Stopping, E::Fail) => {
            S::Failed
        }
        (S::CancelRequested | S::Stopping, E::Cancel) => S::Cancelled,
        (S::Running | S::CancelRequested | S::Stopping, E::BudgetStop) => S::BudgetStopped,
        (S::Running | S::CancelRequested | S::Stopping, E::Interrupt) => S::Interrupted,
        (S::Interrupted, E::BeginReconciliation) => S::Reconciling,
        (S::Reconciling, E::Requeue) => S::Queued,
        _ => return None,
    })
}

fn next(from: JobStatus, event: JobEvent) -> Result<JobStatus, RegistryError> {
    transition(from, event).ok_or(RegistryError::InvalidTransition { from, event })
}

/// Input for a new job. Handler-specific payload validation is outside the registry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewJob {
    /// Work to perform.
    pub kind: JobKind,
    /// Related run, if applicable.
    pub run_id: Option<Uuid>,
    /// Handler-specific request.
    pub payload: Value,
    /// Higher numbers are claimed first.
    pub priority: i32,
    /// Key used to deduplicate submissions in this database.
    pub idempotency_key: Option<String>,
    /// Maximum job cost, in millionths of a euro.
    pub max_cost_micro_eur: Option<MicroEuros>,
}

/// Persisted durable job and the latest attempt's state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobRecord {
    /// Stable job ID across attempts.
    pub id: Uuid,
    /// Work to perform.
    pub kind: JobKind,
    /// Current job state.
    pub status: JobStatus,
    /// Related run, if applicable.
    pub run_id: Option<Uuid>,
    /// Handler-specific request.
    pub payload: Value,
    /// Higher numbers are claimed first.
    pub priority: i32,
    /// Key originally used to submit the job, even after reuse by another job.
    pub idempotency_key: Option<String>,
    /// Maximum job cost, in millionths of a euro.
    pub max_cost_micro_eur: Option<MicroEuros>,
    /// Creation time. Persisted jobs always have one.
    pub created_at: Option<Timestamp>,
    /// When the latest attempt started.
    pub started_at: Option<Timestamp>,
    /// When the latest attempt ended.
    pub finished_at: Option<Timestamp>,
    /// Whether a cancellation was requested.
    pub cancel_requested: bool,
    /// First recorded reason for requesting cancellation.
    pub cancel_reason: Option<String>,
    /// Worker ID of the latest attempt.
    pub claimed_by: Option<String>,
    /// Database-wide, monotonically increasing token of the latest attempt.
    pub fence: Option<u64>,
    /// Latest job heartbeat of the current attempt.
    pub heartbeat_at: Option<Timestamp>,
    /// Latest worker-reported progress for the attempt.
    pub progress_json: Value,
    /// Result reported by the worker.
    pub result_json: Option<Value>,
    /// Failure or reconciliation evidence.
    pub error_json: Option<Value>,
    /// Number of times a worker has claimed the job.
    pub attempt: u32,
}

impl sqlx::FromRow<'_, SqliteRow> for JobRecord {
    fn from_row(row: &SqliteRow) -> Result<Self, sqlx::Error> {
        Ok(Self {
            id: Column::decode(row, "id")?,
            kind: Column::decode(row, "kind")?,
            status: Column::decode(row, "status")?,
            run_id: Column::decode(row, "run_id")?,
            payload: Column::decode(row, "payload")?,
            priority: Column::decode(row, "priority")?,
            idempotency_key: Column::decode(row, "idempotency_key")?,
            max_cost_micro_eur: Column::decode(row, "max_cost_micro_eur")?,
            created_at: Column::decode(row, "created_at")?,
            started_at: Column::decode(row, "started_at")?,
            finished_at: Column::decode(row, "finished_at")?,
            cancel_requested: Column::decode(row, "cancel_requested")?,
            cancel_reason: Column::decode(row, "cancel_reason")?,
            claimed_by: Column::decode(row, "claimed_by")?,
            fence: Column::decode(row, "fence")?,
            heartbeat_at: Column::decode(row, "heartbeat_at")?,
            progress_json: Column::decode(row, "progress_json")?,
            result_json: Column::decode(row, "result_json")?,
            error_json: Column::decode(row, "error_json")?,
            attempt: Column::decode(row, "attempt")?,
        })
    }
}

/// A job and the credentials required to mutate its attempt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClaimedJob {
    /// Job after the successful claim.
    pub record: JobRecord,
    /// Worker that owns this attempt.
    pub worker_id: String,
    /// Fencing token required for attempt mutations.
    pub fence: u64,
}

/// Result of a durable enqueue or idempotency-key replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnqueueOutcome {
    /// This call inserted a new job.
    Created(JobRecord),
    /// The key is already associated with this job.
    Existing(JobRecord),
}

/// Result of an idempotent cancellation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelOutcome {
    /// Cancellation was recorded or is already in progress.
    Requested,
    /// There is no active attempt to cancel.
    AlreadyFinished(JobStatus),
}

/// Optional exact matches for queue listings. All specified filters must match.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobFilter {
    /// Match this kind.
    pub kind: Option<JobKind>,
    /// Match this status.
    pub status: Option<JobStatus>,
    /// Match jobs belonging to this run.
    pub run_id: Option<Uuid>,
}

/// Results of one recovery pass. No jobs are retried automatically.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryReport {
    /// Jobs changed to interrupted in this pass.
    pub interrupted_jobs: Vec<Uuid>,
    /// Live workers whose heartbeats were stale. The supervisor decides what to do.
    pub stale_live_workers: Vec<Uuid>,
}

/// Durable queue borrowing a database connection manager.
pub struct JobQueue<'db> {
    db: &'db Db,
    watchdog: Watchdog,
}

impl<'db> JobQueue<'db> {
    /// Use the shared queue with default supervision timings.
    pub fn new(db: &'db Db) -> Self {
        Self {
            db,
            watchdog: Watchdog::default(),
        }
    }

    /// Configure recovery's heartbeat TTL from the worker's watchdog settings.
    #[must_use]
    pub fn with_watchdog(mut self, watchdog: Watchdog) -> Self {
        self.watchdog = watchdog;
        self
    }

    /// Create a job unless its key is already associated with any job.
    /// A new primary training job must be eligible to start or resume its run.
    pub async fn enqueue(&self, job: NewJob) -> Result<EnqueueOutcome, RegistryError> {
        self.enqueue_with_reuse(job, false).await
    }

    /// Optionally reuse a key only when its prior job is terminal, not pending reconciliation.
    /// Job creation and updating the key's binding commit together in one transaction.
    pub async fn enqueue_with_reuse(
        &self,
        job: NewJob,
        reuse_finished_key: bool,
    ) -> Result<EnqueueOutcome, RegistryError> {
        let mut tx = self.db.begin_write().await?;
        if let Some(key) = job.idempotency_key.as_deref()
            && let Some(existing) = sqlx::query_as::<_, JobRecord>(
                "SELECT jobs.* FROM idempotency_keys JOIN jobs ON jobs.id = idempotency_keys.job_id
                 WHERE idempotency_keys.key = ?1",
            )
            .bind(key)
            .fetch_optional(&mut *tx)
            .await?
            && !(reuse_finished_key && existing.status.is_finished())
        {
            tx.commit().await?;
            return Ok(EnqueueOutcome::Existing(existing));
        }

        check_primary_submission(&mut tx, &job).await?;
        check_export_submission(&mut tx, &job).await?;
        check_statistical_submission(&mut tx, &job).await?;

        let id = Uuid::now_v7();
        let now = timestamp_text(Timestamp::now());
        let record = sqlx::query_as::<_, JobRecord>(
            "INSERT INTO jobs (id, kind, status, run_id, payload, priority, idempotency_key, max_cost_micro_eur, created_at)
             VALUES (?1, ?2, 'queued', ?3, ?4, ?5, ?6, ?7, ?8) RETURNING *",
        )
        .bind(id.encode()).bind(job.kind.encode()).bind(job.run_id.encode())
        .bind(job.payload.encode()).bind(job.priority).bind(job.idempotency_key.as_deref())
        .bind(job.max_cost_micro_eur.map(MicroEuros::get)).bind(now.as_str())
        .fetch_one(&mut *tx).await?;
        if let Some(key) = job.idempotency_key {
            sqlx::query!(
                "INSERT INTO idempotency_keys (key, job_id, created_at) VALUES (?1, ?2, ?3)
                 ON CONFLICT (key) DO UPDATE SET job_id = excluded.job_id, created_at = excluded.created_at",
                key, id.hyphenated(), now,
            ).execute(&mut *tx).await?;
        }
        tx.commit().await?;
        Ok(EnqueueOutcome::Created(record))
    }

    /// Read the latest durable record for a job.
    pub async fn get(&self, id: Uuid) -> Result<Option<JobRecord>, RegistryError> {
        Ok(sqlx::query_as("SELECT * FROM jobs WHERE id = ?1")
            .bind(id.encode())
            .fetch_optional(self.db.pool())
            .await?)
    }

    /// Claim the highest-priority, oldest queued or reserved job supported by the worker.
    pub async fn claim_next(
        &self,
        worker: &WorkerIdentity,
    ) -> Result<Option<ClaimedJob>, RegistryError> {
        self.claim(worker, None).await
    }

    /// Also constrain claims to a worker's implemented job kinds. An empty slice claims nothing.
    pub async fn claim_next_with_kinds(
        &self,
        worker: &WorkerIdentity,
        kinds: &[JobKind],
    ) -> Result<Option<ClaimedJob>, RegistryError> {
        self.claim(worker, Some(kinds)).await
    }

    async fn claim(
        &self,
        worker: &WorkerIdentity,
        kinds: Option<&[JobKind]>,
    ) -> Result<Option<ClaimedJob>, RegistryError> {
        let mut tx = self.db.begin_write().await?;
        let now = Timestamp::now();
        heartbeat_worker(&mut tx, worker, now).await?;
        let job = sqlx::query(
            "SELECT id, status FROM jobs WHERE status IN ('queued', 'reserved')
                AND (?1 OR json_type(payload, '$.requires_cuda') IS NOT 'true')
                AND (?2 IS NULL OR kind IN (SELECT value FROM json_each(?2)))
             ORDER BY priority DESC, created_at, id LIMIT 1",
        )
        .bind(worker.cuda)
        .bind(kinds.map(Json))
        .fetch_optional(&mut *tx)
        .await?;
        let Some(job) = job else {
            tx.commit().await?;
            return Ok(None);
        };
        let job_id = Uuid::decode(&job, "id")?;
        let next_status = next(JobStatus::decode(&job, "status")?, JobEvent::Claim)?;
        // Job records are retained, including the token on a recovered job.
        // A serialized MAX + 1 is therefore globally monotonic without a second table.
        let previous =
            sqlx::query_scalar!("SELECT coalesce(max(fence), 0) AS \"fence!: i64\" FROM jobs")
                .fetch_one(&mut *tx)
                .await?;
        let fence = previous
            .checked_add(1)
            .ok_or(RegistryError::FenceExhausted)?;
        let worker_id = worker.worker_id.to_string();
        let record = sqlx::query_as(
            "UPDATE jobs SET status = ?2, claimed_by = ?3, fence = ?4,
                 started_at = ?5, heartbeat_at = ?5, attempt = attempt + 1 WHERE id = ?1 RETURNING *",
        ).bind(job_id.encode()).bind(next_status.encode()).bind(worker_id.as_str()).bind(fence)
            .bind(now.encode()).fetch_one(&mut *tx).await?;
        tx.commit().await?;
        Ok(Some(ClaimedJob {
            record,
            worker_id,
            fence: fence as u64,
        }))
    }

    /// Register this worker or refresh its process-level heartbeat. Worker IDs cannot be reused.
    pub async fn heartbeat_worker(&self, identity: &WorkerIdentity) -> Result<(), RegistryError> {
        let mut tx = self.db.begin_write().await?;
        heartbeat_worker(&mut tx, identity, Timestamp::now()).await?;
        tx.commit().await?;
        Ok(())
    }

    /// Record progress iff this worker still owns the running attempt.
    pub async fn heartbeat(
        &self,
        job_id: Uuid,
        worker_id: &str,
        fence: u64,
        progress: Value,
    ) -> Result<bool, RegistryError> {
        let Ok(fence) = i64::try_from(fence) else {
            return Ok(false);
        };
        let mut tx = self.db.begin_write().await?;
        let now = timestamp_text(Timestamp::now());
        let updated = sqlx::query!(
            "UPDATE jobs SET heartbeat_at = max(heartbeat_at, ?4), progress_json = ?5
             WHERE id = ?1 AND claimed_by = ?2 AND fence = ?3 AND status = 'running'",
            job_id.hyphenated(),
            worker_id,
            fence,
            now,
            Json(progress),
        )
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(updated.rows_affected() == 1)
    }

    /// Cancel a queued job immediately or persist a request for the active worker.
    /// Replays never replace the original reason or finish time.
    pub async fn request_cancel(
        &self,
        job_id: Uuid,
        reason: &str,
    ) -> Result<CancelOutcome, RegistryError> {
        let mut tx = self.db.begin_write().await?;
        let status = job_state(&mut tx, job_id).await?.status;
        let target = next(status, JobEvent::RequestCancel)?;
        if status.is_finished() || matches!(status, JobStatus::Interrupted | JobStatus::Reconciling)
        {
            tx.commit().await?;
            return Ok(CancelOutcome::AlreadyFinished(status));
        }
        // Stopping can also have been entered without a cancellation request.
        let finished_at = (target == JobStatus::Cancelled).then(Timestamp::now);
        sqlx::query(
            "UPDATE jobs SET status = ?2, cancel_requested = 1, cancel_reason = ?3,
                 finished_at = coalesce(?4, finished_at) WHERE id = ?1 AND cancel_requested = 0",
        )
        .bind(job_id.encode())
        .bind(target.encode())
        .bind(reason)
        .bind(finished_at.encode())
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(CancelOutcome::Requested)
    }

    /// Whether cancellation was requested. This does not assert ownership of the job.
    pub async fn stop_requested(&self, job_id: Uuid) -> Result<bool, RegistryError> {
        sqlx::query_scalar!(
            "SELECT cancel_requested AS \"cancel_requested!: bool\" FROM jobs WHERE id = ?1",
            job_id.hyphenated(),
        )
        .fetch_optional(self.db.pool())
        .await?
        .ok_or(RegistryError::JobNotFound(job_id))
    }

    /// Move an unclaimed job through preflight, record a preflight failure, or acknowledge
    /// cancellation before a worker starts. An owned attempt requires a fenced operation.
    pub async fn update_unclaimed_status(
        &self,
        job_id: Uuid,
        event: JobEvent,
    ) -> Result<(), RegistryError> {
        let mut tx = self.db.begin_write().await?;
        let state = job_state(&mut tx, job_id).await?;
        let invalid = RegistryError::InvalidTransition {
            from: state.status,
            event,
        };
        if state.has_started
            || !matches!(
                event,
                JobEvent::Validate | JobEvent::Reserve | JobEvent::Fail | JobEvent::Cancel
            )
        {
            return Err(invalid);
        }
        let target = next(state.status, event)?;
        let finished_at = target
            .is_finished()
            .then(|| timestamp_text(Timestamp::now()));
        sqlx::query!(
            "UPDATE jobs SET status = ?2, finished_at = ?3 WHERE id = ?1",
            job_id.hyphenated(),
            target.as_str(),
            finished_at,
        )
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }

    /// End an owned running attempt successfully.
    pub async fn complete(
        &self,
        job_id: Uuid,
        worker_id: &str,
        fence: u64,
        result: Value,
    ) -> Result<(), RegistryError> {
        self.worker_transition(
            job_id,
            worker_id,
            fence,
            JobEvent::Complete,
            Some(result),
            None,
        )
        .await
    }

    /// End an owned attempt with a failure and record the error.
    pub async fn fail(
        &self,
        job_id: Uuid,
        worker_id: &str,
        fence: u64,
        error: Value,
    ) -> Result<(), RegistryError> {
        self.worker_transition(job_id, worker_id, fence, JobEvent::Fail, None, Some(error))
            .await
    }

    /// Start safe shutdown of an owned attempt.
    pub async fn begin_stopping(
        &self,
        job_id: Uuid,
        worker_id: &str,
        fence: u64,
    ) -> Result<(), RegistryError> {
        self.worker_transition(
            job_id,
            worker_id,
            fence,
            JobEvent::BeginStopping,
            None,
            None,
        )
        .await
    }

    /// End an owned attempt after honouring cancellation.
    pub async fn finish_cancelled(
        &self,
        job_id: Uuid,
        worker_id: &str,
        fence: u64,
    ) -> Result<(), RegistryError> {
        self.worker_transition(job_id, worker_id, fence, JobEvent::Cancel, None, None)
            .await
    }

    /// End an owned attempt which cannot continue within its budget.
    pub async fn budget_stop(
        &self,
        job_id: Uuid,
        worker_id: &str,
        fence: u64,
        result: Value,
    ) -> Result<(), RegistryError> {
        self.worker_transition(
            job_id,
            worker_id,
            fence,
            JobEvent::BudgetStop,
            Some(result),
            None,
        )
        .await
    }

    async fn worker_transition(
        &self,
        job_id: Uuid,
        worker_id: &str,
        fence: u64,
        event: JobEvent,
        result: Option<Value>,
        error: Option<Value>,
    ) -> Result<(), RegistryError> {
        let mut tx = self.db.begin_write().await?;
        let state = job_state(&mut tx, job_id).await?;
        if state.claimed_by.as_deref() != Some(worker_id)
            || state.fence != Some(fence)
            || matches!(
                state.status,
                JobStatus::Queued | JobStatus::Interrupted | JobStatus::Reconciling
            )
        {
            return Err(RegistryError::StaleFence(job_id));
        }
        let target = next(state.status, event)?;
        let finished_at = target.is_finished().then(Timestamp::now);
        sqlx::query("UPDATE jobs SET status = ?2, finished_at = ?3, result_json = ?4, error_json = ?5 WHERE id = ?1")
            .bind(job_id.encode()).bind(target.encode()).bind(finished_at.encode())
            .bind(result.map(Json)).bind(error.map(Json)).execute(&mut *tx).await?;
        tx.commit().await?;
        Ok(())
    }

    /// Mark an interrupted attempt as under review. This does not retry any work.
    pub async fn begin_reconciliation(&self, job_id: Uuid) -> Result<(), RegistryError> {
        let mut tx = self.db.begin_write().await?;
        let target = next(
            job_state(&mut tx, job_id).await?.status,
            JobEvent::BeginReconciliation,
        )?;
        sqlx::query("UPDATE jobs SET status = ?2 WHERE id = ?1")
            .bind(job_id.encode())
            .bind(target.encode())
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(())
    }

    /// Requeue only after the supervisor has reconciled logs, artefacts and budget.
    /// The historic fence remains allocated. A subsequent claim gets a new one.
    pub async fn requeue_reconciled(&self, job_id: Uuid) -> Result<(), RegistryError> {
        let mut tx = self.db.begin_write().await?;
        let target = next(job_state(&mut tx, job_id).await?.status, JobEvent::Requeue)?;
        sqlx::query(
            "UPDATE jobs SET status = ?2, started_at = NULL, finished_at = NULL,
                 cancel_requested = 0, cancel_reason = NULL, heartbeat_at = NULL,
                 progress_json = 'null', result_json = NULL, error_json = NULL WHERE id = ?1",
        )
        .bind(job_id.encode())
        .bind(target.encode())
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }

    /// Interrupt only stale attempts whose exact worker incarnation is no longer alive.
    /// A stale heartbeat from a live worker is reported, never treated as proof of death.
    pub async fn recover(
        &self,
        liveness: &dyn WorkerLiveness,
    ) -> Result<RecoveryReport, RegistryError> {
        self.recover_at(liveness, Timestamp::now()).await
    }

    async fn recover_at(
        &self,
        liveness: &dyn WorkerLiveness,
        now: Timestamp,
    ) -> Result<RecoveryReport, RegistryError> {
        let ttl = self.watchdog.heartbeat_ttl;
        let nanos = i128::from(ttl.as_secs()) * 1_000_000_000 + i128::from(ttl.subsec_nanos());
        let cutoff =
            Timestamp::from_nanosecond(now.as_nanosecond() - nanos).unwrap_or(Timestamp::MIN);
        let cutoff = timestamp_text(cutoff);
        let owners = {
            let rows = sqlx::query(
                "SELECT j.id AS job_id, j.fence, w.* FROM workers w
                 LEFT JOIN jobs j ON j.claimed_by = w.worker_id
                   AND j.status IN ('running', 'cancel_requested', 'stopping')
                   AND (j.heartbeat_at IS NULL OR j.heartbeat_at < ?1)
                 WHERE w.last_heartbeat_at < ?1 AND (w.state = 'online' OR j.id IS NOT NULL)
                 ORDER BY w.worker_id, j.id",
            )
            .bind(cutoff.as_str())
            .fetch_all(self.db.pool())
            .await?;
            let mut owners = BTreeMap::<Uuid, (WorkerIdentity, Vec<(Uuid, i64)>)>::new();
            for row in rows {
                let owner_id = Uuid::decode(&row, "worker_id")?;
                let (_, attempts) = match owners.entry(owner_id) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert((WorkerIdentity::from_row(&row)?, Vec::new()))
                    }
                };
                if let Some(job_id) = Option::<Uuid>::decode(&row, "job_id")? {
                    attempts.push((job_id, row.try_get("fence")?));
                }
            }
            owners
        };

        // Probes are supplied by the caller. Do not hold a connection or
        // a SQLite writer lock while invoking them.
        let mut report = RecoveryReport::default();
        let mut dead = Vec::new();
        for (id, (identity, attempts)) in owners {
            if liveness.is_alive(&identity) {
                report.stale_live_workers.push(id);
            } else {
                dead.push((id, attempts));
            }
        }
        if dead.is_empty() {
            return Ok(report);
        }

        let mut tx = self.db.begin_write().await?;
        let now = timestamp_text(now);
        let note = json!({"reason": "worker process exited; reconcile before retry"});
        for (owner, attempts) in dead {
            let owner = owner.to_string();
            for (job_id, fence) in attempts {
                // A heartbeat, completion or new claim may have won the
                // race with the probe. Re-check under the writer lock.
                let state = sqlx::query(
                    "SELECT j.status FROM jobs j JOIN workers w ON j.claimed_by = w.worker_id
                     WHERE j.id = ?1 AND j.claimed_by = ?2 AND j.fence = ?3
                       AND (j.heartbeat_at IS NULL OR j.heartbeat_at < ?4) AND w.last_heartbeat_at < ?4",
                ).bind(job_id.encode()).bind(owner.as_str()).bind(fence).bind(cutoff.as_str())
                    .fetch_optional(&mut *tx).await?
                    .map(|row| JobStatus::decode(&row, "status")).transpose()?;
                if let Some(target) = state.and_then(|state| transition(state, JobEvent::Interrupt))
                {
                    sqlx::query("UPDATE jobs SET status = ?2, finished_at = ?3, error_json = ?4 WHERE id = ?1")
                        .bind(job_id.encode()).bind(target.encode()).bind(now.as_str()).bind(Json(&note))
                        .execute(&mut *tx).await?;
                    report.interrupted_jobs.push(job_id);
                }
            }
            sqlx::query!(
                "UPDATE workers SET state = 'offline' WHERE worker_id = ?1 AND last_heartbeat_at < ?2",
                owner, cutoff,
            ).execute(&mut *tx).await?;
        }
        tx.commit().await?;
        Ok(report)
    }

    /// List jobs in creation order, with ties broken by job ID.
    pub async fn list(
        &self,
        filter: JobFilter,
        page: Page,
    ) -> Result<Vec<JobRecord>, RegistryError> {
        let (limit, offset) = page.bounds()?;
        Ok(sqlx::query_as(
            "SELECT * FROM jobs WHERE (?1 IS NULL OR kind = ?1) AND (?2 IS NULL OR status = ?2)
                 AND (?3 IS NULL OR run_id = ?3) ORDER BY created_at, id LIMIT ?4 OFFSET ?5",
        )
        .bind(filter.kind.encode())
        .bind(filter.status.encode())
        .bind(filter.run_id.encode())
        .bind(limit)
        .bind(offset)
        .fetch_all(self.db.pool())
        .await?)
    }
}

// Check under the same immediate writer lock as enqueue. The worker still
// verifies the native checkpoint contents, which are outside the database.
async fn check_primary_submission(
    conn: &mut SqliteConnection,
    job: &NewJob,
) -> Result<(), RegistryError> {
    let Some(run_id) = job.run_id.filter(|_| job.kind.is_training()) else {
        return Ok(());
    };
    let checkpoint = match job.payload.get("resume_checkpoint_id") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_str()
                .and_then(|id| Uuid::parse_str(id).ok())
                .ok_or(RegistryError::RunNotAdmissible(run_id))?,
        ),
    };
    let state: Option<(bool, bool)> = sqlx::query_as(
        "SELECT EXISTS(SELECT 1 FROM jobs WHERE run_id = r.id AND kind = r.kind
                    AND kind IN ('pretrain', 'sft', 'lora', 'dpo', 'grpo', 'distill')
                    AND status NOT IN ('completed', 'failed', 'cancelled', 'budget_stopped')),
            CASE WHEN ?3 IS NULL THEN r.status = 'queued' AND r.last_checkpoint_id IS NULL
                 ELSE r.status IN ('cancelled', 'budget_stopped', 'failed', 'interrupted')
                     AND r.last_checkpoint_id IS ?3 AND EXISTS(
                         SELECT 1 FROM checkpoints AS c WHERE c.id = ?3 AND c.run_id = r.id
                             AND c.verified = 1 AND c.kind IN ('initial', 'periodic', 'best', 'final')
                     ) END
         FROM runs AS r WHERE r.id = ?1 AND r.kind = ?2",
    )
    .bind(run_id.encode())
    .bind(job.kind.encode())
    .bind(checkpoint.encode())
    .fetch_optional(conn)
    .await?;
    match state {
        Some((true, _)) => Err(RegistryError::PrimaryJobConflict(run_id)),
        Some((false, false)) => Err(RegistryError::RunNotAdmissible(run_id)),
        None if checkpoint.is_some() => Err(RegistryError::RunNotAdmissible(run_id)),
        _ => Ok(()),
    }
}

async fn check_export_submission(
    conn: &mut SqliteConnection,
    job: &NewJob,
) -> Result<(), RegistryError> {
    if matches!(
        job.kind,
        JobKind::ExportModel | JobKind::ExportMetrics | JobKind::Quantise
    ) && let Some(id) = job
        .payload
        .get("export_id")
        .and_then(Value::as_str)
        .and_then(|id| Uuid::parse_str(id).ok())
    {
        let exists: bool = sqlx::query_scalar(
            "SELECT EXISTS(SELECT 1 FROM jobs
                 WHERE kind IN ('export_model', 'export_metrics', 'quantise')
                   AND json_type(payload, '$.export_id') = 'text'
                   AND lower(replace(json_extract(payload, '$.export_id'), '-', '')) =
                       replace(?1, '-', ''))",
        )
        .bind(id.encode())
        .fetch_one(conn)
        .await?;
        if exists {
            return Err(RegistryError::ExportJobConflict(id));
        }
    }
    Ok(())
}

async fn check_statistical_submission(
    conn: &mut SqliteConnection,
    job: &NewJob,
) -> Result<(), RegistryError> {
    if !job.kind.is_statistical() {
        return Ok(());
    }
    let envelope =
        JobEnvelope::deserialize(&job.payload).map_err(|_| RegistryError::InvalidStatisticalJob)?;
    if job.run_id.is_some()
        || job.kind.as_str() != envelope.spec.kind_name()
        || envelope.validate().is_err()
    {
        return Err(RegistryError::InvalidStatisticalJob);
    }
    if let JobSpec::StatisticalFit { model_id, .. } = envelope.spec {
        let owned: bool = sqlx::query_scalar(
            "SELECT EXISTS(SELECT 1 FROM statistical_models WHERE id = ?1)
                 OR EXISTS(SELECT 1 FROM jobs
                     WHERE kind = 'statistical_fit' AND json_type(payload, '$.model_id') = 'text'
                       AND status NOT IN ('completed', 'failed', 'cancelled', 'budget_stopped')
                       AND lower(replace(json_extract(payload, '$.model_id'), '-', '')) =
                           replace(?1, '-', ''))",
        )
        .bind(model_id.encode())
        .fetch_one(conn)
        .await?;
        if owned {
            return Err(RegistryError::StatisticalFitConflict(model_id));
        }
    }
    Ok(())
}

struct JobState {
    has_started: bool,
    status: JobStatus,
    claimed_by: Option<String>,
    fence: Option<u64>,
}

async fn job_state(conn: &mut SqliteConnection, id: Uuid) -> Result<JobState, RegistryError> {
    let row = sqlx::query("SELECT status, claimed_by, fence, started_at IS NOT NULL AS has_started FROM jobs WHERE id = ?1")
        .bind(id.encode())
        .fetch_optional(conn)
        .await?
        .ok_or(RegistryError::JobNotFound(id))?;
    Ok(JobState {
        status: JobStatus::decode(&row, "status")?,
        claimed_by: row.try_get("claimed_by")?,
        fence: row.try_get("fence")?,
        has_started: row.try_get("has_started")?,
    })
}
