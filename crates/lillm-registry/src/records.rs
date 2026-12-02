//! Registry records, provenance and artefact reconciliation (spec §2.3, ADR-006).

use std::path::Path;

use jiff::Timestamp;
use lillm_telemetry::units::MicroEuros;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::sqlite::SqliteRow;
use sqlx::types::Json;
use sqlx::{Row, Sqlite, Transaction};
use uuid::Uuid;

use crate::db::{Column, conversion_error, text_enum};
use crate::specs::{JobEnvelope, JobSpec, StatisticalOrder, StatisticalSource};
use crate::{ClaimedJob, Db, JobKind, JobStatus, Page, RegistryError, WorkerRecord};

text_enum! {
    /// Availability of a dataset or tokenizer.
    pub enum ResourceStatus {
        /// Waiting to be produced.
        Queued => "queued",
        /// Production is in progress.
        Running => "running",
        /// Ready for use.
        Ready => "ready",
        /// Production failed.
        Failed => "failed",
    }
}

text_enum! {
    /// Lifecycle of an experiment plan.
    pub enum ExperimentStatus {
        /// Defined but not submitted.
        Draft => "draft",
        /// Submitted for execution.
        Queued => "queued",
        /// At least one planned run has started.
        Running => "running",
        /// The planned work has finished.
        Completed => "completed",
        /// Execution failed.
        Failed => "failed",
        /// Execution was cancelled.
        Cancelled => "cancelled",
        /// Execution stopped at its allocated cost limit.
        BudgetStopped => "budget_stopped",
    }
}

text_enum! {
    /// Source and contents of an export.
    pub enum ExportKind {
        /// Model artefact derived from one checkpoint.
        Model => "model",
        /// Analytics derived from run metrics.
        Metrics => "metrics",
    }
}

text_enum! {
    /// Availability of a derived artefact.
    pub enum ExportStatus {
        /// Requested and awaiting a worker.
        Queued => "queued",
        /// Generation or independent validation is in progress.
        Running => "running",
        /// Generated and independently validated.
        Validated => "validated",
        /// Generation or validation failed, or the artefact is missing.
        Failed => "failed",
        /// Explicitly unsupported by this runtime.
        Unsupported => "unsupported",
    }
}

/// Typed registry operations. Workers must call [`Self::for_attempt`] before
/// writing records; the unbound registry is for control-plane operations.
pub struct Registry<'db> {
    db: &'db Db,
    attempt: Option<&'db ClaimedJob>,
}

// One ordered column list drives binding and decoding. Keys and ordering are
// explicit per record, and provenance changes are not part of generic CRUD.
macro_rules! record {
    (
        $(#[$meta:meta])* pub struct $record:ident => $table:ident {
            $(#[$key_meta:meta])* $key:ident: $key_type:ty,
            $($(#[$field_meta:meta])* $field:ident: $ty:ty $([stored as $codec:ident])?,)+
        }
        insert $insert:ident, get $get:ident($lookup:ident: $lookup_type:ty => $bind:expr),
        list $list:ident ordered by $order:literal;
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
        pub struct $record {
            $(#[$key_meta])* pub $key: $key_type,
            $($(#[$field_meta])* pub $field: $ty,)+
        }

        impl sqlx::FromRow<'_, SqliteRow> for $record {
            fn from_row(row: &SqliteRow) -> Result<Self, sqlx::Error> {
                Ok(Self {
                    $key: Column::decode(row, stringify!($key))?,
                    $($field: record!(@decode row, $field $(, $codec)?)?,)+
                })
            }
        }

        impl Registry<'_> {
            #[doc = concat!("Insert a new [`", stringify!($record), "`]. Existing keys are not overwritten.")]
            pub async fn $insert(&self, record: &$record) -> Result<(), RegistryError> {
                let mut tx = self.begin_write().await?;
                sqlx::query(concat!(
                    "INSERT INTO ", stringify!($table), " (", stringify!($key),
                    $(", ", stringify!($field),)+ ") VALUES (?",
                    $(", ? /* ", stringify!($field), " */",)+ ")"
                ))
                .bind(record.$key.encode())
                $(.bind(record!(@encode record.$field $(, $codec)?)))+
                .execute(&mut *tx).await?;
                tx.commit().await?;
                Ok(())
            }

            #[doc = concat!("Read a [`", stringify!($record), "`] by key, if present.")]
            pub async fn $get(&self, $lookup: $lookup_type) -> Result<Option<$record>, RegistryError> {
                Ok(sqlx::query_as(concat!("SELECT * FROM ", stringify!($table), " WHERE ", stringify!($key), " = ?1"))
                    .bind($bind).fetch_optional(self.db.pool()).await?)
            }

            #[doc = concat!("List [`", stringify!($record), "`] rows ordered by `", $order, "`.")]
            pub async fn $list(&self, page: Page) -> Result<Vec<$record>, RegistryError> {
                let (limit, offset) = page.bounds()?;
                Ok(sqlx::query_as(concat!("SELECT * FROM ", stringify!($table), " ORDER BY ", $order, " LIMIT ?1 OFFSET ?2"))
                    .bind(limit).bind(offset).fetch_all(self.db.pool()).await?)
            }
        }
    };
    (@decode $row:ident, $field:ident) => { Column::decode($row, stringify!($field)) };
    (@decode $row:ident, $field:ident, seed) => {
        $row.try_get::<&str, _>(stringify!($field))?.parse().map_err(|error| conversion_error(stringify!($field), error))
    };
    (@decode $row:ident, $field:ident, json) => {
        $row.try_get::<Json<_>, _>(stringify!($field)).map(|json| json.0)
    };
    (@encode $record:ident.$field:ident) => { $record.$field.encode() };
    (@encode $record:ident.$field:ident, seed) => { $record.$field.to_string() };
    (@encode $record:ident.$field:ident, json) => { Json(&$record.$field) };
}

record! {
    /// Dataset identity, availability and versioned data manifest.
    pub struct DatasetRecord => datasets {
        /// Stable dataset ID.
        id: Uuid,
        /// Human-readable dataset name.
        name: String,
        /// Availability of this version.
        status: ResourceStatus,
        /// Dataset source, digests, counts and preparation provenance.
        manifest_json: Value,
        /// Registration time.
        created_at: Timestamp,
    }
    insert insert_dataset, get get_dataset(id: Uuid => id.encode()), list list_datasets ordered by "created_at, id";
}

record! {
    /// Tokenizer identity, availability and versioned manifest.
    pub struct TokenizerRecord => tokenizers {
        /// Stable tokenizer ID.
        id: Uuid,
        /// Human-readable tokenizer name.
        name: String,
        /// Dataset used to fit it, when registered locally.
        dataset_id: Option<Uuid>,
        /// Availability of this version.
        status: ResourceStatus,
        /// Tokenizer configuration, digest and provenance.
        manifest_json: Value,
        /// Registration time.
        created_at: Timestamp,
    }
    insert insert_tokenizer, get get_tokenizer(id: Uuid => id.encode()), list list_tokenizers ordered by "created_at, id";
}

record! {
    /// Immutable model configuration and parameter inventory.
    pub struct ModelConfigRecord => model_configs {
        /// Lowercase hexadecimal SHA-256 configuration digest.
        digest: String,
        /// Original TOML configuration.
        toml: String,
        /// Parsed configuration.
        config_json: Value,
        /// Exact number of unique parameters, counting tied weights once.
        parameter_count: u64,
        /// Architecture family.
        family: String,
        /// Independent model size profile.
        profile: String,
    }
    insert insert_model_config, get get_model_config(digest: &str => digest), list list_model_configs ordered by "digest";
}

record! {
    /// Immutable version of an experiment plan and its current lifecycle state.
    pub struct ExperimentRecord => experiments {
        /// Stable ID for this version.
        id: Uuid,
        /// Immutable plan configuration and constraints.
        config_json: Value,
        /// Plan version number.
        version: u32,
        /// Previous experiment version, if any.
        parent_id: Option<Uuid>,
        /// Current lifecycle state.
        status: ExperimentStatus,
        /// Allocated cost in millionths of a euro.
        allocated_cost_micro_eur: MicroEuros,
        /// Planned selection rule and its parameters.
        selection_rule: Value,
        /// Registration time.
        created_at: Timestamp,
    }
    insert insert_experiment, get get_experiment(id: Uuid => id.encode()), list list_experiments ordered by "created_at, id";
}

record! {
    /// Run identity, immutable training inputs and mutable lifecycle metadata.
    pub struct RunRecord => runs {
        /// Stable run ID across attempts.
        id: Uuid,
        /// Operation represented by the run.
        kind: JobKind,
        /// Stage identifier within the experiment or lineage.
        stage: String,
        /// Experiment that requested the run, if any.
        experiment_id: Option<Uuid>,
        /// Run from which this run was forked, if any.
        parent_run_id: Option<Uuid>,
        /// Immutable registered model configuration digest.
        config_digest: String,
        /// Resolved TOML configuration for the run.
        config_toml: String,
        /// Dataset used for the run.
        dataset_id: Uuid,
        /// Tokenizer used for the run.
        tokenizer_id: Uuid,
        /// Starting checkpoint, if not starting from scratch.
        base_checkpoint_id: Option<Uuid>,
        /// Full-width reproducibility seed, stored as decimal text in SQLite.
        seed: u64 [stored as seed],
        /// Current run state, independent of any individual job.
        status: JobStatus,
        /// Creation time.
        created_at: Timestamp,
        /// Time the run started.
        started_at: Option<Timestamp>,
        /// Time the run finished.
        finished_at: Option<Timestamp>,
        /// Number of attempts started for this run.
        attempt_count: u32,
        /// Latest durable checkpoint for the run.
        last_checkpoint_id: Option<Uuid>,
        /// Derived run summary, when available.
        summary_json: Option<Value>,
        /// Structured failure evidence, if any.
        failure_json: Option<Value>,
        /// Run and checkpoint ancestry and provenance.
        lineage_json: Value,
    }
    insert insert_run, get get_run(id: Uuid => id.encode()), list list_runs ordered by "created_at, id";
}

record! {
    /// Durable checkpoint metadata, separate from its on-disk bytes.
    pub struct CheckpointRecord => checkpoints {
        /// Stable checkpoint ID.
        id: Uuid,
        /// Run that created the checkpoint.
        run_id: Uuid,
        /// Attempt that created the checkpoint.
        attempt_id: Uuid,
        /// Job that created the checkpoint.
        job_id: Uuid,
        /// Number of optimiser updates committed before the checkpoint.
        optimizer_step: u64,
        /// Checkpoint kind, such as periodic or final.
        kind: String,
        /// Lowercase hexadecimal SHA-256 path component under the checkpoint root.
        path_digest: String,
        /// Size of the artefact in bytes.
        bytes: u64,
        /// Metric snapshot at the checkpoint boundary.
        metrics_json: Value,
        /// Previous checkpoint in this lineage, if any.
        parent_checkpoint_id: Option<Uuid>,
        /// Publication time.
        created_at: Timestamp,
        /// Whether the referenced data passed checkpoint verification.
        verified: bool,
    }
    insert insert_checkpoint, get get_checkpoint(id: Uuid => id.encode()), list list_checkpoints ordered by "created_at, id";
}

record! {
    /// Request, provenance and validation result for a derived artefact.
    pub struct ExportRecord => exports {
        /// Stable export ID.
        id: Uuid,
        /// Whether this export contains a model or metrics.
        kind: ExportKind,
        /// Requested file format.
        format: String,
        /// Source checkpoint for a model export.
        source_checkpoint_id: Option<Uuid>,
        /// Explicit source runs for metrics, in the order admitted by the job.
        source_run_ids: Vec<Uuid> [stored as json],
        /// Export request including options and requested source watermarks.
        request_json: Value,
        /// Current export state.
        status: ExportStatus,
        /// Validation evidence, when available.
        validation_json: Option<Value>,
        /// Lowercase hexadecimal SHA-256 path component under the export root.
        file_path_digest: Option<String>,
        /// Size of the output file in bytes, when available.
        file_bytes: Option<u64>,
        /// Versions of runtime tools used to generate and validate the output.
        runtime_versions_json: Value,
        /// Creation time.
        created_at: Timestamp,
        /// Time generation and validation finished.
        finished_at: Option<Timestamp>,
        /// Explanation of a failed or unsupported export, if recorded.
        reason: Option<String>,
    }
    insert insert_export, get get_export(id: Uuid => id.encode()), list list_exports ordered by "created_at, id";
}

/// An immutable and verified sparse-counts artefact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatisticalModelRecord {
    /// Stable model ID reserved by its fit job.
    pub id: Uuid,
    /// Version of the persisted counts and fit facts.
    pub format_version: u32,
    /// SHA-256 of the precise manifest bytes and name of the artefact directory.
    pub artifact_digest: String,
    /// Combined manifest and counts size in bytes.
    pub bytes: u64,
    /// Registered corpus used for training.
    pub dataset_id: Uuid,
    /// Registered tokenizer used for training and held-out scoring.
    pub tokenizer_id: Uuid,
    /// Source settings admitted for this fit.
    pub source: StatisticalSource,
    /// Original durable job that published these counts.
    pub fit_job_id: Uuid,
    /// Verified facts from the versioned manifest, including split and content digests.
    pub facts: Value,
    /// Publication time.
    pub created_at: Timestamp,
}

impl sqlx::FromRow<'_, SqliteRow> for StatisticalModelRecord {
    fn from_row(row: &SqliteRow) -> Result<Self, sqlx::Error> {
        Ok(Self {
            id: Column::decode(row, "id")?,
            format_version: Column::decode(row, "format_version")?,
            artifact_digest: Column::decode(row, "artifact_digest")?,
            bytes: Column::decode(row, "bytes")?,
            dataset_id: Column::decode(row, "dataset_id")?,
            tokenizer_id: Column::decode(row, "tokenizer_id")?,
            source: row.try_get::<Json<_>, _>("source")?.0,
            fit_job_id: Column::decode(row, "fit_job_id")?,
            facts: Column::decode(row, "facts")?,
            created_at: Column::decode(row, "created_at")?,
        })
    }
}

/// Current binding of an idempotency key. Only the queue may write these rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdempotencyKeyRecord {
    /// Client-provided deduplication key.
    pub key: String,
    /// Job to which this key currently resolves.
    pub job_id: Uuid,
    /// When this binding was created or replaced.
    pub created_at: Timestamp,
}

impl sqlx::FromRow<'_, SqliteRow> for IdempotencyKeyRecord {
    fn from_row(row: &SqliteRow) -> Result<Self, sqlx::Error> {
        Ok(Self {
            key: row.try_get("key")?,
            job_id: Column::decode(row, "job_id")?,
            created_at: Column::decode(row, "created_at")?,
        })
    }
}

/// Number of records changed during filesystem reconciliation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconciliationReport {
    /// Previously verified checkpoints found missing.
    pub unverified_checkpoints: u64,
    /// Exports marked failed because the referenced path is missing.
    pub failed_exports: u64,
}

impl<'db> Registry<'db> {
    /// Borrow registry operations for the control plane.
    pub fn new(db: &'db Db) -> Self {
        Self { db, attempt: None }
    }

    /// Require this claim to remain current for every write, including publishing
    /// a checkpoint or completing an export. Checks run in the same transaction
    /// as the write, so a stale worker cannot publish after recovery or a new claim.
    pub fn for_attempt<'attempt>(&self, claim: &'attempt ClaimedJob) -> Registry<'attempt>
    where
        'db: 'attempt,
    {
        Registry {
            db: self.db,
            attempt: Some(claim),
        }
    }

    async fn begin_write(&self) -> Result<Transaction<'static, Sqlite>, RegistryError> {
        let mut tx = self.db.begin_write().await?;
        if let Some(claim) = self.attempt {
            let id = claim.record.id;
            let fence = i64::try_from(claim.fence).map_err(|_| RegistryError::StaleFence(id))?;
            let current = sqlx::query_scalar!(
                "SELECT EXISTS(SELECT 1 FROM jobs WHERE id = ?1 AND claimed_by = ?2 AND fence = ?3
                     AND status IN ('running', 'cancel_requested', 'stopping')) AS \"current!: bool\"",
                id.hyphenated(), claim.worker_id.as_str(), fence,
            ).fetch_one(&mut *tx).await?;
            if !current {
                return Err(RegistryError::StaleFence(id));
            }
        }
        Ok(tx)
    }

    /// Runs a short filesystem commit while this attempt is still running.
    ///
    /// This serialises publication with job cancellation and claim recovery.
    /// The callback may only rename validated, synced artefacts and sync their
    /// parent directories; it must not compute, perform network I/O or call
    /// into the database. Transaction rollback cannot undo a filesystem rename.
    pub async fn publish_for_attempt<T>(
        &self,
        path: &Path,
        publish: impl FnOnce() -> std::io::Result<T>,
    ) -> Result<T, RegistryError> {
        let tx = self.begin_publish().await?;
        let artefact = publish().map_err(|source| RegistryError::Filesystem {
            path: path.to_path_buf(),
            source,
        })?;
        tx.commit().await?;
        Ok(artefact)
    }

    async fn begin_publish(&self) -> Result<Transaction<'static, Sqlite>, RegistryError> {
        let claim = self.attempt.ok_or(RegistryError::NotAttemptBound)?;
        let mut tx = self.db.begin_write().await?;
        let id = claim.record.id;
        let fence = i64::try_from(claim.fence).map_err(|_| RegistryError::StaleFence(id))?;
        let current: bool = sqlx::query_scalar(
            "SELECT EXISTS(SELECT 1 FROM jobs WHERE id = ?1 AND claimed_by = ?2 AND fence = ?3
             AND status = 'running' AND cancel_requested = 0)",
        )
        .bind(id.encode())
        .bind(claim.worker_id.as_str())
        .bind(fence)
        .fetch_one(&mut *tx)
        .await?;
        if !current {
            return Err(RegistryError::StaleFence(id));
        }
        Ok(tx)
    }

    /// Read a published statistical model, if present.
    pub async fn get_statistical_model(
        &self,
        id: Uuid,
    ) -> Result<Option<StatisticalModelRecord>, RegistryError> {
        Ok(
            sqlx::query_as("SELECT * FROM statistical_models WHERE id = ?1")
                .bind(id.encode())
                .fetch_optional(self.db.pool())
                .await?,
        )
    }

    /// List published statistical models in creation order.
    pub async fn list_statistical_models(
        &self,
        page: Page,
    ) -> Result<Vec<StatisticalModelRecord>, RegistryError> {
        let (limit, offset) = page.bounds()?;
        Ok(sqlx::query_as(
            "SELECT * FROM statistical_models ORDER BY created_at, id LIMIT ?1 OFFSET ?2",
        )
        .bind(limit)
        .bind(offset)
        .fetch_all(self.db.pool())
        .await?)
    }

    /// Publish verified counts for this live fit. Cancellation, recovery and
    /// duplicate publication cannot execute the filesystem callback.
    ///
    /// The callback may only rename the staged artefact without replacement and
    /// sync its parent. If the process dies after the rename but before the
    /// transaction commits, the digest directory is not registered or selectable.
    pub async fn publish_statistical_model(
        &self,
        record: &StatisticalModelRecord,
        path: &Path,
        publish: impl FnOnce() -> std::io::Result<()>,
    ) -> Result<bool, RegistryError> {
        let claim = self.attempt.ok_or(RegistryError::NotAttemptBound)?;
        if claim.record.id != record.fit_job_id || record.format_version != 1 || record.bytes == 0 {
            return Ok(false);
        }
        let digest = &record.artifact_digest;
        if !is_sha256(digest) || path.file_name().and_then(|name| name.to_str()) != Some(digest) {
            return Err(RegistryError::InvalidPathDigest(digest.clone()));
        }

        let mut tx = self.begin_publish().await?;
        let payload = sqlx::query_scalar::<_, Json<JobEnvelope>>(
            "SELECT payload FROM jobs WHERE id = ?1 AND kind = 'statistical_fit'",
        )
        .bind(record.fit_job_id.encode())
        .fetch_optional(&mut *tx)
        .await?;
        let Some(Json(JobEnvelope {
            spec:
                JobSpec::StatisticalFit {
                    model_id,
                    dataset_id,
                    tokenizer_id,
                    source,
                    order,
                    alpha,
                    limits,
                },
            ..
        })) = payload
        else {
            return Ok(false);
        };
        let facts = &record.facts;
        if record.id != model_id
            || record.dataset_id != dataset_id
            || record.tokenizer_id != tokenizer_id
            || record.source != source
            || Uuid::deserialize(&facts["model_id"]).ok() != Some(model_id)
            || StatisticalOrder::deserialize(&facts["order"]).ok() != Some(order)
            || facts["alpha"].as_f64() != Some(alpha)
            || facts["split"].as_str() != Some("train")
            || !facts["data"]["dataset"].as_str().is_some_and(is_sha256)
            || !facts["data"]["tokenizer"].as_str().is_some_and(is_sha256)
            || !facts["valid_targets"]
                .as_u64()
                .is_some_and(|targets| (1..=limits.max_valid_tokens.get()).contains(&targets))
            || !facts["batches"]
                .as_u64()
                .is_some_and(|batches| (1..=limits.max_batches.get()).contains(&batches))
            || !facts["entries"]
                .as_u64()
                .is_some_and(|entries| (1..=limits.max_entries.get()).contains(&entries))
            || !matches!(
                facts["stop"].as_str(),
                Some("exhausted" | "token_limit" | "batch_limit" | "time_limit")
            )
        {
            return Ok(false);
        }

        let inserted = sqlx::query(
            "INSERT INTO statistical_models (
                id, format_version, artifact_digest, bytes, dataset_id, tokenizer_id,
                source, fit_job_id, facts, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT DO NOTHING",
        )
        .bind(record.id.encode())
        .bind(record.format_version)
        .bind(digest)
        .bind(record.bytes.encode())
        .bind(record.dataset_id.encode())
        .bind(record.tokenizer_id.encode())
        .bind(Json(record.source))
        .bind(record.fit_job_id.encode())
        .bind(record.facts.encode())
        .bind(record.created_at.encode())
        .execute(&mut *tx)
        .await?;
        if inserted.rows_affected() != 1 {
            return Ok(false);
        }
        publish().map_err(|source| RegistryError::Filesystem {
            path: path.to_path_buf(),
            source,
        })?;
        tx.commit().await?;
        Ok(true)
    }

    /// Change dataset availability; returns whether the row exists.
    pub async fn update_dataset_status(
        &self,
        id: Uuid,
        status: ResourceStatus,
    ) -> Result<bool, RegistryError> {
        self.update_state("UPDATE datasets SET status = ?2 WHERE id = ?1", id, status)
            .await
    }

    /// Change tokenizer availability; returns whether the row exists.
    pub async fn update_tokenizer_status(
        &self,
        id: Uuid,
        status: ResourceStatus,
    ) -> Result<bool, RegistryError> {
        self.update_state(
            "UPDATE tokenizers SET status = ?2 WHERE id = ?1",
            id,
            status,
        )
        .await
    }

    /// Change only the experiment's status, leaving its plan immutable.
    pub async fn update_experiment_status(
        &self,
        id: Uuid,
        status: ExperimentStatus,
    ) -> Result<bool, RegistryError> {
        self.update_state(
            "UPDATE experiments SET status = ?2 WHERE id = ?1",
            id,
            status,
        )
        .await
    }

    /// Change only the run status, not the status of its jobs or attempts.
    pub async fn update_run_status(
        &self,
        id: Uuid,
        status: JobStatus,
    ) -> Result<bool, RegistryError> {
        self.update_state("UPDATE runs SET status = ?2 WHERE id = ?1", id, status)
            .await
    }

    /// Persist run lifecycle metadata without rewriting any run inputs or lineage.
    pub async fn update_run(&self, record: &RunRecord) -> Result<bool, RegistryError> {
        let mut tx = self.begin_write().await?;
        let updated = sqlx::query(
            "UPDATE runs SET status = ?2, started_at = ?3, finished_at = ?4, attempt_count = ?5,
                 last_checkpoint_id = ?6, summary_json = ?7, failure_json = ?8 WHERE id = ?1",
        )
        .bind(record.id.encode())
        .bind(record.status.encode())
        .bind(record.started_at.encode())
        .bind(record.finished_at.encode())
        .bind(record.attempt_count)
        .bind(record.last_checkpoint_id.encode())
        .bind(record.summary_json.encode())
        .bind(record.failure_json.encode())
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(updated.rows_affected() == 1)
    }

    /// Change export status without changing request or validation metadata.
    pub async fn update_export_status(
        &self,
        id: Uuid,
        status: ExportStatus,
    ) -> Result<bool, RegistryError> {
        self.update_state("UPDATE exports SET status = ?2 WHERE id = ?1", id, status)
            .await
    }

    /// Publish or update export outputs after writing the artefact to disk.
    pub async fn update_export(&self, record: &ExportRecord) -> Result<bool, RegistryError> {
        let mut tx = self.begin_write().await?;
        let updated = sqlx::query(
            "UPDATE exports SET status = ?2, validation_json = ?3, file_path_digest = ?4, file_bytes = ?5,
                 runtime_versions_json = ?6, finished_at = ?7, reason = ?8 WHERE id = ?1",
        ).bind(record.id.encode()).bind(record.status.encode()).bind(record.validation_json.encode())
            .bind(record.file_path_digest.as_deref()).bind(record.file_bytes.encode())
            .bind(record.runtime_versions_json.encode()).bind(record.finished_at.encode()).bind(record.reason.as_deref())
            .execute(&mut *tx).await?;
        tx.commit().await?;
        Ok(updated.rows_affected() == 1)
    }

    /// Validate one pending export while serialising filesystem publication
    /// with job cancellation and claim recovery. The callback may only install
    /// already verified bytes (or reuse their independently checked destination)
    /// and sync directory entries. A commit error can leave unreferenced files,
    /// but readers cannot see a validated row before the filesystem commit.
    pub async fn publish_export(
        &self,
        record: &ExportRecord,
        path: &Path,
        publish: impl FnOnce() -> std::io::Result<()>,
    ) -> Result<bool, RegistryError> {
        use crate::specs::{JobEnvelope, JobSpec, ModelFormat};

        let claim = self.attempt.ok_or(RegistryError::NotAttemptBound)?;
        let Ok(payload) = JobEnvelope::deserialize(&claim.record.payload) else {
            return Ok(false);
        };
        let (export_id, kind, format, checkpoint, runs) = match (claim.record.kind, &payload.spec) {
            (
                JobKind::ExportModel,
                JobSpec::ExportModel {
                    export_id,
                    checkpoint_id,
                    format,
                    ..
                },
            ) => {
                let format = match format {
                    ModelFormat::SafeTensors => "safe_tensors",
                    ModelFormat::Onnx => "onnx",
                    ModelFormat::Gguf => "gguf",
                };
                (
                    *export_id,
                    ExportKind::Model,
                    format,
                    Some(*checkpoint_id),
                    &[][..],
                )
            }
            (
                JobKind::Quantise,
                JobSpec::Quantise {
                    export_id,
                    checkpoint_id,
                    ..
                },
            ) => (
                *export_id,
                ExportKind::Model,
                "packed_safetensors",
                Some(*checkpoint_id),
                &[][..],
            ),
            (JobKind::ExportMetrics, JobSpec::ExportMetrics { export_id, run_ids })
                if !run_ids
                    .iter()
                    .enumerate()
                    .any(|(i, id)| run_ids[..i].contains(id)) =>
            {
                (
                    *export_id,
                    ExportKind::Metrics,
                    "parquet",
                    None,
                    run_ids.as_slice(),
                )
            }
            _ => return Ok(false),
        };
        if record.status != ExportStatus::Validated
            || record.id != export_id
            || record.kind != kind
            || record.source_checkpoint_id != checkpoint
            || record.source_run_ids != runs
            || record.format != format
            || !serde_json::to_value(&payload.spec).is_ok_and(|spec| spec == record.request_json)
            || record.file_bytes.is_none_or(|bytes| bytes == 0)
            || record.finished_at.is_none()
            || record.reason.is_some()
        {
            return Ok(false);
        }
        let Some(digest) = record.file_path_digest.as_deref() else {
            return Ok(false);
        };
        if !is_sha256(digest) || path.file_name().and_then(|name| name.to_str()) != Some(digest) {
            return Err(RegistryError::InvalidPathDigest(digest.into()));
        }
        let Some(proof) = record.validation_json.as_ref() else {
            return Ok(false);
        };
        let checkpoint_digest = match kind {
            ExportKind::Model => {
                let Some(digest) = proof.get("checkpoint_sha256").and_then(Value::as_str) else {
                    return Ok(false);
                };
                Some(digest)
            }
            ExportKind::Metrics => {
                let Some(files) = proof.get("files").and_then(Value::as_object) else {
                    return Ok(false);
                };
                let member = |name| -> Option<(&str, u64)> {
                    let entry = files.get(name)?;
                    let sha = entry.get("sha256")?.as_str().filter(|sha| is_sha256(sha))?;
                    let bytes = entry.get("bytes")?.as_u64().filter(|bytes| *bytes != 0)?;
                    Some((sha, bytes))
                };
                if files.len() != 2
                    || !member("manifest.json").is_some_and(|(sha, _)| sha == digest)
                    || !member("metrics.parquet")
                        .is_some_and(|(_, bytes)| Some(bytes) == record.file_bytes)
                {
                    return Ok(false);
                }
                None
            }
        };
        let mut tx = self.begin_publish().await?;
        let updated = sqlx::query(
            "UPDATE exports SET status = ?2, finished_at = ?3, reason = NULL
             WHERE id = ?1 AND status = 'running' AND kind = ?4 AND format = ?5
                 AND source_checkpoint_id IS ?6 AND source_run_ids = ?7 AND request_json = ?8
                 AND validation_json = ?9 AND file_path_digest = ?10 AND file_bytes = ?11
                 AND runtime_versions_json = ?12
                 AND (?6 IS NULL OR EXISTS (SELECT 1 FROM checkpoints
                     WHERE id = ?6 AND verified = 1 AND path_digest = ?13))
                 AND NOT EXISTS (SELECT 1 FROM json_each(?7) AS source
                     WHERE NOT EXISTS (SELECT 1 FROM runs WHERE id = source.value))",
        )
        .bind(export_id.encode())
        .bind(record.status.encode())
        .bind(record.finished_at.encode())
        .bind(kind.encode())
        .bind(format)
        .bind(checkpoint.encode())
        .bind(Json(&runs))
        .bind(Json(&record.request_json))
        .bind(record.validation_json.encode())
        .bind(digest)
        .bind(record.file_bytes.encode())
        .bind(Json(&record.runtime_versions_json))
        .bind(checkpoint_digest)
        .execute(&mut *tx)
        .await?;
        if updated.rows_affected() != 1 {
            return Ok(false);
        }
        publish().map_err(|source| RegistryError::Filesystem {
            path: path.to_path_buf(),
            source,
        })?;
        tx.commit().await?;
        Ok(true)
    }

    /// Publish a verified checkpoint and advance the run head atomically.
    /// A replay or a publication against a different head is rejected.
    pub async fn publish_run_checkpoint(
        &self,
        record: &CheckpointRecord,
        previous: Option<Uuid>,
    ) -> Result<bool, RegistryError> {
        let Some(claim) = self.attempt else {
            return Ok(false);
        };
        if claim.record.run_id != Some(record.run_id)
            || claim.record.id != record.job_id
            || !record.verified
        {
            return Ok(false);
        }
        let mut tx = self.begin_write().await?;
        if !Self::write_run_checkpoint(&mut tx, record, previous).await? {
            tx.rollback().await?;
            return Ok(false);
        }
        tx.commit().await?;
        Ok(true)
    }

    /// Publish an already validated checkpoint under an active claim and
    /// atomically advance this run's head. A stale claim or head never invokes
    /// the filesystem callback. The callback may only rename and sync; if a
    /// crash occurs after the rename but before SQLite commits, the directory
    /// is unregistered and cannot be selected as a source.
    pub async fn publish_staged_run_checkpoint(
        &self,
        record: &CheckpointRecord,
        previous: Option<Uuid>,
        path: &Path,
        publish: impl FnOnce() -> std::io::Result<()>,
    ) -> Result<bool, RegistryError> {
        if self.attempt.is_none_or(|claim| {
            claim.record.run_id != Some(record.run_id) || claim.record.id != record.job_id
        }) || !record.verified
        {
            return Ok(false);
        }
        let mut tx = self.begin_publish().await?;
        if !Self::write_run_checkpoint(&mut tx, record, previous).await? {
            tx.rollback().await?;
            return Ok(false);
        }
        publish().map_err(|source| RegistryError::Filesystem {
            path: path.to_path_buf(),
            source,
        })?;
        tx.commit().await?;
        Ok(true)
    }

    async fn write_run_checkpoint(
        tx: &mut Transaction<'static, Sqlite>,
        record: &CheckpointRecord,
        previous: Option<Uuid>,
    ) -> Result<bool, RegistryError> {
        sqlx::query(
            "INSERT INTO checkpoints (id, run_id, attempt_id, job_id, optimizer_step, kind,
             path_digest, bytes, metrics_json, parent_checkpoint_id, created_at, verified)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        )
        .bind(record.id.encode())
        .bind(record.run_id.encode())
        .bind(record.attempt_id.encode())
        .bind(record.job_id.encode())
        .bind(record.optimizer_step.encode())
        .bind(&record.kind)
        .bind(&record.path_digest)
        .bind(record.bytes.encode())
        .bind(record.metrics_json.encode())
        .bind(record.parent_checkpoint_id.encode())
        .bind(record.created_at.encode())
        .bind(record.verified.encode())
        .execute(&mut **tx)
        .await?;
        let updated = sqlx::query(
            "UPDATE runs SET last_checkpoint_id = ?2 WHERE id = ?1 AND last_checkpoint_id IS ?3",
        )
        .bind(record.run_id.encode())
        .bind(record.id.encode())
        .bind(previous.encode())
        .execute(&mut **tx)
        .await?;
        Ok(updated.rows_affected() == 1)
    }

    /// Record the current fenced run's derived result without changing its lifecycle.
    pub async fn update_run_summary(
        &self,
        id: Uuid,
        summary: Value,
    ) -> Result<bool, RegistryError> {
        if self
            .attempt
            .is_none_or(|claim| claim.record.run_id != Some(id))
        {
            return Ok(false);
        }
        let mut tx = self.begin_write().await?;
        let updated = sqlx::query("UPDATE runs SET summary_json = ?2 WHERE id = ?1")
            .bind(id.encode())
            .bind(summary.encode())
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(updated.rows_affected() == 1)
    }

    /// Record the result of verifying the checkpoint without overwriting its provenance.
    pub async fn set_checkpoint_verified(
        &self,
        id: Uuid,
        verified: bool,
    ) -> Result<bool, RegistryError> {
        self.update_state(
            "UPDATE checkpoints SET verified = ?2 WHERE id = ?1",
            id,
            verified,
        )
        .await
    }

    /// Read persisted worker state. Worker registration and heartbeat are queue operations.
    pub async fn get_worker(&self, id: Uuid) -> Result<Option<WorkerRecord>, RegistryError> {
        Ok(sqlx::query_as("SELECT * FROM workers WHERE worker_id = ?1")
            .bind(id.encode())
            .fetch_optional(self.db.pool())
            .await?)
    }

    /// List registered workers in worker-ID order.
    pub async fn list_workers(&self, page: Page) -> Result<Vec<WorkerRecord>, RegistryError> {
        let (limit, offset) = page.bounds()?;
        Ok(
            sqlx::query_as("SELECT * FROM workers ORDER BY worker_id LIMIT ?1 OFFSET ?2")
                .bind(limit)
                .bind(offset)
                .fetch_all(self.db.pool())
                .await?,
        )
    }

    /// Read the current job binding for a submission key.
    pub async fn get_idempotency_key(
        &self,
        key: &str,
    ) -> Result<Option<IdempotencyKeyRecord>, RegistryError> {
        Ok(
            sqlx::query_as("SELECT * FROM idempotency_keys WHERE key = ?1")
                .bind(key)
                .fetch_optional(self.db.pool())
                .await?,
        )
    }

    /// List current submission key bindings in key order.
    pub async fn list_idempotency_keys(
        &self,
        page: Page,
    ) -> Result<Vec<IdempotencyKeyRecord>, RegistryError> {
        let (limit, offset) = page.bounds()?;
        Ok(
            sqlx::query_as("SELECT * FROM idempotency_keys ORDER BY key LIMIT ?1 OFFSET ?2")
                .bind(limit)
                .bind(offset)
                .fetch_all(self.db.pool())
                .await?,
        )
    }

    async fn update_state(
        &self,
        sql: &'static str,
        id: Uuid,
        state: impl Column,
    ) -> Result<bool, RegistryError> {
        let mut tx = self.begin_write().await?;
        let updated = sqlx::query(sql)
            .bind(id.encode())
            .bind(state.encode())
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(updated.rows_affected() == 1)
    }

    /// Preserve rows for missing artefacts but invalidate their availability. Paths
    /// are resolved as `<root>/<digest>`. Use at startup, when no worker is
    /// publishing artefacts: the filesystem does not participate in SQLite transactions.
    /// A filesystem error other than not found rolls back the entire pass.
    pub async fn reconcile_filesystem(
        &self,
        checkpoints_dir: impl AsRef<Path>,
        exports_dir: impl AsRef<Path>,
    ) -> Result<ReconciliationReport, RegistryError> {
        // Inspect the filesystem before taking the writer lock. Recheck each
        // reference under that lock so a concurrent row update wins over a stale scan.
        let checkpoints = missing_paths(
            self.db, checkpoints_dir.as_ref(),
            "SELECT id, path_digest AS digest FROM checkpoints WHERE verified = 1 AND id > ?1 ORDER BY id LIMIT 500",
        ).await?;
        let exports = missing_paths(
            self.db, exports_dir.as_ref(),
            "SELECT id, file_path_digest AS digest FROM exports WHERE file_path_digest IS NOT NULL
                 AND NOT (status = 'failed' AND reason IS 'missing artefact') AND id > ?1 ORDER BY id LIMIT 500",
        ).await?;
        let mut tx = self.begin_write().await?;
        let mut unverified_checkpoints = 0;
        for (id, digest) in checkpoints {
            unverified_checkpoints += sqlx::query!(
                "UPDATE checkpoints SET verified = 0 WHERE id = ?1 AND path_digest = ?2 AND verified = 1",
                id, digest,
            ).execute(&mut *tx).await?.rows_affected();
        }
        let mut failed_exports = 0;
        let now = crate::db::timestamp_text(Timestamp::now());
        for (id, digest) in exports {
            failed_exports += sqlx::query!(
                "UPDATE exports SET status = 'failed', reason = 'missing artefact', finished_at = coalesce(finished_at, ?3)
                 WHERE id = ?1 AND file_path_digest = ?2 AND NOT (status = 'failed' AND reason IS 'missing artefact')",
                id, digest, now,
            ).execute(&mut *tx).await?.rows_affected();
        }
        tx.commit().await?;
        Ok(ReconciliationReport {
            unverified_checkpoints,
            failed_exports,
        })
    }
}

fn is_sha256(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

async fn missing_paths(
    db: &Db,
    root: &Path,
    select: &'static str,
) -> Result<Vec<(String, String)>, RegistryError> {
    let mut after = String::new();
    let mut missing = Vec::new();
    loop {
        let rows = sqlx::query(select)
            .bind(after.as_str())
            .fetch_all(db.pool())
            .await?;
        if rows.is_empty() {
            return Ok(missing);
        }
        for row in rows {
            let digest: &str = row.try_get("digest")?;
            if digest.len() != 64
                || !digest
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            {
                return Err(RegistryError::InvalidPathDigest(digest.to_owned()));
            }
            let path = root.join(digest);
            if !tokio::fs::try_exists(&path)
                .await
                .map_err(|source| RegistryError::Filesystem { path, source })?
            {
                missing.push((row.try_get("id")?, digest.to_owned()));
            }
            after.clear();
            after.push_str(row.try_get("id")?);
        }
    }
}

/// Checks available space on the filesystem used to store registry artefacts.
pub struct DiskSpace;

impl DiskSpace {
    /// Require at least `min_free_bytes` available to an unprivileged user at `root`.
    /// Free space is a snapshot, not a reservation.
    #[cfg(unix)]
    pub fn check(root: impl AsRef<Path>, min_free_bytes: u64) -> Result<(), RegistryError> {
        let root = root.as_ref();
        let stats = rustix::fs::statvfs(root).map_err(|source| RegistryError::Filesystem {
            path: root.to_owned(),
            source: source.into(),
        })?;
        let available_bytes = stats.f_frsize.saturating_mul(stats.f_bavail);
        if available_bytes < min_free_bytes {
            return Err(RegistryError::InsufficientDiskSpace {
                path: root.to_owned(),
                available_bytes,
                min_free_bytes,
            });
        }
        Ok(())
    }

    /// Free disk space cannot be checked on this platform.
    #[cfg(not(unix))]
    pub fn check(_root: impl AsRef<Path>, _min_free_bytes: u64) -> Result<(), RegistryError> {
        Err(RegistryError::UnsupportedDiskSpace)
    }
}
