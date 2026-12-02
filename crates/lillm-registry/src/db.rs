use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use jiff::Timestamp;
use lillm_telemetry::ledger::{self, LedgerError, MeteredRunCut, ValidationReceipt};
use lillm_telemetry::migration::{self, MigrationError, SqlMigration};
use lillm_telemetry::units::MicroEuros;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::sqlite::{SqliteArgumentsBuffer, SqliteRow};
use sqlx::{Encode, Row, Sqlite, SqlitePool, Transaction, Type, ValueRef};
use uuid::Uuid;

use crate::{JobEvent, JobQueue, JobStatus, Registry};

/// Failure to open, read or change the registry.
#[derive(Debug, thiserror::Error)]
pub enum RegistryError {
    /// The shared migration runner could not open or prepare the database.
    #[error(transparent)]
    Migration(#[from] MigrationError),
    /// A publication that must be fenced by a live attempt was requested
    /// through a registry handle that is not bound to one.
    #[error("publication requires an attempt-bound registry")]
    NotAttemptBound,
    /// A SQLite query or constraint failed.
    #[error(transparent)]
    Sqlx(#[from] sqlx::Error),
    /// Pagination must fit the supported limit and SQLite's integer range.
    #[error(
        "invalid page: limit {limit}, offset {offset} (maximum limit {})",
        Page::MAX_LIMIT
    )]
    InvalidPage {
        /// Requested number of rows.
        limit: u32,
        /// Requested starting offset.
        offset: u64,
    },
    /// A required queue record is missing.
    #[error("job {0} does not exist")]
    JobNotFound(Uuid),
    /// There is already a live or unreconciled primary job for this run.
    #[error("run {0} already has a non-terminal primary job")]
    PrimaryJobConflict(Uuid),
    /// The run state or checkpoint does not permit the requested start or resume.
    #[error("run {0} does not permit the requested start or resume")]
    RunNotAdmissible(Uuid),
    /// Another submission already owns this export identifier.
    #[error("export {0} already has a job")]
    ExportJobConflict(Uuid),
    /// Another live fit or a published statistical artefact owns this model ID.
    #[error("statistical model {0} already has a live or published fit")]
    StatisticalFitConflict(Uuid),
    /// The statistical payload is inconsistent with its queue submission.
    #[error("invalid statistical job payload")]
    InvalidStatisticalJob,
    /// A worker ID was used by a different process identity or previously declared dead.
    #[error("worker {0} cannot heartbeat with this process identity")]
    WorkerIdentityMismatch(Uuid),
    /// The command did not present the owner and fencing token of this attempt.
    #[error("worker does not own the current attempt of job {0}")]
    StaleFence(Uuid),
    /// The job state machine does not allow the requested move.
    #[error("cannot apply {event:?} to a job in {from:?}")]
    InvalidTransition {
        /// Current durable job status.
        from: JobStatus,
        /// Requested event.
        event: JobEvent,
    },
    /// All SQLite integer fencing tokens have been used.
    #[error("job fencing token space exhausted")]
    FenceExhausted,
    /// An artefact reference is not a lowercase hexadecimal SHA-256 digest.
    #[error("invalid artefact path digest: {0}")]
    InvalidPathDigest(String),
    /// A filesystem operation failed for a registry path.
    #[error("{path:?}: {source}")]
    Filesystem {
        /// Path checked by the registry.
        path: PathBuf,
        /// Underlying filesystem error.
        source: std::io::Error,
    },
    /// The volume cannot meet the requested minimum free space.
    #[error(
        "insufficient disk space at {path:?}: {available_bytes} bytes available, {min_free_bytes} required"
    )]
    InsufficientDiskSpace {
        /// Path on the affected volume.
        path: PathBuf,
        /// Bytes available to an unprivileged caller.
        available_bytes: u64,
        /// Required minimum in bytes.
        min_free_bytes: u64,
    },
    /// Free disk space cannot be measured on this platform.
    #[error("available disk space is unsupported on this platform")]
    UnsupportedDiskSpace,
}

/// Offset pagination for registry and queue listings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Page {
    /// Requested rows, at most [`Self::MAX_LIMIT`]. A zero limit returns no rows.
    pub limit: u32,
    /// Rows to skip in the listing's stable sort order.
    pub offset: u64,
}

impl Page {
    /// Largest accepted page length.
    pub const MAX_LIMIT: u32 = 500;

    /// Construct and validate pagination for a query.
    pub fn new(limit: u32, offset: u64) -> Result<Self, RegistryError> {
        let page = Self { limit, offset };
        page.bounds()?;
        Ok(page)
    }

    pub(crate) fn bounds(self) -> Result<(i64, i64), RegistryError> {
        let error = RegistryError::InvalidPage {
            limit: self.limit,
            offset: self.offset,
        };
        if self.limit > Self::MAX_LIMIT {
            return Err(error);
        }
        Ok((
            i64::from(self.limit),
            i64::try_from(self.offset).map_err(|_| error)?,
        ))
    }
}

impl Default for Page {
    fn default() -> Self {
        Self {
            limit: 100,
            offset: 0,
        }
    }
}

const MIGRATIONS: &[SqlMigration] = &[
    SqlMigration::new(
        1001,
        "registry",
        "registry_records_and_job_queue",
        include_str!("schema.sql"),
    ),
    SqlMigration::new(
        1002,
        "registry",
        "primary_run_lifecycle_and_export_ownership",
        include_str!("queue_lifecycle.sql"),
    ),
    SqlMigration::new(
        1003,
        "registry",
        "statistical_jobs_and_models",
        include_str!("statistical_models.sql"),
    ),
    SqlMigration::new(
        1004,
        "registry",
        "manual_screening_selections",
        include_str!("manual_selections.sql"),
    ),
];

/// Migrations owned by the registry, beginning at version 1001.
pub fn migrations() -> &'static [SqlMigration] {
    MIGRATIONS
}

/// Migrations for the shared SQLite file, ledger first and registry second.
pub fn combined_migrations() -> &'static [SqlMigration] {
    static COMBINED: LazyLock<Vec<SqlMigration>> = LazyLock::new(|| {
        let ledger = lillm_telemetry::ledger::migrations();
        let registry = migrations();
        let mut all = Vec::with_capacity(ledger.len() + registry.len());
        all.extend_from_slice(ledger);
        all.extend_from_slice(registry);
        all
    });
    &COMBINED
}

/// Pooled connections to the shared registry and electricity ledger (spec §2.3).
/// SQLite immediate transactions serialize writers across threads and processes.
#[derive(Debug, Clone)]
pub struct Db {
    pool: SqlitePool,
}

impl Db {
    /// Open or create a SQLite registry and apply all shared migrations.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self, RegistryError> {
        Self::from_pool(migration::open(path).await?).await
    }

    /// Open an independent in-memory database with the same schema and constraints.
    pub async fn open_in_memory() -> Result<Self, RegistryError> {
        Self::from_pool(migration::open_in_memory().await?).await
    }

    async fn from_pool(pool: SqlitePool) -> Result<Self, RegistryError> {
        migration::apply(&pool, combined_migrations()).await?;
        Ok(Self { pool })
    }

    /// Access datasets, runs, artefacts and other registry records.
    pub fn registry(&self) -> Registry<'_> {
        Registry::new(self)
    }

    /// Access the durable job queue with the default watchdog timings.
    pub fn jobs(&self) -> JobQueue<'_> {
        JobQueue::new(self)
    }

    /// Read immutable supervisor receipts through one checkpoint watermark.
    pub async fn validation_receipts(
        &self,
        run: Uuid,
        attempt: Uuid,
        watermark: u64,
        limit: u32,
    ) -> Result<Vec<ValidationReceipt>, LedgerError> {
        ledger::validation_receipts(&self.pool, run, attempt, watermark, limit).await
    }

    /// Read the settled whole-host meter evidence for one terminal pretraining job.
    pub async fn terminal_pretrain_wall_cut(
        &self,
        run: Uuid,
        job: Uuid,
        attempt: Uuid,
    ) -> Result<Option<MeteredRunCut>, LedgerError> {
        ledger::terminal_pretrain_wall_cut(&self.pool, run, job, attempt).await
    }

    /// Read a run's verified-head candidate and terminal pretrain clock evidence in one snapshot.
    /// The remaining fields are the reservation count, timed reservation count, known active
    /// nanoseconds, and whether the denominator is complete (including the head's own attempt).
    pub async fn pretrain_timing_snapshot(
        &self,
        run: Uuid,
    ) -> Result<
        Option<(
            crate::JobKind,
            Option<crate::CheckpointRecord>,
            u64,
            u64,
            u64,
            bool,
        )>,
        RegistryError,
    > {
        let mut tx = self.pool.begin().await?;
        let row = sqlx::query("SELECT kind, last_checkpoint_id FROM runs WHERE id = ?1")
            .bind(Column::encode(&run))
            .fetch_optional(&mut *tx)
            .await?;
        let Some(row) = row else {
            return Ok(None);
        };
        let kind = crate::JobKind::decode(&row, "kind")?;
        if kind != crate::JobKind::Pretrain {
            return Ok(Some((kind, None, 0, 0, 0, false)));
        }
        let head_id = Option::<Uuid>::decode(&row, "last_checkpoint_id")?;
        let head = match head_id {
            Some(id) => Some(
                sqlx::query_as::<_, crate::CheckpointRecord>(
                    "SELECT * FROM checkpoints WHERE id = ?1",
                )
                .bind(Column::encode(&id))
                .fetch_one(&mut *tx)
                .await?,
            ),
            None => None,
        };
        let head_job = head.as_ref().map(|head| head.job_id);
        let head_attempt = head.as_ref().map(|head| head.attempt_id);
        // Jobs with no reservation never received permission to launch. Receipts for
        // failed jobs still count. A receipt must match the verified head's attempt
        // if its reservation belongs to the job that published that checkpoint.
        let total = sqlx::query(
            "SELECT count(*) AS reservations, count(t.active_ns) AS timed,
                    coalesce(sum(t.active_ns), 0) AS active_ns,
                    count(CASE WHEN r.job_id = ?2 AND t.active_ns IS NOT NULL THEN 1 END) AS head_timed
             FROM energy_reservations r
             JOIN jobs j ON j.id = r.job_id AND j.run_id = r.run_id AND j.kind = 'pretrain'
             LEFT JOIN energy_attempt_times t ON t.reservation_id = r.id
                AND (r.job_id IS NOT ?2 OR t.attempt_id = ?3)
             WHERE r.run_id = ?1",
        )
        .bind(Column::encode(&run))
        .bind(Column::encode(&head_job))
        .bind(Column::encode(&head_attempt))
        .fetch_one(&mut *tx)
        .await?;
        tx.commit().await?;
        let reservations = u64::decode(&total, "reservations")?;
        let timed = u64::decode(&total, "timed")?;
        let known_ns = u64::decode(&total, "active_ns")?;
        let complete =
            timed == reservations && (head_id.is_none() || u64::decode(&total, "head_timed")? == 1);
        Ok(Some((kind, head, reservations, timed, known_ns, complete)))
    }

    pub(crate) fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    pub(crate) async fn begin_write(&self) -> Result<Transaction<'static, Sqlite>, RegistryError> {
        Ok(self.pool.begin_with("BEGIN IMMEDIATE").await?)
    }
}

pub(crate) trait Column: Sized {
    fn encode<'a>(&'a self) -> impl Encode<'a, Sqlite> + Type<Sqlite> + 'a;
    fn decode(row: &SqliteRow, column: &str) -> Result<Self, sqlx::Error>;
}

macro_rules! native_columns {
    ($($ty:ty),+ $(,)?) => { $(
        impl Column for $ty {
            fn encode<'a>(&'a self) -> impl Encode<'a, Sqlite> + Type<Sqlite> + 'a { self }
            fn decode(row: &SqliteRow, column: &str) -> Result<Self, sqlx::Error> { row.try_get(column) }
        }
    )+ };
}

native_columns!(String, bool, i32, u32, i64);

impl Column for MicroEuros {
    fn encode<'a>(&'a self) -> impl Encode<'a, Sqlite> + Type<Sqlite> + 'a {
        self.get()
    }

    fn decode(row: &SqliteRow, column: &str) -> Result<Self, sqlx::Error> {
        Self::new(row.try_get(column)?).map_err(|error| conversion_error(column, error))
    }
}

impl Column for u64 {
    fn encode<'a>(&'a self) -> impl Encode<'a, Sqlite> + Type<Sqlite> + 'a {
        struct Unsigned(u64);

        impl Type<Sqlite> for Unsigned {
            fn type_info() -> sqlx::sqlite::SqliteTypeInfo {
                <i64 as Type<Sqlite>>::type_info()
            }
        }

        impl Encode<'_, Sqlite> for Unsigned {
            fn encode_by_ref(
                &self,
                args: &mut SqliteArgumentsBuffer,
            ) -> Result<sqlx::encode::IsNull, sqlx::error::BoxDynError> {
                Encode::<Sqlite>::encode(i64::try_from(self.0)?, args)
            }
        }

        Unsigned(*self)
    }

    fn decode(row: &SqliteRow, column: &str) -> Result<Self, sqlx::Error> {
        row.try_get(column)
    }
}

impl<T: Column> Column for Option<T> {
    fn encode<'a>(&'a self) -> impl Encode<'a, Sqlite> + Type<Sqlite> + 'a {
        self.as_ref().map(T::encode)
    }

    fn decode(row: &SqliteRow, column: &str) -> Result<Self, sqlx::Error> {
        if row.try_get_raw(column)?.is_null() {
            Ok(None)
        } else {
            T::decode(row, column).map(Some)
        }
    }
}

pub(crate) fn conversion_error(
    column: &str,
    error: impl Into<sqlx::error::BoxDynError>,
) -> sqlx::Error {
    sqlx::Error::ColumnDecode {
        index: column.into(),
        source: error.into(),
    }
}

impl Column for Uuid {
    fn encode<'a>(&'a self) -> impl Encode<'a, Sqlite> + Type<Sqlite> + 'a {
        self.hyphenated()
    }

    fn decode(row: &SqliteRow, column: &str) -> Result<Self, sqlx::Error> {
        row.try_get::<&str, _>(column)?
            .parse()
            .map_err(|error| conversion_error(column, error))
    }
}

impl Column for Timestamp {
    fn encode<'a>(&'a self) -> impl Encode<'a, Sqlite> + Type<Sqlite> + 'a {
        timestamp_text(*self)
    }

    fn decode(row: &SqliteRow, column: &str) -> Result<Self, sqlx::Error> {
        row.try_get::<&str, _>(column)?
            .parse()
            .map_err(|error| conversion_error(column, error))
    }
}

pub(crate) fn timestamp_text(timestamp: Timestamp) -> String {
    // Fixed fractional width makes chronological and SQLite TEXT order agree.
    timestamp.strftime("%Y-%m-%dT%H:%M:%S%.9fZ").to_string()
}

impl Column for Value {
    fn encode<'a>(&'a self) -> impl Encode<'a, Sqlite> + Type<Sqlite> + 'a {
        sqlx::types::Json(self)
    }

    fn decode(row: &SqliteRow, column: &str) -> Result<Self, sqlx::Error> {
        row.try_get::<sqlx::types::Json<Self>, _>(column)
            .map(|json| json.0)
    }
}

macro_rules! text_enum {
    ($(#[$meta:meta])* pub enum $name:ident { $($(#[$variant_meta:meta])* $variant:ident => $value:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
        pub enum $name {
            $($(#[$variant_meta])* #[serde(rename = $value)] $variant),+
        }

        impl $name {
            /// Stable string used in SQLite and serialized records.
            pub const fn as_str(self) -> &'static str {
                match self { $(Self::$variant => $value),+ }
            }
        }

        impl $crate::db::Column for $name {
            fn encode<'a>(&'a self) -> impl sqlx::Encode<'a, sqlx::Sqlite> + sqlx::Type<sqlx::Sqlite> + 'a {
                self.as_str()
            }

            fn decode(row: &sqlx::sqlite::SqliteRow, column: &str) -> Result<Self, sqlx::Error> {
                use sqlx::Row as _;
                let raw = row.try_get::<&str, _>(column)?;
                match raw {
                    $($value => Ok(Self::$variant),)+
                    _ => Err($crate::db::conversion_error(column, format!("invalid {}: {raw}", stringify!($name)))),
                }
            }
        }
    };
}

pub(crate) use text_enum;
