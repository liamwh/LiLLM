//! Minimal, explicit SQL migration runner shared by the electricity ledger
//! (`lillm_telemetry::ledger`, versions `1..1000`) and the registry
//! (`lillm_registry`, versions `1001..`).
//!
//! Both sets of migrations are applied to the same SQLite file
//! (`$LILLM_HOME/registry.sqlite3`) through one bookkeeping table. Migrations are
//! plain SQL scripts with an immutable checksum: a migration that was applied
//! with a different checksum is an error, never a silent re-run. Every migration
//! carries a namespace, so one crate can apply only its own migrations to a
//! database that also holds another crate's schema.

use std::path::Path;
use std::str::FromStr;
use std::time::Duration;

use sha2::{Digest, Sha256};
use sqlx::sqlite::{
    SqliteConnectOptions, SqliteConnection, SqliteJournalMode, SqlitePool, SqlitePoolOptions,
    SqliteSynchronous,
};

/// One versioned SQL migration.
///
/// Versions are globally unique and strictly increasing within a namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SqlMigration {
    /// Globally unique version number; strictly increasing within a namespace.
    pub version: i64,
    /// Namespace this migration belongs to, e.g. `ledger` or `registry`.
    pub namespace: &'static str,
    /// Short stable name recorded in `schema_migrations`.
    pub name: &'static str,
    /// SQL script executed with `sqlx::raw_sql`.
    pub sql: &'static str,
}

impl SqlMigration {
    /// Convenience constructor.
    pub const fn new(
        version: i64,
        namespace: &'static str,
        name: &'static str,
        sql: &'static str,
    ) -> Self {
        Self {
            version,
            namespace,
            name,
            sql,
        }
    }
}

/// An error raised while opening a database or applying migrations.
#[derive(Debug, thiserror::Error)]
pub enum MigrationError {
    /// The SQLite driver reported an error.
    #[error("sqlite: {0}")]
    Sqlx(#[from] sqlx::Error),
    /// A migration that is already applied has a different checksum than the code expects.
    #[error(
        "migration {version} ({name}) was applied with checksum {stored} but the code expects {expected}"
    )]
    ChecksumMismatch {
        /// Version of the offending migration.
        version: i64,
        /// Name of the offending migration.
        name: String,
        /// Checksum recorded in the database.
        stored: String,
        /// Checksum computed from the SQL in this binary.
        expected: String,
    },
    /// The database records a migration of the same namespace that this binary does not know.
    #[error(
        "database has {namespace} migration {version} ({name}) which this binary does not define"
    )]
    UnknownApplied {
        /// Namespace of the recorded migration.
        namespace: String,
        /// Version recorded in the database.
        version: i64,
        /// Name recorded in the database.
        name: String,
    },
    /// The migration list violates the version ordering rules.
    #[error("migration list is not strictly increasing: version {previous} is followed by {next}")]
    Unordered {
        /// Version of the earlier element.
        previous: i64,
        /// Version of the later element.
        next: i64,
    },
}

/// One applied migration as recorded in `schema_migrations`.
#[derive(Debug, Clone, PartialEq, Eq, sqlx::FromRow)]
pub struct AppliedMigration {
    /// Version number.
    pub version: i64,
    /// Namespace the migration belongs to.
    pub namespace: String,
    /// Stable name.
    pub name: String,
    /// Lowercase hex SHA-256 of the SQL script.
    pub checksum: String,
    /// RFC 3339 UTC timestamp of application.
    pub applied_at: String,
}

/// Checksum of a migration script: lowercase hex SHA-256.
pub fn checksum(sql: &str) -> String {
    hex::encode(Sha256::digest(sql.as_bytes()))
}

/// Open (creating if needed) a SQLite pool with the settings every LiLLM
/// process uses: WAL journaling, `FULL` synchronisation (the file is the
/// canonical ledger), foreign keys enabled and a five second busy timeout so
/// that the API server and the worker can share it.
/// An initial WAL transition can return `SQLITE_BUSY` without waiting on the
/// busy handler. Retry only that failure, within the same five-second limit.
pub async fn open(path: impl AsRef<Path>) -> Result<SqlitePool, MigrationError> {
    const BUSY_TIMEOUT: Duration = Duration::from_secs(5);
    let options = SqliteConnectOptions::new()
        .filename(path)
        .create_if_missing(true)
        .journal_mode(SqliteJournalMode::Wal)
        .synchronous(SqliteSynchronous::Full)
        .foreign_keys(true)
        .busy_timeout(BUSY_TIMEOUT);
    let deadline = tokio::time::Instant::now() + BUSY_TIMEOUT;
    loop {
        let result = tokio::time::timeout_at(
            deadline,
            SqlitePoolOptions::new()
                .max_connections(5)
                .acquire_timeout(BUSY_TIMEOUT)
                .connect_with(options.clone()),
        )
        .await
        .map_err(|_| sqlx::Error::PoolTimedOut)?;
        match result {
            Err(error)
                if error
                    .as_database_error()
                    .and_then(|error| error.code())
                    .is_some_and(|code| code == "5")
                    && tokio::time::Instant::now() < deadline =>
            {
                tokio::time::sleep_until(
                    deadline.min(tokio::time::Instant::now() + Duration::from_millis(10)),
                )
                .await;
            }
            other => return Ok(other?),
        }
    }
}

/// Open a private in-memory database (tests and fixtures). A single connection
/// keeps the memory database alive for the lifetime of the pool.
pub async fn open_in_memory() -> Result<SqlitePool, MigrationError> {
    let options = SqliteConnectOptions::from_str("sqlite::memory:")?
        .foreign_keys(true)
        .synchronous(SqliteSynchronous::Off);
    let pool = SqlitePoolOptions::new()
        .max_connections(1)
        .connect_with(options)
        .await?;
    Ok(pool)
}

/// List the migrations already recorded in `pool`.
pub async fn applied(pool: &SqlitePool) -> Result<Vec<AppliedMigration>, MigrationError> {
    let mut conn = pool.acquire().await?;
    ensure_table(&mut conn).await?;
    applied_on(&mut conn).await
}

async fn ensure_table(conn: &mut SqliteConnection) -> Result<(), sqlx::Error> {
    sqlx::raw_sql(
        "CREATE TABLE IF NOT EXISTS schema_migrations (
            version    INTEGER PRIMARY KEY,
            namespace  TEXT NOT NULL DEFAULT '',
            name       TEXT NOT NULL,
            checksum   TEXT NOT NULL,
            applied_at TEXT NOT NULL
        );",
    )
    .execute(conn)
    .await?;
    Ok(())
}

async fn applied_on(conn: &mut SqliteConnection) -> Result<Vec<AppliedMigration>, MigrationError> {
    let rows = sqlx::query_as::<_, AppliedMigration>(
        "SELECT version, namespace, name, checksum, applied_at FROM schema_migrations ORDER BY version",
    )
    .fetch_all(conn)
    .await?;
    Ok(rows)
}

/// Apply every migration in `migrations` that is not yet recorded, in order.
///
/// The whole call runs inside one `BEGIN IMMEDIATE` transaction, so concurrent
/// openers serialise on the database lock. Before applying anything the runner
/// verifies that (a) versions are globally unique and increasing within each
/// namespace, (b) every already-applied migration **of the same namespace** is
/// present in the list with an identical checksum and (c) no missing migration
/// is older than the newest applied one of its namespace. Applied migrations of
/// other namespaces are left alone, so the ledger and the registry can each
/// apply their own list to the shared database file. The call is idempotent:
/// applying to an up-to-date database is a no-op.
pub async fn apply(pool: &SqlitePool, migrations: &[SqlMigration]) -> Result<(), MigrationError> {
    for (i, a) in migrations.iter().enumerate() {
        for b in &migrations[i + 1..] {
            if a.version == b.version || (a.namespace == b.namespace && a.version > b.version) {
                return Err(MigrationError::Unordered {
                    previous: a.version,
                    next: b.version,
                });
            }
        }
    }
    let mut tx = pool.begin_with("BEGIN IMMEDIATE").await?;
    ensure_table(&mut tx).await?;
    let applied_rows = applied_on(&mut tx).await?;
    for row in &applied_rows {
        if !migrations.iter().any(|m| m.namespace == row.namespace) {
            continue;
        }
        match migrations
            .iter()
            .find(|m| m.namespace == row.namespace && m.version == row.version)
        {
            None => {
                return Err(MigrationError::UnknownApplied {
                    namespace: row.namespace.clone(),
                    version: row.version,
                    name: row.name.clone(),
                });
            }
            Some(m) => {
                let expected = checksum(m.sql);
                if expected != row.checksum {
                    return Err(MigrationError::ChecksumMismatch {
                        version: row.version,
                        name: row.name.clone(),
                        stored: row.checksum.clone(),
                        expected,
                    });
                }
            }
        }
    }
    for m in migrations {
        if applied_rows
            .iter()
            .any(|r| r.namespace == m.namespace && r.version == m.version)
        {
            continue;
        }
        let newest_applied = applied_rows
            .iter()
            .filter(|r| r.namespace == m.namespace)
            .map(|r| r.version)
            .max();
        if let Some(newest) = newest_applied
            && m.version < newest
        {
            return Err(MigrationError::Unordered {
                previous: newest,
                next: m.version,
            });
        }
        sqlx::raw_sql(m.sql).execute(&mut *tx).await?;
        sqlx::query(
            "INSERT INTO schema_migrations (version, namespace, name, checksum, applied_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
        )
        .bind(m.version)
        .bind(m.namespace)
        .bind(m.name)
        .bind(checksum(m.sql))
        .bind(jiff::Timestamp::now().to_string())
        .execute(&mut *tx)
        .await?;
    }
    tx.commit().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    const A: SqlMigration = SqlMigration::new(1, "ledger", "a", "CREATE TABLE a(x INTEGER);");
    const B: SqlMigration =
        SqlMigration::new(2, "ledger", "b", "ALTER TABLE a ADD COLUMN y INTEGER;");
    const B_CHANGED: SqlMigration =
        SqlMigration::new(2, "ledger", "b", "ALTER TABLE a ADD COLUMN z INTEGER;");
    const B_STANDALONE: SqlMigration =
        SqlMigration::new(2, "ledger", "b", "CREATE TABLE c(x INTEGER);");
    const R1: SqlMigration =
        SqlMigration::new(1001, "registry", "r1", "CREATE TABLE r(x INTEGER);");
    const R2: SqlMigration = SqlMigration::new(
        1002,
        "registry",
        "r2",
        "ALTER TABLE r ADD COLUMN y INTEGER;",
    );
    const R3: SqlMigration =
        SqlMigration::new(1003, "registry", "r3", "CREATE TABLE s(x INTEGER);");

    #[tokio::test]
    async fn applies_in_order_and_is_idempotent() {
        let pool = open_in_memory().await.unwrap();
        apply(&pool, &[A, B]).await.unwrap();
        apply(&pool, &[A, B]).await.unwrap();
        let rows = applied(&pool).await.unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].version, 1);
        assert_eq!(rows[1].checksum, checksum(B.sql));
        sqlx::query("INSERT INTO a(x, y) VALUES (1, 2)")
            .execute(&pool)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn rejects_changed_checksum_and_unknown_versions() {
        let pool = open_in_memory().await.unwrap();
        apply(&pool, &[A, B]).await.unwrap();
        let err = apply(&pool, &[A, B_CHANGED]).await.unwrap_err();
        assert!(matches!(
            err,
            MigrationError::ChecksumMismatch { version: 2, .. }
        ));
        let err = apply(&pool, &[A]).await.unwrap_err();
        assert!(matches!(
            err,
            MigrationError::UnknownApplied { version: 2, .. }
        ));
    }

    #[tokio::test]
    async fn rejects_unordered_lists() {
        let pool = open_in_memory().await.unwrap();
        let err = apply(&pool, &[B, A]).await.unwrap_err();
        assert!(matches!(err, MigrationError::Unordered { .. }));
        let err = apply(&pool, &[A, A]).await.unwrap_err();
        assert!(matches!(err, MigrationError::Unordered { .. }));
    }

    #[tokio::test]
    async fn refuses_to_backfill_an_older_missing_migration() {
        let pool = open_in_memory().await.unwrap();
        apply(&pool, &[B_STANDALONE]).await.unwrap();
        let err = apply(&pool, &[A, B_STANDALONE]).await.unwrap_err();
        assert!(matches!(
            err,
            MigrationError::Unordered {
                previous: 2,
                next: 1
            }
        ));
        assert_eq!(applied(&pool).await.unwrap().len(), 1);
        let count: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'a'",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(count, 0);
    }

    #[tokio::test]
    async fn namespaces_are_independent_on_a_shared_database() {
        let pool = open_in_memory().await.unwrap();
        // Registry first, then the ledger opens the same file with only its own list.
        apply(&pool, &[R1, R2]).await.unwrap();
        apply(&pool, &[A, B]).await.unwrap();
        assert!(apply(&pool, &[A]).await.is_err()); // ledger 2 unknown to this list
        apply(&pool, &[A, B]).await.unwrap();
        assert_eq!(applied(&pool).await.unwrap().len(), 4);
        // A newer registry migration than this binary knows is still detected.
        apply(&pool, &[R1, R2, R3]).await.unwrap();
        let err = apply(&pool, &[R1, R2]).await.unwrap_err();
        assert!(
            matches!(err, MigrationError::UnknownApplied { namespace, version: 1003, .. } if namespace == "registry")
        );
        apply(&pool, &[A, B]).await.unwrap();
    }

    #[tokio::test]
    async fn concurrent_openers_serialise_on_one_immediate_transaction() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shared.sqlite3");
        let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(4));
        let run = |barrier: std::sync::Arc<tokio::sync::Barrier>| {
            let path = &path;
            async move {
                barrier.wait().await;
                let pool = open(path).await.unwrap();
                apply(&pool, &[A, B]).await.unwrap();
            }
        };
        tokio::join!(
            run(barrier.clone()),
            run(barrier.clone()),
            run(barrier.clone()),
            run(barrier),
        );
        let conn = open(&path).await.unwrap();
        let rows = applied(&conn).await.unwrap();
        assert_eq!(rows.len(), 2, "each migration applied once");
        assert_eq!(rows[1].namespace, "ledger", "correct migration namespace");
    }

    #[tokio::test]
    async fn open_sets_wal_and_foreign_keys_on_a_file_database() {
        let dir = tempfile::tempdir().unwrap();
        let pool = open(dir.path().join("x.sqlite3")).await.unwrap();
        let mode: String = sqlx::query_scalar("PRAGMA journal_mode")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(mode, "wal");
        let fk: i64 = sqlx::query_scalar("PRAGMA foreign_keys")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(fk, 1);
    }
}
