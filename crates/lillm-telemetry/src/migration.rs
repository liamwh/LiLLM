//! Minimal, explicit SQL migration runner shared by the electricity ledger
//! (`lillm_telemetry::ledger`, versions `1..`) and the registry
//! (`lillm_registry`, versions `1001..`).
//!
//! Both sets of migrations are applied to the same SQLite file
//! (`$LILLM_HOME/registry.sqlite3`) by one runner so that a single
//! `schema_migrations` table is authoritative. Migrations are plain SQL scripts
//! with an immutable checksum: a migration that was applied with a different
//! checksum is an error, never a silent re-run.

use std::path::Path;

use rusqlite::Connection;
use sha2::{Digest, Sha256};

/// One versioned SQL migration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SqlMigration {
    /// Strictly increasing version number; the ledger uses `1..`, the registry `1001..`.
    pub version: i64,
    /// Short stable name recorded in `schema_migrations`.
    pub name: &'static str,
    /// SQL script executed with [`rusqlite::Connection::execute_batch`].
    pub sql: &'static str,
}

/// An error raised while opening a database or applying migrations.
#[derive(Debug, thiserror::Error)]
pub enum MigrationError {
    /// The SQLite driver reported an error.
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),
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
    /// The database records a migration this binary does not know.
    #[error("database has migration {version} ({name}) which this binary does not define")]
    UnknownApplied {
        /// Version recorded in the database.
        version: i64,
        /// Name recorded in the database.
        name: String,
    },
    /// The migration list is not strictly increasing by version.
    #[error("migration list is not strictly increasing: version {previous} is followed by {next}")]
    Unordered {
        /// Version of the earlier element.
        previous: i64,
        /// Version of the later element.
        next: i64,
    },
}

/// One applied migration as recorded in `schema_migrations`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppliedMigration {
    /// Version number.
    pub version: i64,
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

/// Open (creating if needed) a SQLite database with the settings every LiLLM
/// process uses: WAL journaling, `FULL` synchronisation (the file is the
/// canonical ledger), foreign keys enabled and a five second busy timeout so
/// that the API server and the worker can share it.
pub fn open(path: impl AsRef<Path>) -> Result<Connection, MigrationError> {
    let conn = Connection::open(path)?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "synchronous", "FULL")?;
    conn.pragma_update(None, "foreign_keys", "ON")?;
    Ok(conn)
}

/// List the migrations already recorded in `conn`.
pub fn applied(conn: &Connection) -> Result<Vec<AppliedMigration>, MigrationError> {
    ensure_table(conn)?;
    let mut stmt = conn.prepare(
        "SELECT version, name, checksum, applied_at FROM schema_migrations ORDER BY version",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(AppliedMigration {
            version: row.get(0)?,
            name: row.get(1)?,
            checksum: row.get(2)?,
            applied_at: row.get(3)?,
        })
    })?;
    let mut out = Vec::new();
    for row in rows {
        out.push(row?);
    }
    Ok(out)
}

fn ensure_table(conn: &Connection) -> Result<(), rusqlite::Error> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS schema_migrations (
            version    INTEGER PRIMARY KEY,
            name       TEXT NOT NULL,
            checksum   TEXT NOT NULL,
            applied_at TEXT NOT NULL
        );",
    )
}

/// Apply every migration in `migrations` that is not yet recorded, in order.
///
/// Each migration runs inside a transaction together with its bookkeeping row.
/// Before applying anything the runner verifies that (a) the list is strictly
/// increasing, (b) every already-applied migration is present in the list with
/// an identical checksum and (c) no missing migration is older than the newest
/// applied one. The call is idempotent: applying to an up-to-date database is a
/// no-op.
pub fn apply(conn: &mut Connection, migrations: &[SqlMigration]) -> Result<(), MigrationError> {
    for pair in migrations.windows(2) {
        if pair[0].version >= pair[1].version {
            return Err(MigrationError::Unordered {
                previous: pair[0].version,
                next: pair[1].version,
            });
        }
    }
    ensure_table(conn)?;
    let applied_rows = applied(conn)?;
    for row in &applied_rows {
        match migrations.iter().find(|m| m.version == row.version) {
            None => {
                return Err(MigrationError::UnknownApplied {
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
    let newest_applied = applied_rows.last().map(|r| r.version);
    for m in migrations {
        if applied_rows.iter().any(|r| r.version == m.version) {
            continue;
        }
        if let Some(newest) = newest_applied
            && m.version < newest
        {
            return Err(MigrationError::Unordered {
                previous: newest,
                next: m.version,
            });
        }
        let tx = conn.transaction()?;
        tx.execute_batch(m.sql)?;
        tx.execute(
            "INSERT INTO schema_migrations (version, name, checksum, applied_at)
             VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![
                m.version,
                m.name,
                checksum(m.sql),
                jiff::Timestamp::now().to_string()
            ],
        )?;
        tx.commit()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    const A: SqlMigration = SqlMigration {
        version: 1,
        name: "a",
        sql: "CREATE TABLE a(x INTEGER);",
    };
    const B: SqlMigration = SqlMigration {
        version: 2,
        name: "b",
        sql: "ALTER TABLE a ADD COLUMN y INTEGER;",
    };
    const B_CHANGED: SqlMigration = SqlMigration {
        version: 2,
        name: "b",
        sql: "ALTER TABLE a ADD COLUMN z INTEGER;",
    };
    const B_STANDALONE: SqlMigration = SqlMigration {
        version: 2,
        name: "b",
        sql: "CREATE TABLE c(x INTEGER);",
    };

    #[test]
    fn applies_in_order_and_is_idempotent() {
        let mut conn = Connection::open_in_memory().unwrap();
        apply(&mut conn, &[A, B]).unwrap();
        apply(&mut conn, &[A, B]).unwrap();
        let rows = applied(&conn).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].version, 1);
        assert_eq!(rows[1].checksum, checksum(B.sql));
        conn.execute("INSERT INTO a(x, y) VALUES (1, 2)", [])
            .unwrap();
    }

    #[test]
    fn rejects_changed_checksum_and_unknown_versions() {
        let mut conn = Connection::open_in_memory().unwrap();
        apply(&mut conn, &[A, B]).unwrap();
        let err = apply(&mut conn, &[A, B_CHANGED]).unwrap_err();
        assert!(matches!(
            err,
            MigrationError::ChecksumMismatch { version: 2, .. }
        ));
        let err = apply(&mut conn, &[A]).unwrap_err();
        assert!(matches!(
            err,
            MigrationError::UnknownApplied { version: 2, .. }
        ));
    }

    #[test]
    fn rejects_unordered_lists() {
        let mut conn = Connection::open_in_memory().unwrap();
        let err = apply(&mut conn, &[B, A]).unwrap_err();
        assert!(matches!(err, MigrationError::Unordered { .. }));
        let err = apply(&mut conn, &[A, A]).unwrap_err();
        assert!(matches!(err, MigrationError::Unordered { .. }));
    }

    #[test]
    fn refuses_to_backfill_an_older_missing_migration() {
        let mut conn = Connection::open_in_memory().unwrap();
        apply(&mut conn, &[B_STANDALONE]).unwrap();
        let err = apply(&mut conn, &[A, B_STANDALONE]).unwrap_err();
        assert!(matches!(
            err,
            MigrationError::Unordered {
                previous: 2,
                next: 1
            }
        ));
        // The refused migration left no trace behind.
        assert_eq!(applied(&conn).unwrap().len(), 1);
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE name = 'a'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn open_sets_wal_and_foreign_keys_on_a_file_database() {
        let dir = tempfile::tempdir().unwrap();
        let conn = open(dir.path().join("x.sqlite3")).unwrap();
        let mode: String = conn
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode, "wal");
        let fk: i64 = conn
            .query_row("PRAGMA foreign_keys", [], |r| r.get(0))
            .unwrap();
        assert_eq!(fk, 1);
    }
}
