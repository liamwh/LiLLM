use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::Path,
};

use jiff::Timestamp;
use serde::Serialize;
use serde_json::json;

use super::{
    EntryReason, LOCKED_RESERVE_MICRO_EUR, Ledger, LedgerError, PLANNED_MICRO_EUR,
    ReconciliationStatus, commit_checked,
    storage::{self, append, point_entry},
};

pub(super) const REGISTRY_FILE: &str = "registry.sqlite3";
const BOOTSTRAP_FILE: &str = "bootstrap-energy.ledger";
const RETIRED_FILE: &str = "bootstrap-energy.retired";
const ACTIVE_FILE: &str = "bootstrap-energy.active";
const BOOTSTRAP_MICRO_EUR: i64 = 1_500_000;

/// Imported use of the owner-authorised autonomous development allowance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, sqlx::FromRow)]
pub struct BootstrapAutonomyStatus {
    /// Charges already settled by the bootstrap wrapper.
    pub settled_micro_eur: i64,
    /// Full commitments for runs without a verified settlement.
    pub held_micro_eur: i64,
    /// Number of those permanent holds.
    pub pending: i64,
    /// Uncommitted allowance before applying the global budget limit.
    pub remaining_micro_eur: i64,
}

impl Ledger {
    /// Retires shell accounting and opens the production ledger in an existing, absolute
    /// `LILLM_HOME`. The same nonblocking GPU flock as the wrapper excludes any live run.
    /// An existing active marker must be reconciled by the wrapper before activation.
    /// Once the retirement marker is durable, a later error never re-enables the wrapper.
    pub async fn activate_project(home: impl AsRef<Path>) -> Result<Self, LedgerError> {
        let home = home.as_ref();
        if !home.is_absolute() {
            return Err(LedgerError::Invalid(
                "LILLM_HOME must be an absolute directory",
            ));
        }
        let home = at(home, home.canonicalize())?;
        let locks = home.join("locks");
        at(
            &locks,
            fs::create_dir(&locks).or_else(|error| {
                if error.kind() == io::ErrorKind::AlreadyExists
                    && fs::symlink_metadata(&locks)?.is_dir()
                {
                    Ok(())
                } else {
                    Err(error)
                }
            }),
        )?;
        let lock_path = locks.join("gpu.lock");
        regular_or_missing(&lock_path)?;
        let lock = at(
            &lock_path,
            OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&lock_path),
        )?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => return Err(LedgerError::BootstrapLeaseBusy),
            Err(fs::TryLockError::Error(error)) => return Err(path_error(&lock_path, error)),
        }
        let active_path = home.join(ACTIVE_FILE);
        if exists(&active_path)? {
            return Err(LedgerError::BootstrapStillActive);
        }

        let registry_path = home.join(REGISTRY_FILE);
        if !regular_or_missing(&registry_path)? && exists(&home.join(RETIRED_FILE))? {
            return Err(LedgerError::BootstrapRegistryChanged);
        }
        let source = read_optional(&home.join(BOOTSTRAP_FILE))?;
        let bytes = source.as_deref().unwrap_or_default();
        let sha256 = hex::encode(<sha2::Sha256 as sha2::Digest>::digest(bytes));
        let origin = if source.is_some() {
            "present"
        } else {
            "absent"
        };
        // A retired home must never initialise a fresh budget if its database is lost.
        // SQLite commits the random identity before we freeze the bootstrap journal.
        let ledger = Self::open(registry_path).await?;
        let identity: String =
            sqlx::query_scalar("SELECT identity FROM energy_bootstrap_registry WHERE id = 1")
                .fetch_one(&ledger.pool)
                .await?;
        retire(&home, &format!("v1\t{identity}\t{origin}\t{sha256}\n"))?;
        let snapshot = Snapshot::parse(bytes)?;
        ledger
            .import_bootstrap(&snapshot, &sha256, source.is_some())
            .await?;
        drop(lock);
        Ok(ledger)
    }

    /// Returns the autonomous allowance carried into this production ledger.
    /// `None` means cutover has not committed. These figures do not authorise a
    /// job: a production launcher must also check global headroom and its class.
    pub async fn bootstrap_autonomy_status(
        &self,
    ) -> Result<Option<BootstrapAutonomyStatus>, LedgerError> {
        Ok(sqlx::query_as(
            "SELECT settled_micro_eur, held_micro_eur, pending,
             ?1 - settled_micro_eur - held_micro_eur AS remaining_micro_eur
             FROM energy_bootstrap_import WHERE id = 1",
        )
        .bind(BOOTSTRAP_MICRO_EUR)
        .fetch_optional(&self.pool)
        .await?)
    }

    async fn import_bootstrap(
        &self,
        snapshot: &Snapshot<'_>,
        sha256: &str,
        had_ledger: bool,
    ) -> Result<(), LedgerError> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let state = storage::status(&mut tx).await?;
        if state.is_fixture {
            return Err(LedgerError::FixtureIsolation);
        }
        if state.migration_blocked {
            return Err(LedgerError::MigrationBlocked);
        }
        let existing: Option<(String, bool, i64, i64, i64)> = sqlx::query_as(
            "SELECT sha256, had_ledger, settled_micro_eur, held_micro_eur, pending
             FROM energy_bootstrap_import WHERE id = 1",
        )
        .fetch_optional(&mut *tx)
        .await?;
        let (charged, held, pending, released): (i64, i64, i64, i64) = sqlx::query_as(
            "SELECT
                (SELECT coalesce(sum(cost_micro_eur), 0) FROM energy_entries
                 WHERE reason IN ('charge', 'correction', 'reconcile', 'owner_external')),
                (SELECT coalesce(sum(remaining_micro_eur), 0) FROM energy_reservations
                 WHERE status != 'released'),
                (SELECT count(*) FROM energy_reservations WHERE status = 'reconciling'),
                (SELECT coalesce(sum(amount_micro_eur), 0) FROM energy_reserve_releases
                 WHERE reservation_id IS NULL)",
        )
        .fetch_one(&mut *tx)
        .await?;
        let historic_held = existing.as_ref().map_or(0, |row| row.3);
        let historic_pending = existing.as_ref().map_or(0, |row| row.4);
        if charged != state.charged_micro_eur
            || held.checked_add(historic_held) != Some(state.held_micro_eur)
            || pending.checked_add(historic_pending)
                != i64::try_from(state.pending_unreconciled).ok()
            || PLANNED_MICRO_EUR.checked_add(released) != Some(state.planned_micro_eur)
            || LOCKED_RESERVE_MICRO_EUR.checked_sub(released)
                != Some(state.locked_reserve_micro_eur)
        {
            return Err(LedgerError::CorruptState);
        }
        if let Some((prior_hash, prior_had_ledger, prior_settled, prior_held, prior_pending)) =
            existing
        {
            if prior_hash != sha256
                || prior_had_ledger != had_ledger
                || prior_settled != snapshot.settled
                || prior_held != snapshot.held
                || prior_pending != snapshot.pending
            {
                return Err(LedgerError::BootstrapChanged);
            }
            tx.commit().await?;
            return Ok(());
        }
        if snapshot.settled + snapshot.held > state.budget_remaining_micro_eur {
            return Err(LedgerError::BootstrapExceedsBudget);
        }
        for attempt in &snapshot.attempts {
            let reserve = &attempt.reserve;
            let mut entry = point_entry(
                EntryReason::OwnerExternal,
                reserve.at,
                None,
                false,
                json!({
                    "source": BOOTSTRAP_FILE, "bootstrap_id": attempt.id,
                    "reserve": reserve, "settle": attempt.settle,
                }),
            );
            entry.source_kind = Some("owner_external".to_owned());
            entry.is_estimate = true;
            if let Some(settle) = &attempt.settle {
                entry.end_utc = reserve.at.max(settle.at);
                // Preserve exact seconds in provenance even beyond SQLite's integer range
                // for elapsed milliseconds.
                entry.elapsed_ms = settle
                    .seconds
                    .checked_mul(1000)
                    .filter(|&ms| i64::try_from(ms).is_ok())
                    .unwrap_or_default();
                entry.cost_micro_eur = settle.cost_micro_eur;
            } else {
                entry.reconciliation_status = ReconciliationStatus::Pending;
            }
            append(&mut tx, &entry).await?;
        }
        let audit = point_entry(
            EntryReason::Migration,
            Timestamp::now(),
            None,
            false,
            json!({
                "source": BOOTSTRAP_FILE, "sha256": sha256, "had_ledger": had_ledger,
                "settled_micro_eur": snapshot.settled, "held_micro_eur": snapshot.held,
                "pending_unreconciled": snapshot.pending, "attempts": snapshot.attempts.len(),
            }),
        );
        let entry_id = append(&mut tx, &audit).await?;
        sqlx::query(
            "INSERT INTO energy_bootstrap_import
            (id, sha256, had_ledger, entry_id, settled_micro_eur, held_micro_eur, pending)
            VALUES (1, ?1, ?2, ?3, ?4, ?5, ?6)",
        )
        .bind(sha256)
        .bind(had_ledger)
        .bind(entry_id.to_string())
        .bind(snapshot.settled)
        .bind(snapshot.held)
        .bind(snapshot.pending)
        .execute(&mut *tx)
        .await?;
        sqlx::query(
            "UPDATE energy_state SET charged_micro_eur = charged_micro_eur + ?1,
            held_micro_eur = held_micro_eur + ?2, pending_unreconciled = pending_unreconciled + ?3
            WHERE id = 1",
        )
        .bind(snapshot.settled)
        .bind(snapshot.held)
        .bind(snapshot.pending)
        .execute(&mut *tx)
        .await?;
        commit_checked(tx).await
    }
}

pub(super) fn is_project_database(path: &Path) -> bool {
    fn canonical_name(path: &Path) -> bool {
        path.file_name().is_some_and(|name| name == REGISTRY_FILE)
    }
    canonical_name(path)
        || path
            .canonicalize()
            .is_ok_and(|resolved| canonical_name(&resolved))
}

pub(super) async fn require_import(conn: &mut sqlx::SqliteConnection) -> Result<(), LedgerError> {
    let imported: bool = sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM energy_bootstrap_import)")
        .fetch_one(conn)
        .await?;
    if !imported {
        return Err(LedgerError::BootstrapNotImported);
    }
    Ok(())
}

pub(super) async fn has_live_pending(
    conn: &mut sqlx::SqliteConnection,
    pending: u64,
) -> Result<bool, LedgerError> {
    if pending == 0 {
        return Ok(false);
    }
    let historic: i64 = sqlx::query_scalar(
        "SELECT coalesce((SELECT pending FROM energy_bootstrap_import WHERE id = 1), 0)",
    )
    .fetch_one(conn)
    .await?;
    let historic = u64::try_from(historic).map_err(|_| LedgerError::CorruptState)?;
    if pending < historic {
        return Err(LedgerError::CorruptState);
    }
    Ok(pending > historic)
}

fn retire(home: &Path, fingerprint: &str) -> Result<(), LedgerError> {
    let path = home.join(RETIRED_FILE);
    if let Some(existing) = read_optional(&path)? {
        if existing != fingerprint.as_bytes() {
            return Err(
                if existing.split(|&byte| byte == b'\t').nth(1)
                    == fingerprint.as_bytes().split(|&byte| byte == b'\t').nth(1)
                {
                    LedgerError::BootstrapChanged
                } else {
                    LedgerError::BootstrapRegistryChanged
                },
            );
        }
    } else {
        // Publish only a complete fingerprint. Never replace an existing marker.
        let temp = home.join(format!("{RETIRED_FILE}.{}.tmp", uuid::Uuid::now_v7()));
        let mut file = at(
            &temp,
            OpenOptions::new().create_new(true).write(true).open(&temp),
        )?;
        let publish = (|| {
            at(&temp, file.write_all(fingerprint.as_bytes()))?;
            at(&temp, file.sync_all())?;
            at(&path, fs::hard_link(&temp, &path))
        })();
        let remove = at(&temp, fs::remove_file(&temp));
        publish?;
        remove?;
    }
    let dir = at(home, File::open(home))?;
    at(home, dir.sync_all())
}

fn read_optional(path: &Path) -> Result<Option<Vec<u8>>, LedgerError> {
    if regular_or_missing(path)? {
        return at(path, fs::read(path)).map(Some);
    }
    Ok(None)
}

fn regular_or_missing(path: &Path) -> Result<bool, LedgerError> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => Ok(true),
        Ok(_) => Err(path_error(
            path,
            io::Error::other("expected a regular file"),
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(path_error(path, error)),
    }
}

fn exists(path: &Path) -> Result<bool, LedgerError> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(path_error(path, error)),
    }
}

fn at<T>(path: &Path, result: io::Result<T>) -> Result<T, LedgerError> {
    result.map_err(|error| path_error(path, error))
}

fn path_error(path: &Path, source: io::Error) -> LedgerError {
    LedgerError::BootstrapIo {
        path: path.to_owned(),
        source,
    }
}

#[derive(Serialize)]
struct Row<'a> {
    line: usize,
    timestamp: &'a str,
    #[serde(skip)]
    at: Timestamp,
    cost_micro_eur: i64,
    seconds: u64,
    label: &'a str,
    user: &'a str,
}

struct Attempt<'a> {
    id: &'a str,
    reserve: Row<'a>,
    settle: Option<Row<'a>>,
}

#[derive(Default)]
struct Snapshot<'a> {
    attempts: Vec<Attempt<'a>>,
    settled: i64,
    held: i64,
    pending: i64,
}

impl<'a> Snapshot<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self, LedgerError> {
        let text = std::str::from_utf8(bytes).map_err(|error| LedgerError::BootstrapInvalid {
            line: 1 + bytes[..error.valid_up_to()]
                .iter()
                .filter(|&&b| b == b'\n')
                .count(),
        })?;
        let mut snapshot = Self::default();
        let mut by_id = HashMap::new();
        for (index, record) in text.split_inclusive('\n').enumerate() {
            let line = index + 1;
            let invalid = || LedgerError::BootstrapInvalid { line };
            let record = record.strip_suffix('\n').ok_or_else(invalid)?;
            let mut fields = record.split('\t');
            let mut field = || fields.next().ok_or_else(invalid);
            let timestamp = field()?;
            let id = field()?;
            let kind = field()?;
            let cost_micro_eur = decimal(field()?)
                .and_then(|n| i64::try_from(n).ok())
                .filter(|n| (1..=BOOTSTRAP_MICRO_EUR).contains(n))
                .ok_or_else(invalid)?;
            let seconds = decimal(field()?).ok_or_else(invalid)?;
            let label = field()?;
            let user = field()?;
            if fields.next().is_some() || !valid_id(id) || !valid_text(label) || !valid_text(user) {
                return Err(invalid());
            }
            let at = utc(timestamp).ok_or_else(invalid)?;
            let row = Row {
                line,
                timestamp,
                at,
                cost_micro_eur,
                seconds,
                label,
                user,
            };
            match kind {
                "reserve" if (1..=300).contains(&seconds) => {
                    if by_id.insert(id, snapshot.attempts.len()).is_some() {
                        return Err(invalid());
                    }
                    snapshot.held += cost_micro_eur;
                    snapshot.pending += 1;
                    snapshot.attempts.push(Attempt {
                        id,
                        reserve: row,
                        settle: None,
                    });
                }
                "settle" => {
                    let attempt = &mut snapshot.attempts[*by_id.get(id).ok_or_else(invalid)?];
                    if attempt.settle.is_some()
                        || cost_micro_eur > attempt.reserve.cost_micro_eur
                        || label != attempt.reserve.label
                        || user != attempt.reserve.user
                    {
                        return Err(invalid());
                    }
                    snapshot.held -= attempt.reserve.cost_micro_eur;
                    snapshot.settled += cost_micro_eur;
                    snapshot.pending -= 1;
                    attempt.settle = Some(row);
                }
                _ => return Err(invalid()),
            }
            if snapshot.held + snapshot.settled > BOOTSTRAP_MICRO_EUR {
                return Err(invalid());
            }
        }
        Ok(snapshot)
    }
}

fn decimal(text: &str) -> Option<u64> {
    if text == "0" || (!text.starts_with('0') && text.bytes().all(|b| b.is_ascii_digit())) {
        return text.parse().ok();
    }
    None
}

fn valid_id(id: &str) -> bool {
    id.len() <= 128
        && id.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

fn valid_text(text: &str) -> bool {
    !text.is_empty() && !text.bytes().any(|b| b.is_ascii_control())
}

fn utc(text: &str) -> Option<Timestamp> {
    if text.len() != 20
        || !text.is_ascii()
        || &text[..4] == "0000"
        || &text[11..13] > "23"
        || &text[14..16] > "59"
        || &text[17..19] > "59"
    {
        return None;
    }
    let shape = b"dddd-dd-ddTdd:dd:ddZ";
    if !text.bytes().zip(shape).all(|(byte, expected)| {
        if *expected == b'd' {
            byte.is_ascii_digit()
        } else {
            byte == *expected
        }
    }) {
        return None;
    }
    text.parse().ok()
}
