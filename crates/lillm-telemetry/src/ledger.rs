//! Persistent, fail-closed whole-system electricity accounting (ADR-028).

mod bootstrap;
mod intervals;
mod metered_cut;
mod receipts;
mod scoped;
mod storage;
mod types;

use std::{io::Write, path::Path};

use jiff::Timestamp;
use serde_json::json;
use sqlx::{Sqlite, SqlitePool, Transaction};
use uuid::Uuid;

use crate::{
    energy::EnergySourceKind,
    migration::{self, SqlMigration},
};

pub use bootstrap::BootstrapAutonomyStatus;
pub use metered_cut::{MeteredRunCut, terminal_pretrain_wall_cut};
pub use receipts::{ValidationBoundary, ValidationReceipt, VerifiedBound, validation_receipts};
use storage::{append, check_fixture, point_entry, sqlite_u64};
pub use types::*;

const MIGRATIONS: &[SqlMigration] = &[
    SqlMigration::new(
        1,
        "ledger",
        "historical_electricity_ledger",
        include_str!("ledger/rev1.sql"),
    ),
    SqlMigration::new(
        2,
        "ledger",
        "revision_2_electricity_budget",
        include_str!("ledger/rev2.sql"),
    ),
    SqlMigration::new(
        3,
        "ledger",
        "bootstrap_electricity_import",
        include_str!("ledger/rev3.sql"),
    ),
    SqlMigration::new(
        4,
        "ledger",
        "immutable_validation_receipts",
        include_str!("ledger/rev4.sql"),
    ),
];

/// Historical ledger migrations, also used by the shared registry.
pub fn migrations() -> &'static [SqlMigration] {
    MIGRATIONS
}

/// A pool of connections to the canonical electricity ledger.
///
/// Every write makes its decisions inside `BEGIN IMMEDIATE`. Separate pool
/// handles and processes cannot overcommit. The registry still owns job claims
/// and device locks: a reservation is not an execution lease.
#[derive(Clone)]
pub struct Ledger {
    pool: SqlitePool,
    project_database: bool,
}

impl Ledger {
    /// Opens a persistent ledger and applies its audited policy revisions.
    /// Writes and budget checks on the canonical `registry.sqlite3` require
    /// successful [`Self::activate_project`] first.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self, LedgerError> {
        let path = path.as_ref();
        let project_database = bootstrap::is_project_database(path);
        Self::open_mode(migration::open(path).await?, false, project_database).await
    }

    /// Creates or reopens a simulation-only database without converting real ledgers.
    pub async fn open_fixture(path: impl AsRef<Path>) -> Result<Self, LedgerError> {
        Self::open_mode(migration::open(path).await?, true, false).await
    }

    /// Creates an isolated, non-fixture in-memory ledger.
    pub async fn open_in_memory() -> Result<Self, LedgerError> {
        Self::open_mode(migration::open_in_memory().await?, false, false).await
    }

    /// Creates an isolated in-memory ledger for simulated sources.
    pub async fn open_fixture_in_memory() -> Result<Self, LedgerError> {
        Self::open_mode(migration::open_in_memory().await?, true, false).await
    }

    async fn open_mode(
        pool: SqlitePool,
        fixture: bool,
        project_database: bool,
    ) -> Result<Self, LedgerError> {
        if fixture {
            let applied = migration::applied(&pool).await?;
            if !applied
                .iter()
                .any(|m| m.namespace == "ledger" && m.version >= 2)
            {
                if !applied.iter().any(|m| m.namespace == "ledger") {
                    migration::apply(&pool, &migrations()[..1]).await?;
                }
                // Mark an untouched ledger before v2 writes its audit entry.
                // If a production opener wins the race, do not convert it.
                sqlx::query!(
                    "UPDATE energy_config SET fixture = 1 WHERE id = 1 AND revision = 1
                    AND NOT EXISTS (SELECT 1 FROM energy_approvals)
                    AND NOT EXISTS (SELECT 1 FROM energy_entries)"
                )
                .execute(&pool)
                .await?;
            }
        }
        migration::apply(&pool, migrations()).await?;
        let mut tx = pool.begin().await?;
        let state = storage::status(&mut tx).await?;
        if (fixture && !state.is_fixture) || (project_database && state.is_fixture) {
            return Err(LedgerError::FixtureIsolation);
        }
        let mixed = sqlx::query_scalar!(
            "SELECT (EXISTS(SELECT 1 FROM energy_approvals WHERE fixture != ?1)
                 OR EXISTS(SELECT 1 FROM energy_reservations WHERE fixture != ?1)
                 OR EXISTS(SELECT 1 FROM energy_entries WHERE fixture != ?1)) AS 'mixed!: bool'",
            state.is_fixture,
        )
        .fetch_one(&mut *tx)
        .await?;
        if mixed {
            return Err(LedgerError::FixtureIsolation);
        }
        tx.commit().await?;
        Ok(Self {
            pool,
            project_database,
        })
    }

    async fn begin_write(&self) -> Result<(Transaction<'_, Sqlite>, LedgerStatus), LedgerError> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let state = storage::status(&mut tx).await?;
        if self.project_database {
            bootstrap::require_import(&mut tx).await?;
        }
        if state.migration_blocked {
            return Err(LedgerError::MigrationBlocked);
        }
        Ok((tx, state))
    }

    /// Returns current project balances without altering them.
    pub async fn status(&self) -> Result<LedgerStatus, LedgerError> {
        storage::status(&mut *self.pool.acquire().await?).await
    }

    /// Records owner-approved tariff, source configuration and validity.
    pub async fn record_approval(&self, approval: NewApproval) -> Result<ApprovalId, LedgerError> {
        types::require_provenance(&approval.provenance)?;
        if approval.valid_from >= approval.valid_until
            || approval.tariff_micro_eur_per_kwh <= 0
            || approval.source_kind == EnergySourceKind::Unavailable
            || (approval.source_kind == EnergySourceKind::ConservativeBound)
                != approval.bound_watts_milli.is_some()
            || approval.bound_watts_milli == Some(0)
        {
            return Err(LedgerError::Invalid(
                "invalid source, tariff, bound or approval validity",
            ));
        }
        let bound = approval.bound_watts_milli.map(sqlite_u64).transpose()?;
        let (mut tx, state) = self.begin_write().await?;
        check_fixture(&state, approval.is_fixture)?;
        if approval.source_kind == EnergySourceKind::FixtureFake && !approval.is_fixture {
            return Err(LedgerError::FixtureIsolation);
        }
        let id = Uuid::now_v7();
        sqlx::query!("INSERT INTO energy_approvals (id, source_kind, tariff_micro_eur_per_kwh,
             bound_watts_milli, approved_by, provenance, valid_from, valid_until, allow_reserve, fixture)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
             id.to_string(), approval.source_kind.as_str(), approval.tariff_micro_eur_per_kwh,
             bound, approval.approved_by.as_str(), approval.provenance.to_string(),
             approval.valid_from.to_string(), approval.valid_until.to_string(),
             approval.allow_reserve, approval.is_fixture,
        ).execute(&mut *tx).await?;
        tx.commit().await?;
        Ok(id)
    }

    /// Revokes future work under an approval without preventing final accounting.
    pub async fn revoke_approval(
        &self,
        id: ApprovalId,
        reason: &str,
        by: Owner,
    ) -> Result<(), LedgerError> {
        types::nonempty(reason, "revocation reason")?;
        let (mut tx, state) = self.begin_write().await?;
        let approval = storage::approval(&mut tx, id)
            .await?
            .ok_or(LedgerError::NoActiveApproval)?;
        check_fixture(&state, approval.terms.is_fixture)?;
        sqlx::query!(
            "UPDATE energy_approvals SET revoked_at = ?2, revoked_by = ?3, revocation_reason = ?4
             WHERE id = ?1 AND revoked_at IS NULL",
            id.to_string(),
            Timestamp::now().to_string(),
            by.as_str(),
            reason,
        )
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }

    /// Returns the most recently recorded approval active at `at`, if any.
    pub async fn active_approval(&self, at: Timestamp) -> Result<Option<Approval>, LedgerError> {
        let mut tx = self.pool.begin().await?;
        let state = storage::status(&mut tx).await?;
        let rows = sqlx::query(
            "SELECT * FROM energy_approvals WHERE revoked_at IS NULL ORDER BY seq DESC",
        )
        .fetch_all(&mut *tx)
        .await?;
        tx.commit().await?;
        for row in rows {
            let approval = storage::read_approval(&row)?;
            check_fixture(&state, approval.terms.is_fixture)?;
            if approval.is_active_at(at) {
                return Ok(Some(approval));
            }
        }
        Ok(None)
    }

    /// Atomically commits budget and shutdown funds before a job starts.
    pub async fn reserve(&self, request: ReserveRequest) -> Result<Reservation, LedgerError> {
        if request.max_micro_eur <= 0 || request.shutdown_margin_micro_eur < 0 {
            return Err(LedgerError::Invalid(
                "invalid reservation or shutdown margin",
            ));
        }
        if request.max_micro_eur < request.shutdown_margin_micro_eur {
            return Err(LedgerError::ShutdownMargin);
        }
        let (mut tx, state) = self.begin_write().await?;
        let reserved_at = Timestamp::now();
        let approval = storage::approval(&mut tx, request.approval_id)
            .await?
            .filter(|a| a.is_active_at(reserved_at))
            .ok_or(LedgerError::NoActiveApproval)?;
        check_fixture(&state, approval.terms.is_fixture)?;
        let duplicate = sqlx::query_scalar!(
            "SELECT EXISTS(SELECT 1 FROM energy_reservations WHERE job_id = ?1) AS 'exists!: bool'",
            request.job_id.to_string(),
        )
        .fetch_one(&mut *tx)
        .await?;
        if duplicate {
            return Err(LedgerError::DuplicateJob(request.job_id));
        }
        if bootstrap::has_live_pending(&mut tx, state.pending_unreconciled).await? {
            return Err(LedgerError::PendingReconciliation);
        }
        if request.max_micro_eur > state.budget_remaining_micro_eur {
            return Err(LedgerError::InsufficientBudget);
        }
        let committed = state.charged_micro_eur + state.held_micro_eur + request.max_micro_eur;
        if !approval.terms.allow_reserve && committed > PLANNED_MICRO_EUR {
            return Err(LedgerError::ExceedsPlanned);
        }
        let run_id = scoped::admit(&mut tx, &request).await?.or(request.run_id);
        let reservation = Reservation {
            id: Uuid::now_v7(),
            job_id: request.job_id,
            run_id,
            reserved_at,
            max_micro_eur: request.max_micro_eur,
            remaining_micro_eur: request.max_micro_eur,
            shutdown_margin_micro_eur: request.shutdown_margin_micro_eur,
            approval,
            status: types::ReservationStatus::Held,
            last_end_utc: None,
            finalized: false,
            baseline_joules: None,
            unbooked_micro_eur: 0,
            released_micro_eur: 0,
        };
        sqlx::query!(
            "INSERT INTO energy_reservations (id, job_id, run_id, approval_id, reserved_at,
             max_micro_eur, remaining_micro_eur, shutdown_margin_micro_eur, status, fixture)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6, ?7, 'held', ?8)",
            reservation.id.to_string(),
            request.job_id.to_string(),
            reservation.run_id.map(|id| id.to_string()),
            request.approval_id.to_string(),
            reserved_at.to_string(),
            request.max_micro_eur,
            request.shutdown_margin_micro_eur,
            state.is_fixture,
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query!(
            "UPDATE energy_state SET held_micro_eur = held_micro_eur + ?1 WHERE id = 1",
            request.max_micro_eur,
        )
        .execute(&mut *tx)
        .await?;
        append(&mut tx, &point_entry(EntryReason::Reservation, reserved_at, Some(&reservation), state.is_fixture, json!({
            "approved_by": reservation.approval.terms.approved_by.as_str(), "approval_id": request.approval_id,
            "max_micro_eur": request.max_micro_eur, "shutdown_margin_micro_eur": request.shutdown_margin_micro_eur,
        }))).await?;
        commit_checked(tx).await?;
        Ok(reservation)
    }

    /// Looks up a job's persistent reservation for restart or reconciliation.
    pub async fn reservation_for_job(&self, job_id: Uuid) -> Result<Reservation, LedgerError> {
        let mut tx = self.pool.begin().await?;
        let r = storage::reservation_for_job(&mut tx, job_id).await?;
        check_fixture(
            &storage::status(&mut tx).await?,
            r.approval.terms.is_fixture,
        )?;
        tx.commit().await?;
        Ok(r)
    }

    /// Tests whether a worst-case next step fits without consuming shutdown funds.
    /// Revoked approvals allow shutdown accounting, not additional work.
    pub async fn check_budget(
        &self,
        id: ReservationId,
        worst_case_micro_eur: i64,
    ) -> Result<bool, LedgerError> {
        if worst_case_micro_eur <= 0 {
            return Err(LedgerError::Invalid("next step estimate must be positive"));
        }
        let mut tx = self.pool.begin().await?;
        let state = storage::status(&mut tx).await?;
        if self.project_database {
            bootstrap::require_import(&mut tx).await?;
        }
        let r = storage::reservation(&mut tx, id).await?;
        let pending = bootstrap::has_live_pending(&mut tx, state.pending_unreconciled).await?;
        check_fixture(&state, r.approval.terms.is_fixture)?;
        tx.commit().await?;
        Ok(!state.migration_blocked
            && !pending
            && r.status == types::ReservationStatus::Held
            && !r.finalized
            && r.approval.is_active_at(Timestamp::now())
            && worst_case_micro_eur <= r.remaining_micro_eur - r.shutdown_margin_micro_eur)
    }

    /// Books owner-reported project electricity outside a job reservation.
    pub async fn add_external_entry(&self, entry: ExternalEntry) -> Result<EntryId, LedgerError> {
        types::require_provenance(&entry.provenance)?;
        if entry.end_utc < entry.start_utc {
            return Err(LedgerError::Invalid(
                "external interval ends before it starts",
            ));
        }
        let (energy, tariff, cost) = match entry.amount {
            ExternalAmount::Energy {
                joules,
                tariff_micro_eur_per_kwh: tariff,
            } if joules > 0 => (Some(joules), Some(tariff), cost_micro_eur(joules, tariff)?),
            ExternalAmount::Cost(cost) if cost > 0 => (None, None, cost),
            _ => {
                return Err(LedgerError::Invalid(
                    "external energy or cost must be positive",
                ));
            }
        };
        let (mut tx, state) = self.begin_write().await?;
        if cost > state.budget_remaining_micro_eur {
            return Err(LedgerError::InsufficientBudget);
        }
        let mut audit = point_entry(
            EntryReason::OwnerExternal,
            entry.end_utc,
            None,
            state.is_fixture,
            json!({ "owner": entry.by.as_str(), "evidence": entry.provenance }),
        );
        audit.source_kind = Some("owner_external".to_owned());
        audit.start_utc = entry.start_utc;
        audit.elapsed_ms = entry.elapsed_ms;
        audit.energy_joules = energy;
        audit.tariff_micro_eur_per_kwh = tariff;
        audit.cost_micro_eur = cost;
        audit.is_estimate = entry.is_estimate;
        sqlx::query!(
            "UPDATE energy_state SET charged_micro_eur = charged_micro_eur + ?1 WHERE id = 1",
            cost
        )
        .execute(&mut *tx)
        .await?;
        let id = append(&mut tx, &audit).await?;
        commit_checked(tx).await?;
        Ok(id)
    }

    /// Unlocks reserve through an owner decision without raising the cap.
    pub async fn release_reserve(
        &self,
        amount_micro_eur: i64,
        reason: &str,
        by: Owner,
    ) -> Result<ReserveRelease, LedgerError> {
        types::nonempty(reason, "reserve release reason")?;
        if amount_micro_eur <= 0 {
            return Err(LedgerError::Invalid(
                "reserve release amount must be positive",
            ));
        }
        let (mut tx, state) = self.begin_write().await?;
        if amount_micro_eur > state.locked_reserve_micro_eur {
            return Err(LedgerError::InsufficientBudget);
        }
        let released_at = Timestamp::now();
        let entry = point_entry(
            EntryReason::ReserveRelease,
            released_at,
            None,
            state.is_fixture,
            json!({ "amount_micro_eur": amount_micro_eur, "owner": by.as_str(), "reason": reason }),
        );
        let entry_id = append(&mut tx, &entry).await?;
        let decision = ReserveRelease {
            id: Uuid::now_v7(),
            entry_id,
            amount_micro_eur,
            reason: reason.to_owned(),
            by,
            released_at,
        };
        insert_reserve_release(&mut tx, &decision, None).await?;
        sqlx::query!(
            "UPDATE energy_state SET locked_micro_eur = locked_micro_eur - ?1 WHERE id = 1",
            amount_micro_eur
        )
        .execute(&mut *tx)
        .await?;
        commit_checked(tx).await?;
        Ok(decision)
    }

    /// Returns immutable entries in insertion order.
    pub async fn history(&self, page: Page) -> Result<Vec<LedgerEntry>, LedgerError> {
        if page.after < 0 || !(1..=1000).contains(&page.limit) {
            return Err(LedgerError::Invalid("invalid history cursor or limit"));
        }
        self.history_through(page, i64::MAX).await
    }

    async fn history_through(
        &self,
        page: Page,
        watermark: i64,
    ) -> Result<Vec<LedgerEntry>, LedgerError> {
        let rows = sqlx::query(
            "SELECT * FROM energy_entries WHERE seq > ?1 AND seq <= ?2 ORDER BY seq LIMIT ?3",
        )
        .bind(page.after)
        .bind(watermark)
        .bind(page.limit)
        .fetch_all(&self.pool)
        .await?;
        rows.iter().map(storage::read_entry).collect()
    }

    /// Writes an immutable history snapshot as RFC 4180 CSV.
    /// No database connection is held while calling the writer.
    pub async fn export_csv<W: Write + ?Sized>(&self, w: &mut W) -> Result<(), LedgerError> {
        let watermark = sqlx::query_scalar!(
            "SELECT coalesce(max(seq), 0) AS 'watermark!: i64' FROM energy_entries"
        )
        .fetch_one(&self.pool)
        .await?;
        let mut writer = csv::WriterBuilder::new()
            .terminator(csv::Terminator::CRLF)
            .from_writer(w);
        writer.write_record([
            "sequence",
            "id",
            "job_id",
            "run_id",
            "reservation_id",
            "source_kind",
            "start_utc",
            "end_utc",
            "elapsed_ms",
            "energy_joules",
            "cost_micro_eur",
            "tariff_micro_eur_per_kwh",
            "is_estimate",
            "is_bound",
            "reason",
            "provenance",
            "reconciliation_status",
            "fixture",
        ])?;
        let mut page = Page {
            after: 0,
            limit: 256,
        };
        while page.after < watermark {
            let entries = self.history_through(page, watermark).await?;
            if entries.is_empty() {
                break;
            }
            for entry in entries {
                write_csv_entry(&mut writer, &entry)?;
                page.after = entry.sequence;
            }
        }
        writer.flush()?;
        Ok(())
    }
}

async fn commit_checked(mut tx: Transaction<'_, Sqlite>) -> Result<(), LedgerError> {
    storage::status(&mut tx).await?;
    tx.commit().await?;
    Ok(())
}

async fn insert_reserve_release(
    tx: &mut Transaction<'_, Sqlite>,
    decision: &ReserveRelease,
    reservation: Option<ReservationId>,
) -> Result<(), LedgerError> {
    sqlx::query!("INSERT INTO energy_reserve_releases (id, entry_id, reservation_id, amount_micro_eur, reason, actor, released_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        decision.id.to_string(), decision.entry_id.to_string(), reservation.map(|id| id.to_string()),
        decision.amount_micro_eur, decision.reason, decision.by.as_str(), decision.released_at.to_string(),
    ).execute(&mut **tx).await?;
    Ok(())
}

fn write_csv_entry(w: &mut csv::Writer<impl Write>, entry: &LedgerEntry) -> csv::Result<()> {
    w.serialize((
        (
            entry.sequence,
            entry.id,
            entry.job_id,
            entry.run_id,
            entry.reservation_id,
            entry.source_kind.as_deref(),
            entry.start_utc,
            entry.end_utc,
            entry.elapsed_ms,
        ),
        (
            entry.energy_joules,
            entry.cost_micro_eur,
            entry.tariff_micro_eur_per_kwh,
            entry.is_estimate,
            entry.is_bound,
            entry.reason.as_str(),
            entry.provenance.to_string(),
            entry.reconciliation_status.as_str(),
            entry.fixture,
        ),
    ))
}

#[cfg(test)]
mod tests;
