//! CPU-only integration tests for canonical, one-way electricity accounting cutover.
#![allow(clippy::expect_used)]

use std::{fs, path::Path};

use jiff::Timestamp;
use lillm_telemetry::{
    energy::EnergySourceKind,
    ledger::{
        EntryReason, Ledger, LedgerError, NewApproval, Owner, Page, ReconciliationStatus,
        ReserveRequest,
    },
    migration,
};
use serde_json::json;
use uuid::Uuid;

const SNAPSHOT: &str = concat!(
    "2026-11-30T00:00:00Z\tdone\treserve\t1000\t5\tCUDA parity\towner\n",
    "2026-11-30T00:00:01Z\theld\treserve\t2000\t7\ttest β\tagent\n",
    "2026-11-30T00:00:02Z\tdone\tsettle\t750\t2\tCUDA parity\towner\n",
);

fn history(home: &Path, snapshot: &str) {
    fs::write(home.join("bootstrap-energy.ledger"), snapshot).expect("write history fixture");
}

#[tokio::test]
async fn imports_all_history_without_spending_outstanding_holds() {
    let home = tempfile::tempdir().expect("create state directory");
    let home = home.path();
    history(home, SNAPSHOT);
    let db = Ledger::open(home.join("registry.sqlite3"))
        .await
        .expect("open before activation");
    assert!(
        matches!(
            db.record_approval(approval()).await,
            Err(LedgerError::BootstrapNotImported)
        ),
        "a canonical pool must not allow writes before cutover"
    );

    let activated = Ledger::activate_project(home).await.expect("activate");
    let status = db.status().await.expect("see import from existing pool");
    assert_eq!(
        (
            status.charged_micro_eur,
            status.held_micro_eur,
            status.pending_unreconciled
        ),
        (750, 2000, 1),
        "count settlement and unresolved hold exactly once and separately"
    );
    assert_eq!(
        status.budget_remaining_micro_eur, 11_997_250,
        "legacy use counts against planned global funds"
    );
    assert_eq!(
        status.locked_reserve_micro_eur, 3_000_000,
        "cutover does not release reserve"
    );
    let allowance = activated
        .bootstrap_autonomy_status()
        .await
        .expect("read allowance")
        .expect("imported");
    assert_eq!(
        allowance.remaining_micro_eur, 1_497_250,
        "legacy use counts against autonomous allowance"
    );

    let entries = activated
        .history(Page::default())
        .await
        .expect("read imported audit");
    let legacy: Vec<_> = entries
        .iter()
        .filter(|e| e.reason == EntryReason::OwnerExternal)
        .collect();
    assert_eq!(legacy.len(), 2, "preserve both attempted runs");
    assert_eq!(
        legacy[0].provenance["settle"],
        json!({
            "line": 3, "timestamp": "2026-11-30T00:00:02Z", "cost_micro_eur": 750,
            "seconds": 2, "label": "CUDA parity", "user": "owner",
        }),
        "settlement keeps original provenance"
    );
    assert_eq!(
        legacy[1].provenance["reserve"],
        json!({
            "line": 2, "timestamp": "2026-11-30T00:00:01Z", "cost_micro_eur": 2000,
            "seconds": 7, "label": "test β", "user": "agent",
        }),
        "unresolved reserve keeps original provenance"
    );
    assert_eq!(
        legacy[1].reconciliation_status,
        ReconciliationStatus::Pending,
        "audit must flag the unresolved hold"
    );
    assert_eq!(
        legacy[1].cost_micro_eur, 0,
        "an unverified hold is not booked as settled spend"
    );

    let approval_id = db
        .record_approval(approval())
        .await
        .expect("use production accounting after activation");
    let reservation = db
        .reserve(ReserveRequest {
            job_id: Uuid::now_v7(),
            run_id: None,
            approval_id,
            max_micro_eur: 20_000,
            shutdown_margin_micro_eur: 1_000,
        })
        .await
        .expect("new reservation remains possible under the reduced balance");
    assert!(
        db.check_budget(reservation.id, 1000)
            .await
            .expect("budget check"),
        "a permanent hold is already funded and is not a live meter gap"
    );
    db.hold_for_reconciliation(reservation.job_id, "worker crashed")
        .await
        .expect("record live gap");
    assert!(
        !db.check_budget(reservation.id, 1000)
            .await
            .expect("budget check"),
        "an actual worker gap stops work"
    );

    let prior = db
        .history(Page::default())
        .await
        .expect("read full committed history");
    drop(activated);
    drop(db);
    let reopened = Ledger::activate_project(home)
        .await
        .expect("repeat activation after reopening database");
    assert_eq!(
        reopened
            .history(Page::default())
            .await
            .expect("read after restart"),
        prior,
        "replay never adds, changes or drops audit entries"
    );
    let status = reopened.status().await.expect("read project after restart");
    assert_eq!(
        (status.held_micro_eur, status.pending_unreconciled),
        (22_000, 2),
        "production reconciliation and bootstrap commitments both survive replay"
    );
}

#[tokio::test]
async fn sql_failure_rolls_back_but_does_not_unretire_bootstrap() {
    let home = tempfile::tempdir().expect("create state directory");
    let home = home.path();
    history(home, SNAPSHOT);
    let path = home.join("registry.sqlite3");
    let db = Ledger::open(&path).await.expect("initialise migrations");
    let pool = migration::open(&path)
        .await
        .expect("inject storage failure");
    sqlx::query(
        "CREATE TRIGGER fail_second_bootstrap_entry BEFORE INSERT ON energy_entries
        WHEN json_extract(NEW.provenance, '$.bootstrap_id') = 'held'
        BEGIN SELECT RAISE(ABORT, 'fixture write failure'); END",
    )
    .execute(&pool)
    .await
    .expect("install failure trigger");
    assert!(
        matches!(
            Ledger::activate_project(home).await,
            Err(LedgerError::Sql(_))
        ),
        "surface storage failure"
    );
    assert!(
        home.join("bootstrap-energy.retired").is_file(),
        "bootstrap stays retired after failed import"
    );
    assert!(
        db.bootstrap_autonomy_status()
            .await
            .expect("read failed import status")
            .is_none(),
        "do not persist completion"
    );
    assert!(
        db.history(Page::default())
            .await
            .expect("read failed import history")
            .iter()
            .all(|entry| entry.reason != EntryReason::OwnerExternal),
        "first inserted row rolls back too"
    );
    assert!(
        matches!(
            db.record_approval(approval()).await,
            Err(LedgerError::BootstrapNotImported)
        ),
        "SQL failure must not enable ordinary production mutation"
    );

    sqlx::query("DROP TRIGGER fail_second_bootstrap_entry")
        .execute(&pool)
        .await
        .expect("repair fixture database");
    let reopened = Ledger::activate_project(home)
        .await
        .expect("retry same frozen snapshot");
    assert_eq!(
        reopened
            .status()
            .await
            .expect("read successful totals")
            .charged_micro_eur,
        750,
        "retry should perform full import exactly once"
    );
    history(home, &SNAPSHOT.replace("CUDA parity", "different"));
    assert!(
        matches!(
            Ledger::activate_project(home).await,
            Err(LedgerError::BootstrapChanged)
        ),
        "otherwise valid history cannot replace the frozen snapshot"
    );
}

#[tokio::test]
async fn cutover_fails_closed_for_an_active_run_or_a_torn_row() {
    let home = tempfile::tempdir().expect("create state directory");
    let home = home.path();
    history(home, SNAPSHOT.trim_end_matches('\n'));
    let active = home.join("bootstrap-energy.active");
    fs::write(&active, "managed scope must be reaped first").expect("write active marker");
    assert!(
        matches!(
            Ledger::activate_project(home).await,
            Err(LedgerError::BootstrapStillActive)
        ),
        "the flock alone is not proof managed compute has stopped"
    );
    assert!(
        !home.join("bootstrap-energy.retired").exists(),
        "leave bootstrap recovery enabled while active"
    );
    fs::remove_file(active).expect("simulate verified recovery");
    assert!(
        matches!(
            Ledger::activate_project(home).await,
            Err(LedgerError::BootstrapInvalid { line: 3 })
        ),
        "refuse a torn append instead of inventing settlement"
    );
    assert!(
        home.join("bootstrap-energy.retired").is_file(),
        "malformed frozen input cannot reopen shell launches"
    );
    let db = Ledger::open(home.join("registry.sqlite3"))
        .await
        .expect("inspect initialized canonical database");
    assert!(
        db.bootstrap_autonomy_status()
            .await
            .expect("read failed import status")
            .is_none(),
        "malformed history cannot activate production accounting"
    );
}

#[tokio::test]
async fn rejects_an_import_that_would_exceed_the_global_cap() {
    let home = tempfile::tempdir().expect("create state directory");
    let home = home.path();
    history(home, SNAPSHOT);
    let path = home.join("registry.sqlite3");
    let db = Ledger::open(&path).await.expect("initialise database");
    let pool = migration::open(&path)
        .await
        .expect("open existing production database");
    let mut tx = pool
        .begin()
        .await
        .expect("start historical fixture transaction");
    sqlx::query("INSERT INTO energy_entries (id, start_utc, end_utc, reason, provenance, cost_micro_eur, fixture)
        VALUES (?1, '2026-11-30T00:00:00Z', '2026-11-30T00:00:00Z', 'owner_external', '{}', 11999000, 0)")
        .bind(Uuid::now_v7().to_string()).execute(&mut *tx).await.expect("write valid pre-cutover charge");
    sqlx::query("UPDATE energy_state SET charged_micro_eur = 11999000 WHERE id = 1")
        .execute(&mut *tx)
        .await
        .expect("carry matching balance");
    tx.commit().await.expect("commit old accounting");
    assert!(
        matches!(
            Ledger::activate_project(home).await,
            Err(LedgerError::BootstrapExceedsBudget)
        ),
        "historical spend plus new hold must not raid locked reserve"
    );
    assert_eq!(
        db.status()
            .await
            .expect("read stable balance")
            .charged_micro_eur,
        11_999_000,
        "failure must not erase or partially import charges"
    );
    assert!(
        home.join("bootstrap-energy.retired").is_file(),
        "failed budget check is not a rollback to shell accounting"
    );

    sqlx::query("UPDATE energy_state SET charged_micro_eur = 11998000 WHERE id = 1")
        .execute(&pool)
        .await
        .expect("inject plausible aggregate drift");
    assert!(
        matches!(
            Ledger::activate_project(home).await,
            Err(LedgerError::CorruptState)
        ),
        "reject corrupt pre-existing accounting instead of trusting cheaper aggregate totals"
    );
}

#[tokio::test]
async fn cannot_reset_a_retired_home_by_replacing_its_registry() {
    let home = tempfile::tempdir().expect("create state directory");
    let home = home.path();
    history(home, SNAPSHOT);
    let ledger = Ledger::activate_project(home)
        .await
        .expect("activate original ledger");
    drop(ledger);
    let path = home.join("registry.sqlite3");
    fs::rename(&path, home.join("original.sqlite3"))
        .expect("simulate losing the original registry");
    assert!(
        matches!(
            Ledger::activate_project(home).await,
            Err(LedgerError::BootstrapRegistryChanged)
        ),
        "loss of registry must not start a fresh accounting history"
    );
    let replacement = Ledger::open(&path)
        .await
        .expect("open independently created registry");
    assert!(
        matches!(
            Ledger::activate_project(home).await,
            Err(LedgerError::BootstrapRegistryChanged)
        ),
        "existing empty registry is no more trusted than a missing file"
    );
    assert!(
        matches!(
            replacement.record_approval(approval()).await,
            Err(LedgerError::BootstrapNotImported)
        ),
        "a fresh registry remains unusable for production writes"
    );
}

fn approval() -> NewApproval {
    NewApproval {
        source_kind: EnergySourceKind::ConservativeBound,
        tariff_micro_eur_per_kwh: 600_000,
        bound_watts_milli: Some(1_000_000),
        approved_by: Owner::new("fixture owner").expect("owner"),
        provenance: json!("scope of test"),
        valid_from: Timestamp::MIN,
        valid_until: Timestamp::MAX,
        allow_reserve: false,
        is_fixture: false,
    }
}
