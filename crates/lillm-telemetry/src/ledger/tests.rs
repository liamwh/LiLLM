#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::time::Duration;

use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed};
use serde_json::Value;

use super::*;
use crate::energy::{AccountingSession, EnergyError, EnergySource, FakeSource, UnavailableSource};

fn owner() -> Owner {
    Owner::new("project-owner").unwrap()
}
fn worker() -> Actor {
    Actor::Worker("worker-1".to_owned())
}

fn terms(kind: EnergySourceKind, fixture: bool, allow_reserve: bool) -> NewApproval {
    NewApproval {
        source_kind: kind,
        tariff_micro_eur_per_kwh: 300_000,
        bound_watts_milli: (kind == EnergySourceKind::ConservativeBound).then_some(450_000),
        approved_by: owner(),
        provenance: json!({"tariff_bill": "test-1", "source": "qualified test source"}),
        valid_from: "2000-01-01T00:00:00Z".parse().unwrap(),
        valid_until: "2099-01-01T00:00:00Z".parse().unwrap(),
        allow_reserve,
        is_fixture: fixture,
    }
}

fn request(approval_id: ApprovalId, max_micro_eur: i64) -> ReserveRequest {
    ReserveRequest {
        job_id: Uuid::now_v7(),
        run_id: Some(Uuid::now_v7()),
        approval_id,
        max_micro_eur,
        shutdown_margin_micro_eur: 1,
    }
}

fn interval(
    start: Timestamp,
    elapsed_ms: u64,
    joules: Option<u64>,
    final_interval: bool,
) -> IntervalMeasurement {
    IntervalMeasurement {
        start_utc: start,
        end_utc: start
            .checked_add(jiff::SignedDuration::from_millis(
                elapsed_ms.try_into().unwrap(),
            ))
            .unwrap(),
        elapsed_ms,
        energy_joules: joules,
        is_estimate: false,
        provenance: json!({"sensor": "fixture"}),
        final_interval,
    }
}

fn invariant(s: LedgerStatus) {
    assert!(s.charged_micro_eur >= 0 && s.held_micro_eur >= 0);
    assert_eq!(
        s.charged_micro_eur
            + s.held_micro_eur
            + s.locked_reserve_micro_eur
            + s.budget_remaining_micro_eur,
        PROJECT_CAP_MICRO_EUR
    );
    assert!(s.budget_remaining_micro_eur >= 0);
}

#[tokio::test]
async fn cap_planned_shutdown_and_duplicate_authorisation() {
    let ledger = Ledger::open_in_memory().await.unwrap();
    let kind = EnergySourceKind::WallMeterFeed;
    assert!(matches!(
        ledger.reserve(request(Uuid::nil(), 20)).await,
        Err(LedgerError::NoActiveApproval)
    ));
    let normal = ledger
        .record_approval(terms(kind, false, false))
        .await
        .unwrap();
    let reserve_allowed = ledger
        .record_approval(terms(kind, false, true))
        .await
        .unwrap();
    assert!(matches!(
        ledger.reserve(request(normal, PLANNED_MICRO_EUR + 1)).await,
        Err(LedgerError::InsufficientBudget)
    ));
    let mut tiny = request(normal, 10);
    tiny.shutdown_margin_micro_eur = 11;
    assert!(matches!(
        ledger.reserve(tiny).await,
        Err(LedgerError::ShutdownMargin)
    ));
    assert!(ledger.release_reserve(1, "  ", owner()).await.is_err());
    let decision = ledger
        .release_reserve(500_000, "approved contingency for qualification", owner())
        .await
        .unwrap();
    let status = ledger.status().await.unwrap();
    assert_eq!(status.planned_micro_eur, 12_500_000);
    assert_eq!(status.locked_reserve_micro_eur, 2_500_000);
    assert!(matches!(
        ledger.reserve(request(normal, PLANNED_MICRO_EUR + 1)).await,
        Err(LedgerError::ExceedsPlanned)
    ));
    let exact = request(reserve_allowed, 12_500_000);
    let reservation = ledger.reserve(exact).await.unwrap();
    assert!(
        matches!(ledger.reserve(exact).await, Err(LedgerError::DuplicateJob(id)) if id == exact.job_id)
    );
    assert!(matches!(
        ledger.reserve(request(reserve_allowed, 1)).await,
        Err(LedgerError::InsufficientBudget)
    ));
    assert!(
        ledger
            .check_budget(reservation.id, 12_499_999)
            .await
            .unwrap()
    );
    assert!(
        !ledger
            .check_budget(reservation.id, 12_500_000)
            .await
            .unwrap()
    );
    ledger
        .revoke_approval(reserve_allowed, "tariff superseded", owner())
        .await
        .unwrap();
    assert!(!ledger.check_budget(reservation.id, 1).await.unwrap());
    assert_eq!(
        ledger
            .active_approval(Timestamp::now())
            .await
            .unwrap()
            .unwrap()
            .id,
        normal
    );
    invariant(ledger.status().await.unwrap());
    let entries = ledger.history(Page::default()).await.unwrap();
    let audit = entries.iter().find(|e| e.id == decision.entry_id).unwrap();
    assert_eq!(audit.reason, EntryReason::ReserveRelease);
    assert_eq!(audit.provenance["owner"], "project-owner");
    assert_eq!(audit.provenance["amount_micro_eur"], 500_000);
}

#[tokio::test]
async fn failed_job_charges_round_up_and_release_is_idempotent() {
    let ledger = Ledger::open_in_memory().await.unwrap();
    let a = ledger
        .record_approval(terms(EnergySourceKind::WallMeterFeed, false, false))
        .await
        .unwrap();
    let r = ledger.reserve(request(a, 100)).await.unwrap();
    assert!(matches!(
        ledger
            .release(r.id, ReleaseReason::JobFailed, worker())
            .await,
        Err(LedgerError::FinalChargeRequired)
    ));
    let first = interval(r.reserved_at, 11, Some(13), false);
    let outcome = ledger.charge(r.id, first.clone()).await.unwrap();
    assert_eq!(outcome.cost_micro_eur, 2);
    assert_eq!(outcome.remaining_micro_eur, 98);
    assert_eq!(
        ledger.charge(r.id, first.clone()).await.unwrap().entry_id,
        outcome.entry_id
    );
    let mut different = first.clone();
    different.energy_joules = Some(14);
    assert!(ledger.charge(r.id, different).await.is_err());
    ledger
        .charge(r.id, interval(first.end_utc, 1, Some(1), true))
        .await
        .unwrap();
    let release = ledger
        .release(r.id, ReleaseReason::JobFailed, worker())
        .await
        .unwrap();
    assert_eq!(release.released_micro_eur, 97);
    assert!(!release.already_released);
    assert!(
        ledger
            .release(r.id, ReleaseReason::JobFailed, worker())
            .await
            .unwrap()
            .already_released
    );
    let state = ledger.status().await.unwrap();
    assert_eq!((state.charged_micro_eur, state.held_micro_eur), (3, 0));
    assert_eq!(state.budget_remaining_micro_eur, PLANNED_MICRO_EUR - 3);
    assert!(
        ledger
            .history(Page::default())
            .await
            .unwrap()
            .iter()
            .any(|entry| entry.provenance["release_reason"] == "job_failed")
    );
    invariant(state);
}

#[tokio::test]
async fn owner_force_release_is_audited_and_cannot_skip_final_interval() {
    let ledger = Ledger::open_in_memory().await.unwrap();
    let a = ledger
        .record_approval(terms(EnergySourceKind::WallMeterFeed, false, false))
        .await
        .unwrap();
    let r = ledger.reserve(request(a, 250)).await.unwrap();
    let forced = ReleaseReason::OwnerForced {
        reason: "settled outside worker".to_owned(),
    };
    assert!(matches!(
        ledger.release(r.id, forced.clone(), worker()).await,
        Err(LedgerError::OwnerRequired)
    ));
    assert!(matches!(
        ledger
            .release(r.id, forced.clone(), Actor::Owner(owner()))
            .await,
        Err(LedgerError::FinalChargeRequired)
    ));
    ledger
        .charge(r.id, interval(r.reserved_at, 1, Some(1), true))
        .await
        .unwrap();
    assert!(
        ledger
            .release(
                r.id,
                ReleaseReason::OwnerForced {
                    reason: " ".to_owned()
                },
                Actor::Owner(owner())
            )
            .await
            .is_err()
    );
    ledger
        .release(r.id, forced, Actor::Owner(owner()))
        .await
        .unwrap();
    let row: (i64, String, String) = sqlx::query_as("SELECT amount_micro_eur, reason, actor FROM energy_reserve_releases WHERE reservation_id = ?1")
        .bind(r.id.to_string()).fetch_one(&ledger.pool).await.unwrap();
    assert_eq!(
        row,
        (
            249,
            "settled outside worker".to_owned(),
            "project-owner".to_owned()
        )
    );
    assert_eq!(
        ledger.status().await.unwrap().locked_reserve_micro_eur,
        LOCKED_RESERVE_MICRO_EUR
    );
}

#[tokio::test]
async fn missing_meter_never_authorises_a_step_or_books_zero() {
    let ledger = Ledger::open_in_memory().await.unwrap();
    let approval = ledger
        .record_approval(terms(EnergySourceKind::WallMeterFeed, false, false))
        .await
        .unwrap();
    let reservation = ledger.reserve(request(approval, 100)).await.unwrap();
    let source = UnavailableSource::default();
    assert!(matches!(source.read(), Err(EnergyError::Unavailable(_))));
    let mut session = AccountingSession::new(&ledger, reservation, Box::new(source)).unwrap();
    assert!(!session.check_budget(10).await);
    assert!(matches!(
        session.tick().await,
        Err(EnergyError::Unavailable(_))
    ));
    assert!(
        session
            .finish(ReleaseReason::JobFailed, worker())
            .await
            .is_err()
    );
    session.abandon("meter disconnected").await.unwrap();
    let status = ledger.status().await.unwrap();
    assert_eq!(
        (
            status.charged_micro_eur,
            status.held_micro_eur,
            status.pending_unreconciled
        ),
        (0, 100, 1)
    );
    assert!(
        ledger
            .history(Page::default())
            .await
            .unwrap()
            .iter()
            .all(|e| e.reason != EntryReason::Charge)
    );
    assert!(matches!(
        ledger.reserve(request(approval, 100)).await,
        Err(LedgerError::PendingReconciliation)
    ));
}

#[tokio::test]
async fn session_requires_settlement_between_steps_and_finishes_after_cancellation() {
    let ledger = Ledger::open_fixture_in_memory().await.unwrap();
    let approval = ledger
        .record_approval(terms(EnergySourceKind::FixtureFake, true, false))
        .await
        .unwrap();
    let reservation = ledger.reserve(request(approval, 100)).await.unwrap();
    let source = FakeSource::new(120).unwrap();
    let mut session =
        AccountingSession::new(&ledger, reservation, Box::new(source.clone())).unwrap();
    assert!(session.check_budget(15).await);
    assert!(!session.check_budget(15).await);
    assert!(matches!(
        session.tick().await,
        Err(EnergyError::NoNewReading)
    ));
    source.advance(Duration::from_secs(1)).unwrap();
    let reference = session.tick().await.unwrap();
    assert_eq!(reference.interval_joules, 120);
    assert_eq!(reference.cost_micro_eur, 10);
    assert!(reference.is_estimate);
    session.cancellation_token().cancel();
    assert!(!session.check_budget(15).await);
    source.advance(Duration::from_secs(1)).unwrap();
    assert_eq!(
        session
            .finish(ReleaseReason::Cancelled, worker())
            .await
            .unwrap()
            .released_micro_eur,
        80
    );
    assert!(
        session
            .finish(ReleaseReason::Cancelled, worker())
            .await
            .unwrap()
            .already_released
    );
}

#[tokio::test]
async fn a_crash_retains_the_hold_and_reconciles_the_conservative_gap_after_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ledger.sqlite3");
    let ledger = Ledger::open(&path).await.unwrap();
    let a = ledger
        .record_approval(terms(EnergySourceKind::ConservativeBound, false, false))
        .await
        .unwrap();
    let r = ledger.reserve(request(a, 1000)).await.unwrap();
    let first = interval(r.reserved_at, 1_000, None, false);
    assert_eq!(
        ledger
            .charge(r.id, first.clone())
            .await
            .unwrap()
            .cost_micro_eur,
        38
    );
    ledger.pool.close().await;
    let reopened = Ledger::open(&path).await.unwrap();
    reopened
        .hold_for_reconciliation(r.job_id, "verified dead process after reboot")
        .await
        .unwrap();
    reopened
        .hold_for_reconciliation(r.job_id, "duplicate supervisor observation")
        .await
        .unwrap();
    assert_eq!(reopened.status().await.unwrap().held_micro_eur, 962);
    assert_eq!(reopened.status().await.unwrap().pending_unreconciled, 1);
    let recovered = reopened.reservation_for_job(r.job_id).await.unwrap();
    assert_eq!(recovered.reconciliation_start(), first.end_utc);
    let gap = interval(recovered.reconciliation_start(), 3_000, None, true);
    let mut short = gap.clone();
    short.elapsed_ms -= 1;
    let evidence =
        json!({"supervisor": "elapsed upper bound after reboot", "shutdown_verified": true});
    assert!(
        reopened
            .reconcile(r.id, short, evidence.clone())
            .await
            .is_err()
    );
    reopened
        .reconcile(r.id, gap.clone(), evidence.clone())
        .await
        .unwrap();
    reopened.reconcile(r.id, gap, evidence).await.unwrap();
    let state = reopened.status().await.unwrap();
    assert_eq!(
        (
            state.charged_micro_eur,
            state.held_micro_eur,
            state.pending_unreconciled
        ),
        (151, 0, 0)
    );
    invariant(state);
}

#[tokio::test]
async fn overshoot_stops_admission_until_recorded_debt_is_reconciled() {
    let ledger = Ledger::open_in_memory().await.unwrap();
    let a = ledger
        .record_approval(terms(EnergySourceKind::WallMeterFeed, false, true))
        .await
        .unwrap();
    let r = ledger.reserve(request(a, PLANNED_MICRO_EUR)).await.unwrap();
    let m = interval(r.reserved_at, 10, Some(144_000_001), true);
    let outcome = ledger.charge(r.id, m.clone()).await.unwrap();
    assert!(outcome.overshoot);
    assert_eq!(outcome.cost_micro_eur, PLANNED_MICRO_EUR);
    assert_eq!(
        ledger.charge(r.id, m).await.unwrap().entry_id,
        outcome.entry_id
    );
    let evidence = json!({"electricity_log": "verified final shutdown"});
    assert!(matches!(
        ledger.reconcile_finalized(r.id, evidence.clone()).await,
        Err(LedgerError::OutstandingOvershoot(1))
    ));
    ledger
        .release_reserve(1, "cover already spent electricity", owner())
        .await
        .unwrap();
    ledger.reconcile_finalized(r.id, evidence).await.unwrap();
    let state = ledger.status().await.unwrap();
    assert_eq!(
        (state.charged_micro_eur, state.pending_unreconciled),
        (PLANNED_MICRO_EUR + 1, 0)
    );
    invariant(state);
    let entries = ledger.history(Page::default()).await.unwrap();
    assert!(
        entries
            .iter()
            .any(|row| row.reason == EntryReason::Correction
                && row.provenance["kind"] == "overshoot")
    );
}

#[tokio::test]
async fn revision_two_preserves_real_v1_balances_and_audit_and_is_idempotent() {
    for released in [0, 500_000] {
        let pool = migration::open_in_memory().await.unwrap();
        migration::apply(&pool, &migrations()[..1]).await.unwrap();
        let old = Ledger {
            pool: pool.clone(),
            project_database: false,
        };
        let a = old
            .record_approval(terms(EnergySourceKind::ConservativeBound, false, false))
            .await
            .unwrap();
        if released != 0 {
            old.release_reserve(released, "rev 1 approved contingency", owner())
                .await
                .unwrap();
        }
        let r = old.reserve(request(a, 100)).await.unwrap();
        old.charge(r.id, interval(r.reserved_at, 1_000, None, false))
            .await
            .unwrap();
        old.hold_for_reconciliation(r.job_id, "historic outstanding gap")
            .await
            .unwrap();
        let history = old.history(Page::default()).await.unwrap();
        migration::apply(&pool, migrations()).await.unwrap();
        let state = old.status().await.unwrap();
        assert_eq!(
            (
                state.cap_micro_eur,
                state.planned_micro_eur,
                state.locked_reserve_micro_eur
            ),
            (
                PROJECT_CAP_MICRO_EUR,
                PLANNED_MICRO_EUR + released,
                LOCKED_RESERVE_MICRO_EUR - released
            )
        );
        assert_eq!(
            (
                state.charged_micro_eur,
                state.held_micro_eur,
                state.pending_unreconciled
            ),
            (38, 62, 1)
        );
        assert_eq!(
            old.active_approval(Timestamp::now())
                .await
                .unwrap()
                .unwrap()
                .id,
            a
        );
        assert_eq!(old.reservation_for_job(r.job_id).await.unwrap().id, r.id);
        let upgraded = old.history(Page::default()).await.unwrap();
        assert_eq!(upgraded[..history.len()], history);
        assert_eq!(upgraded.last().unwrap().reason, EntryReason::Migration);
        assert_eq!(upgraded.last().unwrap().id.get_version_num(), 7);
        migration::apply(&pool, migrations()).await.unwrap();
        assert_eq!(old.history(Page::default()).await.unwrap(), upgraded);
        invariant(state);
    }
}

#[tokio::test]
async fn migration_audits_corrupt_old_balances_and_blocks_new_jobs() {
    let pool = migration::open_in_memory().await.unwrap();
    migration::apply(&pool, &migrations()[..1]).await.unwrap();
    let old = Ledger {
        pool: pool.clone(),
        project_database: false,
    };
    let a = old
        .record_approval(terms(EnergySourceKind::WallMeterFeed, false, false))
        .await
        .unwrap();
    let historic = old
        .release_reserve(500_000, "old contingency", owner())
        .await
        .unwrap();
    sqlx::query("UPDATE energy_reserve_releases SET amount_micro_eur = 3100000 WHERE id = ?1")
        .bind(historic.id.to_string())
        .execute(&pool)
        .await
        .unwrap();
    migration::apply(&pool, migrations()).await.unwrap();
    assert!(old.status().await.unwrap().migration_blocked);
    assert!(matches!(
        old.reserve(request(a, 100)).await,
        Err(LedgerError::MigrationBlocked)
    ));
    let entries = old.history(Page::default()).await.unwrap();
    let last = entries.last().unwrap();
    assert_eq!(last.reconciliation_status, ReconciliationStatus::Pending);
    assert_eq!(last.provenance["historical_release_micro_eur"], 3_100_000);
    assert!(entries.iter().any(|entry| entry.id == historic.entry_id));
}

#[tokio::test]
async fn external_entries_and_csv_round_trip_without_mutating_history() {
    let ledger = Ledger::open_in_memory().await.unwrap();
    let ts = Timestamp::now();
    let evidence = json!({"description": "batch, with \"quotes\"\r\nand a newline"});
    let e = ExternalEntry {
        by: owner(),
        start_utc: ts,
        end_utc: ts,
        elapsed_ms: 0,
        amount: ExternalAmount::Energy {
            joules: 1,
            tariff_micro_eur_per_kwh: 5,
        },
        is_estimate: false,
        provenance: evidence.clone(),
    };
    let id = ledger.add_external_entry(e.clone()).await.unwrap();
    let mut over = e;
    over.amount = ExternalAmount::Cost(PLANNED_MICRO_EUR);
    assert!(matches!(
        ledger.add_external_entry(over).await,
        Err(LedgerError::InsufficientBudget)
    ));
    let mut output = Vec::new();
    ledger.export_csv(&mut output).await.unwrap();
    let mut reader = csv::Reader::from_reader(output.as_slice());
    assert_eq!(reader.headers().unwrap().len(), 18);
    let rows = reader.records().collect::<Result<Vec<_>, _>>().unwrap();
    let row = rows.iter().find(|row| row[1] == id.to_string()).unwrap();
    assert_eq!((&row[5], &row[9], &row[10]), ("owner_external", "1", "1"));
    assert_eq!(
        serde_json::from_str::<Value>(&row[15]).unwrap()["evidence"],
        evidence
    );
    for statement in [
        "UPDATE energy_entries SET cost_micro_eur = 0",
        "DELETE FROM energy_entries",
        "INSERT OR REPLACE INTO energy_entries SELECT * FROM energy_entries",
    ] {
        assert!(sqlx::query(statement).execute(&ledger.pool).await.is_err());
    }
    let first = ledger.history(Page { after: 0, limit: 1 }).await.unwrap();
    let next = ledger
        .history(Page {
            after: first[0].sequence,
            limit: 1,
        })
        .await
        .unwrap();
    assert_eq!(next[0].id, id);
    assert_eq!(ledger.status().await.unwrap().charged_micro_eur, 1);
}

#[tokio::test]
async fn dropping_a_session_cancels_the_worker_but_preserves_the_hold() {
    let ledger = Ledger::open_fixture_in_memory().await.unwrap();
    let id = ledger
        .record_approval(terms(EnergySourceKind::FixtureFake, true, false))
        .await
        .unwrap();
    let reservation = ledger.reserve(request(id, 100)).await.unwrap();
    let job_id = reservation.job_id;
    let mut session = AccountingSession::new(
        &ledger,
        reservation,
        Box::new(FakeSource::new(120).unwrap()),
    )
    .unwrap();
    assert!(session.check_budget(10).await);
    let cancellation = session.cancellation_token();
    drop(session);
    assert!(cancellation.is_cancelled());
    assert_eq!(ledger.status().await.unwrap().held_micro_eur, 100);
    assert_eq!(
        ledger
            .reservation_for_job(job_id)
            .await
            .unwrap()
            .baseline_joules(),
        Some(0)
    );
    ledger
        .hold_for_reconciliation(job_id, "worker session exited")
        .await
        .unwrap();
    assert_eq!(ledger.status().await.unwrap().pending_unreconciled, 1);
}

#[tokio::test]
async fn fixture_approvals_and_audit_cannot_cross_the_database_boundary() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixture.sqlite3");
    let fixture = Ledger::open_fixture(&path).await.unwrap();
    assert!(matches!(
        fixture
            .record_approval(terms(EnergySourceKind::WallMeterFeed, false, false))
            .await,
        Err(LedgerError::FixtureIsolation)
    ));
    let a = fixture
        .record_approval(terms(EnergySourceKind::FixtureFake, true, false))
        .await
        .unwrap();
    fixture.reserve(request(a, 10)).await.unwrap();
    fixture.pool.close().await;
    let reopened = Ledger::open(&path).await.unwrap();
    assert!(
        reopened
            .active_approval(Timestamp::now())
            .await
            .unwrap()
            .unwrap()
            .terms
            .is_fixture
    );
    assert!(
        reopened
            .history(Page::default())
            .await
            .unwrap()
            .iter()
            .all(|entry| entry.fixture)
    );
    let real_path = dir.path().join("production.sqlite3");
    let real = Ledger::open(&real_path).await.unwrap();
    assert!(matches!(
        real.record_approval(terms(EnergySourceKind::FixtureFake, true, false))
            .await,
        Err(LedgerError::FixtureIsolation)
    ));
    assert!(matches!(
        Ledger::open_fixture(&real_path).await,
        Err(LedgerError::FixtureIsolation)
    ));
}

#[derive(Debug, Clone)]
enum Op {
    Reserve(u32),
    Charge(u32),
    Release,
    Reconcile,
}

fn operations() -> impl Strategy<Value = Vec<Op>> {
    proptest::collection::vec(
        prop_oneof![
            (20_000..80_000u32).prop_map(Op::Reserve),
            (1..=1_000u32).prop_map(Op::Charge),
            Just(Op::Release),
            Just(Op::Reconcile),
        ],
        100,
    )
}

async fn apply_operations(ledger: Ledger, a: ApprovalId, operations: Vec<Op>) -> i64 {
    let mut running = None;
    let mut charged = 0;
    for op in operations.into_iter().chain([Op::Release]) {
        match (op, &mut running) {
            (Op::Reserve(amount), None) => {
                match ledger.reserve(request(a, i64::from(amount))).await {
                    Ok(r) => {
                        let cursor = r.reserved_at;
                        running = Some((r, cursor));
                    }
                    Err(LedgerError::PendingReconciliation | LedgerError::InsufficientBudget) => {}
                    Err(other) => std::panic::resume_unwind(Box::new(other)),
                }
            }
            (Op::Charge(joules), Some((r, cursor))) => {
                let m = interval(*cursor, 1000, Some(u64::from(joules)), false);
                let outcome = ledger.charge(r.id, m.clone()).await.unwrap();
                // Independent integer oracle at the fixture tariff of 1/12 µEUR per J.
                let cost = i64::from(joules / 12) + i64::from(!joules.is_multiple_of(12));
                assert_eq!(outcome.cost_micro_eur, cost);
                assert!(!outcome.overshoot);
                charged += cost;
                *cursor = m.end_utc;
            }
            (Op::Release, Some((r, cursor))) => {
                ledger
                    .charge(r.id, interval(*cursor, 1000, Some(1), true))
                    .await
                    .unwrap();
                ledger
                    .release(r.id, ReleaseReason::JobCompleted, worker())
                    .await
                    .unwrap();
                charged += 1;
                running = None;
            }
            (Op::Reconcile, Some((r, cursor))) => {
                ledger
                    .hold_for_reconciliation(r.job_id, "fixture outage")
                    .await
                    .unwrap();
                ledger
                    .reconcile(
                        r.id,
                        interval(*cursor, 1000, Some(120), true),
                        json!("verified fixture counter"),
                    )
                    .await
                    .unwrap();
                charged += 10;
                running = None;
            }
            _ => {}
        }
        invariant(ledger.status().await.unwrap());
    }
    charged
}

proptest! {
    #![proptest_config(Config { cases: 8, rng_seed: RngSeed::Fixed(0x15_12_03), failure_persistence: None, ..Config::default() })]

    #[test]
    fn two_concurrent_writers_preserve_commitments_and_entry_totals(left in operations(), right in operations()) {
        let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        runtime.block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("ledger.sqlite3");
            let ledger = Ledger::open(&path).await.unwrap();
            let other = Ledger::open(&path).await.unwrap();
            let id = ledger.record_approval(terms(EnergySourceKind::WallMeterFeed, false, false)).await.unwrap();
            let first = tokio::spawn(apply_operations(ledger.clone(), id, left));
            let second = tokio::spawn(apply_operations(other, id, right));
            let expected = first.await.unwrap() + second.await.unwrap();
            let state = ledger.status().await.unwrap();
            invariant(state);
            assert_eq!(state.held_micro_eur, 0);
            assert_eq!(state.pending_unreconciled, 0);
            assert_eq!(expected, state.charged_micro_eur);
            let entries = ledger.history(Page { after: 0, limit: 1000 }).await.unwrap();
            assert_eq!(entries.iter().map(|row| row.cost_micro_eur).sum::<i64>(), expected);
        });
    }
}
