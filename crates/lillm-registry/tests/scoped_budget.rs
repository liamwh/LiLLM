//! Cumulative experiment allocations through the canonical ledger transaction.

#![allow(clippy::unwrap_used)]

use std::path::PathBuf;

use jiff::SignedDuration;
use lillm_registry::combined_migrations;
use lillm_telemetry::{
    energy::EnergySourceKind,
    ledger::{
        Actor, IntervalMeasurement, LOCKED_RESERVE_MICRO_EUR, Ledger, LedgerError, NewApproval,
        Owner, PLANNED_MICRO_EUR, ReleaseReason, Reservation, ReserveRequest,
    },
    migration,
};
use serde_json::{Value, json};
use sqlx::SqlitePool;
use tempfile::TempDir;
use uuid::Uuid;

const DIGEST: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const RECIPE: &str = "seed = 7\n";

struct Fixture {
    _dir: TempDir,
    path: PathBuf,
    pool: SqlitePool,
    ledger: Ledger,
    approval_id: Uuid,
    dataset_id: Uuid,
    tokenizer_id: Uuid,
}

impl Fixture {
    async fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shared.sqlite3");
        let pool = migration::open(&path).await.unwrap();
        migration::apply(&pool, combined_migrations())
            .await
            .unwrap();
        let ledger = Ledger::open(&path).await.unwrap();
        let approval_id = ledger
            .record_approval(NewApproval {
                source_kind: EnergySourceKind::WallMeterFeed,
                tariff_micro_eur_per_kwh: 3_600_000, // Exactly one micro-euro per joule.
                bound_watts_milli: None,
                approved_by: Owner::new("owner").unwrap(),
                provenance: json!({"fixture": "meter and tariff"}),
                valid_from: "2000-01-01T00:00:00Z".parse().unwrap(),
                valid_until: "2099-01-01T00:00:00Z".parse().unwrap(),
                allow_reserve: true,
                is_fixture: false,
            })
            .await
            .unwrap();
        let dataset_id = Uuid::now_v7();
        let tokenizer_id = Uuid::now_v7();
        sqlx::query("INSERT INTO datasets VALUES (?1, 'dataset', 'ready', '{}', 'now')")
            .bind(dataset_id.to_string())
            .execute(&pool)
            .await
            .unwrap();
        sqlx::query("INSERT INTO tokenizers VALUES (?1, 'tokenizer', ?2, 'ready', '{}', 'now')")
            .bind(tokenizer_id.to_string())
            .bind(dataset_id.to_string())
            .execute(&pool)
            .await
            .unwrap();
        sqlx::query("INSERT INTO model_configs VALUES (?1, '', '{}', 0, 'dense', 'micro')")
            .bind(DIGEST)
            .execute(&pool)
            .await
            .unwrap();
        Self {
            _dir: dir,
            path,
            pool,
            ledger,
            approval_id,
            dataset_id,
            tokenizer_id,
        }
    }

    fn candidate(&self, seed: u64, cap: i64, recipe: Option<&str>) -> Value {
        let mut candidate = json!({
            "model_config_digest": DIGEST,
            "dataset_id": self.dataset_id,
            "tokenizer_id": self.tokenizer_id,
            "seed": seed.to_string(),
            "cost_cap_micro_eur": cap,
        });
        if let Some(recipe) = recipe {
            candidate["recipe_toml"] = json!(recipe);
        }
        candidate
    }

    async fn plan(&self, cap: i64, candidates: Value) -> Uuid {
        self.experiment(
            cap,
            json!({
                "allocated_cost_micro_eur": cap,
                "screening": {"target": 1},
                "candidates": candidates,
            }),
        )
        .await
    }

    async fn experiment(&self, cap: i64, config: Value) -> Uuid {
        let id = Uuid::now_v7();
        sqlx::query(
            "INSERT INTO experiments (id, config_json, version, status, allocated_cost_micro_eur,
                                      selection_rule, created_at)
             VALUES (?1, ?2, 1, 'queued', ?3, 'null', 'now')",
        )
        .bind(id.to_string())
        .bind(config.to_string())
        .bind(cap)
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn run(&self, experiment: Option<Uuid>, seed: u64, recipe: &str) -> Uuid {
        let id = Uuid::now_v7();
        sqlx::query(
            "INSERT INTO runs (id, kind, stage, experiment_id, config_digest, config_toml,
                               dataset_id, tokenizer_id, seed, status, created_at, attempt_count, lineage_json)
             VALUES (?1, 'pretrain', 'screening', ?2, ?3, ?4, ?5, ?6, ?7, 'queued', 'now', 0, '{}')",
        )
        .bind(id.to_string())
        .bind(experiment.map(|id| id.to_string()))
        .bind(DIGEST)
        .bind(recipe)
        .bind(self.dataset_id.to_string())
        .bind(self.tokenizer_id.to_string())
        .bind(seed.to_string())
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn job(&self, run: Uuid, kind: &str) -> Uuid {
        let id = Uuid::now_v7();
        sqlx::query(
            "INSERT INTO jobs (id, kind, status, run_id, payload, priority, created_at)
             VALUES (?1, ?2, 'reserved', ?3, '{\"run_id\":null,\"experiment_id\":null}', 0, 'now')",
        )
        .bind(id.to_string())
        .bind(kind)
        .bind(run.to_string())
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn failed(&self, job: Uuid) {
        sqlx::query("UPDATE jobs SET status = 'failed' WHERE id = ?1")
            .bind(job.to_string())
            .execute(&self.pool)
            .await
            .unwrap();
    }

    fn request(&self, job_id: Uuid, max_micro_eur: i64) -> ReserveRequest {
        ReserveRequest {
            job_id,
            run_id: None,
            approval_id: self.approval_id,
            max_micro_eur,
            shutdown_margin_micro_eur: 1,
        }
    }
}

fn measurement(
    reservation: &Reservation,
    joules: u64,
    final_interval: bool,
) -> IntervalMeasurement {
    IntervalMeasurement {
        start_utc: reservation.reserved_at,
        end_utc: reservation
            .reserved_at
            .checked_add(SignedDuration::from_millis(1))
            .unwrap(),
        elapsed_ms: 1,
        energy_joules: Some(joules),
        is_estimate: false,
        provenance: json!({"fixture": "meter reading"}),
        final_interval,
    }
}

fn worker() -> Actor {
    Actor::Worker("fixture".to_owned())
}

#[tokio::test]
async fn terminal_wall_cut_counts_earlier_attempts_but_not_unsettled_or_later_work() {
    let f = Fixture::new().await;
    let run = f.run(None, 7, RECIPE).await;
    let db = lillm_registry::Db::open(&f.path).await.unwrap();
    let mut endpoint = None;
    for (state, reason, start, joules) in [
        ("failed", ReleaseReason::JobFailed, 100, 30),
        ("completed", ReleaseReason::JobCompleted, 200, 61),
        ("completed", ReleaseReason::JobCompleted, 290, 42),
    ] {
        let job = f.job(run, "pretrain").await;
        let attempt = Uuid::now_v7();
        let reservation = f
            .ledger
            .reserve(ReserveRequest {
                run_id: Some(run),
                ..f.request(job, 100)
            })
            .await
            .unwrap();
        sqlx::query("UPDATE energy_reservations SET baseline_joules = ?2 WHERE id = ?1")
            .bind(reservation.id.to_string())
            .bind(start as i64)
            .execute(&f.pool)
            .await
            .unwrap();
        let mut sample = measurement(&reservation, joules, true);
        sample.provenance = json!({
            "source_kind": "wall_meter_feed",
            "start_cumulative_joules": start,
            "end_cumulative_joules": start + joules
        });
        let charge = f.ledger.charge(reservation.id, sample).await.unwrap();
        f.ledger
            .record_attempt_time(reservation.id, attempt, std::time::Duration::from_secs(1))
            .await
            .unwrap();
        assert!(
            db.terminal_pretrain_wall_cut(run, job, attempt)
                .await
                .unwrap()
                .is_none(),
            "a booked interval is not a terminal cut until release and terminal job state"
        );
        f.ledger
            .release(reservation.id, reason, worker())
            .await
            .unwrap();
        sqlx::query("UPDATE jobs SET status = ?2 WHERE id = ?1")
            .bind(job.to_string())
            .bind(state)
            .execute(&f.pool)
            .await
            .unwrap();
        if joules == 61 {
            endpoint = Some((job, attempt, reservation.id, charge.entry_id));
        }
    }
    let (job, attempt, reservation, charge) = endpoint.unwrap();
    let cut = db
        .terminal_pretrain_wall_cut(run, job, attempt)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        cut.wall_joules.get(),
        91,
        "include the earlier failed run but not the later retry"
    );
    assert_eq!(
        cut.cost_micro_eur.get(),
        91,
        "sums the actual booked charge for both attempts"
    );
    assert_eq!(
        cut.endpoint_reservation_id, reservation,
        "cut belongs to the selected checkpoint attempt"
    );
    assert_eq!(
        cut.final_charge_entry_id, charge,
        "immutable final entry identifies the measured endpoint"
    );
    assert!(
        db.terminal_pretrain_wall_cut(run, job, Uuid::nil())
            .await
            .unwrap()
            .is_none(),
        "measured cut cannot be reused for a different attempt"
    );
}

#[tokio::test]
async fn terminal_wall_cut_rejects_counter_gap() {
    let f = Fixture::new().await;
    let run = f.run(None, 7, RECIPE).await;
    let job = f.job(run, "pretrain").await;
    let attempt = Uuid::now_v7();
    let reservation = f
        .ledger
        .reserve(ReserveRequest {
            run_id: Some(run),
            ..f.request(job, 100)
        })
        .await
        .unwrap();
    sqlx::query("UPDATE energy_reservations SET baseline_joules = 100 WHERE id = ?1")
        .bind(reservation.id.to_string())
        .execute(&f.pool)
        .await
        .unwrap();
    let mut sample = measurement(&reservation, 10, true);
    sample.provenance = json!({"source_kind":"wall_meter_feed", "start_cumulative_joules":101, "end_cumulative_joules":111});
    f.ledger.charge(reservation.id, sample).await.unwrap();
    f.ledger
        .record_attempt_time(reservation.id, attempt, std::time::Duration::from_secs(1))
        .await
        .unwrap();
    f.ledger
        .release(reservation.id, ReleaseReason::JobCompleted, worker())
        .await
        .unwrap();
    sqlx::query("UPDATE jobs SET status = 'completed' WHERE id = ?1")
        .bind(job.to_string())
        .execute(&f.pool)
        .await
        .unwrap();
    let db = lillm_registry::Db::open(&f.path).await.unwrap();
    assert!(
        db.terminal_pretrain_wall_cut(run, job, attempt)
            .await
            .unwrap()
            .is_none(),
        "a positive and fully booked interval does not repair conflicting counter provenance"
    );
}

#[tokio::test]
async fn failed_and_replayed_attempts_keep_only_the_incurred_cost() {
    let f = Fixture::new().await;
    let plan = f.plan(100, json!([f.candidate(7, 100, None)])).await;
    let run = f.run(Some(plan), 7, RECIPE).await;
    let first = f.job(run, "pretrain").await;
    let request = f.request(first, 100);
    let reservation = f.ledger.reserve(request).await.unwrap();
    let final_reading = measurement(&reservation, 30, true);
    let charged = f
        .ledger
        .charge(reservation.id, final_reading.clone())
        .await
        .unwrap();
    let released = f
        .ledger
        .release(reservation.id, ReleaseReason::JobFailed, worker())
        .await
        .unwrap();
    assert_eq!(released.released_micro_eur, 70);
    let replayed = f
        .ledger
        .charge(reservation.id, final_reading)
        .await
        .unwrap();
    assert_eq!(replayed.entry_id, charged.entry_id);
    assert!(matches!(
        f.ledger.reserve(request).await,
        Err(LedgerError::DuplicateJob(id)) if id == first
    ));
    f.failed(first).await;

    let retry = f.job(run, "pretrain").await;
    assert!(matches!(
        f.ledger.reserve(f.request(retry, 71)).await,
        Err(LedgerError::InsufficientBudget)
    ));
    f.ledger.reserve(f.request(retry, 70)).await.unwrap();
    let status = f.ledger.status().await.unwrap();
    assert_eq!((status.charged_micro_eur, status.held_micro_eur), (30, 70));
}

#[tokio::test]
async fn distinct_runs_share_one_candidate_cap_across_concurrent_writers() {
    let f = Fixture::new().await;
    let plan = f
        .plan(200, json!([f.candidate(7, 100, Some(RECIPE))]))
        .await;
    let run_a = f.run(Some(plan), 7, RECIPE).await;
    let run_b = f.run(Some(plan), 7, RECIPE).await;
    let a = f.job(run_a, "pretrain").await;
    let b = f.job(run_b, "pretrain").await;
    let independent = Ledger::open(&f.path).await.unwrap();
    let (a_result, b_result) = tokio::join!(
        f.ledger.reserve(f.request(a, 60)),
        independent.reserve(f.request(b, 60)),
    );
    let held = match (&a_result, &b_result) {
        (Ok(held), Err(LedgerError::InsufficientBudget))
        | (Err(LedgerError::InsufficientBudget), Ok(held)) => Some(held),
        _ => None,
    };
    assert!(
        held.is_some(),
        "expected one admission and one budget denial, got {a_result:?}, {b_result:?}"
    );
    let held = held.unwrap();
    let denied = if held.job_id == a { b } else { a };
    f.ledger
        .charge(held.id, measurement(held, 30, false))
        .await
        .unwrap();
    assert!(matches!(
        f.ledger.reserve(f.request(denied, 41)).await,
        Err(LedgerError::InsufficientBudget)
    ));
    f.ledger.reserve(f.request(denied, 40)).await.unwrap();
}

#[tokio::test]
async fn pending_overshoot_blocks_admission_and_settlement_is_counted_once() {
    let f = Fixture::new().await;
    let plan = f.plan(150, json!([f.candidate(7, 150, None)])).await;
    let run = f.run(Some(plan), 7, RECIPE).await;
    let first = f.job(run, "pretrain").await;
    let second_run = f.run(Some(plan), 7, RECIPE).await;
    let next = f.job(second_run, "pretrain").await;
    let reservation = f.ledger.reserve(f.request(first, 50)).await.unwrap();
    assert!(
        f.ledger
            .charge(reservation.id, measurement(&reservation, 110, true))
            .await
            .unwrap()
            .overshoot
    );
    assert!(matches!(
        f.ledger.reserve(f.request(next, 40)).await,
        Err(LedgerError::PendingReconciliation)
    ));
    f.ledger
        .reconcile_finalized(reservation.id, json!({"fixture": "verified shutdown"}))
        .await
        .unwrap();
    assert!(matches!(
        f.ledger.reserve(f.request(next, 41)).await,
        Err(LedgerError::InsufficientBudget)
    ));
    f.ledger.reserve(f.request(next, 40)).await.unwrap();
}

#[tokio::test]
async fn screening_uses_durable_job_identity_and_requires_exactly_one_candidate() {
    let f = Fixture::new().await;
    let seed = u64::MAX;
    let plan = f
        .plan(100, json!([f.candidate(seed, 100, Some(RECIPE))]))
        .await;
    let matching_run = f.run(Some(plan), seed, RECIPE).await;
    let matching_job = f.job(matching_run, "pretrain").await;
    let wrong_run = f.run(Some(plan), seed, "seed=7\n").await;
    let wrong_job = f.job(wrong_run, "pretrain").await;
    let unrelated = f.run(None, seed, RECIPE).await;
    let mut request = f.request(matching_job, 101);
    request.run_id = Some(unrelated);
    assert!(matches!(
        f.ledger.reserve(request).await,
        Err(LedgerError::InsufficientBudget)
    ));
    request.max_micro_eur = 100;
    assert_eq!(
        f.ledger.reserve(request).await.unwrap().run_id,
        Some(matching_run)
    );
    let mut spoofed = f.request(wrong_job, 1);
    spoofed.run_id = Some(matching_run);
    assert!(matches!(
        f.ledger.reserve(spoofed).await,
        Err(LedgerError::Invalid(_))
    ));

    let overlapping_plan = f
        .plan(
            200,
            json!([
                f.candidate(seed, 100, None),
                f.candidate(seed, 100, Some(RECIPE))
            ]),
        )
        .await;
    let ambiguous_run = f.run(Some(overlapping_plan), seed, RECIPE).await;
    let ambiguous = f.job(ambiguous_run, "pretrain").await;
    assert!(matches!(
        f.ledger.reserve(f.request(ambiguous, 1)).await,
        Err(LedgerError::Invalid(_))
    ));
}

#[tokio::test]
async fn experiment_allocation_and_global_limits_remain_independent() {
    let f = Fixture::new().await;
    let plan = f.plan(200, json!([f.candidate(7, 100, None)])).await;
    let run = f.run(Some(plan), 7, RECIPE).await;
    let evaluation = f.job(run, "evaluate").await;
    let held = f.ledger.reserve(f.request(evaluation, 120)).await.unwrap();
    let pending = f.job(run, "pretrain").await;
    f.ledger
        .hold_for_reconciliation(held.job_id, "fixture outage")
        .await
        .unwrap();
    assert!(matches!(
        f.ledger.reserve(f.request(pending, 80)).await,
        Err(LedgerError::PendingReconciliation)
    ));
    f.ledger
        .reconcile(
            held.id,
            measurement(&held, 120, true),
            json!({"fixture": "outage settled"}),
        )
        .await
        .unwrap();
    let prior = f.ledger.status().await.unwrap();
    assert!(matches!(
        f.ledger.reserve(f.request(pending, 81)).await,
        Err(LedgerError::InsufficientBudget)
    ));
    assert_eq!(f.ledger.status().await.unwrap(), prior);
    let mut unapproved = f.request(pending, 80);
    unapproved.approval_id = Uuid::nil();
    assert!(matches!(
        f.ledger.reserve(unapproved).await,
        Err(LedgerError::NoActiveApproval)
    ));
    f.ledger.reserve(f.request(pending, 80)).await.unwrap();

    let old_plan = f.experiment(1, json!({"name": "pre-screening plan"})).await;
    let unplanned = f.run(Some(old_plan), 7, RECIPE).await;
    let legacy_job = f.job(unplanned, "pretrain").await;
    f.ledger
        .reserve(f.request(legacy_job, PLANNED_MICRO_EUR - 200))
        .await
        .unwrap();
    let exhausted = f.ledger.status().await.unwrap();
    assert_eq!(exhausted.budget_remaining_micro_eur, 0);
    assert_eq!(exhausted.locked_reserve_micro_eur, LOCKED_RESERVE_MICRO_EUR);
    let unrelated = f.run(None, 7, RECIPE).await;
    let unrelated_job = f.job(unrelated, "pretrain").await;
    assert!(matches!(
        f.ledger.reserve(f.request(unrelated_job, 1)).await,
        Err(LedgerError::InsufficientBudget)
    ));
    assert_eq!(f.ledger.status().await.unwrap(), exhausted);
}
