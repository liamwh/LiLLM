//! Goodput uses supervisor clocks rather than the wall-clock distance between jobs.
#![allow(clippy::unwrap_used)]

use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use lillm_registry::{
    CheckpointRecord, ClaimedJob, DatasetRecord, Db, JobKind, JobStatus, ModelConfigRecord, NewJob,
    ResourceStatus, RunRecord, TokenizerRecord, WorkerIdentity,
};
use lillm_server::pretrain_goodput;
use lillm_telemetry::energy::EnergySourceKind;
use lillm_telemetry::ledger::{
    Actor, ApprovalId, IntervalMeasurement, Ledger, NewApproval, Owner, ReleaseReason, Reservation,
    ReserveRequest,
};
use lillm_train::efficiency::{CheckpointWallTime, TrainingWallTime};
use serde_json::{Value, json};
use uuid::Uuid;

#[tokio::test]
async fn counts_terminal_failed_work_and_resume_without_queue_or_pause_time() {
    exercise(false, true).await;
}

#[tokio::test]
async fn old_checkpoint_work_does_not_become_zero_productive_time_on_resume() {
    exercise(true, true).await;
}

#[tokio::test]
async fn recovered_attempt_without_a_stop_cut_keeps_the_denominator_unknown() {
    exercise(false, false).await;
}

async fn exercise(legacy_checkpoint: bool, have_first_cut: bool) {
    let home = tempfile::tempdir().unwrap();
    let path = home.path().join("goodput.sqlite3");
    let db = Db::open(&path).await.unwrap();
    let ledger = Ledger::open(&path).await.unwrap();
    let approval = approved_bound(&ledger).await;
    let run = register_run(&db).await;
    let worker = WorkerIdentity::current(false, json!({}));
    let queue = db.jobs();

    enqueue(&db, run, None).await;
    let queued = report(&db, run).await;
    assert_eq!(queued["active_ns"], 0);
    assert_eq!(queued["goodput_unavailable"], "no_active_time");
    let first = queue.claim_next(&worker).await.unwrap().unwrap();
    let first_reservation = reserve(&ledger, &first, approval).await;
    let first_timing = CheckpointWallTime {
        training: TrainingWallTime {
            forward_backward_ns: 20_000_000,
            optimizer_ns: 10_000_000,
            muon_orthogonalization_ns: 2_000_000,
            data_ns: 10_000_000,
            averaging_ns: 10_000_000,
            discarded_ns: 20_000_000,
            ..Default::default()
        },
        startup_recovery_ns: 20_000_000,
        checkpoint_ns: 10_000_000,
    };
    let checkpoint = publish(
        &db,
        &first,
        1,
        None,
        (!legacy_checkpoint).then_some(first_timing),
    )
    .await;
    fail(
        &db,
        &ledger,
        &first,
        &first_reservation,
        checkpoint.attempt_id,
        have_first_cut.then_some(Duration::from_millis(200)),
    )
    .await;

    enqueue(&db, run, Some(checkpoint.id)).await;
    let between = report(&db, run).await;
    assert_eq!(
        between["reservations"], 1,
        "queued resume has no clock window"
    );
    assert_eq!(
        between["active_ns"],
        if have_first_cut {
            json!(200_000_000)
        } else {
            Value::Null
        }
    );
    let abandoned = queue.claim_next(&worker).await.unwrap().unwrap();
    let abandoned_reservation = reserve(&ledger, &abandoned, approval).await;
    fail(
        &db,
        &ledger,
        &abandoned,
        &abandoned_reservation,
        Uuid::now_v7(),
        Some(Duration::from_millis(500)),
    )
    .await;
    assert_eq!(
        report(&db, run).await["checkpoint_id"],
        json!(checkpoint.id)
    );

    enqueue(&db, run, Some(checkpoint.id)).await;
    let replay = queue.claim_next(&worker).await.unwrap().unwrap();
    let replay_reservation = reserve(&ledger, &replay, approval).await;
    let now = CheckpointWallTime {
        training: TrainingWallTime {
            measured_from_step: u64::from(legacy_checkpoint),
            forward_backward_ns: 70_000_000,
            optimizer_ns: 30_000_000,
            muon_orthogonalization_ns: 5_000_000,
            data_ns: 20_000_000,
            averaging_ns: 20_000_000,
            validation_ns: 30_000_000,
            discarded_ns: 20_000_000,
        },
        startup_recovery_ns: 25_000_000,
        checkpoint_ns: 20_000_000,
    };
    let resumed = publish(&db, &replay, 2, Some(checkpoint.id), Some(now)).await;
    let running = report(&db, run).await;
    assert_eq!(running["reservations"], 3);
    assert_eq!(running["goodput_unavailable"], "missing_attempt_time");
    assert!(running["goodput"].is_null() && running["unclassified_ns"].is_null());

    fail(
        &db,
        &ledger,
        &replay,
        &replay_reservation,
        resumed.attempt_id,
        Some(Duration::from_millis(300)),
    )
    .await;
    let report = report(&db, run).await;
    assert_eq!(report["checkpoint_id"], json!(resumed.id));
    assert_eq!(
        report["valid_tokens"], 200,
        "use resumed cumulative progress once"
    );
    assert_eq!(
        report["classified_ns"], 235_000_000,
        "Muon is part of optimiser time, not additive"
    );
    assert_eq!(report["timing"]["discarded_ns"], 20_000_000);
    if have_first_cut {
        assert_eq!(
            report["active_ns"], 1_000_000_000,
            "include the failed replay that never published a checkpoint"
        );
        assert_eq!(report["unclassified_ns"], 765_000_000);
        assert_eq!(report["valid_tokens_per_second"], 200.0);
        if legacy_checkpoint {
            assert!(report["goodput"].is_null());
            assert_eq!(report["goodput_unavailable"], "missing_productive_time");
        } else {
            assert_eq!(
                report["goodput"], 0.1,
                "only committed forward/backward and optimiser are productive"
            );
        }
    } else {
        assert_eq!(report["timed_reservations"], 2);
        assert_eq!(report["known_active_ns"], 800_000_000);
        assert!(report["active_ns"].is_null() && report["valid_tokens_per_second"].is_null());
        assert_eq!(report["goodput_unavailable"], "missing_attempt_time");
    }
}

async fn report(db: &Db, run: Uuid) -> Value {
    serde_json::to_value(pretrain_goodput(db, run).await.unwrap()).unwrap()
}

async fn approved_bound(ledger: &Ledger) -> ApprovalId {
    ledger.record_approval(NewApproval {
        source_kind: EnergySourceKind::ConservativeBound,
        tariff_micro_eur_per_kwh: 3_600_000,
        bound_watts_milli: Some(1_000_000),
        approved_by: Owner::new("isolated timing fixture").unwrap(),
        provenance: json!({"purpose": "synthetic ledger settlement, not a physical measurement"}),
        valid_from: "2020-01-01T00:00:00Z".parse().unwrap(),
        valid_until: "2090-01-01T00:00:00Z".parse().unwrap(),
        allow_reserve: false,
        is_fixture: false,
    }).await.unwrap()
}

async fn register_run(db: &Db) -> Uuid {
    let registry = db.registry();
    let (dataset, tokenizer, id) = (Uuid::now_v7(), Uuid::now_v7(), Uuid::now_v7());
    let created_at = Timestamp::now();
    let digest = "a".repeat(64);
    registry
        .insert_dataset(&DatasetRecord {
            id: dataset,
            name: "wall-clock fixture".into(),
            status: ResourceStatus::Ready,
            manifest_json: json!({}),
            created_at,
        })
        .await
        .unwrap();
    registry
        .insert_tokenizer(&TokenizerRecord {
            id: tokenizer,
            name: "wall-clock fixture".into(),
            dataset_id: Some(dataset),
            status: ResourceStatus::Ready,
            manifest_json: json!({}),
            created_at,
        })
        .await
        .unwrap();
    registry
        .insert_model_config(&ModelConfigRecord {
            digest: digest.clone(),
            toml: String::new(),
            config_json: json!({}),
            parameter_count: 0,
            family: "dense".into(),
            profile: "test".into(),
        })
        .await
        .unwrap();
    registry
        .insert_run(&RunRecord {
            id,
            kind: JobKind::Pretrain,
            stage: "pretrain".into(),
            experiment_id: None,
            parent_run_id: None,
            config_digest: digest,
            config_toml: String::new(),
            dataset_id: dataset,
            tokenizer_id: tokenizer,
            base_checkpoint_id: None,
            seed: 1,
            status: JobStatus::Queued,
            created_at,
            started_at: None,
            finished_at: None,
            attempt_count: 0,
            last_checkpoint_id: None,
            summary_json: None,
            failure_json: None,
            lineage_json: json!({}),
        })
        .await
        .unwrap();
    id
}

async fn enqueue(db: &Db, run: Uuid, checkpoint: Option<Uuid>) {
    db.jobs()
        .enqueue(NewJob {
            kind: JobKind::Pretrain,
            run_id: Some(run),
            payload: json!({"resume_checkpoint_id": checkpoint}),
            priority: 0,
            idempotency_key: None,
            max_cost_micro_eur: None,
        })
        .await
        .unwrap();
}

async fn reserve(ledger: &Ledger, claim: &ClaimedJob, approval_id: ApprovalId) -> Reservation {
    ledger
        .reserve(ReserveRequest {
            job_id: claim.record.id,
            run_id: claim.record.run_id,
            approval_id,
            max_micro_eur: 1_000,
            shutdown_margin_micro_eur: 100,
        })
        .await
        .unwrap()
}

async fn publish(
    db: &Db,
    claim: &ClaimedJob,
    step: u64,
    parent: Option<Uuid>,
    timing: Option<CheckpointWallTime>,
) -> CheckpointRecord {
    let mut metrics_json = json!({"committed_training": {
        "valid_tokens": 100 * step, "estimated_model_flops": 1_000 * step, "mean_loop_count": null,
    }});
    if let Some(timing) = timing {
        metrics_json["goodput_timing"] = serde_json::to_value(timing).unwrap();
    }
    let checkpoint = CheckpointRecord {
        id: Uuid::now_v7(),
        run_id: claim.record.run_id.unwrap(),
        attempt_id: Uuid::now_v7(),
        job_id: claim.record.id,
        optimizer_step: step,
        kind: "periodic".into(),
        path_digest: "c".repeat(64),
        bytes: 1,
        metrics_json,
        parent_checkpoint_id: parent,
        created_at: Timestamp::now(),
        verified: true,
    };
    assert!(
        db.registry()
            .for_attempt(claim)
            .publish_run_checkpoint(&checkpoint, parent)
            .await
            .unwrap()
    );
    checkpoint
}

async fn fail(
    db: &Db,
    ledger: &Ledger,
    claim: &ClaimedJob,
    reservation: &Reservation,
    attempt: Uuid,
    active: Option<Duration>,
) {
    if let Some(active) = active {
        ledger
            .record_attempt_time(reservation.id, attempt, active)
            .await
            .unwrap();
    }
    // Calendar timestamps and the billing interval are not the active clock.
    let start = reservation.reserved_at;
    ledger
        .charge(
            reservation.id,
            IntervalMeasurement {
                start_utc: start,
                end_utc: start.checked_add(SignedDuration::from_millis(1)).unwrap(),
                elapsed_ms: 1,
                energy_joules: None,
                is_estimate: true,
                provenance: json!({"source_kind": "conservative_bound"}),
                final_interval: true,
            },
        )
        .await
        .unwrap();
    ledger
        .release(
            reservation.id,
            ReleaseReason::JobFailed,
            Actor::Worker(claim.worker_id.clone()),
        )
        .await
        .unwrap();
    db.jobs()
        .fail(claim.record.id, &claim.worker_id, claim.fence, json!({}))
        .await
        .unwrap();
}
