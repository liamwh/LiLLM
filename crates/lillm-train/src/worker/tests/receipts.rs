use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use lillm_registry::{
    CheckpointRecord, ClaimedJob, DatasetRecord, Db, EnqueueOutcome, JobKind, JobStatus,
    ModelConfigRecord, NewJob, ResourceStatus, RunRecord, TokenizerRecord, WorkerIdentity,
};
use lillm_telemetry::energy::EnergySourceKind;
use lillm_telemetry::ledger::{
    Actor, ApprovalId, ChargeOutcome, IntervalMeasurement, Ledger, NewApproval, Owner,
    ReleaseReason, Reservation, ReserveRequest, ValidationBoundary,
};
use serde_json::json;
use uuid::Uuid;

#[tokio::test]
async fn validation_cut_includes_failed_attempt_and_never_includes_later_charges() {
    let home = tempfile::tempdir().unwrap();
    let path = home.path().join(super::DATABASE);
    let db = Db::open(&path).await.unwrap();
    let ledger = Ledger::open(&path).await.unwrap();
    let approval = approved_test_bound(&ledger).await;
    let run = register_run(&db).await;
    let worker = WorkerIdentity::current(false, json!({}));
    let first = claim(&db, &worker, run, None).await;
    let checkpoint = CheckpointRecord {
        id: Uuid::now_v7(),
        run_id: run,
        attempt_id: Uuid::now_v7(),
        job_id: first.record.id,
        optimizer_step: 0,
        kind: "initial".into(),
        path_digest: "b".repeat(64),
        bytes: 1,
        metrics_json: json!({"metrics_sequence": 0}),
        parent_checkpoint_id: None,
        created_at: Timestamp::now(),
        verified: true,
    };
    assert!(
        db.registry()
            .for_attempt(&first)
            .publish_run_checkpoint(&checkpoint, None)
            .await
            .unwrap(),
        "failed attempt leaves an admissible restart checkpoint"
    );
    let first_reservation = reserve(&ledger, &first, approval).await;
    // Deliberately use a final sample UTC later than the resumed attempt's
    // start. Attribution must use immutable ledger sequence, never UTC.
    let shutdown = first_reservation
        .reserved_at
        .checked_add(SignedDuration::from_secs(10))
        .unwrap();
    charge(
        &ledger,
        &first_reservation,
        first_reservation.reserved_at,
        shutdown,
        7,
        true,
    )
    .await;
    ledger
        .record_attempt_time(
            first_reservation.id,
            checkpoint.attempt_id,
            Duration::from_micros(1_100),
        )
        .await
        .unwrap();
    ledger
        .release(
            first_reservation.id,
            ReleaseReason::JobFailed,
            Actor::Worker(first.worker_id.clone()),
        )
        .await
        .unwrap();
    db.jobs()
        .fail(first.record.id, &first.worker_id, first.fence, json!({}))
        .await
        .unwrap();

    let replay = claim(&db, &worker, run, Some(checkpoint.id)).await;
    let attempt = Uuid::now_v7();
    assert!(
        db.jobs()
            .heartbeat(
                replay.record.id,
                &replay.worker_id,
                replay.fence,
                json!({"attempt_id": attempt})
            )
            .await
            .unwrap(),
        "claim still owns the replay"
    );
    let reservation = reserve(&ledger, &replay, approval).await;
    let start = reservation.reserved_at;
    let cut = start.checked_add(SignedDuration::from_millis(5)).unwrap();
    let booked = charge(&ledger, &reservation, start, cut, 5, false).await;
    let boundary = ValidationBoundary {
        sequence: 3,
        optimizer_step: 2,
        event_sha256: [0x33; 32],
    };
    ledger
        .record_validation_receipt(
            reservation.id,
            attempt,
            boundary,
            Duration::from_millis(5),
            Some(booked.entry_id),
        )
        .await
        .unwrap();
    let rows = db.validation_receipts(run, attempt, 3, 10).await.unwrap();
    let [receipt] = rows.as_slice() else {
        panic!("expected one pinned receipt, got {rows:?}")
    };
    assert_eq!(
        receipt.boundary, boundary,
        "pin the precise event bytes and step"
    );
    assert_eq!(
        receipt.charge_entry_id,
        Some(booked.entry_id),
        "pin the charge at the cut"
    );
    assert_eq!(
        receipt.elapsed_ms,
        Some(7),
        "sum monotonic durations before rounding just once"
    );
    let bound = receipt
        .bound
        .expect("isolated simulated owner bound covers both reservations");
    assert_eq!(
        bound.joules, 12,
        "include all seven failed-attempt joules and five replay joules"
    );
    assert_eq!(
        bound.cost_micro_eur, 12,
        "sum booked costs, not prorated costs"
    );

    let later_cut = cut.checked_add(SignedDuration::from_millis(20)).unwrap();
    let later = charge(&ledger, &reservation, cut, later_cut, 20, false).await;
    ledger
        .record_validation_receipt(
            reservation.id,
            attempt,
            ValidationBoundary {
                sequence: 9,
                optimizer_step: 4,
                event_sha256: [0x99; 32],
            },
            Duration::from_millis(25),
            Some(later.entry_id),
        )
        .await
        .unwrap();
    assert_eq!(
        db.validation_receipts(run, attempt, 3, 10).await.unwrap(),
        rows,
        "a later charge and receipt never change the pinned checkpoint result"
    );
    assert!(
        ledger
            .record_validation_receipt(
                reservation.id,
                attempt,
                ValidationBoundary {
                    event_sha256: [0xff; 32],
                    ..boundary
                },
                Duration::from_millis(5),
                Some(booked.entry_id)
            )
            .await
            .is_err(),
        "a retry cannot substitute a different event digest"
    );
}

async fn approved_test_bound(ledger: &Ledger) -> ApprovalId {
    let now = Timestamp::now();
    ledger.record_approval(NewApproval {
        source_kind: EnergySourceKind::ConservativeBound,
        tariff_micro_eur_per_kwh: 3_600_000,
        bound_watts_milli: Some(1_000_000),
        approved_by: Owner::new("isolated synthetic test terms").unwrap(),
        provenance: json!({"test_only": "synthetic charge arithmetic, no physical measurement"}),
        valid_from: now.checked_sub(SignedDuration::from_secs(1)).unwrap(),
        valid_until: now.checked_add(SignedDuration::from_secs(60)).unwrap(),
        allow_reserve: false,
        is_fixture: false,
    }).await.unwrap()
}

async fn register_run(db: &Db) -> Uuid {
    let registry = db.registry();
    let created_at = Timestamp::now();
    let dataset = Uuid::now_v7();
    let tokenizer = Uuid::now_v7();
    let run = Uuid::now_v7();
    let digest = "a".repeat(64);
    registry
        .insert_dataset(&DatasetRecord {
            id: dataset,
            name: "receipt fixture".into(),
            status: ResourceStatus::Ready,
            manifest_json: json!({}),
            created_at,
        })
        .await
        .unwrap();
    registry
        .insert_tokenizer(&TokenizerRecord {
            id: tokenizer,
            name: "receipt fixture".into(),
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
            id: run,
            kind: JobKind::Pretrain,
            stage: "fixture".into(),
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
    run
}

async fn claim(
    db: &Db,
    worker: &WorkerIdentity,
    run: Uuid,
    checkpoint: Option<Uuid>,
) -> ClaimedJob {
    let queue = db.jobs();
    let EnqueueOutcome::Created(job) = queue
        .enqueue(NewJob {
            kind: JobKind::Pretrain,
            run_id: Some(run),
            payload: json!({"resume_checkpoint_id": checkpoint}),
            priority: 0,
            idempotency_key: None,
            max_cost_micro_eur: None,
        })
        .await
        .unwrap()
    else {
        panic!("new job was deduplicated")
    };
    let claim = queue.claim_next(worker).await.unwrap().unwrap();
    assert_eq!(
        claim.record.id, job.id,
        "claim selects the queued pretraining job"
    );
    claim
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

async fn charge(
    ledger: &Ledger,
    reservation: &Reservation,
    start_utc: Timestamp,
    end_utc: Timestamp,
    elapsed_ms: u64,
    final_interval: bool,
) -> ChargeOutcome {
    ledger
        .charge(
            reservation.id,
            IntervalMeasurement {
                start_utc,
                end_utc,
                elapsed_ms,
                energy_joules: None,
                is_estimate: true,
                provenance: json!({"source_kind": "conservative_bound"}),
                final_interval,
            },
        )
        .await
        .unwrap()
}
