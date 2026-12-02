#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeMap, BTreeSet};
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use jiff::Timestamp;
use lillm_telemetry::migration;
use lillm_telemetry::units::MicroEuros;
use proptest::prelude::*;
use proptest::test_runner::RngSeed;
use serde_json::json;
use tokio::sync::Barrier;
use uuid::Uuid;

use super::*;
use crate::db::Column;
use crate::records::StatisticalModelRecord;
use crate::specs::{
    DeviceSelection, JobEnvelope, JobSpec, StatisticalFitLimits, StatisticalOrder,
    StatisticalSource,
};

fn job(kind: JobKind, key: Option<&str>, priority: i32, requires_cuda: bool) -> NewJob {
    NewJob {
        kind,
        run_id: None,
        payload: json!({"requires_cuda": requires_cuda}),
        priority,
        idempotency_key: key.map(str::to_owned),
        max_cost_micro_eur: Some(MicroEuros::new(25).unwrap()),
    }
}

async fn enqueue(queue: &JobQueue<'_>, new: NewJob) -> JobRecord {
    let outcome = queue.enqueue(new).await.unwrap();
    assert!(matches!(&outcome, EnqueueOutcome::Created(_)));
    let (EnqueueOutcome::Created(record) | EnqueueOutcome::Existing(record)) = outcome;
    record
}

fn worker(id: u32, cuda: bool) -> WorkerIdentity {
    WorkerIdentity {
        worker_id: Uuid::now_v7(),
        hostname: "fixture".into(),
        pid: id,
        process_start_time_ticks: Some(15),
        boot_id: Some("fixture-boot".into()),
        cuda,
        versions: json!({"worker": "fixture"}),
    }
}

const STALE: &str = "2000-01-01T00:00:00.000000000Z";

#[tokio::test]
async fn applies_shared_schema_idempotently_with_foreign_keys() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("registry.sqlite3");
    let (first, second) = tokio::join!(Db::open(&path), Db::open(&path));
    let first = first.unwrap();
    let second = second.unwrap();
    let history = migration::applied(first.pool()).await.unwrap();
    assert!(history.iter().any(|row| row.namespace == "ledger"));
    assert_eq!(history, migration::applied(second.pool()).await.unwrap());
    assert_eq!(history.len(), combined_migrations().len());
    let row = history.iter().find(|row| row.version == 1001).unwrap();
    assert_eq!(row.namespace, "registry");
    assert_eq!(row.checksum, migration::checksum(migrations()[0].sql));
    assert_eq!(
        sqlx::query_scalar::<_, i32>("PRAGMA foreign_keys")
            .fetch_one(first.pool())
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        sqlx::query_scalar::<_, String>("PRAGMA journal_mode")
            .fetch_one(first.pool())
            .await
            .unwrap(),
        "wal"
    );
}

struct RegistryFixture {
    dataset: DatasetRecord,
    tokenizer: TokenizerRecord,
    config: ModelConfigRecord,
    experiment: ExperimentRecord,
    run: RunRecord,
    checkpoint: CheckpointRecord,
    export: ExportRecord,
}

async fn registry_fixture(db: &Db) -> RegistryFixture {
    let registry = db.registry();
    let created_at: Timestamp = "2025-01-02T03:04:05.123456789Z".parse().unwrap();
    let dataset = DatasetRecord {
        id: Uuid::now_v7(),
        name: "fixture dataset".into(),
        status: ResourceStatus::Ready,
        manifest_json: json!({"documents": 10}),
        created_at,
    };
    registry.insert_dataset(&dataset).await.unwrap();
    let tokenizer = TokenizerRecord {
        id: Uuid::now_v7(),
        name: "fixture tokenizer".into(),
        dataset_id: Some(dataset.id),
        status: ResourceStatus::Ready,
        manifest_json: json!({"vocab": 64}),
        created_at,
    };
    registry.insert_tokenizer(&tokenizer).await.unwrap();
    let config = ModelConfigRecord {
        digest: "a".repeat(64),
        toml: "family = 'dense'".into(),
        config_json: json!({"family":"dense"}),
        parameter_count: 128,
        family: "dense".into(),
        profile: "micro".into(),
    };
    registry.insert_model_config(&config).await.unwrap();
    let experiment = ExperimentRecord {
        id: Uuid::now_v7(),
        config_json: json!({"seed": 10}),
        version: 1,
        parent_id: None,
        status: ExperimentStatus::Draft,
        allocated_cost_micro_eur: MicroEuros::new(500).unwrap(),
        selection_rule: json!({"metric":"ce"}),
        created_at,
    };
    registry.insert_experiment(&experiment).await.unwrap();
    let run = RunRecord {
        id: Uuid::now_v7(),
        kind: JobKind::Pretrain,
        stage: "baseline".into(),
        experiment_id: Some(experiment.id),
        parent_run_id: None,
        config_digest: config.digest.clone(),
        config_toml: config.toml.clone(),
        dataset_id: dataset.id,
        tokenizer_id: tokenizer.id,
        base_checkpoint_id: None,
        seed: u64::MAX,
        status: JobStatus::Queued,
        created_at,
        started_at: None,
        finished_at: None,
        attempt_count: 0,
        last_checkpoint_id: None,
        summary_json: None,
        failure_json: None,
        lineage_json: json!({"schema_version":1}),
    };
    registry.insert_run(&run).await.unwrap();
    let job = enqueue(
        &db.jobs(),
        NewJob {
            run_id: Some(run.id),
            ..job(JobKind::Pretrain, None, 1, false)
        },
    )
    .await;
    let checkpoint = CheckpointRecord {
        id: Uuid::now_v7(),
        run_id: run.id,
        attempt_id: Uuid::now_v7(),
        job_id: job.id,
        optimizer_step: 17,
        kind: "periodic".into(),
        path_digest: "b".repeat(64),
        bytes: 200,
        metrics_json: json!({"loss": 1.25}),
        parent_checkpoint_id: None,
        created_at,
        verified: true,
    };
    registry.insert_checkpoint(&checkpoint).await.unwrap();
    let export = ExportRecord {
        id: Uuid::now_v7(),
        kind: ExportKind::Metrics,
        format: "parquet".into(),
        source_checkpoint_id: None,
        source_run_ids: vec![run.id],
        request_json: json!({"sequence": 100}),
        status: ExportStatus::Validated,
        validation_json: Some(json!({"rows": 3})),
        file_path_digest: Some("c".repeat(64)),
        file_bytes: Some(100),
        runtime_versions_json: json!({"exporter":"0.1"}),
        created_at,
        finished_at: Some(created_at),
        reason: None,
    };
    registry.insert_export(&export).await.unwrap();
    RegistryFixture {
        dataset,
        tokenizer,
        config,
        experiment,
        run,
        checkpoint,
        export,
    }
}

#[tokio::test]
async fn manual_selection_concurrent_replay_cannot_replace_evidence() {
    let home = tempfile::tempdir().unwrap();
    let path = home.path().join("registry.sqlite3");
    let db = Db::open(&path).await.unwrap();
    let experiment = registry_fixture(&db).await.experiment.id;
    let owner = lillm_telemetry::ledger::Owner::new("fixture owner").unwrap();
    let id = Uuid::now_v7();
    let input = json!({"rationale": "Prefer comparable held-out evidence"});
    let changed = json!({"rationale": "A different decision"});
    let first = json!({"watermark": 11});
    let second = json!({"watermark": 13});
    let (a, b) = tokio::join!(
        db.append_manual_selection(id, experiment, &owner, &input, &first),
        db.append_manual_selection(id, experiment, &owner, &input, &second),
    );
    let a = a.unwrap().unwrap();
    let b = b.unwrap().unwrap();
    assert_eq!(
        a.evidence_json, b.evidence_json,
        "concurrent replay returns the first committed evidence"
    );
    assert_eq!(
        a.created_at, b.created_at,
        "the duplicate does not create another decision"
    );
    assert!(
        db.append_manual_selection(id, experiment, &owner, &changed, &second)
            .await
            .unwrap()
            .is_none(),
        "same request ID with changed reasons is a conflict"
    );
    assert!(
        sqlx::query("UPDATE manual_selections SET evidence_json = '{}' WHERE id = ?1")
            .bind(id.encode())
            .execute(db.pool())
            .await
            .is_err(),
        "SQLite refuses to rewrite an audited decision"
    );
    assert!(
        sqlx::query("DELETE FROM manual_selections WHERE id = ?1")
            .bind(id.encode())
            .execute(db.pool())
            .await
            .is_err(),
        "SQLite refuses to delete an audited decision"
    );
    let history = Db::open(&path)
        .await
        .unwrap()
        .manual_selections(experiment, Page::default())
        .await
        .unwrap();
    assert_eq!(history.len(), 1, "there is only one entry after restart");
    assert_eq!(
        history[0].evidence_json, a.evidence_json,
        "the audited proof survives restart unchanged"
    );
}

#[tokio::test]
async fn statistical_migration_preserves_populated_queue_foreign_keys_and_receipts() {
    let home = tempfile::tempdir().unwrap();
    let path = home.path().join("registry.sqlite3");
    let pool = migration::open(&path).await.unwrap();
    let all = combined_migrations();
    let previous = &all[..all.partition_point(|migration| migration.version < 1003)];
    assert_eq!(
        previous.last().unwrap().version,
        1002,
        "seed the actual pre-statistical schema"
    );
    migration::apply(&pool, previous).await.unwrap();
    let run = Uuid::now_v7();
    let primary = Uuid::now_v7();
    let checkpoint = Uuid::now_v7();
    let attempt = Uuid::now_v7();
    let export = Uuid::now_v7();
    let reservation = Uuid::now_v7();
    sqlx::query("INSERT INTO datasets VALUES ('dataset', 'fixture', 'ready', '{}', ?1)")
        .bind(STALE)
        .execute(&pool)
        .await
        .unwrap();
    sqlx::query(
        "INSERT INTO tokenizers VALUES ('tokenizer', 'fixture', 'dataset', 'ready', '{}', ?1)",
    )
    .bind(STALE)
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query("INSERT INTO model_configs VALUES (?1, '', '{}', 0, 'dense', 'fixture')")
        .bind("b".repeat(64))
        .execute(&pool)
        .await
        .unwrap();
    sqlx::query(
        "INSERT INTO runs (id, kind, stage, config_digest, config_toml, dataset_id, tokenizer_id,
             seed, status, created_at, attempt_count, lineage_json)
         VALUES (?1, 'pretrain', 'fixture', ?2, '', 'dataset', 'tokenizer', '7', 'queued', ?3, 0, '{}')",
    )
    .bind(run.encode()).bind("b".repeat(64)).bind(STALE).execute(&pool).await.unwrap();
    sqlx::query(
        "INSERT INTO workers (worker_id, hostname, pid, cuda, versions_json, last_heartbeat_at, state)
         VALUES ('worker', 'fixture', 1, 0, '{}', ?1, 'online')",
    )
    .bind(STALE).execute(&pool).await.unwrap();
    sqlx::query(
        "INSERT INTO jobs (id, kind, status, run_id, payload, priority, idempotency_key, created_at)
         VALUES (?1, 'pretrain', 'queued', ?2, '{\"requires_cuda\":false}', 2, 'old-key', ?3)",
    )
    .bind(primary.encode()).bind(run.encode()).bind(STALE).execute(&pool).await.unwrap();
    sqlx::query(
        "UPDATE jobs SET status = 'running', claimed_by = 'worker', fence = 7, attempt = 1,
            started_at = ?2, heartbeat_at = ?2, progress_json = '{\"step\":17}' WHERE id = ?1",
    )
    .bind(primary.encode())
    .bind(STALE)
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query("INSERT INTO idempotency_keys VALUES ('old-key', ?1, ?2)")
        .bind(primary.encode())
        .bind(STALE)
        .execute(&pool)
        .await
        .unwrap();
    sqlx::query(
        "INSERT INTO checkpoints VALUES (?1, ?2, ?3, ?4, 17, 'periodic', ?5, 37, '{}', NULL, ?6, 1)",
    )
    .bind(checkpoint.encode()).bind(run.encode()).bind(attempt.encode()).bind(primary.encode())
    .bind("c".repeat(64)).bind(STALE).execute(&pool).await.unwrap();
    sqlx::query("UPDATE runs SET last_checkpoint_id = ?1 WHERE id = ?2")
        .bind(checkpoint.encode())
        .bind(run.encode())
        .execute(&pool)
        .await
        .unwrap();
    sqlx::query(
        "INSERT INTO exports (id, kind, format, source_checkpoint_id, source_run_ids, request_json,
              status, runtime_versions_json, created_at)
         VALUES (?1, 'model', 'safe_tensors', ?2, '[]', '{}', 'running', '{}', ?3)",
    )
    .bind(export.encode())
    .bind(checkpoint.encode())
    .bind(STALE)
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO jobs (id, kind, status, payload, priority, created_at)
         VALUES (?1, 'export_model', 'running', json_object('export_id', ?2), 0, ?3)",
    )
    .bind(Uuid::now_v7().encode())
    .bind(export.encode())
    .bind(STALE)
    .execute(&pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO energy_approvals (id, source_kind, tariff_micro_eur_per_kwh, bound_watts_milli,
             approved_by, provenance, valid_from, valid_until, allow_reserve, fixture)
         VALUES ('approval', 'conservative_bound', 3600000, 1000000, 'test', '{}', ?1, ?1, 0, 0)",
    )
    .bind(STALE).execute(&pool).await.unwrap();
    sqlx::query(
        "INSERT INTO energy_reservations (id, job_id, run_id, approval_id, reserved_at, max_micro_eur,
             remaining_micro_eur, shutdown_margin_micro_eur, status, fixture)
         VALUES (?1, ?2, ?3, 'approval', ?4, 100, 100, 10, 'held', 0)",
    )
    .bind(reservation.encode()).bind(primary.encode()).bind(run.encode()).bind(STALE)
    .execute(&pool).await.unwrap();
    sqlx::query(
        "INSERT INTO energy_validation_receipts
             (run_id, attempt_id, sequence, optimizer_step, event_sha256, reservation_id, elapsed_ms)
         VALUES (?1, ?2, 3, 17, zeroblob(32), ?3, 5)",
    )
    .bind(run.encode()).bind(attempt.encode()).bind(reservation.encode()).execute(&pool).await.unwrap();
    let rows = sqlx::query_as::<_, JobRecord>("SELECT * FROM jobs ORDER BY created_at, id")
        .fetch_all(&pool)
        .await
        .unwrap();
    let old_migrations = migration::applied(&pool).await.unwrap();
    let old_indexes: Vec<String> = sqlx::query_scalar(
        "SELECT name FROM sqlite_schema WHERE tbl_name = 'jobs' AND type = 'index' ORDER BY name",
    )
    .fetch_all(&pool)
    .await
    .unwrap();

    let db = Db::open(&path).await.unwrap();
    let registry = db.registry();
    let queue = db.jobs();
    let migrations = migration::applied(db.pool()).await.unwrap();
    assert!(
        migrations.starts_with(&old_migrations),
        "upgrades cannot rewrite prior migration history"
    );
    assert_eq!(
        migrations[old_migrations.len()].version,
        1003,
        "the queue upgrade immediately follows the seeded migration"
    );
    assert_eq!(
        sqlx::query_as::<_, JobRecord>("SELECT * FROM jobs ORDER BY created_at, id")
            .fetch_all(db.pool())
            .await
            .unwrap(),
        rows
    );
    let indexes: Vec<String> = sqlx::query_scalar(
        "SELECT name FROM sqlite_schema WHERE tbl_name = 'jobs' AND type = 'index'
           AND name <> 'jobs_statistical_fit_target' ORDER BY name",
    )
    .fetch_all(db.pool())
    .await
    .unwrap();
    assert_eq!(indexes, old_indexes);
    let receipts = db.validation_receipts(run, attempt, 3, 10).await.unwrap();
    assert_eq!(receipts[0].job_id, primary);
    assert_eq!(receipts[0].boundary.optimizer_step, 17);
    assert_eq!(receipts[0].elapsed_ms, Some(5));
    assert_eq!(
        registry
            .get_idempotency_key("old-key")
            .await
            .unwrap()
            .unwrap()
            .job_id,
        primary
    );
    assert_eq!(
        registry
            .get_export(export)
            .await
            .unwrap()
            .unwrap()
            .source_checkpoint_id,
        Some(checkpoint)
    );
    assert_eq!(
        sqlx::query_scalar::<_, i64>("SELECT count(*) FROM pragma_foreign_key_check")
            .fetch_one(db.pool())
            .await
            .unwrap(),
        0
    );
    assert!(
        sqlx::query("DELETE FROM jobs WHERE id = ?1")
            .bind(primary.encode())
            .execute(db.pool())
            .await
            .is_err()
    );
    assert!(matches!(
        queue.enqueue(NewJob {
            payload: json!({"export_id": export}),
            ..job(JobKind::ExportModel, None, 0, false)
        }).await,
        Err(RegistryError::ExportJobConflict(id)) if id == export
    ));
    queue
        .complete(primary, "worker", 7, json!({"ok": true}))
        .await
        .unwrap();
    let run = sqlx::query_as::<_, (String, i64, String)>(
        "SELECT status, attempt_count, last_checkpoint_id FROM runs WHERE id = ?1",
    )
    .bind(run.encode())
    .fetch_one(db.pool())
    .await
    .unwrap();
    assert_eq!(
        run,
        ("completed".into(), 1, checkpoint.to_string()),
        "the old fence and run projection still work after rebuilding jobs"
    );
}

#[tokio::test]
async fn statistical_model_publication_needs_the_live_fit_and_owns_the_id() {
    let db = Db::open_in_memory().await.unwrap();
    let fixture = registry_fixture(&db).await;
    let queue = db.jobs();
    let registry = db.registry();
    let worker = worker(1, false);
    let model_id = Uuid::now_v7();
    let source = StatisticalSource {
        rows: NonZeroU64::MIN,
        seed: 678,
        epochs: NonZeroUsize::MIN,
        comparator_run_id: Some(fixture.run.id),
    };
    let fit = |key| NewJob {
        payload: serde_json::to_value(JobEnvelope::new(
            JobSpec::StatisticalFit {
                model_id,
                dataset_id: fixture.dataset.id,
                tokenizer_id: fixture.tokenizer.id,
                source,
                order: StatisticalOrder::Bigram,
                alpha: 0.5,
                limits: StatisticalFitLimits {
                    max_valid_tokens: NonZeroU64::new(4).unwrap(),
                    max_batches: NonZeroU64::MIN,
                    max_elapsed_ms: NonZeroU64::MIN,
                    max_entries: NonZeroU64::new(2).unwrap(),
                },
            },
            DeviceSelection::Cpu,
            None,
        ))
        .unwrap(),
        ..job(JobKind::StatisticalFit, Some(key), 0, false)
    };
    let claim_fit = || queue.claim_next_with_kinds(&worker, &[JobKind::StatisticalFit]);
    let first = enqueue(&queue, fit("first-fit")).await;
    assert_eq!(
        queue.enqueue(fit("first-fit")).await.unwrap(),
        EnqueueOutcome::Existing(first.clone())
    );
    assert!(matches!(
        queue.enqueue(fit("competing-fit")).await,
        Err(RegistryError::StatisticalFitConflict(id)) if id == model_id
    ));
    let cancelled = claim_fit().await.unwrap().unwrap();
    queue.request_cancel(first.id, "test").await.unwrap();
    let root = tempfile::tempdir().unwrap();
    let staged = root.path().join("pending");
    let contents = b"staged counts fixture";
    std::fs::write(&staged, contents).unwrap();
    let artifact_digest = "d".repeat(64);
    let published = root.path().join(&artifact_digest);
    let publish = || std::fs::rename(&staged, &published);
    let mut record = StatisticalModelRecord {
        id: model_id,
        format_version: 1,
        artifact_digest,
        bytes: contents.len() as u64,
        dataset_id: fixture.dataset.id,
        tokenizer_id: fixture.tokenizer.id,
        source,
        fit_job_id: first.id,
        facts: json!({
            "model_id": model_id,
            "order": "bigram",
            "alpha": 0.5,
            "split": "train",
            "data": {"dataset": "e".repeat(64), "tokenizer": "f".repeat(64)},
            "valid_targets": 4,
            "batches": 1,
            "entries": 2,
            "stop": "token_limit",
        }),
        created_at: Timestamp::now(),
    };
    assert!(matches!(
        registry.for_attempt(&cancelled).publish_statistical_model(&record, &published, publish).await,
        Err(RegistryError::StaleFence(id)) if id == first.id
    ));
    queue
        .finish_cancelled(first.id, &cancelled.worker_id, cancelled.fence)
        .await
        .unwrap();
    let failed = enqueue(&queue, fit("failed-fit")).await;
    let failed_claim = claim_fit().await.unwrap().unwrap();
    queue
        .fail(
            failed.id,
            &failed_claim.worker_id,
            failed_claim.fence,
            json!({}),
        )
        .await
        .unwrap();

    let final_job = enqueue(&queue, fit("final-fit")).await;
    let claim = claim_fit().await.unwrap().unwrap();
    record.fit_job_id = final_job.id;
    let live = registry.for_attempt(&claim);
    let mut bad_record = record.clone();
    bad_record.facts["split"] = "validation".into();
    assert!(
        !live
            .publish_statistical_model(&bad_record, &published, publish)
            .await
            .unwrap()
    );
    assert!(staged.exists() && !published.exists());
    let missing = root.path().join("missing");
    assert!(matches!(
        live.publish_statistical_model(&record, &published, || std::fs::rename(
            &missing, &published
        ))
        .await,
        Err(RegistryError::Filesystem { .. })
    ));
    assert!(
        registry
            .get_statistical_model(model_id)
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        live.publish_statistical_model(&record, &published, publish)
            .await
            .unwrap()
    );
    assert_eq!(std::fs::read(&published).unwrap(), contents);
    assert_eq!(
        registry
            .get_statistical_model(model_id)
            .await
            .unwrap()
            .as_ref(),
        Some(&record)
    );
    assert_eq!(
        registry
            .list_statistical_models(Page::default())
            .await
            .unwrap(),
        vec![record.clone()]
    );
    assert!(
        !live
            .publish_statistical_model(&record, &published, publish)
            .await
            .unwrap()
    );
    queue
        .complete(
            final_job.id,
            &claim.worker_id,
            claim.fence,
            json!({"model_id": model_id}),
        )
        .await
        .unwrap();
    assert!(matches!(
        queue.enqueue(fit("new-fit")).await,
        Err(RegistryError::StatisticalFitConflict(id)) if id == model_id
    ));
}

#[tokio::test]
async fn round_trips_records_and_updates_lifecycle_without_rewriting_provenance() {
    let db = Db::open_in_memory().await.unwrap();
    let RegistryFixture {
        dataset,
        tokenizer,
        config,
        experiment,
        run,
        checkpoint,
        export,
    } = registry_fixture(&db).await;
    let registry = db.registry();
    let page = Page::default();
    assert_eq!(
        registry.get_dataset(dataset.id).await.unwrap().as_ref(),
        Some(&dataset)
    );
    assert_eq!(
        registry.list_datasets(page).await.unwrap(),
        std::slice::from_ref(&dataset)
    );
    assert_eq!(
        registry.get_tokenizer(tokenizer.id).await.unwrap().as_ref(),
        Some(&tokenizer)
    );
    assert_eq!(
        registry.list_tokenizers(page).await.unwrap(),
        std::slice::from_ref(&tokenizer)
    );
    assert_eq!(
        registry
            .get_model_config(&config.digest)
            .await
            .unwrap()
            .as_ref(),
        Some(&config)
    );
    assert_eq!(
        registry.list_model_configs(page).await.unwrap(),
        std::slice::from_ref(&config)
    );
    assert_eq!(
        registry
            .get_experiment(experiment.id)
            .await
            .unwrap()
            .as_ref(),
        Some(&experiment)
    );
    assert_eq!(
        registry.list_experiments(page).await.unwrap(),
        std::slice::from_ref(&experiment)
    );
    assert_eq!(registry.get_run(run.id).await.unwrap().as_ref(), Some(&run));
    assert_eq!(
        registry.list_runs(page).await.unwrap(),
        std::slice::from_ref(&run)
    );
    assert_eq!(
        registry
            .get_checkpoint(checkpoint.id)
            .await
            .unwrap()
            .as_ref(),
        Some(&checkpoint)
    );
    assert_eq!(
        registry.list_checkpoints(page).await.unwrap(),
        std::slice::from_ref(&checkpoint)
    );
    assert_eq!(
        registry.get_export(export.id).await.unwrap().as_ref(),
        Some(&export)
    );
    assert_eq!(
        registry.list_exports(page).await.unwrap(),
        std::slice::from_ref(&export)
    );
    assert!(registry.insert_model_config(&config).await.is_err());

    assert!(
        registry
            .update_dataset_status(dataset.id, ResourceStatus::Failed)
            .await
            .unwrap()
    );
    assert!(
        registry
            .update_tokenizer_status(tokenizer.id, ResourceStatus::Failed)
            .await
            .unwrap()
    );
    assert!(
        registry
            .update_experiment_status(experiment.id, ExperimentStatus::Running)
            .await
            .unwrap()
    );
    let updated = registry
        .get_experiment(experiment.id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        updated,
        ExperimentRecord {
            status: ExperimentStatus::Running,
            ..experiment
        }
    );

    let run_update = RunRecord {
        config_toml: "must not change".into(),
        status: JobStatus::Running,
        started_at: Some(run.created_at),
        attempt_count: 1,
        last_checkpoint_id: Some(checkpoint.id),
        ..run.clone()
    };
    assert!(registry.update_run(&run_update).await.unwrap());
    assert_eq!(
        registry.get_run(run.id).await.unwrap().unwrap(),
        RunRecord {
            config_toml: run.config_toml,
            ..run_update
        }
    );
    assert!(
        registry
            .set_checkpoint_verified(checkpoint.id, false)
            .await
            .unwrap()
    );
    assert!(
        !registry
            .get_checkpoint(checkpoint.id)
            .await
            .unwrap()
            .unwrap()
            .verified
    );

    let export_update = ExportRecord {
        request_json: json!({"must not change": true}),
        status: ExportStatus::Failed,
        reason: Some("validation failed".into()),
        ..export.clone()
    };
    assert!(registry.update_export(&export_update).await.unwrap());
    assert_eq!(
        registry.get_export(export.id).await.unwrap().unwrap(),
        ExportRecord {
            request_json: export.request_json.clone(),
            ..export_update
        }
    );

    let invalid_tokenizer = TokenizerRecord {
        id: Uuid::now_v7(),
        dataset_id: Some(Uuid::now_v7()),
        ..tokenizer
    };
    assert!(registry.insert_tokenizer(&invalid_tokenizer).await.is_err());
    let invalid_export = ExportRecord {
        id: Uuid::now_v7(),
        source_run_ids: vec![Uuid::now_v7()],
        ..export
    };
    assert!(registry.insert_export(&invalid_export).await.is_err());

    let identity = worker(10, false);
    db.jobs().heartbeat_worker(&identity).await.unwrap();
    let state = registry
        .get_worker(identity.worker_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(state.identity, identity);
    assert_eq!(state.state, WorkerState::Online);
    assert_eq!(registry.list_workers(page).await.unwrap(), [state]);
    let reused_identity = WorkerIdentity {
        pid: identity.pid + 1,
        ..identity
    };
    assert!(matches!(
        db.jobs().heartbeat_worker(&reused_identity).await,
        Err(RegistryError::WorkerIdentityMismatch(_))
    ));
}

#[tokio::test]
async fn pagination_is_bounded_and_offset_is_stable() {
    let db = Db::open_in_memory().await.unwrap();
    let registry = db.registry();
    let created_at = STALE.parse().unwrap();
    for name in ["one", "two", "three"] {
        registry
            .insert_dataset(&DatasetRecord {
                id: Uuid::now_v7(),
                name: name.into(),
                status: ResourceStatus::Ready,
                manifest_json: json!(null),
                created_at,
            })
            .await
            .unwrap();
    }
    let all = registry.list_datasets(Page::default()).await.unwrap();
    assert_eq!(
        registry
            .list_datasets(Page::new(1, 1).unwrap())
            .await
            .unwrap(),
        [all[1].clone()]
    );
    assert!(
        registry
            .list_datasets(Page::new(0, 0).unwrap())
            .await
            .unwrap()
            .is_empty()
    );
    assert!(Page::new(500, i64::MAX as u64).is_ok());
    assert!(matches!(
        registry
            .list_datasets(Page {
                limit: 501,
                offset: 0
            })
            .await,
        Err(RegistryError::InvalidPage { .. })
    ));
    assert!(matches!(
        db.jobs()
            .list(
                JobFilter::default(),
                Page {
                    limit: 10,
                    offset: u64::MAX
                }
            )
            .await,
        Err(RegistryError::InvalidPage { .. })
    ));
}

#[tokio::test]
async fn idempotency_retains_history_and_reuses_only_finished_keys_on_request() {
    let db = Db::open_in_memory().await.unwrap();
    let queue = db.jobs();
    let new_job = job(JobKind::Inspect, Some("once"), 3, false);
    let original = enqueue(&queue, new_job.clone()).await;
    assert_eq!(
        queue.enqueue(new_job.clone()).await.unwrap(),
        EnqueueOutcome::Existing(original.clone())
    );
    assert_eq!(
        queue
            .enqueue_with_reuse(new_job.clone(), true)
            .await
            .unwrap(),
        EnqueueOutcome::Existing(original.clone())
    );
    let another = enqueue(&queue, job(JobKind::Inspect, Some("twice"), 3, false)).await;
    assert_ne!(another.id, original.id);
    queue
        .request_cancel(original.id, "not needed")
        .await
        .unwrap();
    assert!(
        matches!(queue.enqueue(new_job.clone()).await.unwrap(), EnqueueOutcome::Existing(row) if row.id == original.id)
    );
    let reused = queue
        .enqueue_with_reuse(new_job.clone(), true)
        .await
        .unwrap();
    assert!(matches!(&reused, EnqueueOutcome::Created(row) if row.id != original.id));
    let (EnqueueOutcome::Created(reused) | EnqueueOutcome::Existing(reused)) = reused;
    let registry = db.registry();
    let key = registry.get_idempotency_key("once").await.unwrap().unwrap();
    assert_eq!(key.job_id, reused.id);
    assert_eq!(Some(key.created_at), reused.created_at);
    assert_eq!(
        registry
            .list_idempotency_keys(Page::new(1, 0).unwrap())
            .await
            .unwrap(),
        [key]
    );
    assert_eq!(
        queue.enqueue(new_job).await.unwrap(),
        EnqueueOutcome::Existing(reused)
    );
    assert_eq!(
        queue
            .get(original.id)
            .await
            .unwrap()
            .unwrap()
            .idempotency_key
            .as_deref(),
        Some("once")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_claims_through_separate_pools_are_unique_and_fences_increase() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("queue.sqlite3");
    let db = Db::open(&path).await.unwrap();
    let mut expected = BTreeSet::new();
    for priority in 0..24 {
        expected.insert(
            enqueue(&db.jobs(), job(JobKind::Inspect, None, priority, false))
                .await
                .id,
        );
    }

    let start = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for pid in [100, 101] {
        let start = Arc::clone(&start);
        let path = path.clone();
        handles.push(tokio::spawn(async move {
            let db = Db::open(path).await.unwrap();
            let queue = db.jobs();
            let identity = worker(pid, false);
            start.wait().await;
            let mut claims = Vec::new();
            while let Some(claim) = queue.claim_next(&identity).await.unwrap() {
                assert_eq!(claim.record.status, JobStatus::Running);
                assert_eq!(claim.record.attempt, 1);
                assert_eq!(claim.record.fence, Some(claim.fence));
                claims.push((claim.fence, claim.record.id, claim.record.priority));
            }
            assert!(claims.windows(2).all(|pair| pair[0].0 < pair[1].0));
            claims
        }));
    }
    let mut all = Vec::new();
    for handle in handles {
        all.extend(handle.await.unwrap());
    }
    all.sort_unstable();
    assert_eq!(all.len(), expected.len());
    assert_eq!(
        all.iter().map(|&(_, id, _)| id).collect::<BTreeSet<_>>(),
        expected
    );
    assert!(
        all.iter()
            .zip(1..)
            .all(|(&(fence, _, _), expected)| fence == expected)
    );
    assert!(all.windows(2).all(|pair| pair[0].2 > pair[1].2));
}

#[tokio::test]
async fn claims_respect_priority_age_cuda_and_kind() {
    let db = Db::open_in_memory().await.unwrap();
    let queue = db.jobs();
    let gpu = enqueue(&queue, job(JobKind::Pretrain, None, 99, true)).await;
    let old = enqueue(&queue, job(JobKind::Inspect, None, 10, false)).await;
    let new = enqueue(&queue, job(JobKind::Inspect, None, 10, false)).await;
    let lower = enqueue(&queue, job(JobKind::Benchmark, None, 1, false)).await;
    // Make age ordering deterministic without waiting on the clock.
    let mut tx = db.begin_write().await.unwrap();
    sqlx::query("UPDATE jobs SET created_at = ?2 WHERE id = ?1")
        .bind(old.id.encode())
        .bind(STALE)
        .execute(&mut *tx)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let cpu = worker(20, false);
    assert!(
        queue
            .claim_next_with_kinds(&cpu, &[])
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(
        queue
            .claim_next_with_kinds(&cpu, &[JobKind::Benchmark])
            .await
            .unwrap()
            .unwrap()
            .record
            .id,
        lower.id
    );
    assert_eq!(
        queue.claim_next(&cpu).await.unwrap().unwrap().record.id,
        old.id
    );
    assert_eq!(
        queue.claim_next(&cpu).await.unwrap().unwrap().record.id,
        new.id
    );
    assert!(queue.claim_next(&cpu).await.unwrap().is_none());
    assert_eq!(
        queue
            .claim_next(&worker(21, true))
            .await
            .unwrap()
            .unwrap()
            .record
            .id,
        gpu.id
    );
    assert_eq!(
        queue
            .list(
                JobFilter {
                    kind: Some(JobKind::Inspect),
                    status: Some(JobStatus::Running),
                    run_id: None
                },
                Page::default()
            )
            .await
            .unwrap()
            .iter()
            .map(|record| record.id)
            .collect::<Vec<_>>(),
        [old.id, new.id]
    );
}

#[tokio::test]
async fn stale_fence_and_wrong_worker_cannot_change_an_attempt() {
    let db = Db::open_in_memory().await.unwrap();
    let queue = db.jobs();
    let row = enqueue(&queue, job(JobKind::Inspect, None, 0, false)).await;
    let claim = queue.claim_next(&worker(22, false)).await.unwrap().unwrap();
    assert!(
        !queue
            .heartbeat(
                row.id,
                &claim.worker_id,
                claim.fence + 1,
                json!("fence mismatch")
            )
            .await
            .unwrap()
    );
    assert!(
        !queue
            .heartbeat(row.id, "wrong owner", claim.fence, json!("owner mismatch"))
            .await
            .unwrap()
    );
    assert!(
        matches!(queue.complete(row.id, &claim.worker_id, claim.fence + 1, json!(null)).await, Err(RegistryError::StaleFence(id)) if id == row.id)
    );
    assert!(
        matches!(queue.fail(row.id, "wrong owner", claim.fence, json!(null)).await, Err(RegistryError::StaleFence(id)) if id == row.id)
    );
    let progress = json!({"step": 3});
    assert!(
        queue
            .heartbeat(row.id, &claim.worker_id, claim.fence, progress.clone())
            .await
            .unwrap()
    );
    let result = json!({"loss": 0.5});
    queue
        .complete(row.id, &claim.worker_id, claim.fence, result.clone())
        .await
        .unwrap();
    let record = queue.get(row.id).await.unwrap().unwrap();
    assert_eq!(record.progress_json, progress);
    assert_eq!(record.result_json, Some(result));
    assert_eq!(record.status, JobStatus::Completed);
    assert!(record.finished_at.is_some());
    assert!(
        !queue
            .heartbeat(row.id, &claim.worker_id, claim.fence, json!(null))
            .await
            .unwrap()
    );
    assert!(matches!(
        queue
            .complete(row.id, &claim.worker_id, claim.fence, json!(null))
            .await,
        Err(RegistryError::InvalidTransition { .. })
    ));
}

const STATUSES: [JobStatus; 12] = {
    use JobStatus::*;
    [
        Queued,
        Validating,
        Reserved,
        Running,
        CancelRequested,
        Stopping,
        Completed,
        Failed,
        Cancelled,
        BudgetStopped,
        Interrupted,
        Reconciling,
    ]
};

#[test]
fn state_machine_exhaustively_matches_the_lifecycle_matrix() {
    use JobEvent as E;
    use JobStatus as S;
    let events = [
        E::Validate,
        E::Reserve,
        E::Claim,
        E::RequestCancel,
        E::BeginStopping,
        E::Complete,
        E::Fail,
        E::Cancel,
        E::BudgetStop,
        E::Interrupt,
        E::BeginReconciliation,
        E::Requeue,
    ];
    let valid: [&[(JobEvent, JobStatus)]; 12] = [
        &[
            (E::Validate, S::Validating),
            (E::Claim, S::Running),
            (E::RequestCancel, S::Cancelled),
        ],
        &[
            (E::Reserve, S::Reserved),
            (E::RequestCancel, S::CancelRequested),
            (E::Fail, S::Failed),
        ],
        &[
            (E::Claim, S::Running),
            (E::RequestCancel, S::CancelRequested),
            (E::Fail, S::Failed),
        ],
        &[
            (E::RequestCancel, S::CancelRequested),
            (E::BeginStopping, S::Stopping),
            (E::Complete, S::Completed),
            (E::Fail, S::Failed),
            (E::BudgetStop, S::BudgetStopped),
            (E::Interrupt, S::Interrupted),
        ],
        &[
            (E::BeginStopping, S::Stopping),
            (E::Fail, S::Failed),
            (E::Cancel, S::Cancelled),
            (E::BudgetStop, S::BudgetStopped),
            (E::Interrupt, S::Interrupted),
        ],
        &[
            (E::Fail, S::Failed),
            (E::Cancel, S::Cancelled),
            (E::BudgetStop, S::BudgetStopped),
            (E::Interrupt, S::Interrupted),
        ],
        &[],
        &[],
        &[],
        &[],
        &[(E::BeginReconciliation, S::Reconciling)],
        &[(E::Requeue, S::Queued)],
    ];
    for (status, row) in STATUSES.into_iter().zip(valid) {
        for event in events {
            let expected = row
                .iter()
                .find_map(|&(kind, target)| (kind == event).then_some(target))
                .or_else(|| (event == E::RequestCancel).then_some(status));
            assert_eq!(
                transition(status, event),
                expected,
                "{status:?} + {event:?}"
            );
        }
    }
}

#[tokio::test]
async fn cancel_is_idempotent_from_every_state() {
    let db = Db::open_in_memory().await.unwrap();
    let queue = db.jobs();
    for status in STATUSES {
        let record = enqueue(&queue, job(JobKind::Inspect, None, 0, false)).await;
        let mut tx = db.begin_write().await.unwrap();
        sqlx::query("UPDATE jobs SET status = ?2 WHERE id = ?1")
            .bind(record.id.encode())
            .bind(status.encode())
            .execute(&mut *tx)
            .await
            .unwrap();
        tx.commit().await.unwrap();
        let first = queue
            .request_cancel(record.id, "first reason")
            .await
            .unwrap();
        let after = queue.get(record.id).await.unwrap().unwrap();
        let second = queue
            .request_cancel(record.id, "different reason")
            .await
            .unwrap();
        assert_eq!(after, queue.get(record.id).await.unwrap().unwrap());
        match status {
            JobStatus::Queued => {
                assert_eq!(first, CancelOutcome::Requested);
                assert_eq!(second, CancelOutcome::AlreadyFinished(JobStatus::Cancelled));
                assert!(after.finished_at.is_some());
            }
            JobStatus::Validating
            | JobStatus::Reserved
            | JobStatus::Running
            | JobStatus::CancelRequested
            | JobStatus::Stopping => {
                assert_eq!(first, CancelOutcome::Requested);
                assert_eq!(second, first);
                assert!(queue.stop_requested(record.id).await.unwrap());
                assert_eq!(after.cancel_reason.as_deref(), Some("first reason"));
            }
            _ => {
                assert_eq!(first, CancelOutcome::AlreadyFinished(status));
                assert_eq!(second, first);
                assert!(!after.cancel_requested);
            }
        }
        assert_eq!(
            Some(after.status),
            transition(status, JobEvent::RequestCancel)
        );
    }
}

#[tokio::test]
async fn preflight_can_reserve_or_cancel_but_cannot_change_an_owned_attempt() {
    let db = Db::open_in_memory().await.unwrap();
    let queue = db.jobs();
    let identity = worker(23, false);
    let job_a = enqueue(&queue, job(JobKind::Inspect, None, 1, false)).await;
    queue
        .update_unclaimed_status(job_a.id, JobEvent::Validate)
        .await
        .unwrap();
    assert!(queue.claim_next(&identity).await.unwrap().is_none());
    queue
        .update_unclaimed_status(job_a.id, JobEvent::Reserve)
        .await
        .unwrap();
    let claim = queue.claim_next(&identity).await.unwrap().unwrap();
    assert_eq!(claim.record.id, job_a.id);
    assert!(matches!(
        queue
            .update_unclaimed_status(job_a.id, JobEvent::Fail)
            .await,
        Err(RegistryError::InvalidTransition { .. })
    ));

    let job_b = enqueue(&queue, job(JobKind::Inspect, None, 1, false)).await;
    queue
        .update_unclaimed_status(job_b.id, JobEvent::Validate)
        .await
        .unwrap();
    queue
        .request_cancel(job_b.id, "cancel before execution")
        .await
        .unwrap();
    queue
        .update_unclaimed_status(job_b.id, JobEvent::Cancel)
        .await
        .unwrap();
    assert_eq!(
        queue.get(job_b.id).await.unwrap().unwrap().status,
        JobStatus::Cancelled
    );
    assert!(queue.claim_next(&identity).await.unwrap().is_none());
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 24, rng_seed: RngSeed::Fixed(0x1211), ..ProptestConfig::default() })]

    #[test]
    fn random_state_machine_sequences_can_end_without_reopening_finished_jobs(
        choices in proptest::collection::vec(0usize..12, 0..64),
    ) {
        use JobEvent as E;
        use JobStatus as S;
        let events = [E::Validate, E::Reserve, E::Claim, E::RequestCancel, E::BeginStopping,
            E::Complete, E::Fail, E::Cancel, E::BudgetStop, E::Interrupt, E::BeginReconciliation, E::Requeue];
        let mut status = S::Queued;
        for choice in choices {
            if let Some(target) = transition(status, events[choice]) {
                if status.is_finished() {
                    prop_assert_eq!(target, status);
                    prop_assert_eq!(events[choice], E::RequestCancel);
                }
                status = target;
            }
        }
        let end: &[E] = match status {
            S::Queued => &[E::RequestCancel],
            S::Validating | S::Reserved | S::Running => &[E::Fail],
            S::CancelRequested | S::Stopping => &[E::Cancel],
            S::Interrupted => &[E::BeginReconciliation, E::Requeue, E::RequestCancel],
            S::Reconciling => &[E::Requeue, E::RequestCancel],
            S::Completed | S::Failed | S::Cancelled | S::BudgetStopped => &[],
        };
        for &event in end {
            status = transition(status, event).unwrap();
        }
        prop_assert!(status.is_finished());
    }

    #[test]
    fn random_worker_interleavings_only_advance_fences(
        operations in proptest::collection::vec((any::<bool>(), any::<bool>(), any::<i16>()), 1..16),
    ) {
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
            let db = Db::open_in_memory().await.unwrap();
            let queue = db.jobs();
            let identities = [worker(50, false), worker(51, false)];
            let mut last_fence = 0;
            for (use_second, cancel, priority) in operations {
                let job = enqueue(&queue, job(JobKind::Inspect, None, priority.into(), false)).await;
                let identity = &identities[usize::from(use_second)];
                let claim = queue.claim_next(identity).await.unwrap().unwrap();
                prop_assert_eq!(claim.record.id, job.id);
                prop_assert_eq!(claim.fence, last_fence + 1);
                prop_assert!(!queue.heartbeat(job.id, &claim.worker_id, last_fence, json!(null)).await.unwrap());
                if cancel {
                    queue.request_cancel(job.id, "fixture").await.unwrap();
                    queue.finish_cancelled(job.id, &claim.worker_id, claim.fence).await.unwrap();
                } else {
                    queue.complete(job.id, &claim.worker_id, claim.fence, json!(null)).await.unwrap();
                }
                last_fence = claim.fence;
            }
            Ok(())
        })?;
    }
}

struct FakeLiveness(BTreeMap<u32, (Option<u64>, Option<String>)>);

impl WorkerLiveness for FakeLiveness {
    fn is_alive(&self, identity: &WorkerIdentity) -> bool {
        self.0.get(&identity.pid).is_some_and(|(ticks, boot)| {
            *ticks == identity.process_start_time_ticks && boot == &identity.boot_id
        })
    }
}

struct PausedProbe {
    found: Arc<tokio::sync::Notify>,
    resume: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
}

impl WorkerLiveness for PausedProbe {
    fn is_alive(&self, _: &WorkerIdentity) -> bool {
        tokio::task::block_in_place(|| {
            self.found.notify_one();
            self.resume
                .lock()
                .unwrap()
                .recv_timeout(std::time::Duration::from_secs(3))
                .unwrap();
        });
        false
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn recovery_rechecks_heartbeats_after_a_liveness_probe() {
    let db = Db::open_in_memory().await.unwrap();
    let queue = db.jobs();
    let worker = worker(56, false);
    let record = enqueue(&queue, job(JobKind::Inspect, None, 1, false)).await;
    queue.claim_next(&worker).await.unwrap().unwrap();
    let mut tx = db.begin_write().await.unwrap();
    sqlx::query("UPDATE jobs SET heartbeat_at = ?1")
        .bind(STALE)
        .execute(&mut *tx)
        .await
        .unwrap();
    sqlx::query("UPDATE workers SET last_heartbeat_at = ?1")
        .bind(STALE)
        .execute(&mut *tx)
        .await
        .unwrap();
    tx.commit().await.unwrap();

    let found = Arc::new(tokio::sync::Notify::new());
    let (resume, paused) = std::sync::mpsc::channel();
    let probe = PausedProbe {
        found: Arc::clone(&found),
        resume: std::sync::Mutex::new(paused),
    };
    let recovery_db = db.clone();
    let recovery = tokio::spawn(async move { recovery_db.jobs().recover(&probe).await });
    tokio::time::timeout(std::time::Duration::from_secs(3), found.notified())
        .await
        .unwrap();
    queue.heartbeat_worker(&worker).await.unwrap();
    resume.send(()).unwrap();
    assert!(recovery.await.unwrap().unwrap().interrupted_jobs.is_empty());
    assert_eq!(
        queue.get(record.id).await.unwrap().unwrap().status,
        JobStatus::Running
    );
    assert_eq!(
        db.registry()
            .get_worker(worker.worker_id)
            .await
            .unwrap()
            .unwrap()
            .state,
        WorkerState::Online
    );
}

#[tokio::test]
async fn recovery_requires_staleness_and_detects_death_pid_reuse_and_reboot() {
    let db = Db::open_in_memory().await.unwrap();
    let queue = db.jobs();
    let (dead, live, reused_pid, rebooted, fresh) = (
        worker(30, false),
        worker(31, false),
        worker(32, false),
        worker(33, false),
        worker(34, false),
    );
    let mut claims = Vec::new();
    for identity in [&dead, &live, &reused_pid, &rebooted, &fresh] {
        enqueue(&queue, job(JobKind::Inspect, None, 0, false)).await;
        claims.push(queue.claim_next(identity).await.unwrap().unwrap());
    }
    let [crashed, active, reused, reboot, fresh_job]: [ClaimedJob; 5] = claims.try_into().unwrap();
    queue
        .request_cancel(reused.record.id, "test cancellation")
        .await
        .unwrap();
    queue
        .begin_stopping(reboot.record.id, &reboot.worker_id, reboot.fence)
        .await
        .unwrap();
    let mut tx = db.begin_write().await.unwrap();
    sqlx::query("UPDATE workers SET last_heartbeat_at = ?2 WHERE worker_id != ?1")
        .bind(fresh.worker_id.encode())
        .bind(STALE)
        .execute(&mut *tx)
        .await
        .unwrap();
    sqlx::query("UPDATE jobs SET heartbeat_at = ?2 WHERE id != ?1")
        .bind(fresh_job.record.id.encode())
        .bind(STALE)
        .execute(&mut *tx)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let fake = FakeLiveness(BTreeMap::from([
        (
            live.pid,
            (live.process_start_time_ticks, live.boot_id.clone()),
        ),
        (reused_pid.pid, (Some(16), reused_pid.boot_id.clone())),
        (
            rebooted.pid,
            (rebooted.process_start_time_ticks, Some("next boot".into())),
        ),
    ]));
    let report = queue.recover(&fake).await.unwrap();
    assert_eq!(report.stale_live_workers, [live.worker_id]);
    assert_eq!(
        report.interrupted_jobs.into_iter().collect::<BTreeSet<_>>(),
        BTreeSet::from([crashed.record.id, reused.record.id, reboot.record.id])
    );
    for claim in [&crashed, &reused, &reboot] {
        let record = queue.get(claim.record.id).await.unwrap().unwrap();
        assert_eq!(record.status, JobStatus::Interrupted);
        assert!(record.finished_at.is_some());
        assert!(record.error_json.is_some());
        assert!(matches!(
            queue
                .fail(record.id, &claim.worker_id, claim.fence, json!(null))
                .await,
            Err(RegistryError::StaleFence(_))
        ));
    }
    for claim in [&active, &fresh_job] {
        assert_eq!(
            queue.get(claim.record.id).await.unwrap().unwrap().status,
            JobStatus::Running
        );
    }
    assert_eq!(
        db.registry()
            .get_worker(dead.worker_id)
            .await
            .unwrap()
            .unwrap()
            .state,
        WorkerState::Offline
    );
    assert!(
        queue
            .recover(&fake)
            .await
            .unwrap()
            .interrupted_jobs
            .is_empty()
    );
    assert!(matches!(
        queue.requeue_reconciled(crashed.record.id).await,
        Err(RegistryError::InvalidTransition { .. })
    ));
    queue.begin_reconciliation(crashed.record.id).await.unwrap();
    queue.requeue_reconciled(crashed.record.id).await.unwrap();
    let restarted = queue
        .claim_next(&worker(dead.pid, false))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(restarted.record.id, crashed.record.id);
    assert_eq!(restarted.record.attempt, 2);
    assert!(restarted.fence > fresh_job.fence);
    assert!(
        !queue
            .heartbeat(
                crashed.record.id,
                &crashed.worker_id,
                crashed.fence,
                json!(null)
            )
            .await
            .unwrap()
    );
}

#[tokio::test]
async fn worker_record_writes_are_fenced_before_and_after_recovery() {
    let db = Db::open_in_memory().await.unwrap();
    let fixture = registry_fixture(&db).await;
    let queue = db.jobs();
    let registry = db.registry();
    let identity = worker(24, false);
    let claim = queue.claim_next(&identity).await.unwrap().unwrap();
    let wrong = ClaimedJob {
        fence: claim.fence + 1,
        ..claim.clone()
    };
    let checkpoint = CheckpointRecord {
        id: Uuid::now_v7(),
        ..fixture.checkpoint
    };
    assert!(
        matches!(registry.for_attempt(&wrong).insert_checkpoint(&checkpoint).await,
        Err(RegistryError::StaleFence(id)) if id == claim.record.id)
    );
    let fenced = registry.for_attempt(&claim);
    fenced.insert_checkpoint(&checkpoint).await.unwrap();
    assert!(
        fenced
            .update_run_status(fixture.run.id, JobStatus::Running)
            .await
            .unwrap()
    );

    let mut tx = db.begin_write().await.unwrap();
    sqlx::query("UPDATE jobs SET heartbeat_at = ?1")
        .bind(STALE)
        .execute(&mut *tx)
        .await
        .unwrap();
    sqlx::query("UPDATE workers SET last_heartbeat_at = ?1")
        .bind(STALE)
        .execute(&mut *tx)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    queue.recover(&FakeLiveness(BTreeMap::new())).await.unwrap();
    assert!(
        matches!(fenced.set_checkpoint_verified(checkpoint.id, false).await,
        Err(RegistryError::StaleFence(id)) if id == claim.record.id)
    );
    assert!(
        registry
            .get_checkpoint(checkpoint.id)
            .await
            .unwrap()
            .unwrap()
            .verified
    );

    queue.begin_reconciliation(claim.record.id).await.unwrap();
    queue.requeue_reconciled(claim.record.id).await.unwrap();
    let restarted = queue
        .claim_next(&worker(identity.pid, false))
        .await
        .unwrap()
        .unwrap();
    assert!(
        matches!(fenced.update_export_status(fixture.export.id, ExportStatus::Failed).await,
        Err(RegistryError::StaleFence(id)) if id == claim.record.id)
    );
    assert!(
        registry
            .for_attempt(&restarted)
            .update_export_status(fixture.export.id, ExportStatus::Failed)
            .await
            .unwrap()
    );
}

#[tokio::test]
async fn queue_lifecycle_projects_current_primary_across_recovery_and_restart() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("registry.sqlite3");
    let db = Db::open(&path).await.unwrap();
    let fixture = registry_fixture(&db).await;
    let run_id = fixture.run.id;
    let queue = db.jobs();
    let registry = db.registry();
    let current_run = || async { registry.get_run(run_id).await.unwrap().unwrap() };
    let primary_id = fixture.checkpoint.job_id;
    let primary = queue.claim_next(&worker(43, false)).await.unwrap().unwrap();
    assert_eq!(primary.record.id, primary_id, "claim selected primary");
    let started = current_run().await;
    assert_eq!(started.status, JobStatus::Running, "claim starts run");
    assert_eq!(started.attempt_count, 1, "first attempt is counted");
    assert_eq!(
        started.started_at, primary.record.started_at,
        "start is atomic"
    );

    let eval = enqueue(
        &queue,
        NewJob {
            run_id: Some(run_id),
            ..job(JobKind::Evaluate, None, 1, false)
        },
    )
    .await;
    let evaluation = queue.claim_next(&worker(44, false)).await.unwrap().unwrap();
    assert_eq!(evaluation.record.id, eval.id, "claim selected evaluation");
    queue
        .complete(eval.id, &evaluation.worker_id, evaluation.fence, json!({}))
        .await
        .unwrap();
    assert_eq!(
        current_run().await,
        started,
        "evaluation never changes the run"
    );

    let mut tx = db.begin_write().await.unwrap();
    sqlx::query("UPDATE jobs SET heartbeat_at = ?1 WHERE id = ?2")
        .bind(STALE)
        .bind(primary_id.encode())
        .execute(&mut *tx)
        .await
        .unwrap();
    sqlx::query("UPDATE workers SET last_heartbeat_at = ?1 WHERE worker_id = ?2")
        .bind(STALE)
        .bind(&primary.worker_id)
        .execute(&mut *tx)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let recovery = queue.recover(&FakeLiveness(BTreeMap::new())).await.unwrap();
    assert_eq!(
        recovery.interrupted_jobs,
        [primary_id],
        "only dead primary recovered"
    );
    let interrupted = current_run().await;
    assert_eq!(
        interrupted.status,
        JobStatus::Interrupted,
        "interruption projected"
    );
    assert!(
        interrupted.finished_at.is_some(),
        "dead attempt has an end time"
    );
    assert!(
        interrupted.failure_json.is_some(),
        "dead attempt retains evidence"
    );
    assert_eq!(
        interrupted.attempt_count, 1,
        "recovery does not start an attempt"
    );
    let duplicate = sqlx::query(
        "INSERT INTO jobs (id, kind, status, run_id, payload, priority, created_at)
         VALUES (?1, 'pretrain', 'queued', ?2, '{}', 0, ?3)",
    )
    .bind(Uuid::now_v7().encode())
    .bind(run_id.encode())
    .bind(STALE)
    .execute(db.pool())
    .await
    .unwrap_err();
    assert!(
        duplicate
            .as_database_error()
            .is_some_and(|db| db.is_unique_violation()),
        "SQLite blocks competing primary jobs while recovery is pending"
    );

    let restarted = Db::open(&path).await.unwrap();
    let queue = restarted.jobs();
    let registry = restarted.registry();
    let current_run = || async { registry.get_run(run_id).await.unwrap().unwrap() };
    assert_eq!(
        current_run().await,
        interrupted,
        "recovery survives reopening"
    );
    queue.begin_reconciliation(primary_id).await.unwrap();
    assert_eq!(
        current_run().await.status,
        JobStatus::Reconciling,
        "review projected"
    );
    queue.requeue_reconciled(primary_id).await.unwrap();
    let requeued = current_run().await;
    assert_eq!(requeued.status, JobStatus::Queued, "requeue projected");
    assert!(
        requeued.finished_at.is_none(),
        "pending retry has no end time"
    );
    assert!(
        requeued.failure_json.is_none(),
        "old failure is not current"
    );
    let retry = queue.claim_next(&worker(45, false)).await.unwrap().unwrap();
    assert_eq!(
        retry.record.id, primary_id,
        "retry keeps durable job identity"
    );
    assert!(retry.fence > primary.fence, "retry has a new fence");
    let running = current_run().await;
    assert_eq!(
        running.attempt_count, 2,
        "second claim advances run attempt"
    );
    assert_eq!(
        running.started_at, started.started_at,
        "original run start retained"
    );
    assert!(
        matches!(
            queue
                .fail(primary_id, &primary.worker_id, primary.fence, json!({}))
                .await,
            Err(RegistryError::StaleFence(id)) if id == primary_id
        ),
        "the old fence cannot finish the replacement attempt"
    );
    assert_eq!(
        current_run().await,
        running,
        "stale writes cannot change run state"
    );
    let failure = json!({"code": "trainer_failed"});
    queue
        .fail(primary_id, &retry.worker_id, retry.fence, failure.clone())
        .await
        .unwrap();
    let failed = current_run().await;
    assert_eq!(failed.status, JobStatus::Failed, "failure projected");
    assert_eq!(
        failed.failure_json,
        Some(failure),
        "current worker error retained"
    );
    assert_eq!(
        failed.finished_at,
        queue.get(primary_id).await.unwrap().unwrap().finished_at,
        "job and run end together"
    );
}

#[tokio::test]
async fn staged_checkpoint_rename_requires_live_fence_and_current_head() {
    let db = Db::open_in_memory().await.unwrap();
    let fixture = registry_fixture(&db).await;
    let queue = db.jobs();
    let registry = db.registry();
    let claim = queue.claim_next(&worker(46, false)).await.unwrap().unwrap();
    let stale = ClaimedJob {
        fence: claim.fence + 1,
        ..claim.clone()
    };
    let checkpoint = CheckpointRecord {
        id: Uuid::now_v7(),
        ..fixture.checkpoint.clone()
    };
    let root = tempfile::tempdir().unwrap();
    let pending = root.path().join("pending");
    let published = root.path().join("published");
    let commit = || std::fs::rename(&pending, &published);
    std::fs::write(&pending, b"checkpoint payload").unwrap();
    assert!(
        matches!(
            registry.for_attempt(&stale)
                .publish_staged_run_checkpoint(&checkpoint, None, &published, commit).await,
            Err(RegistryError::StaleFence(id)) if id == claim.record.id
        ),
        "a stale claim cannot publish the checkpoint"
    );
    let live = registry.for_attempt(&claim);
    assert!(
        !live
            .publish_staged_run_checkpoint(
                &checkpoint,
                Some(fixture.checkpoint.id),
                &published,
                commit,
            )
            .await
            .unwrap(),
        "even a live claim must publish against the exact run head"
    );
    assert!(
        pending.is_file() && !published.exists(),
        "rejections do not invoke the rename"
    );
    assert!(
        matches!(
            live.publish_staged_run_checkpoint(&checkpoint, None, &published, || {
                std::fs::rename(root.path().join("missing"), &published)
            })
            .await,
            Err(RegistryError::Filesystem { .. })
        ),
        "rename errors abort publication"
    );
    assert_eq!(
        registry
            .get_run(fixture.run.id)
            .await
            .unwrap()
            .unwrap()
            .last_checkpoint_id,
        None,
        "rejected publications did not change the head"
    );
    assert!(
        registry
            .get_checkpoint(checkpoint.id)
            .await
            .unwrap()
            .is_none(),
        "the insert rolled back"
    );
    assert!(
        live.publish_staged_run_checkpoint(&checkpoint, None, &published, commit)
            .await
            .unwrap(),
        "the live claim moves the file and exposes its row and head together"
    );
    assert_eq!(
        std::fs::read(&published).unwrap(),
        b"checkpoint payload",
        "the committed bytes are visible"
    );
    assert_eq!(
        registry
            .get_run(fixture.run.id)
            .await
            .unwrap()
            .unwrap()
            .last_checkpoint_id,
        Some(checkpoint.id),
        "the head points at the committed file"
    );
}

#[tokio::test]
async fn queue_lifecycle_cancelled_resume_requires_verified_current_native_checkpoint() {
    let db = Db::open_in_memory().await.unwrap();
    let fixture = registry_fixture(&db).await;
    let run_id = fixture.run.id;
    let queue = db.jobs();
    let registry = db.registry();
    let current_run = || async { registry.get_run(run_id).await.unwrap().unwrap() };
    let primary = queue.claim_next(&worker(46, false)).await.unwrap().unwrap();
    let checkpoint = CheckpointRecord {
        id: Uuid::now_v7(),
        ..fixture.checkpoint.clone()
    };
    assert!(
        registry
            .for_attempt(&primary)
            .publish_run_checkpoint(&checkpoint, None)
            .await
            .unwrap(),
        "fixture publishes a verified current checkpoint"
    );
    let fresh = NewJob {
        run_id: Some(run_id),
        ..job(JobKind::Pretrain, None, 0, false)
    };
    let resume = |checkpoint_id| NewJob {
        payload: json!({"resume_checkpoint_id": checkpoint_id, "requires_cuda": false}),
        ..fresh.clone()
    };
    let old_id = primary.record.id;
    let resume_job = resume(checkpoint.id);
    for submission in [fresh.clone(), resume_job.clone()] {
        assert!(
            matches!(queue.enqueue(submission).await, Err(RegistryError::PrimaryJobConflict(id)) if id == run_id),
            "an active primary excludes a competing submission"
        );
    }
    queue
        .request_cancel(old_id, "operator requested")
        .await
        .unwrap();
    assert_eq!(
        current_run().await.status,
        JobStatus::CancelRequested,
        "request projected"
    );
    queue
        .begin_stopping(old_id, &primary.worker_id, primary.fence)
        .await
        .unwrap();
    assert_eq!(
        current_run().await.status,
        JobStatus::Stopping,
        "stopping projected"
    );
    queue
        .finish_cancelled(old_id, &primary.worker_id, primary.fence)
        .await
        .unwrap();
    let cancelled = current_run().await;
    assert_eq!(
        cancelled.status,
        JobStatus::Cancelled,
        "cancellation projected"
    );
    let stale_checkpoint = resume(fixture.checkpoint.id);
    for submission in [fresh, stale_checkpoint] {
        assert!(
            matches!(queue.enqueue(submission).await, Err(RegistryError::RunNotAdmissible(id)) if id == run_id),
            "cancelled runs need an explicit current checkpoint"
        );
    }
    registry
        .set_checkpoint_verified(checkpoint.id, false)
        .await
        .unwrap();
    assert!(
        matches!(queue.enqueue(resume_job.clone()).await, Err(RegistryError::RunNotAdmissible(id)) if id == run_id),
        "the current checkpoint must still be verified when submitted"
    );
    registry
        .set_checkpoint_verified(checkpoint.id, true)
        .await
        .unwrap();
    let enqueued = enqueue(&queue, resume_job).await;
    let queued = current_run().await;
    assert_eq!(
        queued.status,
        JobStatus::Queued,
        "valid resume reopens the run"
    );
    assert!(
        queued.finished_at.is_none(),
        "valid resume clears the old finish time"
    );
    assert_eq!(queued.attempt_count, 1, "submitting is not starting");
    assert_eq!(
        queued.last_checkpoint_id,
        Some(checkpoint.id),
        "run head retained"
    );
    assert_eq!(
        queue
            .request_cancel(old_id, "replayed cancellation")
            .await
            .unwrap(),
        CancelOutcome::AlreadyFinished(JobStatus::Cancelled),
        "historical cancellation is idempotent"
    );
    assert_eq!(
        current_run().await,
        queued,
        "old primary cannot cancel a new one"
    );
    let claim = queue.claim_next(&worker(47, false)).await.unwrap().unwrap();
    assert_eq!(claim.record.id, enqueued.id, "new resume job claimed");
    assert_eq!(
        claim.record.attempt, 1,
        "new job has its own attempt history"
    );
    assert_eq!(
        current_run().await.attempt_count,
        2,
        "run counts both jobs' attempts"
    );
}

#[tokio::test]
async fn queue_lifecycle_reserves_export_uuid_across_job_kinds_and_completion() {
    let db = Db::open_in_memory().await.unwrap();
    let queue = db.jobs();
    let id = Uuid::now_v7();
    let export = NewJob {
        payload: json!({"export_id": id}),
        ..job(JobKind::ExportModel, Some("export"), 0, false)
    };
    let original = enqueue(&queue, export.clone()).await;
    let duplicate = NewJob {
        payload: json!({"export_id": id.simple().to_string().to_uppercase()}),
        ..job(JobKind::ExportMetrics, Some("other-kind"), 0, false)
    };
    assert!(
        matches!(queue.enqueue(duplicate.clone()).await, Err(RegistryError::ExportJobConflict(conflict)) if conflict == id),
        "different formatting and job kind do not change export identity"
    );
    queue.request_cancel(original.id, "stop").await.unwrap();
    assert!(
        matches!(queue.enqueue(duplicate).await, Err(RegistryError::ExportJobConflict(conflict)) if conflict == id),
        "terminal jobs still own their export ID"
    );
    assert!(
        matches!(queue.enqueue(export).await, Ok(EnqueueOutcome::Existing(replay)) if replay.id == original.id),
        "idempotency still replays the original job"
    );
}

#[tokio::test]
async fn model_export_publication_fences_cancel_and_recovers_renamed_bytes() {
    use crate::specs::{DeviceSelection, ExportDtype, JobEnvelope, JobSpec, ModelFormat};
    use std::{fs, io};

    let db = Db::open_in_memory().await.unwrap();
    let fixture = registry_fixture(&db).await;
    let root = tempfile::tempdir().unwrap();
    let queue = db.jobs();
    let registry = db.registry();
    for cancel in [true, false] {
        let id = Uuid::now_v7();
        let checkpoint = &fixture.checkpoint;
        let spec = JobSpec::ExportModel {
            export_id: id,
            checkpoint_id: checkpoint.id,
            format: ModelFormat::SafeTensors,
            dtype: ExportDtype::F32,
            loops: None,
            gguf_quantisation: None,
            weights: None,
        };
        let request_json = serde_json::to_value(&spec).unwrap();
        let payload =
            serde_json::to_value(JobEnvelope::new(spec, DeviceSelection::Cpu, None)).unwrap();
        let job = enqueue(
            &queue,
            NewJob {
                payload,
                ..job(JobKind::ExportModel, None, 0, false)
            },
        )
        .await;
        let owner = worker(51 + u32::from(cancel), false);
        let claim = queue
            .claim_next_with_kinds(&owner, &[JobKind::ExportModel])
            .await
            .unwrap()
            .unwrap();
        assert_eq!(claim.record.id, job.id, "claim the intended export job");
        let guarded = registry.for_attempt(&claim);
        let digest = if cancel { "a" } else { "d" }.repeat(64);
        let staged = root.path().join(format!("staged-{id}"));
        let destination = root.path().join(&digest);
        fs::create_dir(&staged).unwrap();
        fs::write(staged.join("model.safetensors"), b"verified fixture bytes").unwrap();
        let pending = ExportRecord {
            id,
            kind: ExportKind::Model,
            format: "safe_tensors".into(),
            source_checkpoint_id: Some(checkpoint.id),
            source_run_ids: Vec::new(),
            request_json,
            status: ExportStatus::Running,
            validation_json: Some(json!({"checkpoint_sha256":checkpoint.path_digest})),
            file_path_digest: Some(digest),
            file_bytes: Some(22),
            runtime_versions_json: json!({}),
            created_at: Timestamp::now(),
            finished_at: None,
            reason: None,
        };
        guarded.insert_export(&pending).await.unwrap();
        let verified = ExportRecord {
            status: ExportStatus::Validated,
            finished_at: Some(Timestamp::now()),
            ..pending.clone()
        };
        let wrong_source = ExportRecord {
            validation_json: Some(json!({"checkpoint_sha256":"0".repeat(64)})),
            ..verified.clone()
        };
        assert!(
            !guarded
                .publish_export(&wrong_source, &destination, || fs::rename(
                    &staged,
                    &destination
                ))
                .await
                .unwrap(),
            "a receipt for a different source digest cannot move the directory",
        );
        if cancel {
            queue
                .request_cancel(job.id, "fixture operator request")
                .await
                .unwrap();
            assert!(
                matches!(guarded.publish_export(&verified, &destination, || fs::rename(&staged, &destination)).await,
                    Err(RegistryError::StaleFence(stale)) if stale == job.id),
                "durable cancellation must win before filesystem publication",
            );
            assert!(
                !destination.exists(),
                "cancellation never invokes filesystem commit"
            );
            assert_eq!(
                registry.get_export(id).await.unwrap(),
                Some(pending),
                "pending row does not become downloadable"
            );
        } else {
            assert!(
                matches!(
                    guarded
                        .publish_export(&verified, &destination, || {
                            fs::rename(&staged, &destination)?;
                            Err(io::Error::other("simulated directory fsync failure"))
                        })
                        .await,
                    Err(RegistryError::Filesystem { .. })
                ),
                "a filesystem failure prevents SQLite publication even after rename",
            );
            assert_eq!(
                registry.get_export(id).await.unwrap(),
                Some(pending),
                "transaction rollback preserves recovery receipt"
            );
            assert!(
                guarded
                    .publish_export(&verified, &destination, || {
                        fs::File::open(root.path())?.sync_all()
                    })
                    .await
                    .unwrap(),
                "retry can commit the verified existing directory"
            );
            assert_eq!(
                fs::read(destination.join("model.safetensors")).unwrap(),
                b"verified fixture bytes",
                "retry preserves the original artefact without repeating the rename"
            );
            assert_eq!(
                registry.get_export(id).await.unwrap(),
                Some(verified),
                "only successful commit makes evidence downloadable"
            );
        }
    }
}

#[tokio::test]
async fn metrics_publication_binds_the_admitted_runs_and_exact_pending_receipt() {
    use crate::specs::{DeviceSelection, JobEnvelope, JobSpec};

    let db = Db::open_in_memory().await.unwrap();
    let fixture = registry_fixture(&db).await;
    let registry = db.registry();
    let queue = db.jobs();
    let second = RunRecord {
        id: Uuid::now_v7(),
        ..fixture.run.clone()
    };
    registry.insert_run(&second).await.unwrap();
    let runs = vec![fixture.run.id, second.id];
    let root = tempfile::tempdir().unwrap();
    let digest = "d".repeat(64);
    let target = root.path().join(&digest);

    for wrong_pending_sources in [true, false] {
        let id = Uuid::now_v7();
        let spec = JobSpec::ExportMetrics {
            export_id: id,
            run_ids: runs.clone(),
        };
        let request_json = serde_json::to_value(&spec).unwrap();
        let job = enqueue(
            &queue,
            NewJob {
                payload: serde_json::to_value(JobEnvelope::new(spec, DeviceSelection::Cpu, None))
                    .unwrap(),
                ..job(JobKind::ExportMetrics, None, 0, false)
            },
        )
        .await;
        let owner = worker(53 + u32::from(wrong_pending_sources), false);
        let claim = queue
            .claim_next_with_kinds(&owner, &[JobKind::ExportMetrics])
            .await
            .unwrap()
            .unwrap();
        assert_eq!(claim.record.id, job.id);
        let guarded = registry.for_attempt(&claim);
        let mut pending = ExportRecord {
            id,
            kind: ExportKind::Metrics,
            format: "parquet".into(),
            source_checkpoint_id: None,
            source_run_ids: runs.clone(),
            request_json,
            status: ExportStatus::Running,
            validation_json: Some(json!({
                "rows": 2,
                "files": {
                    "metrics.parquet": {"sha256": "e".repeat(64), "bytes": 25},
                    "manifest.json": {"sha256": digest, "bytes": 40}
                }
            })),
            file_path_digest: Some(digest.clone()),
            file_bytes: Some(25),
            runtime_versions_json: json!({}),
            created_at: Timestamp::now(),
            finished_at: None,
            reason: None,
        };
        let verified = ExportRecord {
            status: ExportStatus::Validated,
            finished_at: Some(Timestamp::now()),
            ..pending.clone()
        };
        if wrong_pending_sources {
            pending.source_run_ids.reverse();
        }
        guarded.insert_export(&pending).await.unwrap();

        let mut wrong_receipt = verified.clone();
        wrong_receipt.validation_json.as_mut().unwrap()["rows"] = json!(3);
        assert!(
            !guarded
                .publish_export(&wrong_receipt, &target, || std::fs::create_dir(&target))
                .await
                .unwrap()
        );
        assert!(
            !target.exists(),
            "a mismatched receipt cannot install any files"
        );
        assert_eq!(
            guarded
                .publish_export(&verified, &target, || std::fs::create_dir(&target))
                .await
                .unwrap(),
            !wrong_pending_sources
        );
        assert_eq!(
            registry.get_export(id).await.unwrap(),
            Some(if wrong_pending_sources {
                pending
            } else {
                verified
            })
        );
        assert_eq!(target.exists(), !wrong_pending_sources);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn system_probe_compares_linux_process_start_ticks_and_boot_id() {
    let identity = WorkerIdentity::current(false, json!(null));
    assert!(SystemLiveness.is_alive(&identity));
    let ticks = identity.process_start_time_ticks.unwrap();
    assert!(identity.boot_id.is_some());
    let reused = WorkerIdentity {
        process_start_time_ticks: Some(ticks ^ 1),
        ..identity.clone()
    };
    let rebooted = WorkerIdentity {
        boot_id: Some("different boot".into()),
        ..identity
    };
    assert!(!SystemLiveness.is_alive(&reused));
    assert!(!SystemLiveness.is_alive(&rebooted));
}

#[test]
fn gpu_lock_excludes_a_second_worker_and_hands_off_after_drop() {
    let dir = tempfile::tempdir().unwrap();
    let first = WorkerIdentity::current(true, json!(null));
    let second = WorkerIdentity::current(true, json!(null));
    let guard = GpuLock::try_acquire(dir.path(), first.clone()).unwrap();
    let holder = GpuLock::current_holder(dir.path()).unwrap();
    assert_eq!(holder.worker_id, first.worker_id);
    assert!(holder.alive);
    let blocked = GpuLock::try_acquire(dir.path(), second.clone()).unwrap_err();
    assert!(
        matches!(blocked, LockError::AlreadyHeld {holder: Some(holder)} if holder["worker_id"] == first.worker_id.to_string())
    );
    drop(guard);
    assert!(GpuLock::current_holder(dir.path()).is_none());
    let _second = GpuLock::try_acquire(dir.path(), second.clone()).unwrap();
    assert_eq!(
        GpuLock::current_holder(dir.path()).unwrap().worker_id,
        second.worker_id
    );
}

#[cfg(target_os = "linux")]
#[test]
fn stale_gpu_holder_metadata_does_not_prevent_acquisition() {
    let dir = tempfile::tempdir().unwrap();
    let holder = Holder {
        worker_id: Uuid::now_v7(),
        pid: std::process::id(),
        process_start_time_ticks: None,
        boot_id: Some("previous boot".into()),
        acquired_at: STALE.parse().unwrap(),
        alive: true,
    };
    std::fs::write(
        dir.path().join("gpu.lock.holder.json"),
        serde_json::to_vec(&holder).unwrap(),
    )
    .unwrap();
    assert!(!GpuLock::current_holder(dir.path()).unwrap().alive);
    let next = WorkerIdentity::current(true, json!(null));
    let _next_guard = GpuLock::try_acquire(dir.path(), next.clone()).unwrap();
    assert_eq!(
        GpuLock::current_holder(dir.path()).unwrap().worker_id,
        next.worker_id
    );
}

#[tokio::test]
async fn reconciliation_keeps_existing_artefacts_and_marks_missing_without_deleting() {
    let db = Db::open_in_memory().await.unwrap();
    let registry = db.registry();
    let fixture = registry_fixture(&db).await;
    let checkpoints = tempfile::tempdir().unwrap();
    let exports = tempfile::tempdir().unwrap();
    let published_checkpoint = CheckpointRecord {
        id: Uuid::now_v7(),
        path_digest: "d".repeat(64),
        ..fixture.checkpoint.clone()
    };
    registry
        .insert_checkpoint(&published_checkpoint)
        .await
        .unwrap();
    std::fs::create_dir(checkpoints.path().join(&published_checkpoint.path_digest)).unwrap();
    let published_export = ExportRecord {
        id: Uuid::now_v7(),
        file_path_digest: Some("e".repeat(64)),
        ..fixture.export.clone()
    };
    registry.insert_export(&published_export).await.unwrap();
    std::fs::write(
        exports
            .path()
            .join(published_export.file_path_digest.as_deref().unwrap()),
        b"fixture",
    )
    .unwrap();
    let report = registry
        .reconcile_filesystem(checkpoints.path(), exports.path())
        .await
        .unwrap();
    assert_eq!(
        report,
        ReconciliationReport {
            unverified_checkpoints: 1,
            failed_exports: 1
        }
    );
    assert!(
        registry
            .get_checkpoint(published_checkpoint.id)
            .await
            .unwrap()
            .unwrap()
            .verified
    );
    assert!(
        !registry
            .get_checkpoint(fixture.checkpoint.id)
            .await
            .unwrap()
            .unwrap()
            .verified
    );
    assert_eq!(
        registry
            .get_export(published_export.id)
            .await
            .unwrap()
            .unwrap()
            .status,
        ExportStatus::Validated
    );
    let missing = registry
        .get_export(fixture.export.id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(missing.status, ExportStatus::Failed);
    assert_eq!(missing.reason.as_deref(), Some("missing artefact"));
    assert_eq!(missing.finished_at, fixture.export.finished_at);
    assert_eq!(
        registry
            .reconcile_filesystem(checkpoints.path(), exports.path())
            .await
            .unwrap(),
        ReconciliationReport::default()
    );
}

#[cfg(unix)]
#[tokio::test]
async fn reconciliation_does_not_invalidate_other_records_after_a_filesystem_error() {
    let db = Db::open_in_memory().await.unwrap();
    let registry = db.registry();
    let fixture = registry_fixture(&db).await;
    let checkpoints = tempfile::tempdir().unwrap();
    let exports = tempfile::tempdir().unwrap();
    let digest = fixture.export.file_path_digest.as_deref().unwrap();
    std::os::unix::fs::symlink(digest, exports.path().join(digest)).unwrap();
    assert!(matches!(
        registry
            .reconcile_filesystem(checkpoints.path(), exports.path())
            .await,
        Err(RegistryError::Filesystem { .. })
    ));
    assert!(
        registry
            .get_checkpoint(fixture.checkpoint.id)
            .await
            .unwrap()
            .unwrap()
            .verified
    );
    assert_eq!(
        registry
            .get_export(fixture.export.id)
            .await
            .unwrap()
            .unwrap()
            .status,
        ExportStatus::Validated
    );
}

#[cfg(unix)]
#[test]
fn disk_space_rejects_an_impossible_floor() {
    let root = tempfile::tempdir().unwrap();
    DiskSpace::check(root.path(), 0).unwrap();
    assert!(matches!(
        DiskSpace::check(root.path(), u64::MAX),
        Err(RegistryError::InsufficientDiskSpace { .. })
    ));
}
