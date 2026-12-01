//! Local HTTP contract tests using real SQLite and bounded CPU-only fixtures.
#![allow(clippy::unwrap_used)]

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use jiff::Timestamp;
use lillm_registry::specs::{DatasetSource, DeviceSelection, JobEnvelope, JobSpec};
use lillm_registry::{Db, ExportKind, ExportRecord, ExportStatus, JobKind, NewJob, WorkerIdentity};
use lillm_server::{ServerConfig, router};
use lillm_telemetry::energy::EnergySourceKind;
use lillm_telemetry::events::{EventKind, StreamId, StreamKind};
use lillm_telemetry::jsonl::JsonlLog;
use lillm_telemetry::ledger::{Ledger, NewApproval, Owner};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::net::SocketAddr;
use tempfile::TempDir;
use tower::ServiceExt;
use uuid::Uuid;

fn request(method: &str, path: &str) -> axum::http::request::Builder {
    Request::builder()
        .method(method)
        .uri(path)
        .header("host", "127.0.0.1:8080")
}

async fn setup() -> (TempDir, axum::Router, Db, Ledger) {
    let dir = tempfile::tempdir().unwrap();
    // `registry.sqlite3` is the production ledger name, which refuses every
    // write until the one-way bootstrap cutover (as `lillm serve` requires).
    // Perform it on the throwaway home with no bootstrap journal: a clean,
    // zero-spend project ledger an operator would have after activation.
    Ledger::activate_project(dir.path()).await.unwrap();
    let path = dir.path().join("registry.sqlite3");
    let app = router(ServerConfig::local(
        "127.0.0.1:8080".parse::<SocketAddr>().unwrap(),
        dir.path().to_owned(),
    ))
    .await
    .unwrap();
    let db = Db::open(&path).await.unwrap();
    let ledger = Ledger::open(&path).await.unwrap();
    (dir, app, db, ledger)
}

async fn json_body(response: axum::response::Response) -> Value {
    let data = to_bytes(response.into_body(), 2 * 1024 * 1024)
        .await
        .unwrap();
    serde_json::from_slice(&data).unwrap()
}

async fn send(
    app: &axum::Router,
    builder: axum::http::request::Builder,
    body: Body,
) -> axum::response::Response {
    app.clone()
        .oneshot(builder.body(body).unwrap())
        .await
        .unwrap()
}

#[tokio::test]
async fn rejects_untrusted_browser_requests_and_unbounded_bodies() {
    let (_dir, app, _db, _ledger) = setup().await;
    let route = "/api/v1/jobs";
    let response = send(
        &app,
        Request::post(route).header("host", "evil.example:8080"),
        Body::empty(),
    )
    .await;
    assert_eq!(
        response.status(),
        StatusCode::MISDIRECTED_REQUEST,
        "deny DNS rebinding host"
    );
    let response = send(
        &app,
        request("POST", route).header("origin", "https://evil.example"),
        Body::empty(),
    )
    .await;
    assert_eq!(
        response.status(),
        StatusCode::FORBIDDEN,
        "deny cross-origin mutation"
    );
    let response = send(&app, request("POST", route), Body::from("{}")).await;
    assert_eq!(
        response.status(),
        StatusCode::UNSUPPORTED_MEDIA_TYPE,
        "non-JSON posts are not accepted"
    );
    let response = send(
        &app,
        request("POST", route).header("content-type", "application/json"),
        Body::from(vec![b' '; 65537]),
    )
    .await;
    assert_eq!(
        response.status(),
        StatusCode::PAYLOAD_TOO_LARGE,
        "chunkless request length must not bypass limit"
    );
    let response = send(
        &app,
        request("POST", route).header("content-type", "application/json"),
        Body::from("{"),
    )
    .await;
    assert_eq!(
        response.status(),
        StatusCode::BAD_REQUEST,
        "malformed JSON status"
    );
    assert!(
        json_body(response).await["request_id"].is_string(),
        "structured errors include a request identifier"
    );
    let response = send(&app, request("GET", "/api/v2/missing"), Body::empty()).await;
    assert_eq!(
        response.status(),
        StatusCode::NOT_FOUND,
        "unknown API versions return JSON errors"
    );
    assert_eq!(
        json_body(response).await["code"],
        "not_found",
        "API fallback never serves Studio HTML"
    );
}

#[tokio::test]
async fn admission_requires_live_support_and_replays_same_job_across_router_restart() {
    let (dir, app, db, ledger) = setup().await;
    let path = "/api/v1/jobs";
    let envelope = JobEnvelope::new(
        JobSpec::DownloadDataset {
            source: DatasetSource::Fixture,
            max_bytes: Some(4096),
        },
        DeviceSelection::Cpu,
        None,
    );
    let json = serde_json::to_string(&envelope).unwrap();
    let submit = |key| {
        request("POST", path)
            .header("content-type", "application/json")
            .header("idempotency-key", key)
    };
    let body = send(&app, submit("fixture-download"), Body::from(json.clone())).await;
    assert_eq!(
        body.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "queue admission must not fabricate worker readiness"
    );
    assert_eq!(
        json_body(body).await["code"],
        "worker_unavailable",
        "readiness cause is explicit"
    );
    db.jobs()
        .heartbeat_worker(&WorkerIdentity::current(
            false,
            json!({"job_kinds":["download_dataset"]}),
        ))
        .await
        .unwrap();
    let body = send(&app, submit("fixture-download"), Body::from(json.clone())).await;
    assert_eq!(
        json_body(body).await["code"],
        "measurement_unavailable",
        "worker registration is not energy approval"
    );
    ledger
        .record_approval(NewApproval {
            source_kind: EnergySourceKind::ConservativeBound,
            tariff_micro_eur_per_kwh: 600_000,
            bound_watts_milli: Some(100_000),
            approved_by: Owner::new("api-test").unwrap(),
            provenance: json!({"fixture":true}),
            valid_from: "2020-01-01T00:00:00Z".parse().unwrap(),
            valid_until: "2090-01-01T00:00:00Z".parse().unwrap(),
            allow_reserve: false,
            is_fixture: false,
        })
        .await
        .unwrap();
    let response = send(&app, submit("fixture-download"), Body::from(json.clone())).await;
    assert_eq!(
        response.status(),
        StatusCode::ACCEPTED,
        "approved submission returns asynchronous acceptance"
    );
    let first = json_body(response).await;
    let app = router(ServerConfig::local(
        "127.0.0.1:8080".parse().unwrap(),
        dir.path().to_owned(),
    ))
    .await
    .unwrap();
    let replay = json_body(send(&app, submit("fixture-download"), Body::from(json)).await).await;
    assert_eq!(
        first["id"], replay["id"],
        "identical key is durable across router restart"
    );
    let mut changed = serde_json::to_value(envelope).unwrap();
    changed["max_bytes"] = json!(8192);
    let conflict = send(
        &app,
        submit("fixture-download"),
        Body::from(changed.to_string()),
    )
    .await;
    assert_eq!(
        conflict.status(),
        StatusCode::CONFLICT,
        "same key cannot silently change payload"
    );
    let status_url = first["status_url"].as_str().unwrap();
    let cancellation = format!("{status_url}/cancel");
    for _ in 0..2 {
        let cancelled = send(
            &app,
            request("POST", &cancellation).header("content-type", "application/json"),
            Body::from("{}"),
        )
        .await;
        assert_eq!(
            json_body(cancelled).await["status"],
            "cancelled",
            "cancel immediately and idempotently for queued jobs"
        );
    }
}

#[tokio::test]
async fn rejects_symlink_download_even_for_registry_validated_export() {
    let (dir, app, db, _ledger) = setup().await;
    let sha256 = |bytes: &[u8]| hex::encode(Sha256::digest(bytes));
    let digest = sha256(b"{}");
    let directory = dir.path().join("exports").join(&digest);
    std::fs::create_dir_all(&directory).unwrap();
    let id = Uuid::now_v7();
    db.registry()
        .insert_export(&ExportRecord {
            id,
            kind: ExportKind::Metrics,
            format: "parquet".into(),
            source_checkpoint_id: None,
            source_run_ids: Vec::new(),
            request_json: json!({}),
            status: ExportStatus::Validated,
            validation_json: Some(json!({
                "files": {
                    "manifest.json": {"sha256": digest, "bytes": 2},
                    "metrics.parquet": {"sha256": sha256(b"public"), "bytes": 6},
                    "../private": {"sha256": sha256(b"secret"), "bytes": 6}
                }
            })),
            file_path_digest: Some(digest),
            file_bytes: Some(6),
            runtime_versions_json: json!({}),
            created_at: Timestamp::now(),
            finished_at: Some(Timestamp::now()),
            reason: None,
        })
        .await
        .unwrap();
    let file = directory.join("metrics.parquet");
    let secret = dir.path().join("private");
    std::fs::write(&secret, "secret").unwrap();
    std::os::unix::fs::symlink(secret, &file).unwrap();
    let route = format!("/api/v1/exports/{id}/download");
    assert_eq!(
        send(&app, request("GET", &route), Body::empty())
            .await
            .status(),
        StatusCode::NOT_FOUND,
        "verified row cannot authorise a symlink"
    );
    std::fs::remove_file(&file).unwrap();
    std::fs::write(file, "public").unwrap();
    let published = send(&app, request("GET", &route), Body::empty()).await;
    assert_eq!(
        published.status(),
        StatusCode::OK,
        "validated regular file can be downloaded"
    );
    assert_eq!(
        to_bytes(published.into_body(), 6).await.unwrap(),
        "public",
        "download streams the validated registry file"
    );

    std::fs::write(directory.join("manifest.json"), "{}").unwrap();
    let manifest = send(
        &app,
        request("GET", &format!("{route}?member=manifest.json")),
        Body::empty(),
    )
    .await;
    assert_eq!(
        manifest.status(),
        StatusCode::OK,
        "registered manifest can be downloaded"
    );
    assert_eq!(
        to_bytes(manifest.into_body(), 2).await.unwrap(),
        "{}",
        "intact manifest bytes"
    );
    for member in ["%2e%2e%2fprivate", "config.json", "source%2fmanifest.json"] {
        let response = send(
            &app,
            request("GET", &format!("{route}?member={member}")),
            Body::empty(),
        )
        .await;
        assert_eq!(
            response.status(),
            StatusCode::NOT_FOUND,
            "reject unlisted member {member}"
        );
    }
    std::fs::write(directory.join("manifest.json"), "changed").unwrap();
    let changed = send(
        &app,
        request("GET", &format!("{route}?member=manifest.json")),
        Body::empty(),
    )
    .await;
    assert_eq!(
        changed.status(),
        StatusCode::CONFLICT,
        "an altered member size is never served"
    );
    std::fs::write(directory.join("manifest.json"), "[]").unwrap();
    let corrupted = send(
        &app,
        request("GET", &format!("{route}?member=manifest.json")),
        Body::empty(),
    )
    .await;
    assert_eq!(
        corrupted.status(),
        StatusCode::CONFLICT,
        "same-size corruption is rejected"
    );
}

#[tokio::test]
async fn reconnect_replays_only_unseen_events_from_durable_job_log() {
    let (dir, app, db, _ledger) = setup().await;
    let job = match db
        .jobs()
        .enqueue(NewJob {
            kind: JobKind::Generate,
            run_id: None,
            payload: json!({}),
            priority: 0,
            idempotency_key: None,
            max_cost_micro_eur: None,
        })
        .await
        .unwrap()
    {
        lillm_registry::EnqueueOutcome::Created(job)
        | lillm_registry::EnqueueOutcome::Existing(job) => job,
    };
    let attempt = Uuid::now_v7();
    let path = dir
        .path()
        .join("jobs")
        .join(job.id.to_string())
        .join("attempts")
        .join(attempt.to_string());
    std::fs::create_dir_all(&path).unwrap();
    let (mut writer, _) =
        JsonlLog::open(&path, &StreamId::new(job.id, attempt, StreamKind::Metrics)).unwrap();
    let clock = lillm_telemetry::jsonl::EventClock::new(Timestamp::now());
    for index in 1..=3 {
        writer
            .append(
                EventKind::ActivationSummary,
                &json!({"index":index}),
                &clock,
            )
            .unwrap();
    }
    writer.close().unwrap();
    let path = format!("/api/v1/events?job_id={}&attempt_id={attempt}", job.id);
    let response = send(
        &app,
        request("GET", &path).header("last-event-id", format!("{attempt}:2")),
        Body::empty(),
    )
    .await;
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "reconnects to original durable attempt"
    );
    let mut stream = response.into_body().into_data_stream();
    let body = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        tokio_stream::StreamExt::next(&mut stream),
    )
    .await
    .unwrap()
    .unwrap()
    .unwrap();
    let body = std::str::from_utf8(&body).unwrap();
    assert!(
        body.contains(&format!("id: {attempt}:3")),
        "first replayed record follows cursor: {body}"
    );
    assert!(
        !body.contains("\"sequence\":2"),
        "previously received record is absent"
    );
    let other = Uuid::now_v7();
    let response = send(
        &app,
        request("GET", &path).header("last-event-id", format!("{other}:2")),
        Body::empty(),
    )
    .await;
    assert_eq!(
        response.status(),
        StatusCode::CONFLICT,
        "wrong-attempt cursor must re-snapshot"
    );
    assert!(
        json_body(response).await["details"]["snapshot_url"].is_string(),
        "resync reports a REST snapshot location"
    );
}
