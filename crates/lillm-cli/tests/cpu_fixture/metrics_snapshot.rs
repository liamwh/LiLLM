use std::fs;
use std::path::Path;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use lillm_registry::specs::{JobEnvelope, JobSpec};
use lillm_registry::{Db, ExportStatus, JobRecord};
use lillm_server::{ServerConfig, router};
use lillm_telemetry::events::{EventKind, RawEvent, StreamId, StreamKind, TrainStepPayload};
use lillm_telemetry::jsonl::{EventClock, JsonlLog};
use lillm_telemetry::ledger::{EntryReason, Ledger, Page};
use lillm_telemetry::parquet_export::{ExportManifest, PARQUET_FILE_NAME, read_back};
use lillm_train::config::Sha256Digest;
use serde_json::Value;
use tower::ServiceExt;
use uuid::Uuid;

use super::{cli, download, job};

pub(super) async fn verify(home: &Path, db: &Db, jobs: [JobRecord; 2]) {
    let runs = jobs.each_ref().map(|job| job.run_id.unwrap());
    let configured = ServerConfig::local("127.0.0.1:8080".parse().unwrap(), home.to_owned());
    let app = router(configured).await.unwrap();
    let sources = jobs.map(|job| {
        let run = job.run_id.unwrap();
        let attempt = job.result_json.unwrap()["attempt_id"]
            .as_str()
            .unwrap()
            .parse::<Uuid>()
            .unwrap();
        let directory = home
            .join("runs")
            .join(run.to_string())
            .join("attempts")
            .join(attempt.to_string());
        StreamKind::ALL
            .into_iter()
            .filter_map(|stream| {
                let path = directory.join(stream.file_name());
                match fs::read(&path) {
                    Ok(bytes) => Some((run, attempt, stream, path, bytes)),
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                    Err(error) => panic!("reading fixture stream: {error}"),
                }
            })
            .collect::<Vec<_>>()
    });
    for (selector, count) in [(vec!["--run", &runs[0].to_string()], 1), (vec!["--all"], 2)] {
        let completed = job(home, &[&["metrics", "export"][..], &selector].concat());
        let envelope: JobEnvelope = serde_json::from_value(completed.payload).unwrap();
        let JobSpec::ExportMetrics { export_id, run_ids } = envelope.spec else {
            panic!("expected a metrics job");
        };
        let record = db.registry().get_export(export_id).await.unwrap().unwrap();
        assert_eq!(
            record.status,
            ExportStatus::Validated,
            "read-back precedes publication"
        );
        assert_eq!(
            record.source_run_ids, run_ids,
            "registry preserves the admitted IDs"
        );
        let digest = record.file_path_digest.as_ref().unwrap();
        let root = home.join("exports").join(digest);
        let manifest_bytes = fs::read(root.join("manifest.json")).unwrap();
        assert_eq!(
            &Sha256Digest::of(&manifest_bytes).to_string(),
            digest,
            "manifest identity matches its location"
        );
        let manifest: ExportManifest = serde_json::from_slice(&manifest_bytes).unwrap();
        assert_eq!(
            manifest.export_id, export_id,
            "manifest belongs to the completed export"
        );
        let expected = sources[..count].iter().flatten().collect::<Vec<_>>();
        assert_eq!(
            manifest.sources.len(),
            expected.len(),
            "every canonical snapshot stream is listed"
        );
        for (run, attempt, kind, path, bytes) in expected {
            let source = manifest
                .sources
                .iter()
                .find(|source| {
                    source.run_id == *run && source.attempt_id == *attempt && source.stream == *kind
                })
                .unwrap();
            let last: RawEvent = serde_json::from_slice(
                bytes
                    .split(|&byte| byte == b'\n')
                    .rfind(|line| !line.is_empty())
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                source.inclusive_watermark, last.sequence,
                "snapshot reaches the committed head"
            );
            assert!(
                fs::read(path).unwrap() == *bytes,
                "export does not mutate {path:?}"
            );
        }
        let parquet = root.join(PARQUET_FILE_NAME);
        let read = read_back(&parquet).unwrap();
        assert_eq!(
            read.rows as u64, manifest.rows,
            "independent reader sees every published row"
        );
        assert!(
            read.rows >= 12 * count,
            "actual optimiser updates appear in the export"
        );
        let response = download(&app, &record, "").await;
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "API streams the validated Parquet file"
        );
        let expected = fs::read(parquet).unwrap();
        assert_eq!(
            to_bytes(response.into_body(), expected.len())
                .await
                .unwrap(),
            expected,
            "API returns the exact validated bytes"
        );
        let response = download(&app, &record, "?member=manifest.json").await;
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "the paired manifest is downloadable"
        );
        let decoded: Value = serde_json::from_slice(
            &to_bytes(response.into_body(), manifest_bytes.len())
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            decoded["rows"], manifest.rows,
            "API manifest exposes the snapshot row count"
        );
    }
    check_matched_quality(&app, home, db, runs).await;
}

async fn comparison(app: &axum::Router, runs: [Uuid; 2], query: &str) -> Value {
    let response = app
        .clone()
        .oneshot(
            Request::get(format!(
                "/api/v1/experiments/matched-quality?baseline={}&candidate={}&{query}",
                runs[0], runs[1]
            ))
            .header("host", "127.0.0.1:8080")
            .body(Body::empty())
            .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    assert_eq!(
        status,
        StatusCode::OK,
        "comparison response: {}",
        String::from_utf8_lossy(&body)
    );
    serde_json::from_slice(&body).unwrap()
}

async fn check_matched_quality(app: &axum::Router, home: &Path, db: &Db, runs: [Uuid; 2]) {
    let report = comparison(app, runs, "threshold_bpb=10").await;
    let ledger = Ledger::open(home.join("registry.sqlite3")).await.unwrap();
    let booked = ledger
        .history(Page {
            after: 0,
            limit: 1000,
        })
        .await
        .unwrap();
    let mut checkpoints = [Uuid::nil(); 2];
    for (index, id) in runs.into_iter().enumerate() {
        let run = db.registry().get_run(id).await.unwrap().unwrap();
        let checkpoint = db
            .registry()
            .get_checkpoint(run.last_checkpoint_id.unwrap())
            .await
            .unwrap()
            .unwrap();
        let attempt = checkpoint.attempt_id;
        let stream = StreamId::new(id, attempt, StreamKind::Metrics);
        let directory = home
            .join("runs")
            .join(id.to_string())
            .join("attempts")
            .join(attempt.to_string());
        let bytes = fs::read(stream.path_in(&directory)).unwrap();
        let watermark = checkpoint.metrics_json["metrics_sequence"]
            .as_u64()
            .unwrap();
        let mut prefix = 0;
        let mut tokens = 0;
        let mut flops = 0.0;
        let mut reached = None;
        for line in bytes.split_inclusive(|&byte| byte == b'\n') {
            let event: RawEvent = serde_json::from_slice(line).unwrap();
            if event.sequence > watermark {
                break;
            }
            prefix += line.len();
            if reached.is_some() {
                continue;
            }
            match event.kind {
                EventKind::TrainStep => {
                    let step: TrainStepPayload = serde_json::from_value(event.payload).unwrap();
                    tokens += step.valid_tokens;
                    flops += step.estimated_flops.unwrap();
                }
                EventKind::Validation
                    if event.payload["bpb"].as_f64().is_some_and(|q| q <= 10.0) =>
                {
                    reached = Some((event.sequence, event.payload, Sha256Digest::of(line)));
                }
                _ => {}
            }
        }
        let (sequence, mut validation, event_digest) = reached.unwrap();
        let arm = if index == 0 { "baseline" } else { "candidate" };
        assert_eq!(
            report["axes"][0][arm]["value"].as_f64(),
            Some(tokens as f64)
        );
        assert_eq!(report["axes"][0][arm]["reached"]["sequence"], sequence);
        assert_eq!(report["axes"][2][arm]["value"].as_f64(), Some(flops));
        assert_eq!(
            report["sources"][index]["streams"][0]["inclusive_watermark"],
            watermark
        );
        assert_eq!(
            report["sources"][index]["streams"][0]["prefix_sha256"],
            Sha256Digest::of(&bytes[..prefix]).to_string()
        );
        let receipt = &report["sources"][index]["streams"][0]["validation_receipts"][0];
        assert_eq!(
            receipt["event_sha256"],
            event_digest.to_string(),
            "aligned resource receipt binds the exact persisted validation line"
        );
        assert_eq!(
            receipt["sequence"], sequence,
            "the receipt and crossing identify the same event"
        );
        let charge_id: Uuid = serde_json::from_value(receipt["charge_entry_id"].clone()).unwrap();
        let reservation: Uuid = serde_json::from_value(receipt["reservation_id"].clone()).unwrap();
        let through = booked
            .iter()
            .find(|row| row.id == charge_id)
            .unwrap()
            .sequence;
        let (joules, cost) = booked
            .iter()
            .filter(|row| {
                row.reservation_id == Some(reservation)
                    && row.sequence <= through
                    && row.reason == EntryReason::Charge
            })
            .fold((0, 0), |(j, e), row| {
                (j + row.energy_joules.unwrap(), e + row.cost_micro_eur)
            });
        assert_eq!(
            receipt["conservative_wall_joules"], joules,
            "sum exact simulated bound charges through the receipt, never shutdown spend"
        );
        assert_eq!(
            receipt["conservative_cost_micro_eur"], cost,
            "booked cost reconciles without interpolation"
        );
        assert_eq!(
            report["axes"][3][arm]["value"].as_f64(),
            Some(joules as f64),
            "charged joules at the exact validation boundary"
        );
        assert_eq!(
            report["axes"][4][arm]["value"].as_f64(),
            Some(cost as f64),
            "cost at the exact validation boundary"
        );
        let elapsed = receipt["active_elapsed_ms"].as_u64().unwrap();
        assert!(elapsed > 0, "supervisor recorded a positive active window");
        assert_eq!(
            report["axes"][1][arm]["value"].as_f64(),
            Some(elapsed as f64),
            "the ratio uses supervised active time, not the child timestamp"
        );
        assert_eq!(
            report["sources"][index]["conservative_bound"]["watts_milli"], 1_000_000,
            "test-only policy is labelled a conservative bound"
        );
        assert_eq!(
            fs::read(stream.path_in(&directory)).unwrap(),
            bytes,
            "comparison does not rewrite telemetry"
        );
        checkpoints[index] = checkpoint.id;
        if index == 1 {
            // Simulate a durable log record that arrived after the chosen
            // checkpoint. It is not part of this comparison's source prefix.
            validation["bpb"] = serde_json::json!(0.0);
            let (mut log, _) = JsonlLog::open(&directory, &stream).unwrap();
            log.append(
                EventKind::Validation,
                &validation,
                &EventClock::new(jiff::Timestamp::now()),
            )
            .unwrap();
            log.close().unwrap();
        }
    }
    assert_eq!(report["axes"][0]["efficiency_gain"].as_f64(), Some(1.0));
    for axis in [1, 3, 4] {
        let baseline = report["axes"][axis]["baseline"]["value"].as_f64().unwrap();
        let candidate = report["axes"][axis]["candidate"]["value"].as_f64().unwrap();
        assert_eq!(
            report["axes"][axis]["efficiency_gain"].as_f64(),
            Some(baseline / candidate),
            "ratio uses equal-source charged values"
        );
    }
    let pinned = format!(
        "baseline_head={}&candidate_head={}",
        checkpoints[0], checkpoints[1]
    );
    let replay = comparison(app, runs, &format!("{pinned}&threshold_bpb=10")).await;
    assert_eq!(
        replay, report,
        "later log bytes leave sealed comparison evidence unchanged"
    );
    let from_cli: Value = cli(
        home,
        &[
            "experiment",
            "compare",
            "--baseline",
            &runs[0].to_string(),
            "--candidate",
            &runs[1].to_string(),
            "--baseline-head",
            &checkpoints[0].to_string(),
            "--candidate-head",
            &checkpoints[1].to_string(),
            "--threshold-bpb",
            "10",
        ],
    );
    assert_eq!(
        from_cli, report,
        "CLI and API read the same pinned evidence"
    );
    let censored = comparison(app, runs, &format!("{pinned}&threshold_bpb=0")).await;
    assert_eq!(
        censored["axes"][0]["candidate"]["reason"], "threshold_not_reached",
        "noncheckpointed validation must not create a crossing"
    );
    let linear = comparison(app, runs, &format!("{pinned}&threshold_bpb=10&rule=linear")).await;
    assert_eq!(
        linear["axes"][0]["baseline"]["reason"], "missing_bracket",
        "a first recorded evaluation can establish an upper bound but not an interpolation"
    );
}
