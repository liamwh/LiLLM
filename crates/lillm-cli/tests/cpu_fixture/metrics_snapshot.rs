use std::fs;
use std::path::Path;

use axum::body::to_bytes;
use axum::http::StatusCode;
use lillm_registry::specs::{JobEnvelope, JobSpec};
use lillm_registry::{Db, ExportStatus, JobRecord};
use lillm_server::{ServerConfig, router};
use lillm_telemetry::events::{RawEvent, StreamKind};
use lillm_telemetry::parquet_export::{ExportManifest, PARQUET_FILE_NAME, read_back};
use lillm_train::config::Sha256Digest;
use serde_json::Value;
use uuid::Uuid;

use super::{download, job};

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
}
