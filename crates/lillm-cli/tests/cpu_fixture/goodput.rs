use std::fs;
use std::path::Path;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use lillm_registry::CheckpointRecord;
use lillm_server::{ServerConfig, router};
use serde_json::{Value, json};
use tower::ServiceExt;

use super::cli;

pub(super) async fn verify_resume(
    home: &Path,
    before: &CheckpointRecord,
    after: &CheckpointRecord,
) {
    let run_id = after.run_id.to_string();
    let report: Value = cli(home, &["run", "goodput", &run_id]);
    let response = router(ServerConfig::local(
        "127.0.0.1:8080".parse().unwrap(),
        home.to_owned(),
    ))
    .await
    .unwrap()
    .oneshot(
        Request::get(format!("/api/v1/runs/{run_id}/goodput"))
            .header("host", "127.0.0.1:8080")
            .body(Body::empty())
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let api: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 64 * 1024).await.unwrap()).unwrap();
    assert_eq!(report, api, "both entrypoints report the same sealed run");
    assert_eq!(report["checkpoint_id"], json!(after.id));
    assert_eq!(
        report["timed_reservations"], 2,
        "count the cancelled and resumed jobs"
    );

    let state = |checkpoint: &CheckpointRecord| -> Value {
        let path = home
            .join("checkpoints")
            .join(&checkpoint.path_digest)
            .join("state.json");
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    };
    let prior = state(before);
    let final_state = state(after);
    let training = &final_state["progress"]["timing"];
    let timing = &report["timing"];
    assert_eq!(
        report["valid_tokens"],
        final_state["progress"]["valid_tokens"]
    );
    assert_eq!(timing["measured_from_step"], 0);
    for key in ["forward_backward_ns", "optimizer_ns", "data_ns"] {
        let elapsed = timing[key].as_u64().unwrap();
        assert_eq!(
            timing[key], training[key],
            "{key} comes from committed training progress"
        );
        assert!(
            elapsed > prior["progress"]["timing"][key].as_u64().unwrap(),
            "{key} must accumulate across resume"
        );
    }
    for key in ["startup_recovery_ns", "checkpoint_ns"] {
        assert!(
            timing[key].as_u64().unwrap()
                > before.metrics_json["goodput_timing"][key].as_u64().unwrap(),
            "{key} must include the first attempt and the new interval"
        );
    }
    assert!(timing["validation_ns"].as_u64().unwrap() > 0);
    let classified = [
        "forward_backward_ns",
        "optimizer_ns",
        "data_ns",
        "averaging_ns",
        "validation_ns",
        "startup_recovery_ns",
        "checkpoint_ns",
        "discarded_ns",
    ]
    .into_iter()
    .map(|key| timing[key].as_u64().unwrap())
    .sum::<u64>();
    let active = report["active_ns"].as_u64().unwrap();
    let productive =
        timing["forward_backward_ns"].as_u64().unwrap() + timing["optimizer_ns"].as_u64().unwrap();
    assert_eq!(report["classified_ns"], classified);
    assert_eq!(report["unclassified_ns"], active - classified);
    assert_eq!(
        report["goodput"].as_f64(),
        Some(productive as f64 / active as f64)
    );
    assert_eq!(report["mfu"]["reason"], "unqualified_peak");
}
