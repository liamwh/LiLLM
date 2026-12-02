use std::fs;
use std::path::Path;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use lillm_registry::JobRecord;
use lillm_server::{ServerConfig, router};
use serde_json::{Value, json};
use tower::ServiceExt;

use super::{cli, command, job};

pub(super) async fn freeze(home: &Path, checkpoint: uuid::Uuid, protocol: Value) -> Value {
    let bind = "127.0.0.1:8080".parse().unwrap();
    let app = router(ServerConfig::local(bind, home.to_owned()))
        .await
        .unwrap();
    let before: Value = cli(home, &["energy", "status"]);
    let jobs_before: Value = cli(home, &["job", "list"]);
    let mut input = json!({
        "name": "Common validation at one native checkpoint",
        "objective": "Score only the same frozen held-out prefix",
        "checkpoint_id": checkpoint, "allocated_cost_micro_eur": 300000,
        "evaluation_cost_cap_micro_eur": 40000, "protocol": protocol,
    });
    let post = |path, input: &Value| {
        Request::post(path)
            .header("host", "127.0.0.1:8080")
            .header("origin", "http://127.0.0.1:8080")
            .header("content-type", "application/json")
            .body(Body::from(input.to_string()))
            .unwrap()
    };
    input["allocated_cost_micro_eur"] = json!(1);
    let response = app
        .clone()
        .oneshot(post("/api/v1/experiments/evaluation-plans/dry-run", &input))
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        StatusCode::CONFLICT,
        "frozen job caps must fit the declared allocation"
    );
    input["allocated_cost_micro_eur"] = json!(300000);
    let response = app
        .clone()
        .oneshot(post("/api/v1/experiments/evaluation-plans/dry-run", &input))
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "the exact source can be previewed"
    );
    let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    let preview: Value = serde_json::from_slice(&body).unwrap();
    let preview_id = preview["id"].as_str().unwrap();
    command(home)
        .args(["experiment", "evaluation-plan", preview_id])
        .assert()
        .failure();
    reject(home, &preview["jobs"][0]["envelope"], "exact envelope");
    let saved: Value = if input["protocol"]["kind"] == "statistical_baseline" {
        let response = app
            .clone()
            .oneshot(post("/api/v1/experiments/evaluation-plans", &input))
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            StatusCode::CREATED,
            "HTTP freezes the approved draft without submitting work"
        );
        serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap()
    } else {
        let input_file = home.join("evaluation-plan.json");
        fs::write(&input_file, input.to_string()).unwrap();
        cli(
            home,
            &[
                "experiment",
                "evaluation-create",
                input_file.to_str().unwrap(),
            ],
        )
    };
    let id = saved["id"].as_str().unwrap();
    assert_eq!(
        saved["validation"], preview["validation"],
        "preview and freeze pin the same held-out inputs"
    );
    assert_eq!(
        saved["source"]["checkpoint_id"],
        checkpoint.to_string(),
        "freeze pins the requested anchor"
    );
    let response = app
        .oneshot(
            Request::get(format!("/api/v1/experiments/evaluation-plans/{id}"))
                .header("host", "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "the frozen plan is addressable by version ID"
    );
    let read: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap();
    assert_eq!(
        saved, read,
        "HTTP replays the exact CLI plan and job idempotency keys"
    );
    let local: Value = cli(home, &["experiment", "evaluation-plan", id]);
    assert_eq!(saved, local, "CLI reads the same frozen representation");
    let mut repriced = saved["jobs"][0]["envelope"].clone();
    repriced["max_cost_micro_eur"] = json!(40001);
    reject(home, &repriced, "exact envelope");
    if input["protocol"]["kind"] == "statistical_baseline" {
        reject(
            home,
            &saved["jobs"][1]["envelope"],
            "Complete the matching statistical fit",
        );
    }
    let ledger: Value = cli(home, &["energy", "status"]);
    let jobs: Value = cli(home, &["job", "list"]);
    assert_eq!(before, ledger, "freezing a plan cannot hold electricity");
    assert_eq!(jobs_before, jobs, "freezing a plan cannot submit any jobs");
    saved
}

pub(super) fn submit(home: &Path, plan: &Value, index: usize) -> JobRecord {
    let file = home.join("planned-envelope.json");
    fs::write(&file, plan["jobs"][index]["envelope"].to_string()).unwrap();
    job(home, &["submit", file.to_str().unwrap()])
}

fn reject(home: &Path, envelope: &Value, message: &str) {
    let file = home.join("refused-envelope.json");
    fs::write(&file, envelope.to_string()).unwrap();
    let refusal = command(home)
        .args(["submit", file.to_str().unwrap()])
        .assert()
        .failure();
    assert!(
        String::from_utf8_lossy(&refusal.get_output().stderr).contains(message),
        "invalid proposal must fail for the requested reason: {refusal}"
    );
}
