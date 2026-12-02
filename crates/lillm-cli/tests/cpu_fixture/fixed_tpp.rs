use std::path::Path;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use lillm_registry::{Db, RunRecord};
use lillm_train::config::TrainConfig;
use serde_json::{Value, json};
use tower::ServiceExt;
use uuid::Uuid;

use super::cli;

pub(super) async fn plan(
    app: &axum::Router,
    db: &Db,
    run: &RunRecord,
    recipe: &TrainConfig,
) -> Uuid {
    let model = db
        .registry()
        .get_model_config(&run.config_digest)
        .await
        .unwrap()
        .unwrap();
    let valid = run.summary_json.as_ref().unwrap()["progress"]["valid_tokens"]
        .as_u64()
        .unwrap();
    let validation = recipe.validation.unwrap();
    let coverage = &run.summary_json.as_ref().unwrap()["last_validation"]["report"]["raw_coverage"];
    let request = json!({
        "name": "Exact exposure",
        "objective": "Replay the fixture at its observed tokens per unique parameter",
        "allocated_cost_micro_eur": 500000,
        "selection_rule": "lowest_validation_bits_per_byte",
        "candidates": [{
            "model_config_digest": run.config_digest,
            "dataset_id": run.dataset_id,
            "tokenizer_id": run.tokenizer_id,
            "seed": run.seed.to_string(),
            "cost_cap_micro_eur": 200000
        }, {
            "model_config_digest": run.config_digest,
            "dataset_id": run.dataset_id,
            "tokenizer_id": run.tokenizer_id,
            "seed": (run.seed + 1).to_string(),
            "cost_cap_micro_eur": 200000
        }],
        "fixed_tpp": {
            "numerator": valid,
            "denominator": model.parameter_count,
            "parameter_basis": "unique_active",
            "train_shards_sha256": recipe.data.dataset,
            "validation_shards_sha256": validation.data.dataset,
            "validation_max_batches": validation.max_batches,
            "micro_batch_rows": recipe.micro_batch_rows,
        }
        , "screening": {
            "resource": {"axis": "valid_tokens", "tokenizer_sha256": recipe.data.tokenizer},
            "target": valid,
            "tolerance": 0,
            "warmup_steps": recipe.limits.max_steps,
            "stable_steps": 1,
            "validation_sha256": coverage,
            "survivors": 1,
            "tie_margin_bpb": 0.1,
            "confirmation_budget_micro_eur": 100000
        }
    });
    let post = |path| {
        Request::post(path)
            .header("origin", "http://127.0.0.1:8080")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&request).unwrap()))
            .unwrap()
    };
    let projected = send(app, post("/api/v1/experiments/dry-run"), StatusCode::OK).await;
    assert_eq!(
        projected["fixed_tpp_targets"][0]["target_valid_tokens"], valid,
        "rational ratio reproduces exact integer exposure"
    );
    assert_eq!(
        projected["fixed_tpp_targets"][0]["unique_active"], model.parameter_count,
        "dense denominator counts tied storage once"
    );
    let registered = send(app, post("/api/v1/experiments"), StatusCode::CREATED).await;
    serde_json::from_value(registered["id"].clone()).unwrap()
}

pub(super) async fn verify(
    app: &axum::Router,
    home: &Path,
    db: &Db,
    id: Uuid,
    baseline: &RunRecord,
) {
    let url = format!("/api/v1/experiments/fixed-tpp/{id}");
    let get = |path: &str| Request::get(path).body(Body::empty()).unwrap();
    let result = send(app, get(&url), StatusCode::OK).await;
    let expected = &baseline.summary_json.as_ref().unwrap()["progress"];
    assert_eq!(
        result["observation"]["valid_tokens"], expected["valid_tokens"],
        "final checkpoint matches independently committed baseline exposure"
    );
    assert_eq!(
        result["observation"]["estimated_model_flops"], expected["estimated_flops"],
        "only committed model FLOPs are reported"
    );
    assert_eq!(result["observation"]["matched"], true, "exact cap matches");
    let registry = db.registry();
    let mut checkpoint = registry
        .get_checkpoint(serde_json::from_value(result["checkpoint_id"].clone()).unwrap())
        .await
        .unwrap()
        .unwrap();
    while let Some(parent) = checkpoint.parent_checkpoint_id {
        checkpoint = registry.get_checkpoint(parent).await.unwrap().unwrap();
    }
    let early = send(
        app,
        get(&format!("{url}?checkpoint={}", checkpoint.id)),
        StatusCode::OK,
    )
    .await;
    assert_eq!(
        early["observation"]["valid_tokens"], 0,
        "pinned initial checkpoint excludes later updates"
    );
    assert_eq!(
        early["observation"]["matched"], false,
        "short exposure is unmatched"
    );
    assert!(
        early["observation"]["mean_logical_depth_per_update"].is_null(),
        "no updates means no observed depth"
    );
    let cli_result: Value = cli(home, &["experiment", "fixed-tpp", &id.to_string()]);
    assert_eq!(cli_result, result, "HTTP and CLI share the same report");
    let other = baseline.last_checkpoint_id.unwrap();
    let rejected = send(
        app,
        get(&format!("{url}?checkpoint={other}")),
        StatusCode::CONFLICT,
    )
    .await;
    assert_eq!(
        rejected["code"], "tpp_evidence",
        "a checkpoint from another run is not evidence"
    );
}

pub(super) async fn screen(
    app: &axum::Router,
    home: &Path,
    experiment: &str,
    scored: Uuid,
    missing: Uuid,
) {
    let runs = json!([{"run_id": scored}, {"run_id": missing}]);
    let route = format!("/api/v1/experiments/{experiment}/screening");
    let report = send(
        app,
        Request::post(route)
            .header("origin", "http://127.0.0.1:8080")
            .header("content-type", "application/json")
            .body(Body::from(json!({"runs": runs}).to_string()))
            .unwrap(),
        StatusCode::OK,
    )
    .await;
    let candidates = &report["candidates"];
    assert_eq!(
        candidates[0]["disposition"]["reason"], "before_horizon",
        "quality before the frozen horizon cannot eliminate a run"
    );
    assert_eq!(
        candidates[1]["disposition"]["reason"], "missing_evidence",
        "keep a queued candidate without held-out evidence"
    );
    assert!(
        candidates[0]["evaluation"]["sequence"].as_u64().unwrap() > 0,
        "eligible resource point identifies its exact event"
    );
    assert!(
        candidates[1]["checkpoint_id"].is_null(),
        "no fabricated checkpoint for an unlaunched candidate"
    );
    let plan = home.join("screening-runs.json");
    std::fs::write(&plan, runs.to_string()).unwrap();
    let from_cli: Value = cli(
        home,
        &[
            "experiment",
            "screen",
            experiment,
            "--runs",
            plan.to_str().unwrap(),
        ],
    );
    assert_eq!(
        from_cli, report,
        "CLI and API calculate the same auditable dispositions"
    );
    verify_decision(app, home, experiment, scored, missing, &report).await;
}

async fn verify_decision(
    app: &axum::Router,
    home: &Path,
    experiment: &str,
    scored: Uuid,
    missing: Uuid,
    report: &Value,
) {
    let bind = "127.0.0.1:8080".parse().unwrap();
    let mut config = lillm_server::ServerConfig::local(bind, home.to_owned());
    config.owner = Some("fixture reviewer".into());
    let owned = lillm_server::router(config).await.unwrap();
    let route = format!("/api/v1/experiments/{experiment}/screening/selections");
    let request = |decision: &Value| {
        Request::post(&route)
            .header("origin", "http://127.0.0.1:8080")
            .header("content-type", "application/json")
            .body(Body::from(decision.to_string()))
            .unwrap()
    };
    let mut decision = json!({
        "id": Uuid::now_v7(), "selected_run_id": scored,
        "runs": [{"run_id": scored, "checkpoint_id": report["candidates"][0]["checkpoint_id"]},
                 {"run_id": missing, "checkpoint_id": null}],
        "rationale": "Retain the observed validation checkpoint while acknowledging the incomplete horizon",
    });
    assert_eq!(
        send(app, request(&decision), StatusCode::FORBIDDEN).await["code"],
        "owner_required"
    );
    let mut unpinned = decision.clone();
    unpinned["runs"][0]["checkpoint_id"] = Value::Null;
    send(&owned, request(&unpinned), StatusCode::UNPROCESSABLE_ENTITY).await;
    let original_ledger: Value = cli(home, &["energy", "status"]);
    let saved = send(&owned, request(&decision), StatusCode::OK).await;
    assert_eq!(saved["owner"], "fixture reviewer");
    let observed = saved["evidence"]["screening"]["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["run_id"] == scored.to_string())
        .unwrap();
    assert_eq!(
        observed["evaluation"],
        report["candidates"][0]["evaluation"]
    );
    assert_eq!(observed["disposition"]["reason"], "before_horizon");
    assert!(
        saved["evidence"]["report_sha256"]
            .as_str()
            .is_some_and(|digest| digest.len() == 64)
    );
    let path = home.join("owner-decision.json");
    std::fs::write(&path, decision.to_string()).unwrap();
    let replay: Value = cli(
        home,
        &[
            "experiment",
            "select",
            experiment,
            path.to_str().unwrap(),
            "--owner",
            "fixture reviewer",
        ],
    );
    assert_eq!(
        replay, saved,
        "CLI and HTTP replay the same immutable owner decision"
    );
    decision["rationale"] = json!("Another reason");
    assert_eq!(
        send(&owned, request(&decision), StatusCode::CONFLICT).await["code"],
        "selection_conflict"
    );
    let history = send(
        app,
        Request::get(route).body(Body::empty()).unwrap(),
        StatusCode::OK,
    )
    .await;
    assert_eq!(history["items"], json!([saved]));
    let final_ledger: Value = cli(home, &["energy", "status"]);
    assert_eq!(
        original_ledger, final_ledger,
        "a selection cannot change electricity state"
    );
}

async fn send(app: &axum::Router, mut request: Request<Body>, status: StatusCode) -> Value {
    request
        .headers_mut()
        .insert("host", "127.0.0.1:8080".parse().unwrap());
    let response = app.clone().oneshot(request).await.unwrap();
    let actual = response.status();
    let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    assert_eq!(
        actual,
        status,
        "fixed TPP API response: {}",
        String::from_utf8_lossy(&body)
    );
    serde_json::from_slice(&body).unwrap()
}
