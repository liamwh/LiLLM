use std::path::Path;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use lillm_registry::specs::{JobEnvelope, JobSpec};
use lillm_registry::{CheckpointRecord, RunRecord};
use lillm_server::{ServerConfig, router};
use lillm_telemetry::events::{EventKind, SamplePayload, ValidationPayload};
use lillm_train::statistical::NgramCounts;
use serde_json::Value;
use tower::ServiceExt;

use super::{attempt_events, cli, command, job};

pub(super) async fn verify(home: &Path, run: &RunRecord, checkpoint: &CheckpointRecord) {
    let dataset = run.dataset_id.to_string();
    let tokenizer = run.tokenizer_id.to_string();
    let run_id = run.id.to_string();
    let fit = job(
        home,
        &[
            "statistical",
            "fit",
            "--dataset",
            &dataset,
            "--tokenizer",
            &tokenizer,
            "--order",
            "trigram",
            "--epochs",
            "12",
            "--seed",
            "9",
            "--comparator",
            &run_id,
            "--max-batches",
            "12",
            "--idempotency-key",
            "fixture-trigram",
        ],
    );
    let envelope: JobEnvelope = serde_json::from_value(fit.payload.clone()).unwrap();
    let JobSpec::StatisticalFit { model_id, .. } = envelope.spec else {
        panic!("fit must use its own supervised operation")
    };
    let id = model_id.to_string();
    let record: Value = cli(home, &["statistical", "show", &id]);
    assert_eq!(
        record["fit_job_id"],
        fit.id.to_string(),
        "model is published by the fenced fit"
    );
    assert_eq!(
        record["facts"]["valid_targets"],
        run.summary_json.as_ref().unwrap()["progress"]["valid_tokens"],
        "fit and comparator consume the same determined train prefix"
    );
    let recipe: lillm_train::config::TrainConfig = toml::from_str(&run.config_toml).unwrap();
    assert_eq!(
        record["facts"]["data"]["dataset"],
        recipe.data.dataset.to_string(),
        "fit binds the exact trained shard identity"
    );
    let digest = record["artifact_digest"].as_str().unwrap();
    let path = home.join("statistical-models").join(digest);
    let observed = NgramCounts::load(&path).unwrap();
    assert_eq!(
        observed.facts().model_id,
        model_id,
        "reloaded counts retain durable model ID"
    );
    assert_eq!(
        observed.order().n(),
        3,
        "loaded artifact uses the requested context order"
    );
    let app = router(ServerConfig::local(
        "127.0.0.1:8080".parse().unwrap(),
        home.to_owned(),
    ))
    .await
    .unwrap();
    let response = app
        .oneshot(
            Request::get(format!("/api/v1/statistical-models/{id}"))
                .header("host", "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "registry exposes the verified statistical artifact without executing it"
    );
    let view: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap();
    assert_eq!(
        view["artifact_digest"], digest,
        "HTTP and CLI refer to the same immutable count artifact"
    );

    let score = job(
        home,
        &[
            "statistical",
            "evaluate",
            &id,
            "--max-batches",
            "1",
            "--compare-checkpoint",
            &checkpoint.id.to_string(),
        ],
    );
    let events = attempt_events(home, &score, "metrics");
    let metric: ValidationPayload = serde_json::from_value(
        events
            .iter()
            .find(|row| row.kind == EventKind::Validation)
            .unwrap()
            .payload
            .clone(),
    )
    .unwrap();
    assert_eq!(metric.split, "validation", "report is on validation only");
    let evidence = &events
        .iter()
        .find(|row| row.payload["phase"] == "statistical_evaluation")
        .unwrap()
        .payload["provenance"];
    assert_eq!(
        evidence["score"]["role"], "held_out",
        "score has the registered held-out split proof"
    );
    let reference = &evidence["comparison"]["neural"];
    let native = &run.summary_json.as_ref().unwrap()["last_validation"]["report"];
    assert_eq!(
        reference["raw_coverage"], native["raw_coverage"],
        "neural comparison scored precisely the frozen validation bytes"
    );
    assert_eq!(
        reference["raw_coverage"], evidence["score"]["report"]["raw_coverage"],
        "statistical and neural support the same raw comparison"
    );
    assert!(
        (reference["cross_entropy"].as_f64().unwrap() - native["cross_entropy"].as_f64().unwrap())
            .abs()
            < 1e-6,
        "standalone comparison agrees with in-run native scoring"
    );

    let generate = || {
        let generated = job(
            home,
            &[
                "statistical",
                "generate",
                &id,
                "--prompt",
                "Once",
                "--sample",
                "--seed",
                "105",
                "--max-new-tokens",
                "8",
            ],
        );
        serde_json::from_value::<SamplePayload>(
            attempt_events(home, &generated, "samples")
                .into_iter()
                .find(|row| row.kind == EventKind::Sample)
                .unwrap()
                .payload,
        )
        .unwrap()
    };
    let first = generate();
    let second = generate();
    assert_eq!(
        first, second,
        "seeded reload reproduces the actual generated token sequence and log probabilities"
    );
    assert!(
        (1..=8).contains(&first.generated_token_ids.len()),
        "worker generates bounded real continuation tokens"
    );
    let payload = path.join("counts.lnc");
    let mut bytes = std::fs::read(&payload).unwrap();
    bytes[0] ^= 1;
    std::fs::write(payload, bytes).unwrap();
    command(home)
        .args(["statistical", "evaluate", &id, "--wait"])
        .assert()
        .failure();
}
