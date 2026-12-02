use std::path::Path;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use lillm_core::config::ModelConfig;
use lillm_core::units::OptimizerStep;

use lillm_registry::{CheckpointRecord, ExperimentRecord, RunRecord};
use lillm_train::config::TrainConfig;
use serde_json::{Value, json};
use tower::ServiceExt;

use super::{attempt_events, cli, command, job};

pub(super) fn curriculum_plan(
    home: &Path,
    candidate: &TrainConfig,
    recipe_path: &str,
    dataset: &str,
    tokenizer: &str,
) -> String {
    let mut baseline = candidate.clone();
    baseline.sampling.as_mut().unwrap().curriculum = None;
    let baseline = toml::to_string_pretty(&baseline).unwrap();
    let candidate_text = std::fs::read_to_string(recipe_path).unwrap();
    let request = |candidate_text: String| {
        let arm = |recipe_toml: String| {
            json!({
                "model_config_digest": candidate.model.digest(), "dataset_id": dataset,
                "tokenizer_id": tokenizer, "seed": candidate.seeds.weights.to_string(),
                "cost_cap_micro_eur": 100000, "recipe_toml": recipe_toml,
            })
        };
        json!({
            "name": "Fixture order-only ablation", "objective": "Compare shuffled and difficulty order without changing a window",
            "allocated_cost_micro_eur": 200000, "selection_rule": "lowest_validation_bits_per_byte",
            "protocol": {"kind": "curriculum"}, "candidates": [arm(baseline.clone()), arm(candidate_text)],
        })
    };
    let plan = home.join("experiment.json");
    let path = plan.to_str().unwrap();
    let mut drift = candidate.clone();
    drift.optimizer.embedding.rate.peak_lr *= 2.0;
    std::fs::write(
        &plan,
        request(toml::to_string_pretty(&drift).unwrap()).to_string(),
    )
    .unwrap();
    let refused = command(home)
        .args(["experiment", "create", path, "--dry-run"])
        .assert()
        .failure();
    assert!(String::from_utf8_lossy(&refused.get_output().stderr).contains("control field"));
    std::fs::write(&plan, request(candidate_text).to_string()).unwrap();
    let projection: Value = cli(home, &["experiment", "create", path, "--dry-run"]);
    assert_eq!(projection["protocol"]["kind"], "curriculum");
    let registered: ExperimentRecord = cli(home, &["experiment", "create", path]);
    assert_eq!(
        registered.config_json["candidates"][0]["recipe_toml"],
        baseline
    );
    registered.id.to_string()
}

pub(super) async fn energy_match_has_no_measured_cut(
    app: &axum::Router,
    home: &Path,
    recipe: &TrainConfig,
    dataset: &str,
    tokenizer: &str,
) {
    let mut baseline = recipe.clone();
    baseline.limits.max_steps = OptimizerStep::new(1);
    baseline.validation.as_mut().unwrap().every_steps = std::num::NonZeroU64::MIN;
    let mut dense = serde_json::to_value(&baseline.model).unwrap();
    dense["shape"]["n_layers"] = json!(4);
    baseline.model = ModelConfig::from_json_value(dense.clone()).unwrap();

    let mut candidate = baseline.clone();
    dense["family"] = json!("loop");
    dense["loop"] = json!({
        "prelude_layers":1,"core_layers":2,"coda_layers":1,"train_loops":3,
        "max_inference_loops":4,"injection":"none"
    });
    candidate.model = ModelConfig::from_json_value(dense).unwrap();
    candidate.validation.as_mut().unwrap().loop_count = Some(3);

    let inputs = [baseline, candidate].map(|recipe| {
        (
            recipe.model.digest(),
            toml::to_string_pretty(&recipe).unwrap(),
            recipe.seeds.weights,
        )
    });
    let candidates: Vec<_> = inputs
        .iter()
        .map(|(model, recipe, seed)| {
            json!({
                "model_config_digest": model, "dataset_id": dataset, "tokenizer_id": tokenizer,
                "seed": seed.to_string(), "recipe_toml": recipe, "cost_cap_micro_eur": 80000,
            })
        })
        .collect();
    let plan = json!({
        "name": "Fixture terminal comparison", "objective":"Do not treat conservative charges as measured energy",
        "allocated_cost_micro_eur":160000, "selection_rule":"lowest_validation_bits_per_byte",
        "protocol":{"kind":"recurrence_energy_matched","target_wall_joules":200,"tolerance_joules":20},
        "candidates":candidates,
    });
    let path = home.join("energy-plan.json");
    std::fs::write(&path, plan.to_string()).unwrap();
    let plan: ExperimentRecord = cli(home, &["experiment", "create", path.to_str().unwrap()]);
    let id = plan.id.to_string();
    let runs = inputs.each_ref().map(|(digest, recipe, _)| {
        let file = home.join(format!("{digest}.toml"));
        std::fs::write(&file, recipe).unwrap();
        let path = file.to_str().unwrap();
        let run: RunRecord = cli(
            home,
            &[
                "run",
                "create",
                "--config",
                path,
                "--dataset",
                dataset,
                "--tokenizer",
                tokenizer,
                "--experiment",
                &id,
            ],
        );
        job(
            home,
            &[
                "train",
                "pretrain",
                "--config",
                path,
                "--run",
                &run.id.to_string(),
                "--max-cost-eur",
                "0.08",
            ],
        );
        let updated: RunRecord = cli(home, &["run", "status", &run.id.to_string()]);
        updated
    });
    let query = json!({"baseline":runs[0].id,"candidate":runs[1].id,
        "baseline_checkpoint":runs[0].last_checkpoint_id,"candidate_checkpoint":runs[1].last_checkpoint_id});
    let response = app
        .clone()
        .oneshot(
            Request::post(format!("/api/v1/experiments/{id}/energy-match"))
                .header("host", "127.0.0.1:8080")
                .header("origin", "http://127.0.0.1:8080")
                .header("content-type", "application/json")
                .body(Body::from(query.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "an unavailable energy match is a successful evidence read"
    );
    let data: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap();
    assert_eq!(
        data["outcome"],
        json!({"status":"unmatched","reason":"no_settled_wall_measurement"}),
        "verified bounds and equal submitted caps are not measured energy"
    );
    assert_eq!(
        data["arms"][0]["unique_parameters"], data["arms"][1]["unique_parameters"],
        "same count still distinguishes the energy comparison"
    );
    assert_eq!(
        data["arms"][1]["logical_validation_depth"], 8,
        "recurrence reuses physical blocks"
    );
    assert!(
        data["arms"]
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row["wall"].is_null() && row["validation_bpb"].is_number()),
        "real validation evidence remains visible when energy evidence is absent"
    );
    let path = home.join("energy-arms.json");
    std::fs::write(&path, query.to_string()).unwrap();
    let local: Value = cli(
        home,
        &["experiment", "energy-match", &id, path.to_str().unwrap()],
    );
    assert_eq!(data, local, "HTTP and CLI replay the same pinned report");
}

pub(super) fn synthetic_evaluation(
    home: &Path,
    recipe: &TrainConfig,
    checkpoint: &CheckpointRecord,
) {
    let validation = recipe.validation.unwrap();
    let held = validation.data;
    let loop_config = validation
        .loop_count
        .map_or_else(String::new, |depth| format!("loop_count = {depth}\n"));
    let depths_config = if validation.loop_count.is_some() {
        "loop_counts = [1, 2, 3, 4]\n"
    } else {
        ""
    };
    let file = home.join("synthetic.toml");
    std::fs::write(&file, format!(
        "device = {{ kind = 'cpu' }}\nsplit = 'validation'\nmax_batches = 1\nmicro_batch_rows = 1\n{loop_config}[data]\ndataset = '{}'\ntokenizer = '{}'\n[synthetic]\n{depths_config}max_new_tokens = 3\n",
        held.dataset, held.tokenizer,
    )).unwrap();
    let evaluation = job(
        home,
        &[
            "eval",
            "--checkpoint",
            &checkpoint.id.to_string(),
            "--config",
            file.to_str().unwrap(),
        ],
    );
    let events = attempt_events(home, &evaluation, "metrics");
    let proof = |name| {
        &events
            .iter()
            .find(|row| row.payload["phase"] == name)
            .unwrap()
            .payload["provenance"]
    };
    let sweep = proof("synthetic_evaluation_completed");
    assert_eq!(sweep["checkpoint_id"], checkpoint.id.to_string());
    assert_eq!(sweep["split"], "held_out");
    assert_eq!(sweep["depths"][0]["quality"]["overall"]["examples"], 12);
    assert_eq!(sweep["baseline"]["overall"]["examples"], 12);
    assert!(
        sweep["depths"][0]["compute"]["forward_calls"]
            .as_u64()
            .unwrap()
            >= 12
    );
    let corpus = proof("corpus_depth_sweep_completed");
    assert_eq!(corpus["checkpoint_id"], checkpoint.id.to_string());
    assert!(
        corpus["depths"][0]["report"]["bits_per_byte"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert!(corpus["depths"][0]["report"]["raw_coverage"].is_string());
    if validation.loop_count.is_some() {
        let synthetic_depths = sweep["depths"].as_array().unwrap();
        let corpus_depths = corpus["depths"].as_array().unwrap();
        assert_eq!(
            synthetic_depths.len(),
            4,
            "every configured depth has a synthetic result"
        );
        assert_eq!(
            corpus_depths.len(),
            4,
            "every configured depth has a held-out corpus score"
        );
        for (index, (tasks, corpus)) in synthetic_depths.iter().zip(corpus_depths).enumerate() {
            assert_eq!(
                tasks["loop_count"],
                index + 1,
                "synthetic rows are ordered by depth"
            );
            let report = &corpus["report"];
            assert_eq!(
                report["loop_count"], tasks["loop_count"],
                "the same depths were evaluated"
            );
            assert_eq!(
                report["raw_coverage"], corpus_depths[0]["report"]["raw_coverage"],
                "all depths cover the same held-out bytes"
            );
            assert_eq!(
                tasks["quality"]["overall"]["examples"], 12,
                "depth cannot change the denominator"
            );
        }
        assert_eq!(
            synthetic_depths[3]["trained_depth_support"], "beyond_observed_maximum",
            "an inference-only depth is identified"
        );
        assert_eq!(
            sweep["trained_depth"]["optimizer_steps"], checkpoint.optimizer_step,
            "depth provenance belongs to the actual evaluated checkpoint"
        );
    }
}
