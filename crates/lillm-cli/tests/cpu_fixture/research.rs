use std::path::Path;

use lillm_registry::{CheckpointRecord, ExperimentRecord};
use lillm_train::config::TrainConfig;
use serde_json::{Value, json};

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
