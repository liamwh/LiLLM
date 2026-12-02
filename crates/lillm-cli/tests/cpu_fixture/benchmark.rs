use std::num::NonZeroU8;
use std::path::Path;

use lillm_core::units::OptimizerStep;
use lillm_registry::RunRecord;
use lillm_telemetry::events::{EventKind, TrainStepPayload};
use lillm_train::benchmark::BenchmarkRecipe;
use lillm_train::config::TrainConfig;
use serde_json::Value;

use super::{attempt_events, cli, command, job};

pub(super) fn verify(home: &Path, baseline: &RunRecord) {
    let mut training: TrainConfig = toml::from_str(&baseline.config_toml).unwrap();
    training.validation = None;
    training.limits.max_steps = OptimizerStep::new(4);
    let mut recipe = BenchmarkRecipe {
        dataset_id: baseline.dataset_id,
        tokenizer_id: baseline.tokenizer_id,
        warmup_steps: NonZeroU8::new(2).unwrap(),
        measured_steps: NonZeroU8::new(2).unwrap(),
        training,
    };
    let path = home.join("bench.toml");
    let cli_path = path.to_str().unwrap();
    let report_job = ["benchmark", "--config", cli_path];
    std::fs::write(&path, toml::to_string_pretty(&recipe).unwrap()).unwrap();
    let plan: Value = cli(home, &[&report_job[..], &["--dry-run"]].concat());
    assert_eq!(
        plan["warmup_steps"], 2,
        "dry run parses the benchmark recipe, not a stand-alone training recipe"
    );
    let measured = job(home, &report_job);
    let events = attempt_events(home, &measured, "metrics");
    let evidence = &events
        .iter()
        .find(|row| row.payload["phase"] == "benchmark_measured")
        .unwrap()
        .payload["provenance"];
    let mut steps = events
        .iter()
        .filter(|row| row.kind == EventKind::TrainStep)
        .map(|row| serde_json::from_value::<TrainStepPayload>(row.payload.clone()).unwrap());
    let mut all = 0;
    let mut timed = 0;
    for row in &mut steps {
        all += row.valid_tokens;
        if row.optimizer_step > 2 {
            timed += row.valid_tokens;
        }
    }
    let count = &evidence["measurement"]["valid_tokens"];
    assert_eq!(count, timed, "timed token count excludes warmup work");
    assert!(all > timed, "warmup ran two real productive updates");
    assert_eq!(
        evidence["measurement"]["steps"], 2,
        "only the post-warmup updates are measured"
    );
    assert!(
        evidence["valid_tokens_per_second"].as_f64().unwrap() > 0.0,
        "timed CPU throughput is measured"
    );
    assert!(
        evidence["measured_window_wall_joules"].is_null(),
        "whole-job energy cannot be prorated into the window"
    );
    assert!(
        evidence["peak_vram_bytes"].is_null(),
        "CPU fixture does not establish GPU memory"
    );
    assert!(
        std::fs::read_dir(home).unwrap().all(|entry| !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".benchmark-")),
        "benchmark does not leave private checkpoints behind"
    );

    recipe.training.limits.max_steps = OptimizerStep::new(5);
    std::fs::write(&path, toml::to_string_pretty(&recipe).unwrap()).unwrap();
    command(home).args(report_job).assert().failure();

    let qualify = job(
        home,
        &[
            "qualify",
            "--suite",
            "forward",
            "--suite",
            "backward",
            "--suite",
            "stability",
            "--suite",
            "checkpoint",
            "--run",
            &baseline.id.to_string(),
        ],
    );
    let events = attempt_events(home, &qualify, "metrics");
    let reports: Vec<_> = events
        .iter()
        .filter(|row| row.payload["phase"] == "qualification_passed")
        .map(|row| &row.payload["provenance"]["result"])
        .collect();
    assert_eq!(
        reports.len(),
        4,
        "every requested numerical or restore gate must execute"
    );
    assert_eq!(
        reports[1]["elements"], 9,
        "each logit gradient is checked, including the masked row"
    );
    assert_eq!(
        reports[2]["name"], "extreme_masked_ce",
        "stability exercises a separate large-logit fixture"
    );
    assert_eq!(
        reports[3]["checkpoint_id"],
        baseline.last_checkpoint_id.unwrap().to_string(),
        "qualification reloads the actual training head"
    );
    assert_eq!(
        reports[3]["valid_tokens"],
        baseline.summary_json.as_ref().unwrap()["progress"]["valid_tokens"],
        "loaded state restores exact progress"
    );
    command(home)
        .args(["qualify", "--suite", "checkpoint"])
        .assert()
        .failure();
}
