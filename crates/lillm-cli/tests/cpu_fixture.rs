//! Runs the real CLI and supervisor against an isolated CPU fixture ledger.
//! Test tariff and power inputs exercise reservation and settlement, not measurement.
#![cfg(target_os = "linux")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fs::{self, File};
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::time::Duration;

use assert_cmd::cargo::cargo_bin;
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use burn::prelude::{Device, Tensor};
use burn::tensor::TensorData;
use jiff::Timestamp;
use lillm_core::config::ModelConfig;
use lillm_core::model::ForwardInput;
use lillm_core::units::OptimizerStep;
use lillm_data::batching::BatchConfig;
use lillm_data::dataset::Split;
use lillm_data::shards::ShardSet;
use lillm_data::tokenizer::BpeTokenizer;
use lillm_inference::{bundle::VerifiedBundle, quantisation::QuantisedModel};
use lillm_registry::specs::{JobEnvelope, JobSpec};
use lillm_registry::{CheckpointRecord, Db, ExportRecord, JobRecord, JobStatus, Page, RunRecord};
use lillm_server::{ServerConfig, router};
use lillm_telemetry::energy::EnergySourceKind;
use lillm_telemetry::events::{
    ActivationSummaryPayload, ConvergenceState, DiagnosticLayer, EventKind, GateStatistics,
    RawEvent, RecurrenceDiagnosticsPayload, TrainStepPayload, ValidationPayload,
};
use lillm_telemetry::ledger::{Ledger, NewApproval, Owner};
use lillm_train::checkpoint;
use lillm_train::config::{
    DeviceConfig, Limits, Precision, Seeds, Sha256Digest, TrainConfig, ValidationConfig,
};
use lillm_train::optim::{MatrixOptimizer, Muon, MuonScaling, OptimizerConfig};
use lillm_train::pretrain::{BatchSource, ShardSource};
use lillm_train::scheduler::Schedule;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tower::ServiceExt;

#[path = "cpu_fixture/benchmark.rs"]
mod benchmark;
#[path = "cpu_fixture/evaluation_plans.rs"]
mod evaluation_plans;
#[path = "cpu_fixture/fixed_tpp.rs"]
mod fixed_tpp;
#[path = "cpu_fixture/goodput.rs"]
mod goodput;
#[path = "cpu_fixture/metrics_snapshot.rs"]
mod metrics_snapshot;
#[path = "cpu_fixture/post_training.rs"]
mod post_training;
#[path = "cpu_fixture/research.rs"]
mod research;
#[path = "cpu_fixture/resume.rs"]
mod resume;
#[path = "cpu_fixture/statistical.rs"]
mod statistical;
#[path = "cpu_fixture/weight_averages.rs"]
mod weight_averages;

struct Worker(Child);

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn fixture_binary() -> PathBuf {
    std::env::var_os("NEXTEST_BIN_EXE_lillm")
        .map_or_else(|| cargo_bin!("lillm").to_path_buf(), PathBuf::from)
}

async fn start_worker(home: &Path, db: &Db) -> Worker {
    let mut worker = Worker(
        std::process::Command::new(fixture_binary())
            .arg("--home")
            .arg(home)
            .args(["worker", "--device", "cpu"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(File::create(home.join("worker.stderr")).unwrap())
            .spawn()
            .unwrap(),
    );
    tokio::time::timeout(Duration::from_secs(3), async {
        while !db
            .registry()
            .list_workers(Page::default())
            .await
            .unwrap()
            .iter()
            .any(|entry| entry.identity.pid == worker.0.id())
        {
            assert!(
                worker.0.try_wait().unwrap().is_none(),
                "worker exited: {}",
                fs::read_to_string(home.join("worker.stderr")).unwrap()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("worker must register");
    worker
}

fn command(home: &Path) -> assert_cmd::Command {
    let mut command = assert_cmd::Command::new(fixture_binary());
    command
        .args(["--json", "--home"])
        .arg(home)
        .timeout(Duration::from_secs(8));
    command
}

fn cli<T: DeserializeOwned>(home: &Path, args: &[&str]) -> T {
    let output = command(home).args(args).assert().success();
    serde_json::from_slice(&output.get_output().stdout).expect("CLI output must be JSON")
}

fn job(home: &Path, args: &[&str]) -> JobRecord {
    let mut cmd = command(home);
    let result = cmd.args(args).arg("--wait").assert();
    assert!(
        result.get_output().status.success(),
        "{args:?}: {result}\nworker log:\n{}",
        fs::read_to_string(home.join("worker.stderr")).unwrap()
    );
    let record: JobRecord = serde_json::from_slice(&result.get_output().stdout).unwrap();
    assert_eq!(record.status, JobStatus::Completed);
    record
}

fn attempt_events(home: &Path, job: &JobRecord, stream: &str) -> Vec<RawEvent> {
    let result = command(home)
        .args(["job", "logs", &job.id.to_string(), "--stream", stream])
        .assert()
        .success();
    String::from_utf8_lossy(&result.get_output().stdout)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn recipe(prepared: &Value) -> TrainConfig {
    let vocab = prepared["vocab_size"].as_u64().unwrap();
    let model = ModelConfig::from_toml_str(&format!(
        "schema_version=1\nfamily=\"dense\"\n[shape]\nvocab_size={vocab}\nd_model=8\nn_layers=1\nn_q_heads=2\nn_kv_heads=1\nd_head=4\ncontext_length=16\n[shape.mlp]\nactivation=\"relu2\"\nhidden=12\n[embeddings]\ntied=true"
    )).unwrap();
    let mut optimizer = OptimizerConfig::default();
    if let MatrixOptimizer::AdamW(matrix) = &mut optimizer.matrix {
        matrix.rate.peak_lr = 0.02;
    } else {
        panic!("expected baseline AdamW");
    }
    optimizer.embedding.rate.peak_lr = 0.02;
    TrainConfig {
        model,
        data: serde_json::from_value(prepared["train"].clone()).unwrap(),
        sampling: None,
        seeds: Seeds {
            weights: 9,
            depth: 42,
            embedding_std: 0.02,
        },
        device: DeviceConfig::Cpu,
        precision: Precision::F32,
        micro_batch_rows: NonZeroU64::MIN,
        accumulate_batches: NonZeroU64::MIN,
        max_grad_norm: 1.0,
        optimizer,
        schedule: Schedule::Constant,
        ema: None,
        stress: None,
        limits: Limits {
            max_steps: OptimizerStep::new(12),
            max_valid_tokens: None,
            max_elapsed_ms: None,
        },
        log_every: NonZeroU64::MIN,
        diagnostics_every: None,
        checkpoint_every: None,
        validation: Some(ValidationConfig {
            data: serde_json::from_value(prepared["validation"].clone()).unwrap(),
            every_steps: NonZeroU64::new(12).unwrap(),
            max_batches: NonZeroU64::MIN,
            loop_count: None,
        }),
    }
}

#[derive(Debug)]
struct OracleReport {
    nll: f64,
    text_nll: f64,
    tokens: u64,
    bytes: u64,
    raw_coverage: String,
}

// Independent f64 log-sum-exp on the actual frozen source and native logits.
// Segment equality masks packed neighbours; Model adds the causal mask.
fn oracle(
    home: &Path,
    run: &RunRecord,
    cp: &CheckpointRecord,
    split: Split,
    loop_count: Option<u32>,
) -> OracleReport {
    let device = Device::flex();
    let (model, _) =
        checkpoint::load_model(&home.join("checkpoints").join(&cp.path_digest), &device).unwrap();
    oracle_model(home, run, &model, split, loop_count)
}

fn oracle_model(
    home: &Path,
    run: &RunRecord,
    model: &lillm_core::model::Model,
    split: Split,
    loop_count: Option<u32>,
) -> OracleReport {
    let data_root = home
        .join("datasets")
        .join(run.dataset_id.to_string())
        .join("shards")
        .join(run.tokenizer_id.to_string())
        .join(split.name());
    let tokenizer =
        BpeTokenizer::load(home.join("tokenizers").join(run.tokenizer_id.to_string())).unwrap();
    let set = ShardSet::open(&data_root).unwrap();
    let split_digest = hex::decode(&set.manifest().source_documents_sha256).unwrap();
    let plan = BatchConfig {
        rows: NonZeroUsize::MIN,
        sequence_len: NonZeroUsize::new(model.config().shape().context_length).unwrap(),
        seed: run.seed,
        epochs: NonZeroUsize::MIN,
    };
    let mut source = ShardSource::new(set, plan, &tokenizer).unwrap();
    let (b, _) = source.next(&source.start()).unwrap().unwrap();
    let n = b.sequence_len;
    assert_eq!(b.rows, 1);
    let attn = b
        .segment_ids
        .iter()
        .flat_map(|&q| b.segment_ids.iter().map(move |&k| q >= 0 && q == k))
        .collect();
    let device = model.device();
    let vocab = model.config().shape().vocab_size;
    let output = model
        .forward(ForwardInput {
            token_ids: Tensor::from_data(TensorData::new(b.input_ids, [1, n]), &device),
            position_ids: Tensor::from_data(TensorData::new(b.position_ids, [1, n]), &device),
            attention_mask: Tensor::from_data(TensorData::new(attn, [1, 1, n, n]), &device),
            loop_count,
        })
        .unwrap()
        .logits
        .into_data();
    let (mut nll, mut text_nll, mut tokens) = (0.0, 0.0, 0);
    let mut scored = Vec::new();
    for ((logits, id), valid) in output
        .as_slice::<f32>()
        .unwrap()
        .chunks_exact(vocab)
        .zip(b.target_ids)
        .zip(b.loss_mask)
    {
        if valid {
            let id = u16::try_from(id).unwrap();
            let max = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let token_nll = logits
                .iter()
                .map(|&logit| (f64::from(logit) - max).exp())
                .sum::<f64>()
                .ln()
                + max
                - f64::from(logits[usize::from(id)]);
            tokens += 1;
            nll += token_nll;
            if let Some(piece) = tokenizer.token_bytes(id) {
                scored.extend_from_slice(piece);
                text_nll += token_nll;
            }
        }
    }
    let raw_coverage = Sha256Digest::of(
        &[
            b"lillm-natural-target-coverage-v1".as_slice(),
            &split_digest,
            &scored,
        ]
        .concat(),
    )
    .to_string();
    OracleReport {
        nll,
        text_nll,
        tokens,
        bytes: scored.len() as u64,
        raw_coverage,
    }
}

#[tokio::test]
async fn variable_depth_muon_and_cache_through_cli_worker() {
    exercise_training(Fixture::Recurrent).await;
}

#[tokio::test]
async fn synthetic_recurrence_sweep_scores_identical_held_out_targets_through_cpu_worker() {
    exercise_training(Fixture::RecurrentSynthetic).await;
}

#[tokio::test]
async fn cpu_fixture_through_cli_worker() {
    exercise_training(Fixture::Dense).await;
}

#[tokio::test]
async fn native_exports_through_cpu_worker() {
    exercise_training(Fixture::NativeExports).await;
}

#[tokio::test]
async fn gated_norm_trains_and_reports_logical_layers_through_cpu_worker() {
    exercise_training(Fixture::GatedNorm).await;
}

#[tokio::test]
async fn widened_residual_trains_and_reports_branch_gates_through_cpu_worker() {
    exercise_training(Fixture::WidenedResidual).await;
}

#[tokio::test]
async fn widened_residual_resume_restores_branch_weights_and_optimizer() {
    exercise_training(Fixture::WidenedResidualResume).await;
}

#[tokio::test]
async fn ngram_memory_trains_and_reports_collisions_through_cpu_worker() {
    exercise_training(Fixture::Ngram).await;
}

#[tokio::test]
async fn ngram_memory_resumes_with_exact_table_and_optimizer_state() {
    exercise_training(Fixture::NgramResume).await;
}

#[tokio::test]
async fn curriculum_worker_counts_two_complete_epochs() {
    exercise_training(Fixture::Curriculum).await;
}

#[tokio::test]
async fn statistical_baseline_fits_compares_generates_and_refuses_corrupt_counts() {
    exercise_training(Fixture::Statistical).await;
}

#[tokio::test]
async fn metrics_snapshot_preserves_single_and_multi_run_jsonl() {
    exercise_training(Fixture::Metrics).await;
}

#[tokio::test]
async fn cancelled_cpu_worker_resumes_verified_periodic_checkpoint() {
    exercise_training(Fixture::Resume).await;
}
#[tokio::test]
#[ignore = "requires the pinned CPU Nix shell with ONNX Runtime and llama.cpp"]
async fn independent_runtime_exports_through_cpu_worker() {
    exercise_training(Fixture::ExternalExports).await;
}

#[derive(Clone, Copy)]
enum Fixture {
    Dense,
    Recurrent,
    RecurrentSynthetic,
    GatedNorm,
    WidenedResidual,
    WidenedResidualResume,
    Ngram,
    NgramResume,
    WeightAverages,
    Curriculum,
    Metrics,
    Statistical,
    Resume,
    PostTraining,
    NativeExports,
    ExternalExports,
}

async fn exercise_training(fixture: Fixture) {
    let recurrent = matches!(
        fixture,
        Fixture::Recurrent
            | Fixture::RecurrentSynthetic
            | Fixture::Resume
            | Fixture::GatedNorm
            | Fixture::WidenedResidual
            | Fixture::WidenedResidualResume
            | Fixture::Ngram
            | Fixture::NgramResume
    );
    let qwen = matches!(fixture, Fixture::ExternalExports);
    let post_training = matches!(fixture, Fixture::PostTraining);
    let synthetic_loop = matches!(fixture, Fixture::RecurrentSynthetic);
    let curriculum = matches!(fixture, Fixture::Curriculum);
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    let _: Value = cli(home, &["init"]);
    Ledger::activate_project(home).await.unwrap();
    let database = home.join("registry.sqlite3");
    let db = Db::open(&database).await.unwrap();
    let ledger = Ledger::open(database).await.unwrap();
    let unavailable = command(home)
        .args(["data", "download", "--source", "fixture"])
        .assert()
        .failure();
    assert!(String::from_utf8_lossy(&unavailable.get_output().stderr).contains("No fresh worker"));
    // These terms exist only under TempDir. Neither the test ledger nor this
    // configuration is a physical measurement or an owner approval.
    ledger
        .record_approval(NewApproval {
            source_kind: EnergySourceKind::ConservativeBound,
            tariff_micro_eur_per_kwh: 600_000,
            bound_watts_milli: Some(1_000_000),
            approved_by: Owner::new("isolated CLI integration test").unwrap(),
            provenance: json!({"purpose":"isolated test of the worker accounting state machine"}),
            valid_from: "2020-01-01T00:00:00Z".parse::<Timestamp>().unwrap(),
            valid_until: "2090-01-01T00:00:00Z".parse::<Timestamp>().unwrap(),
            allow_reserve: false,
            is_fixture: false,
        })
        .await
        .unwrap();
    let worker = start_worker(home, &db).await;
    let dataset = job(home, &["data", "download", "--source", "fixture"])
        .id
        .to_string();
    let tokenizer = job(
        home,
        &[
            "tokenizer",
            "train",
            "--dataset",
            &dataset,
            "--vocab-size",
            "273",
            "--profile",
            if qwen { "qwen2" } else { "lillm-default" },
        ],
    )
    .id
    .to_string();
    let encoded: Value = cli(
        home,
        &[
            "tokenizer",
            "encode",
            "--tokenizer",
            &tokenizer,
            "--text",
            "A fox.",
        ],
    );
    let ids = encoded["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let decoded: Value = cli(
        home,
        &[
            "tokenizer",
            "decode",
            "--tokenizer",
            &tokenizer,
            "--ids",
            &ids,
        ],
    );
    assert_eq!(decoded["text"], "A fox.");
    job(
        home,
        &[
            "data",
            "prepare",
            "--dataset",
            &dataset,
            "--tokenizer",
            &tokenizer,
            "--seq-len",
            if post_training || synthetic_loop {
                "192"
            } else {
                "16"
            },
            "--max-doc-tokens",
            "1024",
            "--max-documents",
            if curriculum { "3" } else { "1" },
        ],
    );
    if curriculum {
        job(
            home,
            &[
                "data",
                "prepare",
                "--dataset",
                &dataset,
                "--tokenizer",
                &tokenizer,
                "--seq-len",
                "16",
                "--max-doc-tokens",
                "1024",
                "--max-documents",
                "3",
                "--difficulty-buckets",
                "4",
            ],
        );
    }
    let data: Value = cli(
        home,
        &["data", "inspect", &dataset, "--tokenizer", &tokenizer],
    );
    let mut recipe = recipe(&data["prepared"]);
    if curriculum {
        let data: Value = cli(
            home,
            &[
                "data",
                "inspect",
                &dataset,
                "--tokenizer",
                &tokenizer,
                "--difficulty-buckets",
                "4",
            ],
        );
        let fit = &data["prepared"]["difficulty"];
        assert_eq!(
            fit["documents"], 3,
            "difficulty must only fit the eligible training prefix"
        );
        assert_eq!(
            fit["split"], "train",
            "held-out documents cannot enter difficulty fitting"
        );
        recipe.sampling = Some(lillm_train::config::SamplingConfig {
            max_epochs: NonZeroUsize::new(2),
            fixed_windows: true,
            curriculum: Some(lillm_train::config::CurriculumConfig {
                buckets: std::num::NonZeroU8::new(4).unwrap(),
                scores_sha256: serde_json::from_value(fit["sha256"].clone()).unwrap(),
                warmup_raw_targets: NonZeroU64::new(32).unwrap(),
            }),
        });
        recipe.micro_batch_rows = NonZeroU64::new(32).unwrap();
        recipe.limits.max_steps = OptimizerStep::new(8);
    }
    if post_training {
        let mut model = serde_json::to_value(&recipe.model).unwrap();
        model["shape"]["context_length"] = json!(192);
        recipe.model = ModelConfig::from_json_value(model).unwrap();
        recipe.limits.max_steps = OptimizerStep::new(2);
    }
    if qwen {
        configure_qwen(&mut recipe);
    }
    let loop_count = if recurrent {
        configure_recurrence(&mut recipe);
        Some(2)
    } else {
        None
    };
    if synthetic_loop {
        let mut model = serde_json::to_value(&recipe.model).unwrap();
        model["shape"]["context_length"] = json!(192);
        model["loop"]["max_inference_loops"] = json!(4);
        recipe.model = ModelConfig::from_json_value(model).unwrap();
        recipe.limits.max_steps = OptimizerStep::new(2);
    }
    let resume = matches!(
        fixture,
        Fixture::Resume | Fixture::WidenedResidualResume | Fixture::NgramResume
    );
    if resume {
        resume::configure(&mut recipe);
    }
    let widened = matches!(
        fixture,
        Fixture::WidenedResidual | Fixture::WidenedResidualResume
    );
    if widened || matches!(fixture, Fixture::GatedNorm) {
        let mut model = serde_json::to_value(&recipe.model).unwrap();
        if widened {
            model["residual"] = json!("gated_branches");
            model["branches"] = json!(2);
        } else {
            model["pre_norm"] = json!("gated");
        }
        model["gate_rank"] = json!(2);
        recipe.model = ModelConfig::from_json_value(model).unwrap();
        recipe.diagnostics_every = Some(NonZeroU64::MIN);
        if !widened {
            recipe.stress = Some(lillm_train::stress::StressConfig {
                lr_multiplier: 1.0,
                loss_spike_ratio: 1.5,
                window: std::num::NonZeroU16::new(8).unwrap(),
                min_loss_samples: std::num::NonZeroU16::new(3).unwrap(),
                activation_every: Some(NonZeroU64::MIN),
            });
        }
    }
    let ngram = matches!(fixture, Fixture::Ngram | Fixture::NgramResume);
    if ngram {
        let mut model = serde_json::to_value(&recipe.model).unwrap();
        model["ngram_memory"] = json!("hashed");
        model["ngram"] = json!({"orders": [2,3], "buckets": [2,2], "width": 4});
        recipe.model = ModelConfig::from_json_value(model).unwrap();
        recipe.optimizer.embedding.rate.peak_decay = 0.001;
        recipe.diagnostics_every = Some(NonZeroU64::MIN);
    }
    if matches!(fixture, Fixture::WeightAverages) {
        weight_averages::configure(&mut recipe);
    }
    assert_ne!(recipe.data.dataset, recipe.validation.unwrap().data.dataset);
    let config_file = home.join("train.toml");
    fs::write(&config_file, toml::to_string_pretty(&recipe).unwrap()).unwrap();
    let path = config_file.to_str().unwrap();
    let experiment =
        curriculum.then(|| research::curriculum_plan(home, &recipe, path, &dataset, &tokenizer));
    let mut register = vec![
        "run",
        "create",
        "--config",
        path,
        "--dataset",
        &dataset,
        "--tokenizer",
        &tokenizer,
    ];
    if let Some(experiment) = &experiment {
        register.extend(["--experiment", experiment]);
    }
    let draft: RunRecord = cli(home, &register);
    if resume {
        resume::verify(home, &db, &ledger, worker, draft, path).await;
        return;
    }
    let run_id = draft.id.to_string();
    let mut train = vec!["train", "pretrain", "--config", path, "--run", &run_id];
    if experiment.is_some() {
        train.extend(["--max-cost-eur", "0.1"]);
    }
    let training = job(home, &train);
    let run: RunRecord = cli(home, &["run", "status", &run_id]);
    assert_eq!(run.status, JobStatus::Completed);
    assert_eq!(run.attempt_count, 1);
    if curriculum {
        let summary = run.summary_json.unwrap();
        let exposure = &summary["exposure"];
        assert_eq!(
            summary["stop_reason"], "data_exhausted",
            "the epoch cap must stop this run"
        );
        assert_eq!(
            exposure["epoch"], 2,
            "two full epochs, not a fresh pass at transition"
        );
        assert_eq!(
            exposure["distinct_documents"], 3,
            "no held-out or excluded documents"
        );
        assert_eq!(
            exposure["unique_raw_targets"], exposure["eligible_raw_targets"],
            "all eligible targets visited"
        );
        assert_eq!(
            exposure["repeated_raw_targets"], exposure["unique_raw_targets"],
            "every raw target repeats exactly once"
        );
        assert_eq!(
            exposure["unique_raw_bytes"], exposure["eligible_raw_bytes"],
            "raw byte denominator is exact"
        );
        assert_eq!(
            exposure["raw_byte_exposures"],
            exposure["eligible_raw_bytes"].as_u64().unwrap() * 2,
            "two passes over the original bytes"
        );
        let observations = attempt_events(home, &training, "metrics");
        let validation = observations
            .iter()
            .rfind(|row| row.kind == EventKind::Validation)
            .unwrap();
        let payload: ValidationPayload =
            serde_json::from_value(validation.payload.clone()).unwrap();
        let observed = payload.exposure.unwrap();
        assert_eq!(
            observed.effective_token_epochs, 2.0,
            "terminal validation binds final coverage"
        );
        assert_eq!(
            observed
                .buckets
                .iter()
                .map(|bucket| bucket.documents_started)
                .sum::<u64>(),
            6,
            "realised histogram includes both passes"
        );
        return;
    }
    let checkpoint = db
        .registry()
        .get_checkpoint(run.last_checkpoint_id.unwrap())
        .await
        .unwrap()
        .unwrap();
    assert!(checkpoint.verified);
    assert_eq!(
        checkpoint.optimizer_step,
        recipe.limits.max_steps.get(),
        "checkpoint records all requested updates"
    );
    if post_training {
        research::synthetic_evaluation(home, &recipe, &checkpoint);
        post_training::verify(home, &db, &ledger, &run, &checkpoint).await;
        return;
    }
    if synthetic_loop {
        research::synthetic_evaluation(home, &recipe, &checkpoint);
        return;
    }
    if matches!(fixture, Fixture::WeightAverages) {
        weight_averages::verify(home, &db, &run, &checkpoint).await;
        return;
    }
    let initial = db
        .registry()
        .list_checkpoints(Page::default())
        .await
        .unwrap()
        .into_iter()
        .find(|cp| cp.run_id == run.id && cp.optimizer_step == 0)
        .unwrap();
    let before = oracle(home, &run, &initial, Split::Train, loop_count);
    let after = oracle(home, &run, &checkpoint, Split::Train, loop_count);
    assert_eq!((before.tokens, before.bytes), (after.tokens, after.bytes));
    assert!(
        after.nll < before.nll,
        "same training inputs at start and finish: {before:?} -> {after:?}"
    );
    let events = attempt_events(home, &training, "metrics");
    let first_update: TrainStepPayload = serde_json::from_value(
        events
            .iter()
            .find(|row| row.kind == EventKind::TrainStep)
            .unwrap()
            .payload
            .clone(),
    )
    .unwrap();
    assert_eq!(
        first_update.mfu_unavailable,
        Some(lillm_telemetry::events::MfuUnavailableReason::UnqualifiedPeak)
    );
    assert_eq!(
        first_update.estimated_mfu, None,
        "CPU must not report a GPU peak"
    );
    let measured = first_update.forward_backward_host_ms.unwrap()
        + first_update.optimizer_ms.unwrap()
        + first_update.data_ms.unwrap()
        + first_update.unclassified_step_ms.unwrap();
    let rounding_gap = first_update
        .step_wall_ms
        .unwrap()
        .checked_sub(measured)
        .unwrap();
    assert!(
        rounding_gap <= 3,
        "the only step wall gap is millisecond rounding"
    );
    if matches!(fixture, Fixture::GatedNorm | Fixture::WidenedResidual) {
        check_gates(
            &events,
            recipe.model.shape().vocab_size,
            recipe.model.branches(),
        );
    }
    if matches!(fixture, Fixture::GatedNorm) {
        let stress: Vec<lillm_telemetry::events::StressPayload> = events
            .iter()
            .filter(|event| event.kind == EventKind::Stress)
            .map(|event| serde_json::from_value(event.payload.clone()).unwrap())
            .collect();
        assert_eq!(
            stress.last().unwrap().attempted_step,
            checkpoint.optimizer_step
        );
        assert_eq!(stress[0].loss_spike, None);
        assert!(
            stress[0]
                .max_abs_activation
                .is_some_and(|value| value > 0.0)
        );
        assert!(stress[0].max_abs_logit.is_some_and(|value| value > 0.0));
        assert!(stress[0].gate_samples > 0);
        assert!(stress[0].gate_saturation_fraction.is_some());
        assert!(stress.iter().all(|probe| {
            probe.status == lillm_telemetry::events::StressStatus::Committed
                && probe.gradient_p95.is_none()
        }));
    }
    if ngram {
        check_ngram(&events);
        check_ngram_updates(home, &initial, &checkpoint);
    }
    let reported: ValidationPayload = serde_json::from_value(
        events
            .into_iter()
            .rev()
            .find(|e| e.kind == EventKind::Validation)
            .unwrap()
            .payload,
    )
    .unwrap();
    let reference = oracle(home, &run, &checkpoint, Split::Validation, loop_count);
    assert_eq!(
        (reported.n_valid_tokens, reported.raw_bytes),
        (reference.tokens, Some(reference.bytes))
    );
    assert_eq!(
        reported
            .raw_coverage
            .as_ref()
            .map(|proof| proof.sha256.as_str()),
        Some(reference.raw_coverage.as_str()),
        "coverage binds the actual scored natural bytes and frozen split"
    );
    let ce = reference.nll / reference.tokens as f64;
    assert!(
        (reported.ce_nats - ce).abs() < 1e-5,
        "independent CE {ce}: {reported:?}"
    );
    assert!(
        (reported.perplexity.unwrap() / ce.exp() - 1.0).abs() < 1e-5,
        "independent perplexity"
    );
    assert!(
        (reported.bpb.unwrap()
            - reference.text_nll / (std::f64::consts::LN_2 * reference.bytes as f64))
            .abs()
            < 1e-5,
        "independent BPB"
    );
    let checkpoint_id = checkpoint.id.to_string();
    let mut args = vec![
        "generate",
        "--checkpoint",
        &checkpoint_id,
        "--prompt",
        "A ",
        "--max-new-tokens",
        "4",
        "--temperature",
        "1.0",
        "--top-k",
        "8",
        "--seed",
        "9",
    ];
    if recurrent {
        args.extend(["--loops", "2"]);
    }
    let generation = job(home, &args);
    let frames = attempt_events(home, &generation, "samples");
    let text: String = frames
        .iter()
        .filter_map(|row| row.payload["text"].as_str())
        .collect();
    if recurrent {
        assert!(
            run.summary_json.as_ref().unwrap()["progress"]["loop_histogram"]
                .as_object()
                .unwrap()
                .len()
                >= 2,
            "training must actually vary depth"
        );
        args.push("--full-prefix");
        let reference = job(home, &args);
        assert_cache_parity(&frames, &attempt_events(home, &reference, "samples"));
    } else {
        assert!(
            !text.is_empty(),
            "the trained checkpoint must emit decoded text: {frames:?}"
        );
    }
    match fixture {
        Fixture::Statistical => {
            benchmark::verify(home, &run);
            statistical::verify(home, &run, &checkpoint).await;
        }
        Fixture::NativeExports => check_native_exports(home, &checkpoint).await,
        Fixture::ExternalExports => check_external_exports(home, &checkpoint),
        Fixture::GatedNorm | Fixture::WidenedResidual | Fixture::Ngram => {
            let (_, root) = validated_export(
                home,
                &checkpoint,
                &["model", "export", "--format", "safetensors"],
            );
            assert!(
                VerifiedBundle::open(root).is_ok(),
                "native reader reloads trained gate or memory tensors"
            );
        }
        Fixture::Metrics => {
            let app = router(ServerConfig::local(
                "127.0.0.1:8080".parse().unwrap(),
                home.to_owned(),
            ))
            .await
            .unwrap();
            let plan = fixed_tpp::plan(&app, &db, &run, &recipe).await.to_string();
            let register = [
                "run",
                "create",
                "--config",
                path,
                "--dataset",
                &dataset,
                "--tokenizer",
                &tokenizer,
                "--experiment",
                &plan,
            ];
            command(home).args(register).assert().failure();
            recipe.limits.max_valid_tokens = Some(
                serde_json::from_value(
                    run.summary_json.as_ref().unwrap()["progress"]["valid_tokens"].clone(),
                )
                .unwrap(),
            );
            fs::write(&config_file, toml::to_string_pretty(&recipe).unwrap()).unwrap();
            let second: RunRecord = cli(home, &register);
            let other = job(
                home,
                &[
                    "train",
                    "pretrain",
                    "--config",
                    path,
                    "--run",
                    &second.id.to_string(),
                ],
            );
            fixed_tpp::verify(&app, home, &db, second.id, &run).await;
            metrics_snapshot::verify(home, &db, [training, other]).await;
            recipe.seeds.weights += 1;
            fs::write(&config_file, toml::to_string_pretty(&recipe).unwrap()).unwrap();
            let unlaunched: RunRecord = cli(home, &register);
            fixed_tpp::screen(&app, home, &plan, second.id, unlaunched.id).await;
            research::energy_match_has_no_measured_cut(&app, home, &recipe, &dataset, &tokenizer)
                .await;
        }
        Fixture::Dense
        | Fixture::Recurrent
        | Fixture::RecurrentSynthetic
        | Fixture::Resume
        | Fixture::WidenedResidualResume
        | Fixture::NgramResume
        | Fixture::WeightAverages
        | Fixture::Curriculum
        | Fixture::PostTraining => {}
    }
    let status = ledger.status().await.unwrap();
    assert!(status.charged_micro_eur > 0);
    assert_eq!(
        (
            status.held_micro_eur,
            status.pending_unreconciled,
            status.locked_reserve_micro_eur
        ),
        (0, 0, 3_000_000)
    );
    #[allow(clippy::print_stderr)]
    {
        eprintln!(
            "same-batch training CE {:.6} -> {:.6}; validation CE {:.6}, PPL {:.6}, BPB {:.6}; generated {text:?}",
            before.nll / before.tokens as f64,
            after.nll / after.tokens as f64,
            ce,
            ce.exp(),
            reported.bpb.unwrap()
        );
    }
}

fn check_ngram(events: &[RawEvent]) {
    let step = events
        .iter()
        .find(|row| row.kind == EventKind::TrainStep)
        .unwrap();
    let metrics: TrainStepPayload = serde_json::from_value(step.payload.clone()).unwrap();
    let rate = |group| {
        metrics
            .lr
            .iter()
            .find(|value| value.group == group)
            .unwrap()
            .value
    };
    let wd = |group| {
        metrics
            .weight_decay
            .iter()
            .find(|value| value.group == group)
            .unwrap()
            .value
    };
    assert_eq!(rate("ngram_table").to_bits(), rate("embedding").to_bits());
    assert_eq!(wd("ngram_table"), 0.0, "table parameters must not decay");
    assert!(
        wd("embedding") > 0.0,
        "ordinary embeddings keep separate decay"
    );
    let summary = events
        .iter()
        .find(|row| row.kind == EventKind::ActivationSummary)
        .unwrap();
    let diagnostics: ActivationSummaryPayload =
        serde_json::from_value(summary.payload.clone()).unwrap();
    let report = diagnostics.ngram.unwrap();
    assert_eq!(report.sampled_positions, 16);
    assert_eq!(report.orders.len(), 2);
    for (index, table) in report.orders.iter().enumerate() {
        assert_eq!(usize::from(table.order), index + 2);
        assert_eq!(table.buckets, 2);
        let visits = table
            .bucket_hits
            .iter()
            .map(|&(bucket, hits)| {
                assert!((1..=2).contains(&bucket));
                hits
            })
            .sum::<u64>();
        assert_eq!(table.valid_hits, visits);
        assert_eq!(table.masked_hits + visits, 16);
        let occupied = table.bucket_hits.len() as u64;
        assert_eq!(table.occupied_buckets, occupied);
        assert!(
            table.distinct_ngrams > occupied,
            "tiny fixture should exercise real collisions"
        );
        assert_eq!(table.collision_keys, table.distinct_ngrams - occupied);
    }
}

fn check_ngram_updates(home: &Path, initial: &CheckpointRecord, trained: &CheckpointRecord) {
    let tensors = |checkpoint: &CheckpointRecord| {
        let path = home
            .join("checkpoints")
            .join(&checkpoint.path_digest)
            .join("model.bpk");
        burn_pack::Reader::from_file_exact(&path)
            .unwrap()
            .into_tensors()
            .unwrap()
            .into_iter()
            .filter_map(|tensor| {
                let (name, _, _, _, data) = tensor.into_parts().unwrap();
                name.starts_with("ngram.").then(|| (name, data.to_vec()))
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let before = tensors(initial);
    let after = tensors(trained);
    for name in ["ngram.bigram", "ngram.trigram", "ngram.projection"] {
        assert_ne!(before[name], after[name], "{name} did not learn");
        if name != "ngram.projection" {
            assert_eq!(
                after[name][..16],
                [0; 16],
                "row zero must stay zero after optimiser updates"
            );
        }
    }
}

fn check_gates(events: &[RawEvent], vocab: usize, branches: Option<usize>) {
    let step = events
        .iter()
        .find(|row| row.kind == EventKind::TrainStep)
        .unwrap();
    let step: TrainStepPayload = serde_json::from_value(step.payload.clone()).unwrap();
    let diagnostics = events
        .iter()
        .find(|row| row.kind == EventKind::ActivationSummary)
        .unwrap();
    let diagnostics: ActivationSummaryPayload =
        serde_json::from_value(diagnostics.payload.clone()).unwrap();
    assert_eq!(
        diagnostics.optimizer_step,
        Some(step.optimizer_step),
        "use diagnostics for the actual update"
    );
    let depth = step.loop_count.unwrap() + 2;
    let layers: Vec<DiagnosticLayer> = if let Some(branches) = branches {
        assert!(
            diagnostics.gate_summaries.is_none(),
            "widened residual replaces standalone pre-norm"
        );
        let gates = diagnostics.residual_gate_summaries.unwrap();
        for sublayer in gates.iter().flat_map(|gate| [&gate.attention, &gate.mlp]) {
            assert_eq!(sublayer.len(), branches, "sample each residual branch");
            for (index, stats) in sublayer.iter().enumerate() {
                assert_eq!(stats.branch, index, "label each branch in execution order");
                check_gate_stats(stats.read, 1.0);
                check_gate_stats(stats.write, 2.0);
            }
        }
        let recurrence = events
            .iter()
            .find(|row| row.kind == EventKind::RecurrenceDiagnostics)
            .unwrap();
        let recurrence: RecurrenceDiagnosticsPayload =
            serde_json::from_value(recurrence.payload.clone()).unwrap();
        assert_eq!(
            recurrence.state,
            Some(ConvergenceState::BranchMean),
            "convergence labels the actual collapsed state"
        );
        gates.iter().map(|gate| gate.layer).collect()
    } else {
        let gates = diagnostics.gate_summaries.unwrap();
        for stats in gates.iter().flat_map(|gate| [gate.attention, gate.mlp]) {
            check_gate_stats(stats, 1.0);
        }
        gates.iter().map(|gate| gate.layer).collect()
    };
    assert_eq!(
        layers.len(),
        depth as usize,
        "one gate record per block application"
    );
    let core_iterations: Vec<_> = layers
        .iter()
        .filter(|layer| layer.physical_block == 1)
        .map(|layer| layer.iteration)
        .collect();
    assert_eq!(
        core_iterations,
        (1..=step.loop_count.unwrap()).collect::<Vec<_>>(),
        "shared core appears once per logical iteration"
    );
    // d=8, hq=2, hkv=1, dh=4, MLP width 12, gate rank 2, context 16.
    // Independent weight sum for one block: Q+K+V+O (192), MLP (192),
    // two gated reads (64), or for K=2 two reads (128) and two writes (64).
    // Each causal matmul uses the full packed shape.
    let gate_weights = if branches.is_some() { 192 } else { 64 };
    let per_position =
        8 * vocab as u64 + u64::from(depth) * (192 + 192 + gate_weights + 2 * 16 * 8);
    assert_eq!(
        step.estimated_flops,
        Some((6 * step.processed_tokens * per_position) as f64),
        "reported FLOPs count both low-rank gate reads in each logical block"
    );
}

fn check_gate_stats(stats: GateStatistics, upper: f64) {
    assert!(
        (1..=256).contains(&stats.samples)
            && 0.0 <= stats.p05
            && stats.p05 <= stats.p50
            && stats.p50 <= stats.p95
            && stats.p95 <= upper,
        "bounded empirical distribution"
    );
    assert!(
        (0.0..=1.0).contains(&stats.saturation_fraction)
            && stats.activation_rms.is_finite()
            && stats.activation_rms > 0.0,
        "observed finite gate activity"
    );
}

fn configure_qwen(recipe: &mut TrainConfig) {
    let vocab = recipe.model.shape().vocab_size;
    recipe.model = ModelConfig::from_json_value(json!({
        "schema_version": 1, "family": "qwen-compatible",
        "shape": {
            "vocab_size": vocab, "d_model": 256, "n_layers": 2, "n_q_heads": 4,
            "n_kv_heads": 2, "d_head": 64, "context_length": 16,
            "mlp": {"activation": "swiglu", "hidden": 256}
        },
        "embeddings": {"tied": true}
    }))
    .unwrap();
    let steps = NonZeroU64::new(3).unwrap();
    recipe.limits.max_steps = OptimizerStep::new(steps.get());
    recipe.validation.as_mut().unwrap().every_steps = steps;
    if let MatrixOptimizer::AdamW(matrix) = &mut recipe.optimizer.matrix {
        matrix.rate.peak_lr = 0.002;
    }
    recipe.optimizer.embedding.rate.peak_lr = 0.002;
}

fn validated_export(
    home: &Path,
    checkpoint: &CheckpointRecord,
    args: &[&str],
) -> (ExportRecord, std::path::PathBuf) {
    let checkpoint_id = checkpoint.id.to_string();
    let args = [args, &["--checkpoint", &checkpoint_id]].concat();
    let completed = job(home, &args);
    let envelope: JobEnvelope = serde_json::from_value(completed.payload).unwrap();
    let export_id = match envelope.spec {
        JobSpec::ExportModel { export_id, .. } | JobSpec::Quantise { export_id, .. } => {
            export_id.to_string()
        }
        _ => panic!("fixture must submit a model export or PTQ"),
    };
    let record: ExportRecord = cli(home, &["model", "validate-export", "--export", &export_id]);
    assert_eq!(
        record.source_checkpoint_id,
        Some(checkpoint.id),
        "published lineage"
    );
    let digest = record.file_path_digest.as_ref().unwrap();
    let root = home.join("exports").join(digest);
    let manifest = fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(
        &Sha256Digest::of(&manifest).to_string(),
        digest,
        "publication path binds the manifest bytes"
    );
    let receipt = record.validation_json.as_ref().unwrap();
    let primary = root.join(receipt["primary"].as_str().unwrap());
    assert_eq!(
        record.file_bytes,
        Some(fs::metadata(primary).unwrap().len()),
        "registry binds the actual model file"
    );
    (record, root)
}

async fn check_native_exports(home: &Path, checkpoint: &CheckpointRecord) {
    let app = router(ServerConfig::local(
        "127.0.0.1:8080".parse().unwrap(),
        home.to_owned(),
    ))
    .await
    .unwrap();
    let (_, native) = validated_export(
        home,
        checkpoint,
        &["model", "export", "--format", "safetensors"],
    );
    assert!(
        VerifiedBundle::open(native).is_ok(),
        "native reader accepts the published canonical bundle"
    );
    for (bits, precision) in [("4", "int4"), ("8", "int8")] {
        let (record, root) = validated_export(home, checkpoint, &["quantise", "--bits", bits]);
        let source = VerifiedBundle::open(root.join("source")).unwrap();
        let packed = QuantisedModel::open(&root, &source).unwrap();
        let receipt = record.validation_json.as_ref().unwrap();
        assert_eq!(
            receipt["manifest"]["precision"], precision,
            "requested packing algorithm"
        );
        assert_eq!(
            receipt["held_out"]["split"], "test",
            "PTQ never scores on the training split"
        );
        let report = packed.manifest();
        assert!(report.baseline.text_bytes > 0, "PTQ scored real raw bytes");
        assert_eq!(
            report.baseline.text_bytes, report.quantised.text_bytes,
            "both scores share the same bytes"
        );
        assert!(
            report.quantised.bits_per_byte.is_finite(),
            "loaded packed weights produced finite quality metrics"
        );

        let config = fs::read(root.join("source/config.json")).unwrap();
        let mut weights = fs::read(root.join("packed.safetensors")).unwrap();
        for (query, expected) in [
            ("", weights.as_slice()),
            ("?member=source%2fconfig.json", config.as_slice()),
        ] {
            let response = download(&app, &record, query).await;
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "registered PTQ member {query}"
            );
            assert_eq!(
                to_bytes(response.into_body(), expected.len())
                    .await
                    .unwrap(),
                expected,
                "API serves the registered member bytes"
            );
        }
        weights[0] ^= 1;
        fs::write(root.join("packed.safetensors"), weights).unwrap();
        assert_eq!(
            download(&app, &record, "").await.status(),
            StatusCode::CONFLICT,
            "same-size corruption must fail API download"
        );
        let rejected = command(home)
            .args([
                "model",
                "validate-export",
                "--export",
                &record.id.to_string(),
            ])
            .assert()
            .failure();
        assert!(
            String::from_utf8_lossy(&rejected.get_output().stderr).contains("checksum"),
            "same-size corruption must fail CLI readback"
        );
    }
    let unsupported = command(home)
        .args([
            "model",
            "export",
            "--format",
            "gguf",
            "--checkpoint",
            &checkpoint.id.to_string(),
            "--wait",
        ])
        .assert()
        .failure();
    let job: JobRecord = serde_json::from_slice(&unsupported.get_output().stdout).unwrap();
    assert_eq!(
        job.status,
        JobStatus::Failed,
        "non-Qwen GGUF cannot complete"
    );
    let envelope: JobEnvelope = serde_json::from_value(job.payload).unwrap();
    let JobSpec::ExportModel { export_id, .. } = envelope.spec else {
        panic!("expected GGUF job payload");
    };
    let db = Db::open(home.join("registry.sqlite3")).await.unwrap();
    let record = db.registry().get_export(export_id).await.unwrap().unwrap();
    assert_eq!(
        record.status,
        lillm_registry::ExportStatus::Unsupported,
        "preserve unsupported configuration evidence"
    );
    assert!(
        record.file_path_digest.is_none(),
        "unsupported GGUF cannot reference a published artefact"
    );
    assert_eq!(
        download(&app, &record, "").await.status(),
        StatusCode::CONFLICT,
        "unsupported export cannot be downloaded"
    );
}

async fn download(
    app: &axum::Router,
    export: &ExportRecord,
    query: &str,
) -> axum::response::Response {
    app.clone()
        .oneshot(
            Request::get(format!("/api/v1/exports/{}/download{query}", export.id))
                .header("host", "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap()
}

fn check_external_exports(home: &Path, checkpoint: &CheckpointRecord) {
    let (onnx, _) = validated_export(home, checkpoint, &["model", "export", "--format", "onnx"]);
    let proof = &onnx.validation_json.unwrap()["manifest"];
    assert_eq!(
        proof["onnx_runtime"], "1.27.1",
        "pinned runtime validated the published graph"
    );
    assert!(
        proof["logits"]["max_absolute_error"].as_f64().unwrap() < 3e-5,
        "ONNX logits match native logits"
    );
    for (quantisation, precision) in [("none", "f32"), ("q8_0", "q8_0"), ("q4_k_m", "q4_k_m")] {
        let (gguf, _) = validated_export(
            home,
            checkpoint,
            &[
                "model",
                "export",
                "--format",
                "gguf",
                "--quantisation",
                quantisation,
            ],
        );
        let receipt = gguf.validation_json.unwrap();
        let proof = &receipt["manifest"];
        assert_eq!(
            proof["precision"], precision,
            "llama.cpp loaded the requested packed file"
        );
        assert!(
            proof["fp32_parity"]["max_absolute_error"].as_f64().unwrap() < 3e-5,
            "independent llama.cpp FP32 logits match native logits"
        );
    }
}

fn configure_recurrence(recipe: &mut TrainConfig) {
    let vocab = recipe.model.shape().vocab_size;
    recipe.model = ModelConfig::from_toml_str(&format!(
        "schema_version=1\nfamily=\"loop\"\n[shape]\nvocab_size={vocab}\nd_model=8\nn_layers=3\nn_q_heads=2\nn_kv_heads=1\nd_head=4\ncontext_length=16\n[shape.mlp]\nactivation=\"relu2\"\nhidden=12\n[embeddings]\ntied=true\n[loop]\nprelude_layers=1\ncore_layers=1\ncoda_layers=1\nmax_inference_loops=3\ninjection=\"reinject\"\ninjection_alpha=0.1\n[loop.variable_loops]\nmin=1\nmax=3\ndistribution=\"uniform\""
    )).unwrap();
    recipe.validation.as_mut().unwrap().loop_count = Some(2);
    recipe.optimizer.matrix = MatrixOptimizer::Muon(Muon {
        scaling: MuonScaling::RmsMatched,
        ..Muon::default()
    });
}

fn assert_cache_parity(cached: &[RawEvent], full: &[RawEvent]) {
    let scores = |events: &[RawEvent]| {
        events
            .iter()
            .filter(|row| row.payload["event"] == "token")
            .map(|row| {
                let selected = &row.payload["selected"];
                (
                    selected["token_id"].as_u64().unwrap(),
                    selected["logit"].as_f64().unwrap(),
                )
            })
            .collect::<Vec<_>>()
    };
    let cached_scores = scores(cached);
    let full_scores = scores(full);
    assert!(
        !cached_scores.is_empty(),
        "the two generation paths exercised logits"
    );
    assert_eq!(cached_scores.len(), full_scores.len());
    for ((id, a), (expected_id, b)) in cached_scores.into_iter().zip(full_scores) {
        assert_eq!(
            id, expected_id,
            "same seed and prefix produce the same sampled token"
        );
        assert!(
            (a - b).abs() <= 1e-5 + 1e-4 * b.abs(),
            "cached logit {a}, full-prefix {b}"
        );
    }
    let cached_stop = &cached.last().unwrap().payload;
    let full_stop = &full.last().unwrap().payload;
    assert_eq!(cached_stop["stop_reason"], full_stop["stop_reason"]);
    assert!(cached_stop["cache_bytes"].as_u64().unwrap() > 0);
    assert_eq!(full_stop["cache_bytes"], 0);
}
