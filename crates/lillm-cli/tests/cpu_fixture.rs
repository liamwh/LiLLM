//! Runs the real CLI and supervisor against an isolated CPU fixture ledger.
//! Test tariff and power inputs exercise reservation and settlement, not measurement.
#![cfg(target_os = "linux")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fs::{self, File};
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::process::{Child, Stdio};
use std::time::Duration;

use assert_cmd::cargo::cargo_bin;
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
use lillm_registry::{CheckpointRecord, Db, JobRecord, JobStatus, Page, RunRecord};
use lillm_telemetry::energy::EnergySourceKind;
use lillm_telemetry::events::{EventKind, RawEvent, ValidationPayload};
use lillm_telemetry::ledger::{Ledger, NewApproval, Owner};
use lillm_train::checkpoint;
use lillm_train::config::{DeviceConfig, Limits, Precision, Seeds, TrainConfig, ValidationConfig};
use lillm_train::optim::{MatrixOptimizer, Muon, MuonScaling, OptimizerConfig};
use lillm_train::pretrain::{BatchSource, ShardSource};
use lillm_train::scheduler::Schedule;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

struct Worker(Child);

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn command(home: &Path) -> assert_cmd::Command {
    let mut command = assert_cmd::Command::new(cargo_bin!("lillm"));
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

// Independent f64 log-sum-exp on the actual frozen source and native logits.
// Segment equality masks packed neighbours; Model adds the causal mask.
fn oracle(
    home: &Path,
    run: &RunRecord,
    cp: &CheckpointRecord,
    split: Split,
    loop_count: Option<u32>,
) -> (f64, u64, u64) {
    let data_root = home
        .join("datasets")
        .join(run.dataset_id.to_string())
        .join("shards")
        .join(run.tokenizer_id.to_string())
        .join(split.name());
    let tokenizer =
        BpeTokenizer::load(home.join("tokenizers").join(run.tokenizer_id.to_string())).unwrap();
    let set = ShardSet::open(&data_root).unwrap();
    let plan = BatchConfig {
        rows: NonZeroUsize::MIN,
        sequence_len: NonZeroUsize::new(16).unwrap(),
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
    let device = Device::flex();
    let (model, _) =
        checkpoint::load_model(&home.join("checkpoints").join(&cp.path_digest), &device).unwrap();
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
    let (mut nll, mut tokens, mut bytes) = (0.0, 0, 0);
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
            nll += logits
                .iter()
                .map(|&logit| (f64::from(logit) - max).exp())
                .sum::<f64>()
                .ln()
                + max
                - f64::from(logits[usize::from(id)]);
            tokens += 1;
            bytes += tokenizer
                .token_bytes(id)
                .map_or(0, |text| text.len() as u64);
        }
    }
    (nll, tokens, bytes)
}

#[tokio::test]
async fn variable_depth_muon_and_cache_through_cli_worker() {
    exercise_training(true).await;
}

#[tokio::test]
async fn cpu_fixture_through_cli_worker() {
    exercise_training(false).await;
}

async fn exercise_training(recurrent: bool) {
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
    let mut process = std::process::Command::new(cargo_bin!("lillm"));
    let mut worker = Worker(
        process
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
        while db
            .registry()
            .list_workers(Page::default())
            .await
            .unwrap()
            .is_empty()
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
            "16",
            "--max-doc-tokens",
            "1024",
            "--max-documents",
            "1",
        ],
    );
    let data: Value = cli(
        home,
        &["data", "inspect", &dataset, "--tokenizer", &tokenizer],
    );
    let mut recipe = recipe(&data["prepared"]);
    let loop_count = if recurrent {
        configure_recurrence(&mut recipe);
        Some(2)
    } else {
        None
    };
    assert_ne!(recipe.data.dataset, recipe.validation.unwrap().data.dataset);
    let config_file = home.join("train.toml");
    fs::write(&config_file, toml::to_string_pretty(&recipe).unwrap()).unwrap();
    let path = config_file.to_str().unwrap();
    let draft: RunRecord = cli(
        home,
        &[
            "run",
            "create",
            "--config",
            path,
            "--dataset",
            &dataset,
            "--tokenizer",
            &tokenizer,
        ],
    );
    let run_id = draft.id.to_string();
    let training = job(
        home,
        &["train", "pretrain", "--config", path, "--run", &run_id],
    );
    let run: RunRecord = cli(home, &["run", "status", &run_id]);
    assert_eq!(run.status, JobStatus::Completed);
    assert_eq!(run.attempt_count, 1);
    let checkpoint = db
        .registry()
        .get_checkpoint(run.last_checkpoint_id.unwrap())
        .await
        .unwrap()
        .unwrap();
    assert!(checkpoint.verified);
    assert_eq!(checkpoint.optimizer_step, 12);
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
    assert_eq!((before.1, before.2), (after.1, after.2));
    assert!(
        after.0 < before.0,
        "same training inputs at start and finish: {before:?} -> {after:?}"
    );
    let events = attempt_events(home, &training, "metrics");
    let reported: ValidationPayload = serde_json::from_value(
        events
            .into_iter()
            .rev()
            .find(|e| e.kind == EventKind::Validation)
            .unwrap()
            .payload,
    )
    .unwrap();
    let (nll, tokens, bytes) = oracle(home, &run, &checkpoint, Split::Validation, loop_count);
    assert_eq!(
        (reported.n_valid_tokens, reported.raw_bytes),
        (tokens, Some(bytes))
    );
    let ce = nll / tokens as f64;
    assert!(
        (reported.ce_nats - ce).abs() < 1e-5,
        "independent CE {ce}: {reported:?}"
    );
    assert!(
        (reported.perplexity.unwrap() / ce.exp() - 1.0).abs() < 1e-5,
        "independent perplexity"
    );
    assert!(
        (reported.bpb.unwrap() - nll / (std::f64::consts::LN_2 * bytes as f64)).abs() < 1e-5,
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
            before.0 / before.1 as f64,
            after.0 / after.1 as f64,
            ce,
            ce.exp(),
            reported.bpb.unwrap()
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
