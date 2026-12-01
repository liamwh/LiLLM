use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use burn::prelude::{Device, Tensor};
use burn::tensor::TensorData;
use burn_pack::Reader;
use lillm_core::model::{ForwardInput, Model};
use lillm_data::dataset::Split;
use lillm_data::fixtures::{PostTrainingFixture, ResponseTokens, encode_response};
use lillm_data::tokenizer::{BpeTokenizer, ChatTemplate};
use lillm_registry::specs::{DeviceSelection, JobEnvelope, JobSpec};
use lillm_registry::{CancelOutcome, CheckpointRecord, Db, JobRecord, JobStatus, Page, RunRecord};
use lillm_server::{ServerConfig, router};
use lillm_telemetry::events::{EventKind, PostTrainMetricsPayload, ResumePayload};
use lillm_telemetry::ledger::{Ledger, Owner};
use lillm_train::checkpoint::{self, Stage};
use lillm_train::optim::Group;
use lillm_train::posttrain::data::{BatchLayout, ResponseBatch, ResponseExample};
use lillm_train::posttrain::{LoraConfig, LoraTrainer, StageOptimisation};
use serde::Deserialize;
use serde_json::Value;
use tower::ServiceExt;
use uuid::Uuid;

use super::resume::{Meter, assert_packs_match};
use super::{Fixture, attempt_events, cli, exercise_training, job};

const STEPS: u64 = 4;
const COMMON: &str = "max_steps=4\ncheckpoint_every=1\n\
[optimisation.adamw]\nbeta1=0.9\nbeta2=0.95\nepsilon=1e-8\n\
[optimisation.adamw.rate]\npeak_lr=0.02\npeak_decay=0.0\n\
[schedule]\nkind='wsd'\nwarmup=2\nstable=0\ndecay=2\nstart_fraction=0.25\nend_fraction=0.5\ncurve='linear'\n";
const ADAPTER: &str = "[lora]\nrank=2\nalpha=4.0\nseed=23\ntargets=['q', 'v']\n";

#[tokio::test]
async fn sft_and_lora_branch_through_cpu_worker() {
    exercise_training(Fixture::PostTraining).await;
}

pub(super) async fn verify(
    home: &Path,
    db: &Db,
    ledger: &Ledger,
    pretrain: &RunRecord,
    base: &CheckpointRecord,
) {
    let pretrain_initial = db
        .registry()
        .list_checkpoints(Page::default())
        .await
        .unwrap()
        .into_iter()
        .find(|row| row.run_id == pretrain.id && row.optimizer_step == 0)
        .unwrap();
    let base_dir = directory(home, base);
    let device = Device::flex();
    let (unchanged, base_manifest) = checkpoint::load_model(&base_dir, &device).unwrap();
    assert_ne!(
        base_manifest.files.model,
        checkpoint::verify(&directory(home, &pretrain_initial))
            .unwrap()
            .files
            .model,
        "the selected base is the result of actual random-init pretraining"
    );
    let tokenizer = BpeTokenizer::load(
        home.join("tokenizers")
            .join(pretrain.tokenizer_id.to_string()),
    )
    .unwrap();
    let fixture = PostTrainingFixture::load().unwrap();
    let full_path = home.join("sft.toml");
    let lora_path = home.join("lora.toml");
    fs::write(&full_path, COMMON).unwrap();
    fs::write(&lora_path, format!("{COMMON}{ADAPTER}")).unwrap();
    let full_path = full_path.to_str().unwrap();
    let lora_path = lora_path.to_str().unwrap();

    let full = register(home, "sft", full_path, base.id);
    let full_job = job(
        home,
        &train_args("sft", full_path, full.id.to_string().as_str()),
    );
    let lora = register(home, "lora", lora_path, base.id);
    let app = router(ServerConfig::local(
        "127.0.0.1:8080".parse().unwrap(),
        home.to_owned(),
    ))
    .await
    .unwrap();
    let lora_job = submit_api(&app, db, &lora).await;
    let control = (&fixture, &tokenizer, &unchanged, base);
    let full_checkpoint = verify_branch(home, db, control, &full_job, Stage::Sft).await;
    let lora_checkpoint = verify_branch(home, db, control, &lora_job, Stage::Lora).await;
    let full_dir = directory(home, &full_checkpoint);
    assert_ne!(
        tensors(&full_dir.join("model.bpk")),
        tensors(&base_dir.join("model.bpk")),
        "full SFT commits different decoder weights"
    );
    let lora_dir = directory(home, &lora_checkpoint);
    verify_merge(&fixture, &tokenizer, &base_dir, &lora_dir, base);

    let first_branch = register(home, "lora", lora_path, base.id);
    verify_resume(
        home,
        db,
        ledger,
        &first_branch,
        lora_path,
        &lora_job,
        &lora_dir,
    )
    .await;

    let generated = job(
        home,
        &[
            "generate",
            "--checkpoint",
            &lora_checkpoint.id.to_string(),
            "--prompt",
            "Kit",
            "--max-new-tokens",
            "2",
        ],
    );
    assert_eq!(
        generated.status,
        JobStatus::Completed,
        "the existing generation path uses the derived merged decoder"
    );
    assert_eq!(
        get_run(db, pretrain.id).await,
        *pretrain,
        "post-training never replaces the source run head"
    );
    assert_eq!(
        checkpoint::verify(&base_dir).unwrap(),
        base_manifest,
        "all original checkpoint bytes still verify unchanged"
    );
    let energy = ledger.status().await.unwrap();
    assert!(
        energy.charged_micro_eur > 0,
        "the real worker settles fixture compute under its test approval"
    );
    assert_eq!(
        (energy.held_micro_eur, energy.pending_unreconciled),
        (0, 0),
        "no stage leaves a held or ambiguous reservation"
    );
}

fn register(home: &Path, stage: &str, path: &str, source: Uuid) -> RunRecord {
    cli(
        home,
        &[
            "run",
            "create-stage",
            "--stage",
            stage,
            "--config",
            path,
            "--checkpoint",
            &source.to_string(),
        ],
    )
}

fn train_args<'a>(stage: &'a str, path: &'a str, run: &'a str) -> [&'a str; 6] {
    ["train", stage, "--config", path, "--run", run]
}

async fn submit_api(app: &axum::Router, db: &Db, run: &RunRecord) -> JobRecord {
    let envelope = JobEnvelope::new(
        JobSpec::Lora {
            run_id: run.id,
            config_toml: run.config_toml.clone(),
            resume_checkpoint_id: None,
        },
        DeviceSelection::Cpu,
        None,
    )
    .with_idempotency_key(format!("fixture-lora-{}", run.id));
    let response = app
        .clone()
        .oneshot(
            Request::post("/api/v1/jobs")
                .header("host", "127.0.0.1:8080")
                .header("origin", "http://127.0.0.1:8080")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&envelope).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    assert_eq!(
        status,
        StatusCode::ACCEPTED,
        "API response: {}",
        String::from_utf8_lossy(&body)
    );
    let payload: Value = serde_json::from_slice(&body).unwrap();
    let id = Uuid::parse_str(payload["id"].as_str().unwrap()).unwrap();
    tokio::time::timeout(Duration::from_secs(8), async {
        loop {
            let row = db.jobs().get(id).await.unwrap().unwrap();
            if row.status.is_finished() {
                assert_eq!(row.status, JobStatus::Completed, "API job failed: {row:?}");
                return row;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("API LoRA job must execute, not remain queued")
}

async fn get_run(db: &Db, id: Uuid) -> RunRecord {
    db.registry().get_run(id).await.unwrap().unwrap()
}

async fn head(db: &Db, run: &RunRecord) -> CheckpointRecord {
    db.registry()
        .get_checkpoint(run.last_checkpoint_id.unwrap())
        .await
        .unwrap()
        .unwrap()
}

fn directory(home: &Path, checkpoint: &CheckpointRecord) -> PathBuf {
    home.join("checkpoints").join(&checkpoint.path_digest)
}

fn step_metrics(home: &Path, job: &JobRecord) -> Vec<PostTrainMetricsPayload> {
    attempt_events(home, job, "metrics")
        .into_iter()
        .filter(|row| row.kind == EventKind::PostTrainMetrics)
        .map(|row| serde_json::from_value(row.payload).unwrap())
        .collect()
}

fn metric(row: &PostTrainMetricsPayload, name: &str) -> f64 {
    row.metrics
        .iter()
        .find(|entry| entry.group == name)
        .unwrap()
        .value
}

async fn verify_branch(
    home: &Path,
    db: &Db,
    control: (
        &PostTrainingFixture,
        &BpeTokenizer,
        &Model,
        &CheckpointRecord,
    ),
    job: &JobRecord,
    stage: Stage,
) -> CheckpointRecord {
    let (fixture, tokenizer, unchanged, base) = control;
    let run = get_run(db, job.run_id.unwrap()).await;
    let checkpoint = head(db, &run).await;
    let (trained, manifest) =
        checkpoint::load_model(&directory(home, &checkpoint), &Device::flex()).unwrap();
    assert_eq!(
        (run.base_checkpoint_id, run.parent_run_id),
        (Some(base.id), Some(base.run_id)),
        "both branches name the same exact base"
    );
    assert_eq!(
        (manifest.metadata.stage, checkpoint.optimizer_step),
        (stage, STEPS),
        "the worker saved stage state at the requested step"
    );
    let summary = run.summary_json.unwrap();
    assert_eq!(
        summary["branch"]["base_manifest"], base.path_digest,
        "record the exact source digest"
    );
    assert_eq!(
        summary["branch"]["data"]["fixture_digest"],
        fixture.digest(),
        "use the committed story fixture"
    );
    assert_ne!(
        summary["branch"]["data"]["train"]["dataset"],
        summary["branch"]["data"]["validation"]["dataset"],
        "train and validation identities are separate"
    );
    assert_ne!(
        summary["branch"]["data"]["test"]["dataset"],
        summary["branch"]["data"]["validation"]["dataset"],
        "the two held-out splits are separate"
    );
    let trainable = summary["trainable_parameters"].as_u64().unwrap();
    let total = summary["total_parameters"].as_u64().unwrap();
    if stage == Stage::Sft {
        assert_eq!(
            trainable, total,
            "full SFT uses all unique decoder parameters"
        );
        assert!(
            manifest.files.adapters.is_none(),
            "full SFT saves no adapter"
        );
    } else {
        assert!(
            trainable > 0 && trainable < total,
            "LoRA trains only factors"
        );
        assert!(
            manifest.files.adapters.is_some() && manifest.merged_parameters.is_some(),
            "LoRA keeps native factors and merged decoder separate"
        );
        assert!(
            manifest
                .parameters
                .iter()
                .all(|member| member.assignment.group == Group::Adapter),
            "no base tensor can enter AdamW state"
        );
    }
    let rows = step_metrics(home, job);
    assert_eq!(rows.len(), STEPS as usize, "observe each real update");
    let train = fixture.examples(Split::Train).collect::<Vec<_>>();
    let mut trained_targets = 0;
    assert_eq!(
        rows.iter()
            .map(|row| metric(row, "lr_multiplier"))
            .collect::<Vec<_>>(),
        [0.25, 1.0, 0.75, 0.5],
        "the worker uses the specified WSD schedule instead of constant rates"
    );
    for (index, row) in rows.iter().enumerate() {
        let item = train[index % train.len()];
        let response = encode_response(tokenizer, &item.prompt, &item.chosen, 192).unwrap();
        let targets = response.loss_mask.iter().filter(|&&keep| keep).count();
        assert_eq!(
            metric(row, "response_tokens"),
            targets as f64,
            "the cursor follows frozen training rows with only assistant targets"
        );
        trained_targets += targets;
        assert!(
            metric(row, "update_l2") > 0.0,
            "the masked objective committed a non-zero step"
        );
    }
    assert_eq!(
        summary["response_tokens"], trained_targets,
        "only the training split contributes tokens"
    );
    let item = train[0];
    let expected = nll(
        unchanged,
        encode_response(tokenizer, &item.prompt, &item.chosen, 192).unwrap(),
    );
    assert_near(
        metric(&rows[0], "response_ce_nats"),
        expected.0 / expected.1 as f64,
        1e-5,
        "first masked update starts at the same unchanged base",
    );
    for (label, split) in [("validation", Split::Validation), ("test", Split::Test)] {
        for (name, model) in [("unchanged", unchanged), ("trained", &trained)] {
            let (total, tokens) = fixture
                .examples(split)
                .map(|item| {
                    nll(
                        model,
                        encode_response(tokenizer, &item.prompt, &item.chosen, 192).unwrap(),
                    )
                })
                .fold((0.0, 0), |(sum, n), (value, count)| {
                    (sum + value, n + count)
                });
            let report = &summary[name][label];
            assert_eq!(
                report["response_tokens"], tokens,
                "use every held-out assistant token and neither prompts nor padding"
            );
            assert_near(
                report["ce_nats"].as_f64().unwrap(),
                total / tokens as f64,
                1e-5,
                "held-out response NLL agrees with the independent oracle",
            );
        }
    }
    checkpoint
}

fn forward(model: &Model, ids: Vec<i32>) -> ForwardInput {
    let n = ids.len();
    let device = model.device();
    ForwardInput {
        token_ids: Tensor::from_data(TensorData::new(ids, [1, n]), &device),
        position_ids: Tensor::from_data(
            TensorData::new((0..n as i32).collect::<Vec<_>>(), [1, n]),
            &device,
        ),
        attention_mask: Tensor::from_data(
            TensorData::new(vec![true; n * n], [1, 1, n, n]),
            &device,
        ),
        loop_count: None,
    }
}

// Shift/mask comes from the independently implemented data fixture encoder.
// Compute sum NLL in f64 from full decoder logits, one unpadded row at a time.
fn nll(model: &Model, row: ResponseTokens) -> (f64, u64) {
    let logits = model
        .forward(forward(model, row.input_ids))
        .unwrap()
        .logits
        .into_data();
    let vocab = model.config().shape().vocab_size;
    logits
        .as_slice::<f32>()
        .unwrap()
        .chunks_exact(vocab)
        .zip(row.target_ids)
        .zip(row.loss_mask)
        .filter(|(_, keep)| *keep)
        .fold((0.0, 0), |(nll, count), ((logits, target), _)| {
            let max = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let sum = logits
                .iter()
                .map(|&x| (f64::from(x) - max).exp())
                .sum::<f64>();
            (
                nll + max + sum.ln() - f64::from(logits[target as usize]),
                count + 1,
            )
        })
}

fn assert_near(actual: f64, expected: f64, tolerance: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: got {actual}, expected {expected}"
    );
}

fn tensors(path: &Path) -> BTreeMap<String, Vec<u8>> {
    Reader::from_file_exact(path)
        .unwrap()
        .into_tensors()
        .unwrap()
        .into_iter()
        .map(|tensor| {
            let (name, _, _, _, bytes) = tensor.into_parts().unwrap();
            (name, bytes.to_vec())
        })
        .collect()
}

fn f32_values(bytes: &[u8]) -> Vec<f64> {
    let (words, tail) = bytes.as_chunks::<4>();
    assert!(
        tail.is_empty(),
        "Burnpack FP32 records contain whole floats"
    );
    words
        .iter()
        .map(|&word| f64::from(f32::from_le_bytes(word)))
        .collect()
}

fn verify_merge(
    fixture: &PostTrainingFixture,
    tokenizer: &BpeTokenizer,
    base_dir: &Path,
    lora_dir: &Path,
    source: &CheckpointRecord,
) {
    let frozen = tensors(&base_dir.join("model.bpk"));
    let merged = tensors(&lora_dir.join("model.bpk"));
    let adapters = tensors(&lora_dir.join("adapters.bpk"));
    assert_eq!(
        frozen.keys().collect::<Vec<_>>(),
        merged.keys().collect::<Vec<_>>(),
        "the merged decoder retains its normal tensor inventory"
    );
    assert_eq!(
        adapters.len(),
        4,
        "only the Q/V A/B factor pairs are stored separately"
    );
    for (name, original) in frozen {
        let projection = match name.as_str() {
            "blocks.0.attn_q" => "q",
            "blocks.0.attn_v" => "v",
            _ => {
                assert_eq!(
                    original, merged[&name],
                    "non-target {name} is bitwise unchanged"
                );
                continue;
            }
        };
        let a = f32_values(&adapters[&format!("blocks.0.{projection}.a")]);
        let b = f32_values(&adapters[&format!("blocks.0.{projection}.b")]);
        let original = f32_values(&original);
        let adjusted = f32_values(&merged[&name]);
        let (inputs, rank) = (8, 2);
        assert!(
            b.iter().any(|&value| value != 0.0),
            "the initially zero B factor learns for {projection}"
        );
        for (index, (&w, &actual)) in original.iter().zip(&adjusted).enumerate() {
            let (out, input) = (index / inputs, index % inputs);
            let delta = (0..rank)
                .map(|k| b[out * rank + k] * a[k * inputs + input])
                .sum::<f64>();
            assert_near(actual, w + 2.0 * delta, 2e-6, &name);
        }
    }

    #[derive(Deserialize)]
    struct AdapterRecipe {
        lora: LoraConfig,
        optimisation: StageOptimisation,
    }
    let recipe: AdapterRecipe = toml::from_str(&format!("{COMMON}{ADAPTER}")).unwrap();
    let device = Device::flex();
    let (base, _) = checkpoint::load_model(base_dir, &device.clone().autodiff()).unwrap();
    let (decoder, _) = checkpoint::load_model(lora_dir, &device).unwrap();
    let config = recipe.lora;
    let digest = source.path_digest.parse().unwrap();
    let trainer = LoraTrainer::new(base, digest, config, recipe.optimisation).unwrap();
    let (trainer, _, _) = trainer.restore_native::<Value>(lora_dir).unwrap();
    let item = fixture.examples(Split::Validation).next().unwrap();
    let example = ResponseExample::from_chat(
        tokenizer,
        ChatTemplate::Lillm,
        &item.prompt,
        &item.chosen,
        192,
    )
    .unwrap();
    let batch = ResponseBatch::new(
        &[example],
        BatchLayout {
            pad: tokenizer.pad_id(),
            vocab: tokenizer.vocab_size(),
            context: 192,
        },
        &device,
    )
    .unwrap();
    let adapter_logits = trainer.logits(&batch).unwrap().into_data();
    let input = encode_response(tokenizer, &item.prompt, &item.chosen, 192)
        .unwrap()
        .input_ids;
    let merged_logits = decoder
        .forward(forward(&decoder, input))
        .unwrap()
        .logits
        .into_data();
    let (adapted, merged) = (
        adapter_logits.as_slice::<f32>().unwrap(),
        merged_logits.as_slice::<f32>().unwrap(),
    );
    assert_eq!(
        adapted.len(),
        merged.len(),
        "both readers score the same token positions"
    );
    for (&actual, &expected) in adapted.iter().zip(merged) {
        assert_near(
            f64::from(actual),
            f64::from(expected),
            2e-5,
            "independent unmerged and merged forward paths",
        );
    }
}

async fn verify_resume(
    home: &Path,
    db: &Db,
    ledger: &Ledger,
    run: &RunRecord,
    path: &str,
    continuous: &JobRecord,
    continuous_dir: &Path,
) {
    let (mut meter, approval) = Meter::activate(home, ledger).await;
    let queued: JobRecord = cli(home, &train_args("lora", path, &run.id.to_string()));
    // The pre-funded permit restores the base. Five further permits allow
    // two control evaluations, the initial save, one update, and its save.
    for _ in 0..5 {
        meter.grant_next(ledger, queued.id).await;
    }
    let at_checkpoint = tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let current = get_run(db, run.id).await;
            if current.last_checkpoint_id.is_some() {
                let record = head(db, &current).await;
                if record.optimizer_step > 0 {
                    break record;
                }
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("LoRA must publish a noninitial resumable checkpoint");
    assert_eq!(
        (at_checkpoint.kind.as_str(), at_checkpoint.optimizer_step),
        ("periodic", 1),
        "the meter stopped work immediately after a nonterminal save"
    );
    let cancelled: CancelOutcome = cli(home, &["job", "cancel", &queued.id.to_string()]);
    assert_eq!(
        cancelled,
        CancelOutcome::Requested,
        "stop the live child through the CLI"
    );
    let stopped = meter.settle(db, queued.id).await;
    assert_eq!(
        stopped.status,
        JobStatus::Cancelled,
        "the supervisor settles the cancelled job"
    );
    assert_eq!(
        head(db, &get_run(db, run.id).await).await.id,
        at_checkpoint.id,
        "no new head after cancellation"
    );
    ledger
        .revoke_approval(
            approval,
            "fixture meter finished",
            Owner::new("isolated CLI integration test").unwrap(),
        )
        .await
        .unwrap();
    let resumed = job(home, &["run", "resume", &run.id.to_string()]);
    let complete = get_run(db, run.id).await;
    assert_eq!(
        (complete.attempt_count, complete.status),
        (2, JobStatus::Completed),
        "resume is a new successful attempt on the same branch"
    );
    let receipt: ResumePayload = serde_json::from_value(
        attempt_events(home, &resumed, "metrics")
            .into_iter()
            .find(|row| row.kind == EventKind::Resume)
            .unwrap()
            .payload,
    )
    .unwrap();
    assert_eq!(
        (receipt.from_checkpoint_id, receipt.optimizer_step),
        (at_checkpoint.id, 1),
        "resume explicitly uses the fenced periodic state"
    );
    let combined = step_metrics(home, &stopped)
        .into_iter()
        .chain(step_metrics(home, &resumed))
        .collect::<Vec<_>>();
    assert_eq!(
        combined,
        step_metrics(home, continuous),
        "exact data cursor, WSD, response loss and updates after resume"
    );
    let replayed = directory(home, &head(db, &complete).await);
    for file in ["adapters.bpk", "optimizer.bpk", "model.bpk"] {
        assert_packs_match(&continuous_dir.join(file), &replayed.join(file));
    }
    let expected: Value =
        serde_json::from_slice(&fs::read(continuous_dir.join("state.json")).unwrap()).unwrap();
    let actual: Value =
        serde_json::from_slice(&fs::read(replayed.join("state.json")).unwrap()).unwrap();
    assert_eq!(
        actual, expected,
        "resume persists the same terminal objective-specific cursor and frozen-base identity"
    );
}
