//! Real, bounded Flex CPU updates and native recovery.
#![allow(clippy::unwrap_used)]

use std::num::NonZeroU64;
use std::path::Path;

use approx::assert_relative_eq;
use burn::module::{Module, ModuleVisitor, Param};
use burn::prelude::{Device, Tensor};
use lillm_core::config::ModelConfig;
use lillm_core::model::Model;
use lillm_core::units::OptimizerStep;
use lillm_data::units::TokenCount;
use lillm_train::checkpoint::{self, CheckpointKind, Lineage, Published};
use lillm_train::config::{
    DataIdentity, DeviceConfig, Limits, Precision, Seeds, Sha256Digest, TrainConfig,
    ValidationConfig,
};
use lillm_train::optim::{Group, MatrixOptimizer, Muon, MuonScaling, OptimizerConfig};
use lillm_train::pretrain::{
    Batch, BatchSource, CallbackError, Control, Event, Hooks, NoValidation, Operation, Progress,
    SourceError, StopReason, Trainer, Validation,
};
use lillm_train::scheduler::{Decay, Phase, Schedule};
use uuid::Uuid;

fn n(v: u64) -> NonZeroU64 {
    NonZeroU64::new(v).unwrap()
}
fn s(v: u64) -> OptimizerStep {
    OptimizerStep::new(v)
}

fn arch(recurrent: bool) -> ModelConfig {
    let (family, extra) = if recurrent {
        (
            "loop",
            "[loop]\nprelude_layers=1\ncore_layers=1\ncoda_layers=1\nmax_inference_loops=3\ninjection=\"reinject\"\ninjection_alpha=0.1\ninjection_learned=true\n[loop.variable_loops]\nmin=1\nmax=3\ndistribution=\"uniform\"\n",
        )
    } else {
        ("dense", "")
    };
    ModelConfig::from_toml_str(&format!("schema_version=1\nfamily=\"{family}\"\n[shape]\nvocab_size=263\nd_model=8\nn_layers={}\nn_q_heads=2\nn_kv_heads=1\nd_head=4\ncontext_length=4\n[shape.mlp]\nhidden=12\n{extra}", if recurrent {3} else {1})).unwrap()
}

fn identity(name: &[u8]) -> DataIdentity {
    DataIdentity {
        dataset: Sha256Digest::of(name),
        tokenizer: Sha256Digest::of(b"byte ids and seven special IDs"),
    }
}

fn config(recurrent: bool, steps: u64) -> TrainConfig {
    TrainConfig {
        model: arch(recurrent),
        data: identity(b"train"),
        sampling: None,
        seeds: Seeds {
            weights: 9,
            depth: 42,
            embedding_std: 0.02,
        },
        device: DeviceConfig::Cpu,
        precision: Precision::F32,
        micro_batch_rows: n(2),
        accumulate_batches: n(1),
        max_grad_norm: 1.0,
        optimizer: OptimizerConfig::default(),
        schedule: Schedule::Constant,
        ema: None,
        stress: None,
        limits: Limits {
            max_steps: s(steps),
            max_valid_tokens: None,
            max_elapsed_ms: None,
        },
        log_every: n(1),
        diagnostics_every: None,
        checkpoint_every: None,
        validation: None,
    }
}

fn lineage() -> Lineage {
    Lineage {
        run_id: Uuid::now_v7(),
        job_id: Uuid::now_v7(),
        attempt: 1,
        parent: None,
    }
}

fn batch(text: &[u8]) -> Batch {
    assert!(
        (1..=3).contains(&text.len()),
        "fixture text must fit its context"
    );
    let mut input_ids = vec![257];
    input_ids.extend(text.iter().map(|&x| i32::from(x)));
    let mut targets: Vec<_> = text.iter().map(|&x| i32::from(x)).collect();
    targets.push(258);
    let length = input_ids.len();
    input_ids.resize(4, 256);
    targets.resize(4, -1);
    Batch {
        rows: 1,
        sequence_len: 4,
        input_ids,
        target_ids: targets,
        position_ids: (0..4)
            .map(|i| if i < length { i as i32 } else { 0 })
            .collect(),
        loss_mask: (0..4).map(|i| i < length).collect(),
        segment_ids: (0..4).map(|i| if i < length { 0 } else { -1 }).collect(),
        byte_lengths: Some((0..4).map(|i| u32::from(i < text.len())).collect()),
    }
}

#[derive(Clone)]
struct Fixture {
    identity: DataIdentity,
    batches: Vec<Batch>,
    repeats: usize,
    reject: Option<usize>,
}

impl Fixture {
    fn new(name: &[u8], batches: Vec<Batch>, repeats: usize) -> Self {
        Self {
            identity: identity(name),
            batches,
            repeats,
            reject: None,
        }
    }
}

impl BatchSource for Fixture {
    type Cursor = usize;
    fn identity(&self) -> DataIdentity {
        self.identity
    }
    fn validate_cursor(&self, cursor: &usize) -> Result<(), SourceError> {
        if *cursor > self.batches.len() * self.repeats || self.reject == Some(*cursor) {
            return Err(std::io::Error::other("cursor outside frozen fixture").into());
        }
        Ok(())
    }
    fn next(&mut self, cursor: &usize) -> Result<Option<(Batch, usize)>, SourceError> {
        self.validate_cursor(cursor)?;
        Ok((*cursor < self.batches.len() * self.repeats).then(|| {
            (
                self.batches[*cursor % self.batches.len()].clone(),
                cursor + 1,
            )
        }))
    }
}

#[derive(Default)]
struct Log {
    stop_at_batch: Option<usize>,
    batches: usize,
    loss: Vec<f64>,
    partial: Vec<bool>,
    depths: Vec<Option<u32>>,
    rates: Vec<Phase>,
    checkpoints: Vec<Published>,
}

impl Hooks for Log {
    fn authorize(&mut self, op: Operation, _: &Progress) -> Result<Control, CallbackError> {
        if op == Operation::TrainBatch {
            self.batches += 1;
            if self.stop_at_batch == Some(self.batches) {
                return Ok(Control::Stop(StopReason::Cancelled));
            }
        }
        Ok(Control::Continue)
    }
    fn report(&mut self, event: Event<'_>) -> Result<(), CallbackError> {
        match event {
            Event::Step { report, .. } => {
                self.loss.push(report.cross_entropy);
                self.partial.push(report.partial);
                self.depths.push(report.loop_count);
                self.rates.push(report.rate.phase);
            }
            Event::Checkpoint(checkpoint) => self.checkpoints.push(checkpoint.clone()),
            Event::Validation { .. } | Event::Stress { .. } => (),
        }
        Ok(())
    }
}

fn weights(model: &Model) -> Vec<f32> {
    #[derive(Default)]
    struct Weights(Vec<f32>);
    impl ModuleVisitor for Weights {
        fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
            self.0
                .extend_from_slice(parameter.val().into_data().as_slice::<f32>().unwrap());
        }
    }
    let mut visitor = Weights::default();
    model.visit(&mut visitor);
    visitor.0
}

fn run_plain(
    trainer: &mut Trainer<usize>,
    source: &mut Fixture,
    root: &Path,
    log: &mut Log,
) -> lillm_train::pretrain::Outcome {
    trainer
        .run(source, None::<Validation<'_, NoValidation>>, root, log)
        .unwrap()
}

#[test]
fn dense_learns_fixture_and_reports_held_out_coverage() {
    let mut cfg = config(false, 40);
    let lr = 0.03;
    if let MatrixOptimizer::AdamW(opt) = &mut cfg.optimizer.matrix {
        opt.rate.peak_lr = lr;
    }
    cfg.optimizer.embedding.rate.peak_lr = lr;
    cfg.optimizer.scale.rate.peak_lr = 0.005;
    cfg.validation = Some(ValidationConfig {
        data: identity(b"validation"),
        every_steps: n(20),
        max_batches: n(2),
        loop_count: None,
    });
    let root = tempfile::tempdir().unwrap();
    let mut training = Fixture::new(b"train", vec![batch(b"hi!")], 40);
    let mut held_out = Fixture::new(b"validation", vec![batch(b"ho!")], 1);
    let mut log = Log::default();
    let mut trainer = Trainer::new(cfg, lineage(), &training, 0, &mut log).unwrap();
    let outcome = trainer
        .run(
            &mut training,
            Some(Validation {
                source: &mut held_out,
                start: &0,
            }),
            root.path(),
            &mut log,
        )
        .unwrap();
    let last = *log.loss.last().unwrap();
    assert!(
        last < log.loss[0] * 0.2 && last < 0.25,
        "fixture should overfit, got {} -> {last}",
        log.loss[0]
    );
    assert_eq!(
        outcome.reason,
        StopReason::StepLimit,
        "limit should stop exactly after configured updates"
    );
    let report = outcome.last_validation.unwrap().report;
    assert_eq!(
        report.raw_bytes,
        Some(3),
        "BOS predicts the first raw byte while EOS has no raw bytes"
    );
    assert_eq!(
        report.valid_tokens.get(),
        4,
        "held-out CE also includes predicted EOS"
    );
    assert!(
        report.bits_per_byte.unwrap().is_finite(),
        "held-out BPB should have its own finite denominator"
    );
    assert!(
        log.checkpoints
            .iter()
            .any(|c| c.manifest.metadata.kind == CheckpointKind::Best),
        "best checkpoint was not saved"
    );
    assert_eq!(
        outcome
            .checkpoint
            .path
            .file_name()
            .unwrap()
            .to_string_lossy(),
        outcome.checkpoint.digest.to_string(),
        "published path must bind manifest bytes"
    );
    let (reloaded, saved) =
        checkpoint::load_model(&outcome.checkpoint.path, &Device::flex()).unwrap();
    assert_eq!(
        weights(&reloaded),
        weights(trainer.model()),
        "checkpoint model must contain the final weights exactly"
    );
    let token_table = saved
        .parameters
        .iter()
        .find(|p| p.assignment.name == "token_embd")
        .unwrap();
    assert_eq!(
        token_table.assignment.aliases,
        ["output"],
        "tied head is an alias, not a second tensor"
    );
}

#[test]
fn dense_adamw_resume_replays_uncommitted_microbatch_exactly() {
    let cfg = config(false, 5);
    assert!(matches!(cfg.optimizer.matrix, MatrixOptimizer::AdamW(_)));
    assert_resume_parity(cfg);
}

#[test]
fn delayed_ema_resume_replays_side_state_and_keeps_raw_weights_separate() {
    let mut cfg = config(false, 5);
    cfg.ema = Some(lillm_train::averaging::EmaConfig {
        start: lillm_train::averaging::EmaStart::Steps { step: s(1) },
        decay: lillm_train::averaging::EmaDecay::ValidTokens { half_life: 9.0 },
    });
    assert_resume_parity(cfg);
}

#[test]
fn variable_depth_resume_replays_uncommitted_microbatch_exactly() {
    let mut cfg = config(true, 5);
    cfg.optimizer.matrix = MatrixOptimizer::Muon(Muon {
        scaling: MuonScaling::RmsMatched,
        ..Muon::default()
    });
    assert_resume_parity(cfg);
}

#[test]
fn gated_norm_native_checkpoint_updates_both_projections_and_resumes_exactly() {
    for recurrent in [false, true] {
        let mut cfg = config(recurrent, 5);
        let mut architecture = serde_json::to_value(&cfg.model).unwrap();
        architecture["pre_norm"] = "gated".into();
        architecture["gate_rank"] = 2.into();
        cfg.model = ModelConfig::from_json_value(architecture).unwrap();
        cfg.optimizer.matrix = MatrixOptimizer::Muon(Muon::default());
        assert_resume_parity(cfg);
    }
}

fn assert_resume_parity(mut cfg: TrainConfig) {
    cfg.accumulate_batches = n(2);
    cfg.schedule = Schedule::Wsd {
        warmup: s(2),
        stable: s(1),
        decay: s(2),
        start_fraction: 0.2,
        end_fraction: 0.1,
        curve: Decay::Linear,
    };
    cfg.checkpoint_every = Some(n(2));
    let root = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(b"train", vec![batch(b"ab"), batch(b"b")], 5);
    let mut uninterrupted = Log::default();
    let mut trainer =
        Trainer::new(cfg.clone(), lineage(), &fixture, 0, &mut uninterrupted).unwrap();
    let gate_initial = cfg.model.gate_rank().map(|_| weights(trainer.model()));
    let complete = run_plain(
        &mut trainer,
        &mut fixture.clone(),
        root.path(),
        &mut uninterrupted,
    );
    if let Some(initial) = gate_initial {
        let model = trainer.model();
        let trained = weights(model);
        let mut start = 0;
        for param in model.parameter_paths() {
            let end = start + param.numel.get() as usize;
            if param.path.contains("_norm_gate.") {
                assert_ne!(initial[start..end], trained[start..end], "{}", param.path);
                let member = complete
                    .checkpoint
                    .manifest
                    .parameters
                    .iter()
                    .find(|member| member.assignment.name == param.path)
                    .unwrap();
                assert_eq!(member.assignment.group, Group::Scale);
            }
            start = end;
        }
        let (inference, _) =
            checkpoint::load_model(&complete.checkpoint.path, &Device::flex()).unwrap();
        assert_eq!(inference.config(), &cfg.model);
        assert_eq!(weights(&inference), trained);
    }
    let mut interrupted = Log {
        stop_at_batch: Some(6),
        ..Log::default()
    };
    let mut partial = Trainer::resume(
        &uninterrupted.checkpoints[0].path,
        &cfg,
        &fixture,
        &mut interrupted,
    )
    .unwrap();
    let stopped = run_plain(
        &mut partial,
        &mut fixture.clone(),
        root.path(),
        &mut interrupted,
    );
    assert_eq!(
        stopped.reason,
        StopReason::Cancelled,
        "cancellation should return a safe terminal path"
    );
    assert_eq!(
        partial.progress().step,
        s(2),
        "uncommitted micro-batch must not advance the step"
    );
    assert_eq!(
        *partial.cursor(),
        4,
        "uncommitted micro-batch must not advance the cursor"
    );
    let mut rest = Log::default();
    let mut resumed = Trainer::resume(&stopped.checkpoint.path, &cfg, &fixture, &mut rest).unwrap();
    let completed = run_plain(&mut resumed, &mut fixture.clone(), root.path(), &mut rest);
    assert_eq!(
        interrupted
            .depths
            .iter()
            .chain(&rest.depths)
            .copied()
            .collect::<Vec<_>>(),
        uninterrupted.depths,
        "depth draws must replay by completed step"
    );
    assert_eq!(
        interrupted
            .rates
            .iter()
            .chain(&rest.rates)
            .copied()
            .collect::<Vec<_>>(),
        uninterrupted.rates,
        "learning rate schedule shifted at resume"
    );
    assert_eq!(
        interrupted
            .loss
            .iter()
            .chain(&rest.loss)
            .copied()
            .collect::<Vec<_>>(),
        uninterrupted.loss,
        "every reported CPU loss must reproduce exactly"
    );
    assert_eq!(
        weights(resumed.model()),
        weights(trainer.model()),
        "uninterrupted and resumed weights must be bitwise equal"
    );
    assert_eq!(
        resumed.progress().loop_histogram,
        trainer.progress().loop_histogram,
        "depth histogram double-counted work"
    );
    assert_eq!(
        complete.checkpoint.manifest.files.optimizer, completed.checkpoint.manifest.files.optimizer,
        "the final native optimiser state must match exactly for the same parameter IDs and values when checked through restart"
    );
    if cfg.ema.is_some() {
        let initial = &uninterrupted.checkpoints[0];
        assert!(
            initial.manifest.ema.is_some_and(|ema| !ema.is_active()),
            "delayed policy persists before activation"
        );
        assert_eq!(
            initial.manifest.files.ema, None,
            "pending EMA must not invent weights"
        );
        assert!(
            checkpoint::load_ema(&initial.path, &Device::flex()).is_err(),
            "pending EMA is not a derived decoder"
        );
        let (_, expected_state, expected) =
            checkpoint::load_ema(&complete.checkpoint.path, &Device::flex()).unwrap();
        let (_, restored_state, restored) =
            checkpoint::load_ema(&completed.checkpoint.path, &Device::flex()).unwrap();
        assert_eq!(
            expected_state, restored_state,
            "resume preserves exact activation and update counts"
        );
        assert_eq!(
            weights(&expected),
            weights(&restored),
            "EMA cannot include the discarded micro-batch"
        );
        assert_ne!(
            weights(&expected),
            weights(trainer.model()),
            "derived EMA may not replace raw resumable weights"
        );
    }
}

fn join(mut a: Batch, b: Batch) -> Batch {
    a.rows += b.rows;
    a.input_ids.extend(b.input_ids);
    a.position_ids.extend(b.position_ids);
    a.target_ids.extend(b.target_ids);
    a.segment_ids.extend(b.segment_ids);
    a.loss_mask.extend(b.loss_mask);
    a.byte_lengths
        .as_mut()
        .unwrap()
        .extend(b.byte_lengths.unwrap());
    a
}

#[test]
fn unequal_microbatches_match_concatenation_and_flush_at_exhaustion() {
    let root = tempfile::tempdir().unwrap();
    let first = batch(b"ab!");
    let second = batch(b"c");
    let source = Fixture::new(b"train", vec![first.clone(), second.clone()], 1);
    let concat = Fixture::new(b"train", vec![join(first, second)], 1);
    let mut c = config(false, 5);
    c.accumulate_batches = n(3);
    let mut separate_log = Log::default();
    let mut separate = Trainer::new(c.clone(), lineage(), &source, 0, &mut separate_log).unwrap();
    let stopped = run_plain(
        &mut separate,
        &mut source.clone(),
        root.path(),
        &mut separate_log,
    );
    c.accumulate_batches = n(1);
    let mut together_log = Log::default();
    let mut together = Trainer::new(c, lineage(), &concat, 0, &mut together_log).unwrap();
    let _ = run_plain(
        &mut together,
        &mut concat.clone(),
        root.path(),
        &mut together_log,
    );
    assert_eq!(
        stopped.reason,
        StopReason::DataExhausted,
        "partial final accumulation should flush on exhaustion"
    );
    assert_eq!(
        separate_log.partial,
        [true],
        "only the single tail update should be partial"
    );
    assert_eq!(
        separate.progress().valid_tokens,
        TokenCount::new(6),
        "normaliser is total true targets, not micro-batch count"
    );
    assert_relative_eq!(separate_log.loss[0], together_log.loss[0], epsilon = 1e-6);
    for (a, b) in weights(separate.model())
        .into_iter()
        .zip(weights(together.model()))
    {
        assert_relative_eq!(a, b, epsilon = 1e-5);
    }
}

#[test]
fn incomplete_corrupt_or_incompatible_checkpoint_is_rejected() {
    let mut cfg = config(false, 2);
    let root = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(b"train", vec![batch(b"ab")], 1);
    let mut log = Log::default();
    let mut trainer = Trainer::new(cfg.clone(), lineage(), &fixture, 0, &mut log).unwrap();
    let outcome = run_plain(&mut trainer, &mut fixture.clone(), root.path(), &mut log);
    let path = &outcome.checkpoint.path;
    let pending = root.path().join(".pending-crash");
    std::fs::create_dir(&pending).unwrap();
    std::fs::copy(path.join("manifest.json"), pending.join("manifest.json")).unwrap();
    assert!(
        checkpoint::verify(&pending).is_err(),
        "staged directory must never be treated as published"
    );
    let mut wrong_cursor = fixture.clone();
    wrong_cursor.reject = Some(1);
    assert!(
        Trainer::resume(path, &cfg, &wrong_cursor, &mut log).is_err(),
        "resumed dataset must validate its cursor"
    );
    let mut wrong_data = fixture.clone();
    wrong_data.identity.tokenizer = Sha256Digest::of(b"other tokenizer");
    assert!(
        Trainer::resume(path, &cfg, &wrong_data, &mut log).is_err(),
        "different tokenizer cannot resume"
    );
    cfg.model = arch(true);
    assert!(
        Trainer::resume(path, &cfg, &fixture, &mut log).is_err(),
        "different architecture cannot resume"
    );
    std::fs::write(path.join("optimizer.bpk"), b"truncated").unwrap();
    assert!(
        checkpoint::verify(path).is_err(),
        "optimizer integrity is part of full-state checkpoint validity"
    );
    assert!(
        checkpoint::verify(&log.checkpoints[0].path).is_ok(),
        "a broken checkpoint cannot damage the previous initial checkpoint"
    );
}

#[test]
fn schedules_have_explicit_boundary_indices() {
    let wsd = Schedule::Wsd {
        warmup: s(3),
        stable: s(1),
        decay: s(2),
        start_fraction: 0.2,
        end_fraction: 0.1,
        curve: Decay::Linear,
    };
    for (i, (phase, multiplier)) in [
        (Phase::Warmup, 0.2),
        (Phase::Warmup, 0.6),
        (Phase::Warmup, 1.0),
        (Phase::Stable, 1.0),
        (Phase::Decay, 0.55),
        (Phase::Decay, 0.1),
        (Phase::Finished, 0.1),
    ]
    .into_iter()
    .enumerate()
    {
        let actual = wsd.at(s(i as u64)).unwrap();
        assert_eq!(actual.phase, phase, "wrong phase for next update {i}");
        assert_relative_eq!(actual.multiplier, multiplier, epsilon = 1e-12);
    }
    let cosine = Schedule::Cosine {
        warmup: s(0),
        decay: s(2),
        start_fraction: 0.0,
        end_fraction: 0.0,
    };
    assert_relative_eq!(cosine.at(s(0)).unwrap().multiplier, 0.5, epsilon = 1e-12);
    assert_relative_eq!(cosine.at(s(1)).unwrap().multiplier, 0.0, epsilon = 1e-12);
    assert_relative_eq!(
        Schedule::Constant.at(s(999)).unwrap().multiplier,
        1.0,
        epsilon = 1e-12
    );
}
