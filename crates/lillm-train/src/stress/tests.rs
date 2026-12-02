#![allow(clippy::unwrap_used)]

use lillm_core::config::ModelConfig;
use uuid::Uuid;

use super::*;
use crate::checkpoint::{CheckpointKind, Lineage, Published};
use crate::config::{
    DataIdentity, DeviceConfig, Limits, Precision, Seeds, Sha256Digest, TrainConfig,
};
use crate::optim::{Group, OptimError, OptimizerConfig};
use crate::pretrain::{
    Batch, BatchSource, CallbackError, Control, Event, Hooks, NoValidation, Operation, Progress,
    SourceError, StopReason, TrainError, Trainer, Validation,
};
use crate::scheduler::{Decay, Schedule};

fn policy(window: u16) -> StressConfig {
    StressConfig {
        lr_multiplier: 2.0,
        loss_spike_ratio: 2.0,
        window: NonZeroU16::new(window).unwrap(),
        min_loss_samples: NonZeroU16::new(3).unwrap(),
        activation_every: NonZeroU64::new(2),
    }
}

#[test]
fn stress_probe_threshold_and_quantiles_use_bounded_committed_samples() {
    let config = policy(40);
    let mut state = StressState::new(config);
    for i in 1..=42 {
        let loss = match i {
            4 => 2.0,
            5 => 3.0,
            _ => 1.0,
        };
        let gradients = GradientStats {
            norm_before_clip: i as f64,
            clip_factor: if i > 5 { 0.5 } else { 1.0 },
        };
        let report = state.commit(
            config,
            OptimizerStep::new(i),
            loss,
            gradients,
            ActivationSample::default(),
        );
        assert_eq!(
            report.loss_spike,
            match i {
                1..=3 => None,
                5 => Some(true),
                _ => Some(false),
            },
            "step {i} must use only eligible prior losses and a strict threshold"
        );
        if i < 40 {
            assert_eq!(
                report.gradient_p95, None,
                "no short-run tail percentile at {i}"
            );
            assert_eq!(
                report.gradient_samples, i as usize,
                "report raw sample count at {i}"
            );
        } else {
            assert_eq!(report.gradient_samples, 40, "window must stay bounded");
            assert_eq!(
                report.gradient_p50,
                Some((i - 20) as f64),
                "nearest-rank p50"
            );
            assert_eq!(
                report.gradient_p95,
                Some((i - 2) as f64),
                "nearest-rank p95"
            );
        }
        assert_eq!(
            report.gradient_clipped,
            i.saturating_sub(5),
            "clipping count at {i}"
        );
    }
    let failed = state.fail(
        config,
        OptimizerStep::new(43),
        StressStatus::NonfiniteLossOrLogits,
        None,
        ActivationSample::default(),
    );
    assert_eq!(
        failed.loss_spike, None,
        "a nonfinite loss cannot be a finite spike"
    );
    assert_eq!(
        failed.loss_spikes, 1,
        "only the committed finite spike counts"
    );
    assert_eq!(
        failed.gradient_p95,
        Some(40.0),
        "failure must not enter the norm window"
    );
    assert!(
        state.is_valid(config, OptimizerStep::new(42)),
        "failure must not advance the window"
    );
}

struct Source(DataIdentity);

impl Source {
    fn new() -> Self {
        Self(DataIdentity {
            dataset: Sha256Digest::of(b"stress-training"),
            tokenizer: Sha256Digest::of(b"stress-tokenizer"),
        })
    }
}

impl BatchSource for Source {
    type Cursor = u64;

    fn identity(&self) -> DataIdentity {
        self.0
    }

    fn validate_cursor(&self, _: &u64) -> Result<(), SourceError> {
        Ok(())
    }

    fn next(&mut self, cursor: &u64) -> Result<Option<(Batch, u64)>, SourceError> {
        let rows = if *cursor == 3 { 1 } else { 2 };
        let token = 4 + (*cursor % 5) as i32;
        Ok(Some((
            Batch {
                rows,
                sequence_len: 4,
                input_ids: [1, token, 3, 0].repeat(rows),
                target_ids: [token, 3, 4, -1].repeat(rows),
                position_ids: [0, 1, 2, 0].repeat(rows),
                loss_mask: [true, true, true, false].repeat(rows),
                segment_ids: [0, 0, 0, -1].repeat(rows),
                byte_lengths: None,
            },
            cursor + 1,
        )))
    }
}

#[derive(Default)]
struct Reports {
    train_permits: Option<u64>,
    stress: Vec<StressReport>,
    steps: Vec<(u64, u64, u64, bool, f64, f64)>,
    checkpoints: Vec<Published>,
}

impl Hooks for Reports {
    fn authorize(&mut self, operation: Operation, _: &Progress) -> Result<Control, CallbackError> {
        if operation == Operation::TrainBatch
            && let Some(remaining) = &mut self.train_permits
        {
            if *remaining == 0 {
                return Ok(Control::Stop(StopReason::Budget));
            }
            *remaining -= 1;
        }
        Ok(Control::Continue)
    }

    fn report(&mut self, event: Event<'_>) -> Result<(), CallbackError> {
        match event {
            Event::Stress { report, .. } => self.stress.push(*report),
            Event::Step {
                progress, report, ..
            } => self.steps.push((
                progress.step.get(),
                report.micro_batches,
                report.valid_tokens.get(),
                report.partial,
                report.rate.multiplier,
                report.optimizer.group_rates[&Group::Matrix].lr,
            )),
            Event::Checkpoint(checkpoint) => self.checkpoints.push(checkpoint.clone()),
            Event::Validation { .. } => (),
        }
        Ok(())
    }
}

fn build_config(source: &Source) -> TrainConfig {
    let model = ModelConfig::from_toml_str(
        r#"schema_version=1
family="dense"
pre_norm="gated"
gate_rank=2
[shape]
vocab_size=263
d_model=8
n_layers=1
n_q_heads=2
n_kv_heads=1
d_head=4
context_length=4
[shape.mlp]
hidden=12
"#,
    )
    .unwrap();
    TrainConfig {
        model,
        data: source.identity(),
        sampling: None,
        seeds: Seeds {
            weights: 9,
            depth: 42,
            embedding_std: 0.02,
        },
        device: DeviceConfig::Cpu,
        precision: Precision::F32,
        micro_batch_rows: NonZeroU64::new(2).unwrap(),
        accumulate_batches: NonZeroU64::new(2).unwrap(),
        max_grad_norm: 0.01,
        optimizer: OptimizerConfig::default(),
        schedule: Schedule::Wsd {
            warmup: OptimizerStep::new(2),
            stable: OptimizerStep::new(5),
            decay: OptimizerStep::new(1),
            start_fraction: 0.25,
            end_fraction: 0.0,
            curve: Decay::Linear,
        },
        stress: Some(policy(4)),
        ema: None,
        limits: Limits {
            max_steps: OptimizerStep::new(6),
            max_valid_tokens: None,
            max_elapsed_ms: None,
        },
        log_every: NonZeroU64::new(2).unwrap(),
        diagnostics_every: None,
        checkpoint_every: None,
        validation: None,
    }
}

fn fresh(source: &Source, config: &TrainConfig, hooks: &mut Reports) -> Trainer<u64> {
    Trainer::new(
        config.clone(),
        Lineage {
            run_id: Uuid::now_v7(),
            job_id: Uuid::now_v7(),
            attempt: 1,
            parent: None,
        },
        source,
        0,
        hooks,
    )
    .unwrap()
}

#[test]
fn fixed_batch_stress_resume_preserves_window_and_independent_lr_warmup() {
    let mut source = Source::new();
    let config = build_config(&source);
    let reference_dir = tempfile::tempdir().unwrap();
    let mut reference = Reports::default();
    let mut baseline = fresh(&source, &config, &mut reference);
    baseline
        .run(
            &mut source,
            None::<Validation<'_, NoValidation>>,
            reference_dir.path(),
            &mut reference,
        )
        .unwrap();
    assert_eq!(
        reference.steps[..2],
        [(1, 2, 12, false, 0.25, 0.0005), (2, 2, 9, true, 1.0, 0.002)],
        "warmup must scale LR, not row/accumulation geometry; short source batches stay visible"
    );
    assert_eq!(
        reference.stress.len(),
        6,
        "probe coverage cannot follow the sparse step log cadence"
    );
    assert_eq!(
        reference.stress[0].max_abs_logit, None,
        "unsampled logits must stay absent"
    );
    let sampled = reference.stress[1];
    assert!(
        sampled.max_abs_logit.is_some_and(|x| x > 0.0),
        "sampled absolute logit"
    );
    assert!(
        sampled.max_abs_activation.is_some_and(|x| x > 0.0),
        "sampled post-gate maximum"
    );
    assert_eq!(
        sampled.gate_samples, 128,
        "two sublayers × 2 rows × 4 tokens × 8 channels"
    );
    assert_eq!(
        sampled.gate_saturation_fraction,
        Some(sampled.gate_saturated as f64 / 128.0),
        "saturation must be derived from its real sample count"
    );

    let restart_dir = tempfile::tempdir().unwrap();
    let mut before = Reports {
        train_permits: Some(7),
        ..Reports::default()
    };
    let mut trainer = fresh(&source, &config, &mut before);
    let stopped = trainer
        .run(
            &mut source,
            None::<Validation<'_, NoValidation>>,
            restart_dir.path(),
            &mut before,
        )
        .unwrap();
    assert_eq!(
        stopped.reason,
        StopReason::Budget,
        "seventh micro-batch must be discarded"
    );
    assert_eq!(
        *trainer.cursor(),
        6,
        "resume starts before the discarded micro-batch"
    );
    assert_eq!(
        before.stress,
        reference.stress[..3],
        "no sample from the discarded step"
    );
    assert_eq!(
        trainer.progress().valid_tokens.get(),
        33,
        "only committed targets count"
    );

    let mut after = Reports::default();
    let mut resumed =
        Trainer::resume(&stopped.checkpoint.path, &config, &source, &mut after).unwrap();
    resumed
        .run(
            &mut source,
            None::<Validation<'_, NoValidation>>,
            restart_dir.path(),
            &mut after,
        )
        .unwrap();
    assert_eq!(
        after.stress,
        reference.stress[3..],
        "exact resume restores the prior median, counts and probe cadence"
    );
    assert_eq!(
        resumed.progress().valid_tokens,
        baseline.progress().valid_tokens,
        "resume consumes the same accepted targets"
    );
}

#[test]
fn nonfinite_stress_update_is_reported_without_committing_progress_or_checkpoint() {
    let mut source = Source::new();
    let mut config = build_config(&source);
    config.schedule = Schedule::Constant;
    config.optimizer.embedding.rate.peak_lr = 1e30;
    let dir = tempfile::tempdir().unwrap();
    let mut reports = Reports::default();
    let mut trainer = fresh(&source, &config, &mut reports);
    let error = trainer
        .run(
            &mut source,
            None::<Validation<'_, NoValidation>>,
            dir.path(),
            &mut reports,
        )
        .unwrap_err();
    assert!(
        matches!(error, TrainError::Optim(OptimError::Nonfinite(_))),
        "overflowing optimiser update was accepted: {error}"
    );
    assert_eq!(reports.stress.len(), 1, "exactly one failed attempt");
    let report = reports.stress[0];
    assert_eq!(
        report.status,
        StressStatus::NonfiniteGradientOrUpdate,
        "numerical failure classification"
    );
    assert_eq!(
        report.attempted_step,
        OptimizerStep::new(1),
        "failure identifies the attempted update"
    );
    assert!(
        report.loss.is_some_and(f64::is_finite),
        "a finite measured loss is retained"
    );
    assert_eq!(
        report.gradient_samples, 0,
        "rejected norm cannot enter the committed window"
    );
    assert_eq!(
        trainer.progress().step,
        OptimizerStep::ZERO,
        "nothing was committed"
    );
    assert_eq!(*trainer.cursor(), 0, "all attempted data is replayable");
    assert_eq!(
        reports.checkpoints.len(),
        1,
        "no checkpoint after the rejected update"
    );
    assert_eq!(
        reports.checkpoints[0].manifest.metadata.kind,
        CheckpointKind::Initial,
        "only the initial checkpoint is safe"
    );
}

#[test]
fn absent_stress_preserves_default_recipe_and_checkpoint_json() {
    let mut source = Source::new();
    let mut config = build_config(&source);
    config.stress = None;
    config.limits.max_steps = OptimizerStep::new(1);
    let recipe = serde_json::to_value(&config).unwrap();
    assert!(
        recipe.get("stress").is_none(),
        "opt-in policy must not change default recipe JSON"
    );
    let dir = tempfile::tempdir().unwrap();
    let mut reports = Reports::default();
    let mut trainer = fresh(&source, &config, &mut reports);
    let finished = trainer
        .run(
            &mut source,
            None::<Validation<'_, NoValidation>>,
            dir.path(),
            &mut reports,
        )
        .unwrap();
    let config_json: serde_json::Value =
        crate::checkpoint::read_state(&finished.checkpoint.path).unwrap();
    assert!(
        config_json.get("stress").is_none(),
        "disabled probes must not alter checkpoint state JSON"
    );
    assert!(
        reports.stress.is_empty(),
        "ordinary training must not emit stress reports"
    );
}

#[test]
fn stress_recipe_rejects_nonrepresentable_scaled_rates_and_unbounded_windows() {
    let source = Source::new();
    let mut config = build_config(&source);
    config.optimizer.embedding.rate.peak_decay = 0.5;
    assert!(
        matches!(
            config.validate(),
            Err(ConfigError::Optimizer(OptimError::Config(_)))
        ),
        "scaled peak decay must remain strictly below one"
    );
    config.optimizer.embedding.rate.peak_decay = 0.0;
    config.stress = Some(policy(257));
    assert!(
        matches!(config.validate(), Err(ConfigError::Invalid(_))),
        "reject oversized history before constructing the trainer"
    );
}
