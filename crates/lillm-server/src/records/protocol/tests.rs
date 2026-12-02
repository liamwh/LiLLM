#![allow(clippy::unwrap_used)]

use std::num::NonZeroUsize;

use lillm_core::units::OptimizerStep;
use lillm_train::config::{
    CurriculumConfig, DataIdentity, DeviceConfig, Limits, Precision, SamplingConfig, Seeds,
    Sha256Digest, ValidationConfig,
};
use lillm_train::optim::OptimizerConfig;
use lillm_train::scheduler::Schedule;

use super::*;

fn small(text: &str, loops: Option<u32>) -> TrainConfig {
    let tokenizer = Sha256Digest::of(b"tokenizer");
    TrainConfig {
        model: ModelConfig::from_toml_str(text).unwrap(),
        data: DataIdentity {
            dataset: Sha256Digest::of(b"train"),
            tokenizer,
        },
        sampling: None,
        seeds: Seeds {
            weights: 9,
            depth: 19,
            embedding_std: 0.02,
        },
        device: DeviceConfig::Cpu,
        precision: Precision::F32,
        micro_batch_rows: NonZeroU64::MIN,
        accumulate_batches: NonZeroU64::MIN,
        max_grad_norm: 1.0,
        optimizer: OptimizerConfig::default(),
        schedule: Schedule::Constant,
        stress: None,
        ema: None,
        limits: Limits {
            max_steps: OptimizerStep::new(4),
            max_valid_tokens: None,
            max_elapsed_ms: None,
        },
        log_every: NonZeroU64::MIN,
        diagnostics_every: None,
        checkpoint_every: None,
        validation: Some(ValidationConfig {
            data: DataIdentity {
                dataset: Sha256Digest::of(b"validation"),
                tokenizer,
            },
            every_steps: NonZeroU64::MIN,
            max_batches: NonZeroU64::MIN,
            loop_count: loops,
        }),
    }
}

const DENSE: &str = include_str!("../../../../../configs/small.toml");
const DEPTH8: &str = include_str!("../../../../../configs/small-dense-depth8.toml");
const LOOP: &str = include_str!("../../../../../configs/small-loop-fixed.toml");
const LEGACY_VARIABLE: &str = include_str!("../../../../../configs/small-loop-variable.toml");

#[test]
fn recurrence_matching_axes_and_ablation_controls_are_distinct() {
    let dense = small(DENSE, None);
    let depth8 = small(DEPTH8, None);
    let recurrent = small(LOOP, Some(3));
    TrainingProtocol::RecurrenceParameterMatched
        .validate(vec![dense.clone(), recurrent.clone()], false)
        .unwrap();
    TrainingProtocol::RecurrenceDepthMatched
        .validate(vec![depth8.clone(), recurrent.clone()], false)
        .unwrap();
    TrainingProtocol::RecurrenceEnergyMatched {
        target_wall_joules: NonZeroU64::new(500).unwrap(),
        tolerance_joules: NonZeroU64::new(50).unwrap(),
    }
    .validate(vec![dense.clone(), recurrent.clone()], false)
    .unwrap();
    assert!(
        TrainingProtocol::RecurrenceParameterMatched
            .validate(vec![depth8, recurrent.clone()], false)
            .is_err()
    );
    assert!(
        TrainingProtocol::RecurrenceDepthMatched
            .validate(vec![dense.clone(), recurrent.clone()], false)
            .is_err()
    );
    let mut changed_seed = recurrent.clone();
    changed_seed.seeds.depth += 1;
    assert!(
        TrainingProtocol::RecurrenceParameterMatched
            .validate(vec![dense, changed_seed], false)
            .is_err()
    );

    let two_changes = small(LEGACY_VARIABLE, Some(3));
    assert!(
        TrainingProtocol::RecurrenceVariableDepth
            .validate(vec![recurrent.clone(), two_changes.clone()], false)
            .is_err()
    );
    assert!(
        TrainingProtocol::RecurrenceInjection
            .validate(vec![recurrent.clone(), two_changes], false)
            .is_err()
    );
    let depth_only = small(
        &LOOP.replace(
            "train_loops = 3",
            "[loop.variable_loops]\nmin=1\nmax=3\ndistribution='uniform'",
        ),
        Some(3),
    );
    TrainingProtocol::RecurrenceVariableDepth
        .validate(vec![recurrent.clone(), depth_only], false)
        .unwrap();
    let injection_only = small(
        &LOOP.replace(
            "injection = \"none\"",
            "injection='reinject'\ninjection_alpha=0.1",
        ),
        Some(3),
    );
    TrainingProtocol::RecurrenceInjection
        .validate(vec![recurrent, injection_only], false)
        .unwrap();
}

#[test]
fn curriculum_requires_identical_windows_and_epoch_controls() {
    let mut baseline = small(DENSE, None);
    baseline.sampling = Some(SamplingConfig {
        max_epochs: NonZeroUsize::new(2),
        fixed_windows: true,
        curriculum: None,
    });
    let mut candidate = baseline.clone();
    candidate.sampling.as_mut().unwrap().curriculum = Some(CurriculumConfig {
        buckets: std::num::NonZeroU8::new(4).unwrap(),
        scores_sha256: Sha256Digest::of(b"fit"),
        warmup_raw_targets: NonZeroU64::new(64).unwrap(),
    });
    TrainingProtocol::Curriculum
        .validate(vec![baseline.clone(), candidate.clone()], false)
        .unwrap();
    candidate.sampling.as_mut().unwrap().max_epochs = NonZeroUsize::new(3);
    assert!(
        TrainingProtocol::Curriculum
            .validate(vec![baseline, candidate], false)
            .is_err()
    );
}

#[test]
fn joint_rate_decay_requires_every_cell_and_keeps_other_hyperparameters() {
    let baseline = small(DENSE, None);
    let arms: Vec<_> = [(0.01, 0.0), (0.01, 0.1), (0.02, 0.0), (0.02, 0.1)]
        .into_iter()
        .map(|(peak_lr, peak_decay)| {
            let mut arm = baseline.clone();
            *matrix_rate(&mut arm.optimizer.matrix) = Rate {
                peak_lr,
                peak_decay,
            };
            arm
        })
        .collect();
    TrainingProtocol::JointLearningRateDecay
        .validate(arms.clone(), false)
        .unwrap();
    let mut bad = arms.clone();
    matrix_rate(&mut bad[3].optimizer.matrix).peak_lr = 0.03;
    assert!(
        TrainingProtocol::JointLearningRateDecay
            .validate(bad, false)
            .is_err()
    );
    let mut bad = arms;
    bad[3].optimizer.embedding.rate.peak_lr *= 2.0;
    assert!(
        TrainingProtocol::JointLearningRateDecay
            .validate(bad, false)
            .is_err()
    );
}
