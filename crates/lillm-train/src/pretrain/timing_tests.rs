#![allow(clippy::unwrap_used)]

use super::*;

use crate::config::{DeviceConfig, Limits, Precision, Seeds};
use crate::optim::OptimizerConfig;
use uuid::Uuid;

struct Source(DataIdentity);

impl BatchSource for Source {
    type Cursor = u64;

    fn identity(&self) -> DataIdentity {
        self.0
    }

    fn validate_cursor(&self, _: &u64) -> Result<(), SourceError> {
        Ok(())
    }

    fn next(&mut self, cursor: &u64) -> Result<Option<(Batch, u64)>, SourceError> {
        Ok(Some((
            Batch {
                rows: 1,
                sequence_len: 4,
                input_ids: vec![1, 2, 3, 0],
                target_ids: vec![2, 3, 4, -1],
                position_ids: vec![0, 1, 2, 0],
                loss_mask: vec![true, true, true, false],
                segment_ids: vec![0, 0, 0, -1],
                byte_lengths: None,
            },
            cursor + 1,
        )))
    }
}

#[derive(Default)]
struct Permits(Option<u64>);

impl Hooks for Permits {
    fn authorize(&mut self, operation: Operation, _: &Progress) -> Result<Control, CallbackError> {
        if operation == Operation::TrainBatch
            && let Some(left) = &mut self.0
        {
            if *left == 0 {
                return Ok(Control::Stop(StopReason::Cancelled));
            }
            *left -= 1;
        }
        Ok(Control::Continue)
    }

    fn report(&mut self, _: Event<'_>) -> Result<(), CallbackError> {
        Ok(())
    }
}

#[test]
fn checkpoint_preserves_discarded_work_and_never_zeros_legacy_productive_time() {
    let mut source = Source(DataIdentity {
        dataset: Sha256Digest::of(b"training"),
        tokenizer: Sha256Digest::of(b"tokenizer"),
    });
    let config = TrainConfig {
        model: ModelConfig::from_toml_str(
            "schema_version=1\nfamily=\"dense\"\n[shape]\nvocab_size=263\nd_model=8\nn_layers=1\nn_q_heads=2\nn_kv_heads=1\nd_head=4\ncontext_length=4\n[shape.mlp]\nhidden=12\n",
        )
        .unwrap(),
        data: source.identity(),
        sampling: None,
        seeds: Seeds { weights: 9, depth: 42, embedding_std: 0.02 },
        device: DeviceConfig::Cpu,
        precision: Precision::F32,
        micro_batch_rows: NonZeroU64::MIN,
        accumulate_batches: NonZeroU64::new(2).unwrap(),
        max_grad_norm: 1.0,
        optimizer: OptimizerConfig::default(),
        schedule: Schedule::Constant,
        ema: None,
        stress: None,
        limits: Limits { max_steps: OptimizerStep::new(2), max_valid_tokens: None, max_elapsed_ms: None },
        log_every: NonZeroU64::new(100).unwrap(),
        diagnostics_every: None,
        checkpoint_every: None,
        validation: None,
    };
    let dir = tempfile::tempdir().unwrap();
    let mut permits = Permits(Some(3));
    let mut original = Trainer::new(
        config.clone(),
        Lineage {
            run_id: Uuid::now_v7(),
            job_id: Uuid::now_v7(),
            attempt: 1,
            parent: None,
        },
        &source,
        0,
        &mut permits,
    )
    .unwrap();
    let stopped = original
        .run(
            &mut source,
            None::<Validation<'_, NoValidation>>,
            dir.path(),
            &mut permits,
        )
        .unwrap();
    let first = original.progress().timing.unwrap();
    assert_eq!(original.progress().valid_tokens.get(), 6);
    assert!(
        first.discarded_ns > 0,
        "one abandoned backward pass is evidenced"
    );
    assert!(first.forward_backward_ns > 0 && first.optimizer_ns > 0);

    let mut permits = Permits::default();
    let mut resumed =
        Trainer::resume(&stopped.checkpoint.path, &config, &source, &mut permits).unwrap();
    assert_eq!(resumed.progress().timing, Some(first));
    resumed
        .run(
            &mut source,
            None::<Validation<'_, NoValidation>>,
            dir.path(),
            &mut permits,
        )
        .unwrap();
    let complete = resumed.progress().timing.unwrap();
    assert_eq!(resumed.progress().valid_tokens.get(), 12);
    assert_eq!(complete.discarded_ns, first.discarded_ns);
    assert!(complete.forward_backward_ns > first.forward_backward_ns);
    assert!(
        complete.optimizer_ns > first.optimizer_ns,
        "the second update is counted despite log cadence"
    );

    original.progress.timing = None;
    let legacy = original
        .save(dir.path(), CheckpointKind::Periodic, &mut permits)
        .unwrap();
    let mut resumed = Trainer::resume(&legacy.path, &config, &source, &mut permits).unwrap();
    resumed
        .run(
            &mut source,
            None::<Validation<'_, NoValidation>>,
            dir.path(),
            &mut permits,
        )
        .unwrap();
    assert_eq!(resumed.progress().valid_tokens.get(), 12);
    let partial = resumed.progress().timing.unwrap();
    assert_eq!(
        partial.measured_from_step, 1,
        "the legacy step remains outside timing coverage"
    );
    assert!(partial.forward_backward_ns > 0 && partial.optimizer_ns > 0);
}
