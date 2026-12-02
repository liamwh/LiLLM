use std::num::NonZeroU64;
use std::time::{Duration, Instant};

use lillm_registry::specs::DeviceSelection;
use lillm_telemetry::events::{EventKind, LifecyclePayload};
use lillm_train::benchmark::BenchmarkRecipe;
use lillm_train::checkpoint::Lineage;
use lillm_train::pretrain::{
    CallbackError, Control, Event, Hooks, NoValidation, Operation, Progress, StepReport,
    StopReason, Trainer, Validation,
};
use serde::Serialize;
use serde_json::{Value, json};
use uuid::Uuid;

use super::inputs::Prepared;
use super::reporting::{Attempt, train_step};
use super::{Result, invalid};

pub(crate) fn validate(text: &str, device: DeviceSelection) -> Result<Value> {
    if device != DeviceSelection::Cpu {
        return Err(invalid(
            "CPU is the only supported throughput benchmark device",
        ));
    }
    let recipe = BenchmarkRecipe::from_toml(text)?;
    Ok(
        json!({"dry_run": true, "device": "cpu", "dataset_id": recipe.dataset_id,
        "tokenizer_id": recipe.tokenizer_id, "warmup_steps": recipe.warmup_steps,
        "measured_steps": recipe.measured_steps, "model_digest": recipe.training.model.digest()}),
    )
}

pub(super) fn run(
    attempt: &mut Attempt,
    scope: Option<Uuid>,
    text: &str,
    device: DeviceSelection,
) -> Result<()> {
    attempt.check_scope(scope)?;
    if device != DeviceSelection::Cpu || scope.is_some() {
        return Err(invalid(
            "Benchmark needs an independent CPU job without a run target",
        ));
    }
    let mut recipe = BenchmarkRecipe::from_toml(text)?;
    recipe.training.log_every = NonZeroU64::MIN;
    attempt.permit()?;
    let prepared = attempt.reactor.block_on(Prepared::open(
        attempt.ctx.home(),
        &attempt.registry(),
        recipe.dataset_id,
        recipe.tokenizer_id,
    ))?;
    let epochs = super::runtime::training_epochs(&recipe.training)?;
    let mut source = prepared.training_source(&recipe.training, epochs)?;
    let start = source.start();
    let root = tempfile::Builder::new()
        .prefix(".benchmark-")
        .tempdir_in(attempt.ctx.home())?;
    let id = attempt.ctx.job_id();
    let lineage = Lineage {
        run_id: id,
        job_id: id,
        attempt: attempt.ctx.claim().record.attempt,
        parent: None,
    };
    let mut hooks = BenchmarkHooks {
        attempt,
        warmup: u64::from(recipe.warmup_steps.get()),
        start: None,
        measurement: Measurement::default(),
    };
    let mut trainer = Trainer::new(recipe.training, lineage, &source, start, &mut hooks)?;
    let outcome = trainer.run(
        &mut source,
        None::<Validation<'_, NoValidation>>,
        root.path(),
        &mut hooks,
    )?;
    let measured = hooks.measurement;
    if measured.steps != u64::from(recipe.measured_steps.get())
        || outcome.reason != StopReason::StepLimit
    {
        return Err(invalid(format!(
            "Benchmark incomplete ({:?}); needed {} post-warmup updates, got {}",
            outcome.reason, recipe.measured_steps, measured.steps
        )));
    }
    let mut report = LifecyclePayload::new("benchmark_measured");
    report.provenance = Some(json!({"mode": "cpu_fp32", "warmup_steps": hooks.warmup,
        "measurement": measured, "valid_tokens_per_second": measured.valid_tokens as f64 / measured.wall.as_secs_f64(),
        "energy_boundary": "whole_job_ledger", "measured_window_wall_joules": null, "peak_vram_bytes": null,
        "estimated_mfu": null}));
    root.close()?;
    hooks.attempt.event(EventKind::Lifecycle, &report)
}

struct BenchmarkHooks<'a> {
    attempt: &'a mut Attempt,
    warmup: u64,
    start: Option<Instant>,
    measurement: Measurement,
}

/// The measured wall interval begins at the first timed authorization request
/// and ends just before logging the final timed update. Setup and checkpoints
/// stay in whole-job accounting, not in this post-warmup interval.
#[derive(Clone, Copy, Default, Serialize)]
struct Measurement {
    steps: u64,
    valid_tokens: u64,
    estimated_model_flops: f64,
    wall: Duration,
    data: Duration,
    forward_backward: Duration,
    optimizer: Duration,
    ema: Duration,
}

impl BenchmarkHooks<'_> {
    fn add_measurement(&mut self, report: &StepReport) -> Result<()> {
        self.measurement.wall = self
            .start
            .ok_or_else(|| invalid("Measured step has no timing origin"))?
            .elapsed();
        self.measurement.steps += 1;
        self.measurement.valid_tokens = self
            .measurement
            .valid_tokens
            .checked_add(report.valid_tokens.get())
            .ok_or_else(|| invalid("Benchmark token overflow"))?;
        self.measurement.estimated_model_flops += report.estimated_flops;
        self.measurement.data += report.data_elapsed;
        self.measurement.forward_backward += report.forward_backward_elapsed;
        self.measurement.optimizer += report.optimizer_elapsed;
        self.measurement.ema += report.averaging_elapsed.unwrap_or_default();
        Ok(())
    }
}

impl Hooks for BenchmarkHooks<'_> {
    fn authorize(
        &mut self,
        operation: Operation,
        progress: &Progress,
    ) -> Result<Control, CallbackError> {
        if operation == Operation::TrainBatch
            && progress.step.get() == self.warmup
            && self.start.is_none()
        {
            self.start = Some(Instant::now());
        }
        self.attempt.authorize_work()
    }

    fn report(&mut self, event: Event<'_>) -> Result<(), CallbackError> {
        match event {
            Event::Step {
                progress, report, ..
            } => {
                if progress.step.get() > self.warmup {
                    self.add_measurement(report)?;
                }
                self.attempt
                    .event(EventKind::TrainStep, &train_step(progress, report)?)?;
            }
            Event::Stress { report, .. } => self.attempt.record_stress(report)?,
            Event::Validation { .. } | Event::Checkpoint(_) => {}
        }
        Ok(())
    }
}
