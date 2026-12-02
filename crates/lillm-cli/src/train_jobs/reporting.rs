use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use jiff::Timestamp;
use lillm_data::batching::Exposure;
use lillm_registry::{CheckpointRecord, Db, Registry, RunRecord};
use lillm_telemetry::events::{
    ByteCoveragePolicy, CheckpointPayload, ConvergenceState, EvaluationTrainingProgress, EventKind,
    ExposureBucket, GroupValue, IterationDelta, LifecyclePayload, MfuUnavailableReason,
    RawEvaluationCoverage, RecurrenceDiagnosticsPayload, StreamId, StreamKind, StressPayload,
    StressStatus, TrainStepPayload, TrainingExposure, ValidationPayload,
};
use lillm_telemetry::jsonl::{EventClock, JsonlLog};
use lillm_train::checkpoint::{self, Published};
use lillm_train::efficiency::{
    self, CheckpointWallTime, ComputeMode, Mfu, MfuUnavailable, TrainingWallTime,
};
use lillm_train::evaluation::EvaluationReport;
use lillm_train::optim::Group;
use lillm_train::pretrain::{Control, Event, Hooks, Operation, Progress, StepReport, StopReason};
use lillm_train::screening::CommittedTraining;
use lillm_train::stress::{StressReport, StressStatus as TrainStressStatus};
use lillm_train::worker::{ChildContext, WorkerError};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use super::inputs::{checkpoint_bytes, checkpoint_kind, require_checkpoint_dir};
use super::{Result, invalid};

pub(super) fn attempt_dir(
    home: &Path,
    run_id: Option<Uuid>,
    job_id: Uuid,
    attempt_id: Uuid,
) -> PathBuf {
    let (parent, id) = run_id.map_or(("jobs", job_id), |id| ("runs", id));
    home.join(parent)
        .join(id.to_string())
        .join("attempts")
        .join(attempt_id.to_string())
}

pub(super) struct Attempt {
    pub ctx: ChildContext,
    pub db: Db,
    pub reactor: tokio::runtime::Handle,
    dir: PathBuf,
    clock: EventClock,
    metrics: JsonlLog,
    samples: Option<JsonlLog>,
    first: bool,
    head: Option<Uuid>,
    run: Option<Uuid>,
    setup_started: Option<(Instant, Duration)>,
    startup_recovery_ns: u64,
    checkpoint_ns: u64,
    checkpoint_started: Option<(Instant, CommittedTraining, TrainingWallTime)>,
    latest_metrics: Option<TrainStepPayload>,
}

impl Attempt {
    pub(super) fn new(ctx: ChildContext, db: Db) -> Result<Self> {
        let dir = attempt_dir(ctx.home(), ctx.run_id(), ctx.job_id(), ctx.attempt_id());
        let stream = StreamId::new(
            ctx.run_id().unwrap_or(ctx.job_id()),
            ctx.attempt_id(),
            StreamKind::Metrics,
        );
        let metrics = JsonlLog::open(&dir, &stream)?.0;
        let mut this = Self {
            ctx,
            db,
            reactor: tokio::runtime::Handle::current(),
            dir,
            clock: EventClock::new(Timestamp::now()),
            metrics,
            samples: None,
            first: true,
            head: None,
            run: None,
            setup_started: None,
            startup_recovery_ns: 0,
            checkpoint_ns: 0,
            checkpoint_started: None,
            latest_metrics: None,
        };
        this.event(EventKind::Lifecycle, &LifecyclePayload::new("started"))?;
        Ok(this)
    }

    pub(super) fn metrics_sequence(&self) -> u64 {
        self.metrics.last_sequence()
    }

    pub(super) fn begin_publication(&mut self, run: &RunRecord) {
        self.run = Some(run.id);
        self.head = run.last_checkpoint_id;
    }

    pub(super) fn start_pretrain_setup(&mut self) {
        self.setup_started = Some((Instant::now(), Duration::ZERO));
    }

    pub(super) fn finish_pretrain_setup(&mut self, previous_metrics: Option<&Value>) -> Result<()> {
        let (started, permit_wait) = self
            .setup_started
            .take()
            .ok_or_else(|| invalid("pretraining setup lacked a timing boundary"))?;
        let previous = previous_metrics
            .and_then(|metrics| metrics.get("goodput_timing"))
            .map(CheckpointWallTime::deserialize)
            .transpose()?;
        self.startup_recovery_ns = with_elapsed(
            previous.map_or(0, |time| time.startup_recovery_ns),
            started.elapsed() - permit_wait,
        )?;
        self.checkpoint_ns = previous.map_or(0, |time| time.checkpoint_ns);
        Ok(())
    }

    pub(super) fn registry(&self) -> Registry<'_> {
        Registry::new(&self.db)
    }

    pub(super) fn check_scope(&self, run: Option<Uuid>) -> Result<()> {
        if self.ctx.run_id() != run {
            return Err(invalid("payload run ID disagrees with durable job scope"));
        }
        Ok(())
    }

    pub(super) fn event(&mut self, kind: EventKind, payload: &impl Serialize) -> Result<()> {
        if kind == EventKind::Sample {
            if self.samples.is_none() {
                let stream = StreamId::new(
                    self.ctx.run_id().unwrap_or(self.ctx.job_id()),
                    self.ctx.attempt_id(),
                    StreamKind::Samples,
                );
                self.samples = Some(JsonlLog::open(&self.dir, &stream)?.0);
            }
            if let Some(log) = self.samples.as_mut() {
                log.append(kind, payload, &self.clock)?;
            }
        } else {
            self.metrics.append(kind, payload, &self.clock)?;
        }
        Ok(())
    }

    pub(super) fn record_stress(&mut self, report: &StressReport) -> Result<()> {
        self.event(
            EventKind::Stress,
            &StressPayload {
                attempted_step: report.attempted_step.get(),
                status: match report.status {
                    TrainStressStatus::Committed => StressStatus::Committed,
                    TrainStressStatus::NonfiniteLossOrLogits => StressStatus::NonfiniteLossOrLogits,
                    TrainStressStatus::NonfiniteGradientOrUpdate => {
                        StressStatus::NonfiniteGradientOrUpdate
                    }
                    TrainStressStatus::AveragingFailed => StressStatus::AveragingFailed,
                    TrainStressStatus::InvalidActivationDiagnostics => {
                        StressStatus::InvalidActivationDiagnostics
                    }
                },
                lr_multiplier: report.lr_multiplier,
                loss_nats: report.loss,
                loss_reference_samples: report.loss_reference_samples,
                loss_median_nats: report.loss_median,
                loss_spike: report.loss_spike,
                loss_spikes: report.loss_spikes,
                gradient_norm: report.gradient_norm,
                gradient_samples: report.gradient_samples,
                gradient_clipped: report.gradient_clipped,
                gradient_p50: report.gradient_p50,
                gradient_p95: report.gradient_p95,
                max_abs_activation: report.max_abs_activation,
                max_abs_logit: report.max_abs_logit,
                gate_samples: report.gate_samples,
                gate_saturated: report.gate_saturated,
                gate_saturation_fraction: report.gate_saturation_fraction,
            },
        )
    }

    pub(super) fn seal_validation(&mut self, payload: &ValidationPayload) -> Result<u64> {
        let (event, digest) =
            self.metrics
                .append_durable_with_digest(EventKind::Validation, payload, &self.clock)?;
        self.ctx
            .record_validation_boundary(payload.optimizer_step, event.sequence, digest)?;
        Ok(event.sequence)
    }

    pub(super) fn authorize_work(&mut self) -> Result<Control> {
        if self.ctx.cancellation_token().is_cancelled() {
            return Ok(Control::Stop(StopReason::Cancelled));
        }
        if std::mem::take(&mut self.first) {
            return Ok(Control::Continue);
        }
        let started = self.setup_started.as_ref().map(|_| Instant::now());
        let authorized = self.ctx.authorize_step();
        if let Some(((_, total), started)) = self.setup_started.as_mut().zip(started) {
            // Only setup work belongs in startup/recovery; grants are gaps.
            *total += started.elapsed();
        }
        match authorized {
            Ok(()) => Ok(Control::Continue),
            // STOP may mean cancellation or budget denial. Only the supervisor
            // knows which and it owns the durable terminal state.
            Err(WorkerError::Stopped) => Ok(Control::Stop(StopReason::Cancelled)),
            Err(error) => Err(error.into()),
        }
    }

    pub(super) fn permit(&mut self) -> Result<()> {
        match self.authorize_work()? {
            Control::Continue => Ok(()),
            Control::Stop(_) => Err(WorkerError::Stopped.into()),
        }
    }

    pub(super) fn checkpoint_root(&self) -> Result<PathBuf> {
        let root = self.ctx.home().join("checkpoints");
        std::fs::create_dir_all(&root)?;
        require_checkpoint_dir(&root)?;
        Ok(root)
    }

    pub(super) fn record_checkpoint(&mut self, published: &Published) -> Result<()> {
        let meta = &published.manifest.metadata;
        if self.run != Some(meta.lineage.run_id) || self.ctx.job_id() != meta.lineage.job_id {
            return Err(invalid(
                "checkpoint does not belong to this training attempt",
            ));
        }
        let digest = published.digest;
        if published.path != self.ctx.home().join("checkpoints").join(digest.to_string())
            || checkpoint::verify(&published.path)? != published.manifest
        {
            return Err(invalid(
                "published checkpoint failed independent verification",
            ));
        }
        let (started, committed_training, training) = self
            .checkpoint_started
            .take()
            .ok_or_else(|| invalid("checkpoint publication lacked a timing boundary"))?;
        let bytes = checkpoint_bytes(&published.path, &published.manifest)?;
        let timing = CheckpointWallTime {
            training,
            startup_recovery_ns: self.startup_recovery_ns,
            checkpoint_ns: with_elapsed(self.checkpoint_ns, started.elapsed())?,
        };
        let record = CheckpointRecord {
            id: published.manifest.checkpoint_id,
            run_id: meta.lineage.run_id,
            attempt_id: self.ctx.attempt_id(),
            job_id: meta.lineage.job_id,
            optimizer_step: meta.step.get(),
            kind: checkpoint_kind(meta.kind).into(),
            path_digest: digest.to_string(),
            bytes,
            metrics_json: json!({"metrics_sequence": self.metrics_sequence(),
                "latest_train_step": &self.latest_metrics,
                "committed_training": committed_training, "goodput_timing": timing}),
            parent_checkpoint_id: self.head,
            created_at: Timestamp::now(),
            verified: true,
        };
        let registry = self.registry().for_attempt(self.ctx.claim());
        if !self
            .reactor
            .block_on(registry.publish_run_checkpoint(&record, self.head))?
        {
            return Err(invalid(
                "checkpoint publication rejected by the current run head or attempt fence",
            ));
        }
        self.head = Some(record.id);
        self.checkpoint_ns = timing.checkpoint_ns;
        self.event(
            EventKind::Checkpoint,
            &CheckpointPayload {
                checkpoint_id: record.id,
                optimizer_step: record.optimizer_step,
                kind: record.kind,
                path_digest: record.path_digest,
                bytes: record.bytes,
                duration_ms: u64::try_from(started.elapsed().as_millis())?,
                resume_verified: false,
            },
        )
    }

    pub(super) fn summary(&mut self, value: Value) -> Result<()> {
        let run = self
            .run
            .ok_or_else(|| invalid("summary publication requires a primary training run"))?;
        let registry = self.registry().for_attempt(self.ctx.claim());
        if !self
            .reactor
            .block_on(registry.update_run_summary(run, value))?
        {
            return Err(invalid("run summary rejected by the current attempt fence"));
        }
        Ok(())
    }
}

impl Hooks for Attempt {
    fn authorize(&mut self, operation: Operation, progress: &Progress) -> Result<Control> {
        let permit = self.authorize_work()?;
        if permit == Control::Continue && matches!(operation, Operation::Checkpoint(_)) {
            let started = Instant::now();
            let timing = progress
                .timing
                .ok_or_else(|| invalid("checkpoint progress lacked a timing cut"))?;
            self.checkpoint_started = Some((started, CommittedTraining::from(progress), timing));
        }
        Ok(permit)
    }

    fn report(&mut self, event: Event<'_>) -> Result<()> {
        match event {
            Event::Step {
                progress,
                report,
                exposure,
            } => {
                let mut payload = train_step(progress, report)?;
                payload.exposure = exposure.map(coverage_payload);
                self.event(EventKind::TrainStep, &payload)?;
                self.latest_metrics = Some(payload);
                if let Some(d) = &report.diagnostics {
                    self.event(
                        EventKind::ActivationSummary,
                        &json!({
                            "optimizer_step": progress.step.get(), "logit_rms": d.logit_rms,
                            "gate_summaries": (!d.gate_summaries.is_empty()).then_some(&d.gate_summaries),
                            "residual_gate_summaries": (!d.residual_gate_summaries.is_empty()).then_some(&d.residual_gate_summaries),
                            "ngram": d.ngram,
                        }),
                    )?;
                    if let Some(loop_count) = report.loop_count {
                        self.event(
                            EventKind::RecurrenceDiagnostics,
                            &RecurrenceDiagnosticsPayload {
                                optimizer_step: progress.step.get(),
                                loop_count,
                                state: Some(if d.residual_gate_summaries.is_empty() {
                                    ConvergenceState::Standard
                                } else {
                                    ConvergenceState::BranchMean
                                }),
                                iterations: d
                                    .loop_deltas
                                    .iter()
                                    .map(|&(iteration, delta, cosine)| IterationDelta {
                                        iteration,
                                        rel_l2_delta: f64::from(delta),
                                        cosine: f64::from(cosine),
                                    })
                                    .collect(),
                            },
                        )?;
                    }
                }
                Ok(())
            }
            Event::Stress { report, .. } => self.record_stress(report),
            Event::Validation {
                progress,
                report,
                exposure,
            } => {
                let mut payload = validation_payload(progress.step.get(), "validation", report);
                payload.exposure = exposure.map(coverage_payload);
                payload.training_progress = Some(EvaluationTrainingProgress {
                    valid_tokens: progress.valid_tokens.get(),
                    estimated_model_flops: progress.estimated_flops,
                });
                match self.seal_validation(&payload) {
                    Ok(_) => Ok(()),
                    Err(error)
                        if matches!(
                            error.downcast_ref::<WorkerError>(),
                            Some(WorkerError::Stopped)
                        ) =>
                    {
                        Ok(())
                    }
                    Err(error) => Err(error),
                }
            }
            Event::Checkpoint(published) => self.record_checkpoint(published),
        }
    }
}

fn with_elapsed(previous_ns: u64, elapsed: Duration) -> Result<u64> {
    previous_ns
        .checked_add(u64::try_from(elapsed.as_nanos())?)
        .ok_or_else(|| invalid("cumulative goodput timing overflow"))
}

fn group_name(group: Group) -> &'static str {
    match group {
        Group::Matrix => "matrix",
        Group::Embedding => "embedding",
        Group::NgramTable => "ngram_table",
        Group::Scale => "scale",
        Group::Adapter => "adapter",
        Group::Frozen => "frozen",
    }
}

pub(super) fn train_step(progress: &Progress, report: &StepReport) -> Result<TrainStepPayload> {
    let groups = &report.optimizer.group_rates;
    let valid = report.valid_tokens.get();
    let processed = report.processed_tokens.get();
    let ms = |duration: std::time::Duration| u64::try_from(duration.as_millis());
    let classified = report.forward_backward_elapsed
        + report.optimizer_elapsed
        + report.data_elapsed
        + report.averaging_elapsed.unwrap_or_default();
    let unclassified = report
        .update_elapsed
        .checked_sub(classified)
        .ok_or_else(|| invalid("step wall intervals overlap"))?;
    // The pretraining worker currently admits CPU only. Do not select a
    // theoretical GPU peak from the requested recipe dtype.
    let (fraction, peak, source, exceeds, reason) = match efficiency::mfu(
        Some(report.estimated_flops),
        report.update_elapsed,
        ComputeMode::Cpu,
    ) {
        Mfu::Estimated {
            fraction,
            peak_flops_per_second,
            peak_source,
            exceeds_peak,
            ..
        } => (
            Some(fraction),
            Some(peak_flops_per_second),
            Some(peak_source.to_owned()),
            Some(exceeds_peak),
            None,
        ),
        Mfu::Unavailable { reason } => (
            None,
            None,
            None,
            None,
            Some(match reason {
                MfuUnavailable::UnqualifiedPeak => MfuUnavailableReason::UnqualifiedPeak,
                MfuUnavailable::EmptyWindow => MfuUnavailableReason::EmptyWindow,
                MfuUnavailable::InvalidFlops => MfuUnavailableReason::InvalidFlops,
            }),
        ),
    };
    Ok(TrainStepPayload {
        optimizer_step: progress.step.get(),
        micro_step: Some(report.micro_batches),
        loop_count: report.loop_count,
        valid_tokens: valid,
        padded_tokens: processed
            .checked_sub(valid)
            .ok_or_else(|| invalid("step has more valid targets than processed slots"))?,
        processed_tokens: processed,
        total_tokens: progress.processed_tokens.get(),
        train_ce_nats: report.cross_entropy,
        lr: groups
            .iter()
            .map(|(&group, rate)| GroupValue {
                group: group_name(group).into(),
                value: rate.lr,
            })
            .collect(),
        weight_decay: groups
            .iter()
            .map(|(&group, rate)| GroupValue {
                group: group_name(group).into(),
                value: rate.weight_decay,
            })
            .collect(),
        grad_norm_before_clip: Some(report.optimizer.gradients.norm_before_clip),
        grad_norm_after_clip: Some(
            report.optimizer.gradients.norm_before_clip * report.optimizer.gradients.clip_factor,
        ),
        update_norm: Some(report.optimizer.update_l2),
        param_norm: Some(report.optimizer.parameter_l2),
        tokens_per_s: Some(report.tokens_per_second),
        step_wall_ms: Some(u64::try_from(report.update_elapsed.as_millis())?),
        compute_ms: None,
        optimizer_ms: Some(u64::try_from(report.optimizer_elapsed.as_millis())?),
        muon_orthogonalization_ms: (!report.optimizer.muon_orthogonalization.is_zero())
            .then(|| ms(report.optimizer.muon_orthogonalization))
            .transpose()?,
        averaging_ms: report.averaging_elapsed.map(ms).transpose()?,
        data_ms: Some(ms(report.data_elapsed)?),
        forward_backward_host_ms: Some(ms(report.forward_backward_elapsed)?),
        unclassified_step_ms: Some(ms(unclassified)?),
        wall_joules: None,
        gpu_joules: None,
        cost_micro_eur: None,
        estimated_flops: Some(report.estimated_flops),
        estimated_mfu: fraction,
        mfu_unavailable: reason,
        mfu_peak_flops_per_second: peak,
        mfu_peak_source: source,
        mfu_exceeds_peak: exceeds,
        peak_vram_bytes: None,
        elapsed_energy_source: None,
        exposure: None,
    })
}

pub(super) fn validation_payload(
    step: u64,
    split: &str,
    report: &EvaluationReport,
) -> ValidationPayload {
    ValidationPayload {
        optimizer_step: step,
        split: split.into(),
        ce_nats: report.cross_entropy,
        perplexity: report.perplexity,
        bpb: report.bits_per_byte,
        n_valid_tokens: report.valid_tokens.get(),
        raw_bytes: report.raw_bytes,
        raw_coverage: report.raw_coverage.map(|digest| RawEvaluationCoverage {
            sha256: digest.to_string(),
            policy: ByteCoveragePolicy::ScoredNaturalTargetsV1,
        }),
        retention: None,
        training_progress: None,
        exposure: None,
        documents: None,
        coverage_pct: report.exhausted.then_some(100.0),
        samples_per_second: None,
    }
}

fn coverage_payload(source: &Exposure) -> TrainingExposure {
    TrainingExposure {
        shards_sha256: hex::encode(source.shards_sha256),
        eligible_documents: source.eligible_documents,
        eligible_raw_targets: source.eligible_raw_targets.get(),
        eligible_raw_bytes: source.eligible_raw_bytes,
        distinct_documents: source.distinct_documents,
        unique_raw_targets: source.unique_raw_targets.get(),
        unique_raw_bytes: source.unique_raw_bytes,
        raw_target_exposures: source.raw_target_exposures.get(),
        raw_byte_exposures: source.raw_byte_exposures,
        repeated_raw_targets: source.repeated_raw_targets.get(),
        effective_token_epochs: source.effective_token_epochs(),
        epoch: source.epoch,
        epoch_raw_targets: source.epoch_raw_targets.get(),
        epoch_documents: source.epoch_documents,
        buckets: source
            .buckets
            .iter()
            .map(|bucket| ExposureBucket {
                documents_started: bucket.documents_started,
                raw_targets: bucket.raw_targets.get(),
            })
            .collect(),
        open_buckets: source.curriculum.map(|phase| phase.open_buckets),
        curriculum_uniform: source.curriculum.map(|phase| phase.uniform),
    }
}
