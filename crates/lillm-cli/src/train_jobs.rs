//! Supervised training, evaluation and qualification jobs.

mod inputs;
mod registration;
mod reporting;
mod runtime;
mod stages;

use std::io;

use lillm_registry::specs::JobSpec;
use lillm_registry::{Db, JobKind};
use lillm_telemetry::events::{EventKind, FailurePayload, LifecyclePayload};
use lillm_train::worker::ChildContext;

pub(crate) use self::registration::{create_pretrain_run, inspect_prepared};
pub(crate) use self::runtime::{validate_benchmark, validate_evaluation};
pub(crate) use self::stages::{create_stage_run, validate_stage};

type Error = Box<dyn std::error::Error + Send + Sync>;
type Result<T, E = Error> = std::result::Result<T, E>;

/// Operations implemented by the training child dispatcher.
pub(crate) const KINDS: &[JobKind] = &[
    JobKind::Pretrain,
    JobKind::Evaluate,
    JobKind::Sft,
    JobKind::Lora,
];

fn invalid(message: impl Into<String>) -> Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into()).into()
}

/// Run one operation inside the authenticated, budget-gated child process.
#[tracing::instrument(skip_all, fields(job_id = %ctx.job_id(), attempt_id = %ctx.attempt_id()), err)]
pub(crate) async fn dispatch(ctx: ChildContext) -> Result<()> {
    let db = Db::open(ctx.home().join("registry.sqlite3")).await?;
    tokio::task::spawn_blocking(move || {
        let mut attempt = reporting::Attempt::new(ctx, db)?;
        let envelope = attempt.ctx.envelope().clone();
        let result = match envelope.spec {
            JobSpec::Pretrain { run_id, config_toml, resume_checkpoint_id } => {
                runtime::pretrain(&mut attempt, run_id, &config_toml, resume_checkpoint_id, envelope.device)
            }
            JobSpec::Evaluate { run_id, checkpoint_id, config_toml } => {
                runtime::evaluate(&mut attempt, run_id, checkpoint_id, &config_toml, envelope.device)
            }
            JobSpec::Benchmark { config_toml, .. } => {
                validate_benchmark(&config_toml, envelope.device).map(|_| ())
            }
            JobSpec::Qualify { .. } => Err(invalid("qualification is not wired yet")),
            JobSpec::Sft { run_id, config_toml, resume_checkpoint_id }
            | JobSpec::Lora { run_id, config_toml, resume_checkpoint_id } => {
                let kind = attempt.ctx.claim().record.kind;
                stages::run_stage(&mut attempt, run_id, kind, &config_toml, resume_checkpoint_id, envelope.device)
            }
            JobSpec::Dpo { .. } | JobSpec::Grpo { .. } | JobSpec::Distill { .. } => {
                Err(invalid("DPO, GRPO and distillation are not available as worker jobs"))
            }
            other => Err(invalid(format!("unsupported training operation {}", other.kind_name()))),
        };
        match result {
            Ok(()) => attempt.event(EventKind::Lifecycle, &LifecyclePayload::new("work_finished")),
            Err(error) => {
                if attempt.ctx.cancellation_token().is_cancelled() {
                    return Err(error);
                }
                if let Err(secondary) = attempt.event(EventKind::Failure, &FailurePayload {
                    fatal: true, code: "TRAINING_JOB_FAILED".into(), message: error.to_string(),
                    document_ids: None, detail: None,
                }) {
                    tracing::error!(job_id = %attempt.ctx.job_id(), %secondary, "could not append failure event");
                }
                Err(error)
            }
        }
    }).await?
}
