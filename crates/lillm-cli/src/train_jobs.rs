//! Supervised training, evaluation and qualification jobs.

mod benchmark;
mod inputs;
mod qualification;
mod registration;
mod reporting;
mod runtime;
mod stages;
mod statistical;
mod synthetic;

use std::io;

use lillm_registry::specs::JobSpec;
use lillm_registry::{Db, JobKind};
use lillm_telemetry::events::{EventKind, FailurePayload, LifecyclePayload};
use lillm_train::worker::ChildContext;

pub(crate) use self::benchmark::validate as validate_benchmark;
pub(crate) use self::registration::{create_pretrain_run, inspect_prepared};
pub(crate) use self::runtime::validate_evaluation;
pub(crate) use self::stages::{create_stage_run, validate_stage};

type Error = Box<dyn std::error::Error + Send + Sync>;
type Result<T, E = Error> = std::result::Result<T, E>;

/// Operations implemented by the training child dispatcher.
pub(crate) const KINDS: &[JobKind] = &[
    JobKind::Pretrain,
    JobKind::Evaluate,
    JobKind::Benchmark,
    JobKind::Qualify,
    JobKind::Sft,
    JobKind::Lora,
    JobKind::Dpo,
    JobKind::Grpo,
    JobKind::Distill,
    JobKind::StatisticalFit,
    JobKind::StatisticalEvaluate,
    JobKind::StatisticalGenerate,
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
            JobSpec::Benchmark { run_id, config_toml } => {
                benchmark::run(&mut attempt, run_id, &config_toml, envelope.device)
            }
            JobSpec::Qualify { run_id, suites } => {
                qualification::run(&mut attempt, run_id, &suites, envelope.device)
            }
            JobSpec::Sft { run_id, config_toml, resume_checkpoint_id }
            | JobSpec::Lora { run_id, config_toml, resume_checkpoint_id }
            | JobSpec::Dpo { run_id, config_toml, resume_checkpoint_id }
            | JobSpec::Grpo { run_id, config_toml, resume_checkpoint_id }
            | JobSpec::Distill { run_id, config_toml, resume_checkpoint_id } => {
                let kind = attempt.ctx.claim().record.kind;
                stages::run_stage(&mut attempt, run_id, kind, &config_toml, resume_checkpoint_id, envelope.device)
            }
            JobSpec::StatisticalFit { model_id, dataset_id, tokenizer_id, source, order, alpha, limits } => {
                statistical::fit(&mut attempt, statistical::FitRequest { model_id, dataset_id, tokenizer_id, source, order, alpha, limits })
            }
            JobSpec::StatisticalEvaluate { model_id, split, max_batches, compare_checkpoint_id } => {
                statistical::evaluate(&mut attempt, model_id, split, max_batches, compare_checkpoint_id)
            }
            JobSpec::StatisticalGenerate { model_id, prompt, mode, seed, max_new_tokens } => {
                statistical::generate(&mut attempt, model_id, prompt, mode, seed, max_new_tokens)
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
