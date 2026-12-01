//! Inference entrypoints for the authenticated, budgeted worker child.

mod export;
mod generate;
mod inspect;
mod source;

use std::io;
use std::path::PathBuf;

use burn::prelude::Device;
use lillm_core::config::ModelConfig;
use lillm_data::tokenizer::{BpeTokenizer, SpecialToken};
use lillm_registry::specs::DeviceSelection;
use lillm_registry::{Db, JobKind};
use lillm_telemetry::events::{StreamId, StreamKind};
use lillm_telemetry::jsonl::{FlushPolicy, JsonlLog};
use lillm_train::config::DeviceConfig;
use lillm_train::worker::{ChildContext, WorkerError};

pub(crate) use export::{export_model, quantise, verify_published};
pub(crate) use generate::generate;
pub(crate) use inspect::inspect;

pub(crate) const KINDS: &[JobKind] = &[
    JobKind::Generate,
    JobKind::Inspect,
    JobKind::ExportModel,
    JobKind::Quantise,
];

type JobResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

async fn db(child: &ChildContext) -> JobResult<Db> {
    Ok(Db::open(child.home().join("registry.sqlite3")).await?)
}

fn device(child: &ChildContext, cpu_only: bool) -> JobResult<Device> {
    let config = match child.envelope().device {
        DeviceSelection::Cpu => DeviceConfig::Cpu,
        DeviceSelection::Cuda if cpu_only => {
            return Err(invalid("export and its independent validation require CPU").into());
        }
        // The worker is launched on the owner's selected visible device. Do
        // not resolve a CUDA device at all on CPU paths.
        DeviceSelection::Cuda => DeviceConfig::Cuda { index: 0 },
    };
    Ok(config.resolve()?)
}

fn check_running(child: &ChildContext) -> Result<(), WorkerError> {
    if child.cancellation_token().is_cancelled() {
        return Err(WorkerError::Stopped);
    }
    Ok(())
}

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason.into())
}

fn attempt_dir(child: &ChildContext) -> PathBuf {
    let (root, id) = child
        .run_id()
        .map_or(("jobs", child.job_id()), |id| ("runs", id));
    child
        .home()
        .join(root)
        .join(id.to_string())
        .join("attempts")
        .join(child.attempt_id().to_string())
}

fn log(child: &ChildContext, kind: StreamKind) -> JobResult<JsonlLog> {
    let stream = StreamId::new(
        child.run_id().unwrap_or_else(|| child.job_id()),
        child.attempt_id(),
        kind,
    );
    let (mut output, _) = JsonlLog::open(&attempt_dir(child), &stream)?;
    output.set_flush_policy(FlushPolicy::EveryWrite);
    Ok(output)
}

fn continuation(tokenizer: &BpeTokenizer, prompt: &str) -> Vec<u16> {
    let mut ids = vec![SpecialToken::Bos.id()];
    ids.extend(tokenizer.encode(prompt));
    ids
}

fn check_depth(config: &ModelConfig, loops: Option<u32>) -> io::Result<()> {
    match (config.recurrence(), loops) {
        (None, None) => Ok(()),
        (Some(recurrence), Some(n))
            if (1..=recurrence.max_inference_loops.min(64)).contains(&n) =>
        {
            Ok(())
        }
        _ => Err(invalid(
            "loop_count is required only for a Loop checkpoint and must be within its inference bound (at most 64)",
        )),
    }
}
