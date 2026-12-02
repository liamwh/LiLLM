//! SQLite records and a durable, fenced job queue shared by the control plane and worker.

#![forbid(unsafe_code)]

mod db;
pub mod jobs;
pub mod manual_selections;
pub mod records;
pub mod specs;
pub mod workers;

pub use db::{Db, Page, RegistryError, combined_migrations, migrations};
pub use jobs::{
    CancelOutcome, ClaimedJob, EnqueueOutcome, JobEvent, JobFilter, JobKind, JobQueue, JobRecord,
    JobStatus, NewJob, RecoveryReport, transition,
};
pub use records::{
    CheckpointRecord, DatasetRecord, DiskSpace, ExperimentRecord, ExperimentStatus, ExportKind,
    ExportRecord, ExportStatus, IdempotencyKeyRecord, ModelConfigRecord, ReconciliationReport,
    Registry, ResourceStatus, RunRecord, TokenizerRecord,
};
pub use workers::{
    GpuLock, Holder, LockError, ProcessLifetimeLimit, SystemLiveness, Watchdog, WorkerIdentity,
    WorkerLiveness, WorkerRecord, WorkerState,
};

#[cfg(test)]
mod tests;
