//! Linux worker supervisor and its authenticated, reservation-scoped child protocol.
//!
//! The CLI owns the local command and job catalogue. Never construct commands
//! from job payloads. Helpers must be pinned local executables that stay in
//! the supervised Linux process group and are synchronously reaped.

mod accounting;
mod child;
mod group;
mod process;
mod supervisor;

#[cfg(test)]
mod tests;

use std::io;
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use lillm_registry::JobKind;

pub use child::{ChildContext, run_child};
pub use supervisor::supervise;

/// Timing limits for one trusted local worker.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct WorkerTiming {
    /// Registry heartbeat and cancellation poll interval.
    pub poll: Duration,
    /// Staleness threshold before probing a previous worker's process identity.
    pub heartbeat_ttl: Duration,
    /// Longest work unit, including accelerator synchronisation.
    pub max_step: Duration,
    /// Longest time authorising new work in a child, including its startup.
    pub max_runtime: Duration,
    /// Time available for a cooperative stop, including a terminal checkpoint.
    pub shutdown: Duration,
}

impl Default for WorkerTiming {
    fn default() -> Self {
        Self {
            poll: Duration::from_secs(1),
            heartbeat_ttl: Duration::from_secs(30),
            max_step: Duration::from_secs(30),
            max_runtime: Duration::from_secs(300),
            shutdown: Duration::from_secs(10),
        }
    }
}

impl WorkerTiming {
    fn valid(self) -> bool {
        self.poll >= Duration::from_millis(10)
            && self.poll <= self.shutdown
            && self.poll.saturating_mul(3) < self.heartbeat_ttl
            && self.heartbeat_ttl <= Duration::from_secs(86_400)
            && self.max_step >= self.poll
            && self.max_step <= self.max_runtime
            && self.max_runtime <= Duration::from_secs(86_400)
            && self.shutdown <= Duration::from_secs(300)
    }

    fn silence(self) -> Duration {
        self.poll * 3
    }
}

/// Trusted worker launch configuration. No job can change the command or paths.
pub struct WorkerConfig {
    home: PathBuf,
    database_path: PathBuf,
    command: tokio::process::Command,
    cuda: bool,
    kinds: Vec<JobKind>,
    timing: WorkerTiming,
}

impl WorkerConfig {
    /// Configure a worker. `command` must invoke the hidden CLI child route
    /// directly, not through a wrapper or shell. Only registered kinds are claimed.
    pub fn new(home: PathBuf, command: Command, cuda: bool) -> Self {
        Self {
            database_path: home.join("registry.sqlite3"),
            home,
            command: command.into(),
            cuda,
            kinds: Vec::new(),
            timing: WorkerTiming::default(),
        }
    }

    /// Set the shared SQLite file opened by the parent and rechecked by the child.
    #[must_use]
    pub fn with_database_path(mut self, database_path: PathBuf) -> Self {
        self.database_path = database_path;
        self
    }

    /// Set the job kinds implemented by the child catalogue.
    #[must_use]
    pub fn with_job_kinds(mut self, kinds: Vec<JobKind>) -> Self {
        self.kinds = kinds;
        self
    }

    /// Set bounded supervision timings. Invalid limits prevent startup.
    #[must_use]
    pub fn with_timing(mut self, timing: WorkerTiming) -> Self {
        self.timing = timing;
        self
    }
}

/// Failure of the worker supervisor or the metered child protocol.
#[derive(Debug, thiserror::Error)]
pub enum WorkerError {
    /// Invalid or unsupported local configuration.
    #[error("worker configuration: {0}")]
    Configuration(&'static str),
    /// Another supervisor already owns this project home.
    #[error("another worker supervisor owns this project home")]
    AlreadyRunning,
    /// Local process, socket or filesystem error.
    #[error(transparent)]
    Io(#[from] io::Error),
    /// The registry rejected an operation.
    #[error(transparent)]
    Registry(#[from] lillm_registry::RegistryError),
    /// The energy ledger rejected an operation.
    #[error(transparent)]
    Ledger(#[from] lillm_telemetry::ledger::LedgerError),
    /// The accounting source could not verify an interval.
    #[error(transparent)]
    Accounting(#[from] lillm_telemetry::energy::EnergyError),
    /// An inherited session failed validation or violated the protocol.
    #[error("worker child protocol: {0}")]
    Protocol(&'static str),
    /// An attempt cannot start more work. The shutdown grace, if signalled,
    /// is for cleanup only.
    #[error("worker stopped authorising work")]
    Stopped,
    /// Supervision, work or shutdown took longer than its verified limit.
    #[error("worker watchdog: {0}")]
    Watchdog(&'static str),
    /// The registered job handler returned an error.
    #[error("job handler failed: {0}")]
    Handler(#[source] Box<dyn std::error::Error + Send + Sync>),
}
