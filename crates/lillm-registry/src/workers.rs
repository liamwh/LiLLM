//! Local worker identity, process liveness and the exclusive GPU lock.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::sqlite::{SqliteConnection, SqliteRow};
use uuid::Uuid;

use crate::RegistryError;
use crate::db::{Column, text_enum};

/// Identity of one worker process incarnation. Generate a new ID on every restart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerIdentity {
    /// Unique worker incarnation ID.
    pub worker_id: Uuid,
    /// Host running the worker.
    pub hostname: String,
    /// Local process ID.
    pub pid: u32,
    /// Linux `/proc/<pid>/stat` field 22, in ticks since boot, when available.
    pub process_start_time_ticks: Option<u64>,
    /// Linux kernel boot ID, when available.
    pub boot_id: Option<String>,
    /// Whether this worker can run CUDA jobs.
    pub cuda: bool,
    /// Worker and runtime version metadata.
    pub versions: Value,
}

impl WorkerIdentity {
    /// Generate an identity for the current process using available host metadata.
    pub fn current(cuda: bool, versions: Value) -> Self {
        let pid = std::process::id();
        #[cfg(target_os = "linux")]
        let (hostname, process_start_time_ticks, boot_id) = (
            proc_value("/proc/sys/kernel/hostname").ok(),
            process_stat(pid).ok().map(|stat| stat.start_ticks),
            proc_value("/proc/sys/kernel/random/boot_id").ok(),
        );
        #[cfg(not(target_os = "linux"))]
        let (hostname, process_start_time_ticks, boot_id) = (None, None, None);

        Self {
            worker_id: Uuid::now_v7(),
            hostname: hostname
                .or_else(|| std::env::var("HOSTNAME").ok())
                .or_else(|| std::env::var("COMPUTERNAME").ok())
                .unwrap_or_else(|| "unknown".into()),
            pid,
            process_start_time_ticks,
            boot_id,
            cuda,
            versions,
        }
    }

    pub(crate) fn from_row(row: &SqliteRow) -> Result<Self, sqlx::Error> {
        Ok(Self {
            worker_id: Column::decode(row, "worker_id")?,
            hostname: Column::decode(row, "hostname")?,
            pid: Column::decode(row, "pid")?,
            process_start_time_ticks: Column::decode(row, "process_start_time_ticks")?,
            boot_id: Column::decode(row, "boot_id")?,
            cuda: Column::decode(row, "cuda")?,
            versions: Column::decode(row, "versions_json")?,
        })
    }
}

text_enum! {
    /// Last known state of a registered worker.
    pub enum WorkerState {
        /// Worker registered and has not been confirmed dead.
        Online => "online",
        /// Recovery confirmed the worker process is gone.
        Offline => "offline",
    }
}

/// Persisted worker identity and health.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerRecord {
    /// Identity and version metadata.
    #[serde(flatten)]
    pub identity: WorkerIdentity,
    /// Last recorded registry heartbeat.
    pub last_heartbeat_at: Timestamp,
    /// Last observed worker state.
    pub state: WorkerState,
}

impl sqlx::FromRow<'_, SqliteRow> for WorkerRecord {
    fn from_row(row: &SqliteRow) -> Result<Self, sqlx::Error> {
        Ok(Self {
            identity: WorkerIdentity::from_row(row)?,
            last_heartbeat_at: Column::decode(row, "last_heartbeat_at")?,
            state: Column::decode(row, "state")?,
        })
    }
}

pub(crate) async fn heartbeat_worker(
    conn: &mut SqliteConnection,
    identity: &WorkerIdentity,
    now: Timestamp,
) -> Result<(), RegistryError> {
    let updated = sqlx::query(
        "INSERT INTO workers (worker_id, hostname, pid, process_start_time_ticks, boot_id,
                              cuda, versions_json, last_heartbeat_at, state)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 'online')
         ON CONFLICT (worker_id) DO UPDATE SET
            cuda = excluded.cuda, versions_json = excluded.versions_json,
            last_heartbeat_at = max(workers.last_heartbeat_at, excluded.last_heartbeat_at)
         WHERE workers.state = 'online' AND workers.hostname = excluded.hostname
           AND workers.pid = excluded.pid
           AND workers.process_start_time_ticks IS excluded.process_start_time_ticks
           AND workers.boot_id IS excluded.boot_id",
    )
    .bind(identity.worker_id.encode())
    .bind(identity.hostname.as_str())
    .bind(identity.pid)
    .bind(identity.process_start_time_ticks.encode())
    .bind(identity.boot_id.as_deref())
    .bind(identity.cuda)
    .bind(identity.versions.encode())
    .bind(now.encode())
    .execute(conn)
    .await?;
    if updated.rows_affected() == 0 {
        return Err(RegistryError::WorkerIdentityMismatch(identity.worker_id));
    }
    Ok(())
}

/// Process probe used in recovery. Return `true` if death cannot be established.
pub trait WorkerLiveness: Send + Sync {
    /// Whether this exact process incarnation may still be alive.
    fn is_alive(&self, identity: &WorkerIdentity) -> bool;
}

/// Local operating-system process probe. On non-Linux systems, cannot prove death.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemLiveness;

impl WorkerLiveness for SystemLiveness {
    fn is_alive(&self, identity: &WorkerIdentity) -> bool {
        process_is_alive(
            identity.pid,
            identity.process_start_time_ticks,
            identity.boot_id.as_deref(),
        )
    }
}

#[cfg(target_os = "linux")]
fn proc_value(path: impl AsRef<Path>) -> io::Result<String> {
    fs::read_to_string(path).map(|mut value| {
        value.truncate(value.trim_end().len());
        value
    })
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
struct ProcessStat {
    start_ticks: u64,
    exited: bool,
}

#[cfg(target_os = "linux")]
fn process_stat(pid: u32) -> io::Result<ProcessStat> {
    // comm (field 2) can contain spaces, newlines and closing parentheses. Its
    // last closing parenthesis precedes field 3, the process state.
    let stat = fs::read(format!("/proc/{pid}/stat"))?;
    let bad_stat = || io::Error::new(io::ErrorKind::InvalidData, "invalid /proc process stat");
    let end_of_comm = stat.iter().rposition(|&b| b == b')').ok_or_else(bad_stat)?;
    let mut fields = stat[end_of_comm + 1..]
        .split(u8::is_ascii_whitespace)
        .filter(|field| !field.is_empty());
    let state = fields.next().ok_or_else(bad_stat)?;
    let start_ticks = fields
        .nth(18)
        .and_then(|field| std::str::from_utf8(field).ok()?.parse().ok())
        .ok_or_else(bad_stat)?;
    Ok(ProcessStat {
        start_ticks,
        exited: matches!(state, b"Z" | b"X" | b"x"),
    })
}

#[cfg(target_os = "linux")]
fn process_is_alive(pid: u32, ticks: Option<u64>, boot_id: Option<&str>) -> bool {
    if let Some(expected) = boot_id
        && let Ok(actual) = proc_value("/proc/sys/kernel/random/boot_id")
        && actual != expected
    {
        return false;
    }
    match process_stat(pid) {
        Ok(stat) => !stat.exited && ticks.is_none_or(|expected| stat.start_ticks == expected),
        // A missing procfs cannot establish that an individual PID is dead.
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            process_stat(std::process::id()).is_err()
        }
        Err(_) => true,
    }
}

#[cfg(not(target_os = "linux"))]
fn process_is_alive(_pid: u32, _ticks: Option<u64>, _boot_id: Option<&str>) -> bool {
    true
}

/// Wall-clock runtime limit for a supervised process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessLifetimeLimit {
    /// Maximum process runtime.
    pub max_runtime: Duration,
}

/// Timings used by worker supervision and queue recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Watchdog {
    /// Interval after which a worker or job heartbeat is considered stale.
    pub heartbeat_ttl: Duration,
    /// Maximum duration allowed for one worker step before the supervisor intervenes.
    pub max_step_duration: Duration,
}

impl Default for Watchdog {
    fn default() -> Self {
        Self {
            heartbeat_ttl: Duration::from_secs(30),
            max_step_duration: Duration::from_secs(300),
        }
    }
}

/// Diagnostic identity published by the GPU lock holder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Holder {
    /// ID of the worker that acquired the lock.
    pub worker_id: Uuid,
    /// Local process ID.
    pub pid: u32,
    /// Process start time in Linux clock ticks since boot, when available.
    pub process_start_time_ticks: Option<u64>,
    /// Kernel boot ID, when available.
    pub boot_id: Option<String>,
    /// Time the process acquired the lock.
    pub acquired_at: Timestamp,
    /// Whether the recorded process may still be alive. This is probed, not persisted.
    #[serde(skip)]
    pub alive: bool,
}

/// Failure to acquire or publish the GPU lock.
#[derive(Debug, thiserror::Error)]
pub enum LockError {
    /// Another open file handle holds the advisory lock.
    #[error("GPU lock is already held")]
    AlreadyHeld {
        /// Best-effort sidecar data; the actual owner may not yet have published it.
        holder: Option<Value>,
    },
    /// Opening, locking or publishing the sidecar failed.
    #[error(transparent)]
    Io(#[from] io::Error),
    /// Encoding the holder metadata failed.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

const GPU_LOCK: &str = "gpu.lock";
const GPU_HOLDER: &str = "gpu.lock.holder.json";

/// Exclusive nonblocking GPU lock for cooperating local workers (ADR-004).
///
/// The open file handle is authoritative; the sidecar is only diagnostic. The
/// lock file itself is never removed, since replacing its inode would let two
/// processes acquire different locks at the same path.
#[must_use = "dropping the guard releases the GPU lock"]
#[derive(Debug)]
pub struct GpuLock {
    _file: File,
    holder_path: PathBuf,
}

impl GpuLock {
    /// Acquire the lock and atomically publish holder metadata while it is held.
    pub fn try_acquire(
        locks_dir: impl AsRef<Path>,
        holder: WorkerIdentity,
    ) -> Result<Self, LockError> {
        let locks_dir = locks_dir.as_ref();
        fs::create_dir_all(locks_dir)?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(locks_dir.join(GPU_LOCK))?;
        let holder_path = locks_dir.join(GPU_HOLDER);
        match file.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => {
                return Err(LockError::AlreadyHeld {
                    holder: read_holder(&holder_path),
                });
            }
            Err(fs::TryLockError::Error(error)) => return Err(error.into()),
        }

        let stored = Holder {
            worker_id: holder.worker_id,
            pid: holder.pid,
            process_start_time_ticks: holder.process_start_time_ticks,
            boot_id: holder.boot_id,
            acquired_at: Timestamp::now(),
            alive: true,
        };
        let temp_path = locks_dir.join(format!("gpu.lock.holder.{}.tmp", Uuid::now_v7()));
        let mut temp = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temp_path)?;
        let published = (|| {
            serde_json::to_writer(&mut temp, &stored)?;
            temp.sync_all()?;
            drop(temp);
            fs::rename(&temp_path, &holder_path)?;
            Ok::<(), LockError>(())
        })();
        if published.is_err() {
            let _ = fs::remove_file(&temp_path);
        }
        published?;
        Ok(Self {
            _file: file,
            holder_path,
        })
    }

    /// Read the sidecar and probe the recorded process. This does not test flock ownership.
    pub fn current_holder(locks_dir: impl AsRef<Path>) -> Option<Holder> {
        let mut holder: Holder = read_holder(&locks_dir.as_ref().join(GPU_HOLDER))?;
        holder.alive = process_is_alive(
            holder.pid,
            holder.process_start_time_ticks,
            holder.boot_id.as_deref(),
        );
        Some(holder)
    }
}

impl Drop for GpuLock {
    fn drop(&mut self) {
        // Drop runs before the file handle closes, so the next owner cannot
        // publish a sidecar which is then deleted by this owner.
        if let Err(error) = fs::remove_file(&self.holder_path)
            && error.kind() != io::ErrorKind::NotFound
        {
            tracing::warn!(path = ?self.holder_path, %error, "could not remove GPU holder sidecar");
        }
    }
}

fn read_holder<T: serde::de::DeserializeOwned>(path: &Path) -> Option<T> {
    serde_json::from_reader(std::io::BufReader::new(File::open(path).ok()?)).ok()
}
