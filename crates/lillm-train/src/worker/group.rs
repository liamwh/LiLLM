use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

use rustix::process::{
    Pid, Signal, getpgrp, getpid, kill_current_process_group, kill_process_group,
};
use serde::{Deserialize, Serialize};
use tokio::time::{Instant, sleep};

use super::{WorkerError, WorkerTiming};

const JOURNAL: &str = "worker-child.json";
const MAX_RECORD_BYTES: u64 = 512;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Group {
    pgid: u32,
    boot_id: String,
    pid_namespace: u64,
}

pub(super) fn require_leader() -> Result<(), WorkerError> {
    if getpid() == getpgrp() && getpid() != Pid::INIT {
        Ok(())
    } else {
        Err(WorkerError::Protocol(
            "child must lead an isolated process group",
        ))
    }
}

pub(super) fn kill_self() -> ! {
    // require_leader was checked before the first permit. The dedicated
    // launcher and its allowlisted subprocesses do not change groups.
    if let Err(error) = kill_current_process_group(Signal::KILL) {
        tracing::error!(%error, "could not hard-stop worker process group");
    }
    std::process::exit(125);
}

pub(super) fn kill_owned(pgid: u32) -> Result<(), WorkerError> {
    // Only call for the original direct child, before it has been reaped. The
    // kernel can't recycle that PID while this parent owns the wait record.
    let pgid = i32::try_from(pgid)
        .ok()
        .filter(|&id| id > 1)
        .and_then(Pid::from_raw)
        .ok_or(WorkerError::Protocol("invalid child process group"))?;
    if let Err(error) = kill_process_group(pgid, Signal::KILL)
        && error != rustix::io::Errno::SRCH
    {
        return Err(io::Error::from(error).into());
    }
    Ok(())
}

impl Group {
    pub fn publish(locks: &Path, pgid: u32, boot_id: &str) -> Result<Self, WorkerError> {
        // Publish atomically before granting work. A crash during serialisation
        // leaves at most a temp file from a child that could not compute.
        let group = Self {
            pgid,
            boot_id: boot_id.to_owned(),
            pid_namespace: pid_namespace()?,
        };
        let mut file = tempfile::NamedTempFile::new_in(locks)?;
        serde_json::to_writer(&mut file, &group).map_err(io::Error::other)?;
        file.as_file().sync_all()?;
        file.persist_noclobber(locks.join(JOURNAL))
            .map_err(|error| error.error)?;
        File::open(locks)?.sync_all()?;
        Ok(group)
    }

    pub fn load(locks: &Path) -> Result<Option<Self>, WorkerError> {
        let file = match File::open(locks.join(JOURNAL)) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let mut bytes = Vec::new();
        file.take(MAX_RECORD_BYTES + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_RECORD_BYTES {
            return Err(WorkerError::Protocol(
                "worker process group journal is too large",
            ));
        }
        let group: Self = serde_json::from_slice(&bytes).map_err(io::Error::other)?;
        if group.pgid <= 1 || uuid::Uuid::parse_str(&group.boot_id).is_err() {
            return Err(WorkerError::Protocol(
                "invalid worker process group journal",
            ));
        }
        Ok(Some(group))
    }

    pub fn live(&self, boot_id: &str) -> Result<bool, WorkerError> {
        if self.boot_id != boot_id {
            return Ok(false);
        }
        if self.pid_namespace != pid_namespace()? {
            return Err(WorkerError::Protocol(
                "cannot verify a group in another PID namespace",
            ));
        }
        // /proc scans do not signal or reap anyone. An already recycled PGID
        // can delay admission, but can never cause stopping an unrelated job.
        for entry in fs::read_dir("/proc")? {
            let entry = entry?;
            if entry
                .file_name()
                .to_str()
                .and_then(|id| id.parse::<u32>().ok())
                .is_none()
            {
                continue;
            }
            let stat = match fs::read(entry.path().join("stat")) {
                Ok(stat) => stat,
                // Processes belonging to this group run with the same UID
                // and cannot acquire privileges or leave the group.
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
                    ) =>
                {
                    continue;
                }
                Err(error)
                    if error.raw_os_error() == Some(rustix::io::Errno::SRCH.raw_os_error()) =>
                {
                    continue;
                }
                Err(error) => return Err(error.into()),
            };
            if is_live_member(&stat, self.pgid)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub async fn wait_empty(
        &self,
        boot_id: &str,
        timing: WorkerTiming,
        deadline: Instant,
    ) -> Result<(), WorkerError> {
        loop {
            if !self.live(boot_id)? {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(WorkerError::Watchdog(
                    "could not verify shutdown of the entire worker group",
                ));
            }
            sleep(timing.poll).await;
        }
    }

    pub fn remove(locks: &Path) -> Result<(), WorkerError> {
        fs::remove_file(locks.join(JOURNAL))?;
        File::open(locks)?.sync_all()?;
        Ok(())
    }
}

fn pid_namespace() -> io::Result<u64> {
    Ok(fs::metadata("/proc/self/ns/pid")?.ino())
}

fn is_live_member(stat: &[u8], group: u32) -> Result<bool, WorkerError> {
    let invalid = || WorkerError::Protocol("could not parse Linux process group");
    let end = stat.iter().rposition(|&b| b == b')').ok_or_else(invalid)?;
    let mut fields = stat[end + 1..]
        .split(u8::is_ascii_whitespace)
        .filter(|field| !field.is_empty());
    let state = fields.next().ok_or_else(invalid)?;
    let pgid = fields
        .nth(1)
        .and_then(|field| std::str::from_utf8(field).ok()?.parse::<u32>().ok())
        .ok_or_else(invalid)?;
    Ok(pgid == group && !matches!(state, b"Z" | b"X" | b"x"))
}
