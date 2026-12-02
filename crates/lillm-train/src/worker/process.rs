use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::os::linux::net::SocketAddrExt;
use std::os::unix::net::{SocketAddr, UnixListener as StdListener, UnixStream as StdStream};
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::process::Child;
use tokio::time::{Instant, timeout_at};
use uuid::Uuid;

use super::{WorkerError, WorkerTiming};

const SOCKET_ENV: &str = "LILLM_WORKER_SESSION";
const MAX_LAUNCH_BYTES: usize = 64 * 1024;

pub(super) const READY: u8 = 1;
pub(super) const NEXT: u8 = 2;
pub(super) const GRANT: u8 = 3;
pub(super) const HEARTBEAT: u8 = 4;
pub(super) const STOP: u8 = 5;
pub(super) const GPU_BUSY: u8 = 6;
pub(super) const DONE: u8 = 7;
pub(super) const VALIDATION: u8 = 8;
pub(super) const RECEIPT: u8 = 9;

pub(super) struct ValidationFrame {
    pub step: u64,
    pub sequence: u64,
    pub event_sha256: [u8; 32],
}

impl ValidationFrame {
    pub fn send(&self, socket: &mut StdStream) -> io::Result<()> {
        let mut frame = [0; 1 + 8 + 8 + 32];
        let mut out = frame.as_mut_slice();
        out.write_all(&[VALIDATION])?;
        out.write_all(&self.step.to_be_bytes())?;
        out.write_all(&self.sequence.to_be_bytes())?;
        out.write_all(&self.event_sha256)?;
        socket.write_all(&frame)
    }

    pub async fn receive(socket: &mut UnixStream) -> io::Result<Self> {
        let step = socket.read_u64().await?;
        let sequence = socket.read_u64().await?;
        let mut event_sha256 = [0; 32];
        socket.read_exact(&mut event_sha256).await?;
        Ok(Self {
            step,
            sequence,
            event_sha256,
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Launch {
    pub home: PathBuf,
    pub database: PathBuf,
    pub job: Uuid,
    pub attempt: Uuid,
    pub fence: u64,
    pub worker: Uuid,
    pub approval: Uuid,
    pub reservation: Uuid,
    pub slot_cost: i64,
    pub timing: WorkerTiming,
}

/// The file stays in place so a process can never lock a replacement inode.
pub(super) fn try_lock(path: &Path) -> io::Result<Option<File>> {
    let fd = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    match fd.try_lock() {
        Ok(()) => Ok(Some(fd)),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(error)) => Err(error),
    }
}

pub(super) fn spawn(
    cmd: &mut tokio::process::Command,
) -> Result<(Child, UnixListener), WorkerError> {
    // Abstract sockets have no filesystem entry to unlink or replace. SO_PEERCRED
    // pins the connection at both ends; the address alone is not a capability.
    let name = format!("lillm-worker-{}", Uuid::now_v7());
    let raw = StdListener::bind_addr(&address(&name)?)?;
    raw.set_nonblocking(true)?;
    let listener = UnixListener::from_std(raw)?;
    let child = cmd
        .env(SOCKET_ENV, name)
        .stdin(Stdio::null())
        .process_group(0)
        .kill_on_drop(true)
        .spawn()?;
    Ok((child, listener))
}

pub(super) async fn accept(listener: UnixListener, pid: u32) -> Result<UnixStream, WorkerError> {
    loop {
        let (socket, _) = listener.accept().await?;
        if peer_pid(&socket)? == pid {
            return Ok(socket);
        }
    }
}

pub(super) fn connect() -> Result<(UnixStream, u32), WorkerError> {
    // Linux /proc/self/stat field 4 is the actual parent PID. The last `)`
    // closes field 2 even if the command name contains parentheses or blanks.
    let stat = std::fs::read("/proc/self/stat")?;
    let end = stat
        .iter()
        .rposition(|&b| b == b')')
        .ok_or(WorkerError::Protocol("invalid process identity"))?;
    let parent = stat[end + 1..]
        .split(u8::is_ascii_whitespace)
        .filter(|field| !field.is_empty())
        .nth(1)
        .and_then(|field| std::str::from_utf8(field).ok()?.parse::<u32>().ok())
        .ok_or(WorkerError::Protocol("invalid parent process identity"))?;
    let name = std::env::var(SOCKET_ENV)
        .map_err(|_| WorkerError::Protocol("missing supervisor session"))?;
    let raw = StdStream::connect_addr(&address(&name)?)?;
    raw.set_nonblocking(true)?;
    let socket = UnixStream::from_std(raw)?;
    if parent <= 1 || peer_pid(&socket)? != parent {
        return Err(WorkerError::Protocol("session peer is not the launcher"));
    }
    Ok((socket, parent))
}

fn address(name: &str) -> io::Result<SocketAddr> {
    SocketAddr::from_abstract_name(name.as_bytes())
}

fn peer_pid(socket: &UnixStream) -> Result<u32, WorkerError> {
    socket
        .peer_cred()?
        .pid()
        .and_then(|pid| u32::try_from(pid).ok())
        .ok_or(WorkerError::Protocol("Linux peer PID unavailable"))
}

pub(super) async fn send_launch(
    socket: &mut UnixStream,
    launch: &Launch,
) -> Result<(), WorkerError> {
    let bytes =
        serde_json::to_vec(launch).map_err(|_| WorkerError::Protocol("cannot encode launch"))?;
    if bytes.len() > MAX_LAUNCH_BYTES {
        return Err(WorkerError::Protocol("launch frame too large"));
    }
    socket.write_u32(bytes.len() as u32).await?;
    socket.write_all(&bytes).await?;
    Ok(())
}

pub(super) async fn receive_launch(socket: &mut UnixStream) -> Result<Launch, WorkerError> {
    let len = socket.read_u32().await? as usize;
    if len == 0 || len > MAX_LAUNCH_BYTES {
        return Err(WorkerError::Protocol("invalid launch frame length"));
    }
    let mut bytes = vec![0; len];
    socket.read_exact(&mut bytes).await?;
    serde_json::from_slice(&bytes).map_err(|_| WorkerError::Protocol("invalid launch frame"))
}

pub(super) async fn stop(
    child: &mut Child,
    socket: Option<&mut UnixStream>,
    timing: WorkerTiming,
    hard_deadline: Instant,
) -> Result<ExitStatus, WorkerError> {
    if let Some(status) = child.try_wait()? {
        return Ok(status);
    }
    if let Some(socket) = socket {
        // Never delay issuing the hard stop because the control socket stalls.
        let stop_deadline = (Instant::now() + timing.shutdown).min(hard_deadline);
        let notify_deadline = (Instant::now() + timing.poll).min(stop_deadline);
        if let Ok(Ok(())) = timeout_at(notify_deadline, socket.write_u8(STOP)).await
            && let Ok(status) = timeout_at(stop_deadline, child.wait()).await
        {
            return Ok(status?);
        }
    }
    if let Some(pid) = child.id() {
        super::group::kill_owned(pid)?;
    }
    timeout_at(Instant::now() + timing.silence(), child.wait())
        .await
        .map_err(|_| WorkerError::Watchdog("could not reap the child after SIGKILL"))?
        .map_err(Into::into)
}
