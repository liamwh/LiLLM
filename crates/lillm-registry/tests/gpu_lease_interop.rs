//! CPU-only cross-process tests for the shared GPU lease.
#![cfg(target_os = "linux")]
#![allow(clippy::expect_used)]

use std::{
    fs,
    path::Path,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use lillm_registry::{GpuLock, LockError, WorkerIdentity};
use lillm_telemetry::ledger::{Ledger, LedgerError};
use serde_json::json;

fn wrapper(home: &Path) -> Command {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut command = Command::new("bash");
    command
        .arg(root.join("scripts/gpu-run.sh"))
        .env("LILLM_HOME", home)
        .env_remove("LILLM_BOOTSTRAP_CONFIG");
    command
}

fn lease(home: &Path) -> Result<GpuLock, LockError> {
    GpuLock::try_acquire(
        home.join("locks"),
        WorkerIdentity::current(false, json!({})),
    )
}

#[test]
fn rust_gpu_lease_blocks_shell_wrapper() {
    let home = tempfile::tempdir().expect("make isolated state directory");
    let home = home.path();
    let held = lease(home).expect("Rust acquires project GPU lease");
    let busy = wrapper(home)
        .arg("--status")
        .output()
        .expect("invoke actual shell wrapper");
    assert_eq!(
        busy.status.code(),
        Some(75),
        "wrapper must reject Rust's flock: {busy:?}"
    );
    drop(held);
    let free = wrapper(home)
        .arg("--status")
        .output()
        .expect("retry wrapper after Rust releases");
    assert!(
        free.status.success(),
        "wrapper can acquire only after Rust drops the same lease: {free:?}"
    );
}

#[tokio::test]
#[ignore = "requires Linux cgroup v2 and a systemd user manager; runs only a CPU readiness script"]
async fn shell_wrapper_gpu_lease_blocks_rust() {
    let home = tempfile::tempdir().expect("make isolated state directory");
    let home = home.path();
    let ready = home.join("ready");
    let release = home.join("release");
    let mut child = wrapper(home)
        .args(["--seconds", "6", "--label", "gpu-lease-interop", "--"])
        .args([
            "bash",
            "-c",
            "touch -- \"$1\"; until [[ -e \"$2\" ]]; do sleep 0.02; done",
            "lease-interop",
        ])
        .arg(&ready)
        .arg(&release)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("launch actual wrapper with CPU-only command");
    let deadline = Instant::now() + Duration::from_secs(8);
    let mut blocked = false;
    let mut activation_blocked = false;
    while !ready.exists() && Instant::now() < deadline {
        if child
            .try_wait()
            .expect("poll contained CPU fixture")
            .is_some()
        {
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    if ready.exists() {
        blocked = matches!(lease(home), Err(LockError::AlreadyHeld { .. }));
        activation_blocked = matches!(
            Ledger::activate_project(home).await,
            Err(LedgerError::BootstrapLeaseBusy)
        );
    }
    fs::write(release, b"release\n").expect("allow CPU command to end without a signal");
    let output = child
        .wait_with_output()
        .expect("wait for wrapper to clean up and settle");
    assert!(
        output.status.success(),
        "wrapper should launch and settle without any GPU work: {output:?}"
    );
    assert!(
        blocked,
        "running command began, but Rust was not excluded by the wrapper's actual lease"
    );
    assert!(
        activation_blocked,
        "cutover must not retire an in-flight bootstrap run"
    );
    assert!(
        lease(home).is_ok(),
        "wrapper must release the lease at the end of settlement"
    );
    let ledger = Ledger::activate_project(home)
        .await
        .expect("import real shell settlement after lease release");
    let imported = ledger
        .bootstrap_autonomy_status()
        .await
        .expect("read allowance")
        .expect("cutover committed");
    assert!(
        imported.settled_micro_eur > 0 && imported.pending == 0,
        "the contained CPU invocation reached the same production accounting"
    );
    let forbidden = home.join("forbidden");
    let refuse = wrapper(home)
        .args(["--seconds", "1", "--", "touch"])
        .arg(&forbidden)
        .output()
        .expect("invoke the retired wrapper");
    assert_eq!(
        refuse.status.code(),
        Some(78),
        "retired wrapper must fail closed: {refuse:?}"
    );
    assert!(
        !forbidden.exists(),
        "a retired source cannot launch and charge again"
    );
}
