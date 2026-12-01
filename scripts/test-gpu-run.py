#!/usr/bin/env python3
"""CPU-only checks. Never pass --pause-strata to a wrapper on Zeus."""

import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time


WRAPPER = Path(__file__).with_name("gpu-run.sh").resolve()
PYTHON = Path(sys.executable).resolve()
TRUE = shutil.which("true")
SLEEP = shutil.which("sleep")
STAMP = "2026-11-30T12:00:00Z"


def environment(home, **updates):
    env = os.environ.copy()
    env.pop("LILLM_BOOTSTRAP_CONFIG", None)
    env.update(LILLM_HOME=str(home), **updates)
    return env


def call(home, *args, env=None, stdin=None):
    return subprocess.run(
        [str(WRAPPER), *args], env=env or environment(home), input=stdin,
        capture_output=True, text=True, timeout=8,
    )


def expect(result, code, message=""):
    assert result.returncode == code, (result.args, result.returncode, result.stdout, result.stderr)
    assert message in result.stdout + result.stderr, (message, result.stdout, result.stderr)


def row(run_id, kind, micro, seconds, label="fixture", user="tester", timestamp=STAMP):
    return f"{timestamp}\t{run_id}\t{kind}\t{micro}\t{seconds}\t{label}\t{user}\n".encode()


def accounting(root):
    home = root / "accounting"
    home.mkdir()
    alias = root / "alias"
    alias.symlink_to(home, target_is_directory=True)
    ledger = home / "bootstrap-energy.ledger"
    reserve = row("legacy-123", "reserve", 1_490_000, 300)
    settle = row("legacy-123", "settle", 1_490_000, 301)
    ledger.write_bytes(reserve + settle + row("unresolved", "reserve", 7000, 1))
    expect(call(alias, "--status"), 0, "remaining 0.003000 EUR")
    expect(call(home, "--seconds", "1", "--", TRUE), 78, "would exceed the allowance")
    assert ledger.read_bytes() == reserve + settle + row("unresolved", "reserve", 7000, 1)

    invalid_rows = [
        reserve[:-1],
        reserve + reserve,
        reserve + settle + settle,
        settle + reserve,
        reserve + row("legacy-123", "settle", 1_490_001, 301),
        reserve + row("legacy-123", "settle", 1, 1, label="wrong-label"),
        reserve + row("legacy-123", "settle", 1, 1, user="wrong-user"),
        reserve + row("over-limit", "reserve", 10_001, 1) + settle,
        row("id", "reserve", "01", 1),
        row("id", "reserve", 1, 301),
        row("id", "reserve", 1, 1, timestamp="2026-11-31T12:00:00Z"),
        row("id", "reserve", 1, 1, label="extra\tfield"),
        row("id", "reserve", 1, 1, label="control\x00"),
        row("id", "reserve", 1, 1).replace(b"fixture", b"\x80"),
        row("id", "reserve", 1, 1).replace(b"\n", b"\r\n"),
    ]
    for torn in invalid_rows:
        ledger.write_bytes(torn)
        expect(call(home, "--status"), 78, "invalid ledger")
        expect(call(home, "--", TRUE), 78, "invalid ledger")
        assert ledger.read_bytes() == torn
    ledger.unlink()

    # The canonical inode is held even when invoked through a directory alias.
    lock = home / "locks/gpu.lock"
    with lock.open("ab") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        expect(call(alias, "--status"), 75, "GPU lease is held")
        expect(call(alias, "--", TRUE), 75, "GPU lease is held")

    retired = home / "bootstrap-energy.retired"
    retired.write_bytes(b"cutover may have failed")
    for _ in range(2):
        expect(call(home, "--", TRUE), 78, "is retired")
        expect(call(home, "--recover"), 0)
        expect(call(home, "--status"), 0, "bootstrap retired")
    assert retired.read_bytes() == b"cutover may have failed"
    assert not ledger.exists()


def refusal_cases(root):
    home = root / "refusals"
    home.mkdir()
    config = root / "assumptions.env"
    env = environment(home, LILLM_BOOTSTRAP_CONFIG=str(config))
    default = "BOOTSTRAP_WALL_BOUND_W=1000\nBOOTSTRAP_TARIFF_MICRO_EUR_PER_KWH=600000\n"
    sentinel = root / "unexpected-config-execution"
    for value, error in (
        (default + "BOOTSTRAP_ALLOWANCE_MICRO_EUR=150000000\n", "unknown or duplicate"),
        (default + "BOOTSTRAP_MAX_SECONDS=3600\n", "unknown or duplicate"),
        (default.replace("1000", "999"), "expected a decimal integer"),
        (default.replace("600000", "599999"), "expected a decimal integer"),
        (default.replace("1000", f"$(touch {sentinel})"), "expected a decimal integer"),
        (default.replace("600000", "18446744073709551616"), "expected a decimal integer"),
        (default.replace("1000", "18446744073709551615"), "would exceed the allowance"),
    ):
        config.write_text(value)
        expect(call(home, "--", TRUE, env=env), 78, error)
    assert not sentinel.exists()
    expect(call(home, "--seconds", "301", "--", TRUE), 78, "1..300")
    assert not (home / "bootstrap-energy.ledger").exists()

    if socket.gethostname().partition(".")[0].lower() != "zeus":
        expect(call(home, "--pause-strata", "--", TRUE), 78, "only authorized on Zeus")

    # Deny the launcher by omitting it from PATH, not by simulating systemd.
    bin_dir = root / "no-systemd"
    bin_dir.mkdir()
    (bin_dir / "bash").symlink_to(shutil.which("bash"))
    (bin_dir / "python3").symlink_to(PYTHON)
    expect(call(home, "--", TRUE, env=environment(home, PATH=str(bin_dir))), 69, "containment unavailable")
    assert not (home / "bootstrap-energy.ledger").exists()

    active = home / "bootstrap-energy.active"
    active.write_text("{torn")
    expect(call(home, "--", TRUE), 75, "needs recovery")
    expect(call(home, "--recover"), 74)
    assert active.read_text() == "{torn"
    active.write_text(json.dumps({
        "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "uid": os.getuid(), "host": socket.gethostname().partition(".")[0].lower(),
        "cgroup_ns": os.stat("/proc/self/ns/cgroup").st_ino, "group": None, "strata": [],
    }))
    expect(call(home, "--recover"), 0)
    expect(call(home, "--recover"), 0)
    assert not active.exists()


TREE = """
import os, subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
scratch = Path(sys.argv[1])
scratch.with_suffix('.tmp').write_text(f'{os.getpid()} {child.pid}')
scratch.with_suffix('.tmp').rename(scratch)
if sys.argv[2] == 'exit':
    sys.exit(23)
time.sleep(20)
"""


def wait_for(predicate, limit=6):
    deadline = time.monotonic() + limit
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for the managed processes"
        time.sleep(0.01)


def runnable(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state not in {"Z", "X"}


def containment(root):
    home = root / "probe"
    home.mkdir()
    if not shutil.which("systemd-run") or not Path("/sys/fs/cgroup/cgroup.controllers").is_file():
        print("SKIP real scope checks: systemd-run and unified cgroup v2 are required")
        return
    manager = subprocess.run(["systemctl", "--user", "show", "--property=Version", "--value"],
                             capture_output=True, text=True, timeout=5)
    if manager.returncode != 0:
        print("SKIP real scope checks: no reachable systemd user manager")
        return
    code = "import os, sys; print(sys.stdin.read(), end=''); sys.exit(int(sys.argv[1]))"
    result = call(home, "--seconds", "3", "--", str(PYTHON), "-c", code, "23", stdin="$literal\n")
    expect(result, 23, "using unverified assumptions")
    assert result.stdout == "$literal\n", result.stdout
    expect(call(home, "--status"), 0, "held/spent 0.005167 EUR")

    unrelated = subprocess.Popen([SLEEP, "20"], start_new_session=True)
    try:
        for action, seconds, expected in (
            ("exit", 3, 23), ("timeout", 2, 124), ("cancel", 4, 143), ("crash", 4, -signal.SIGKILL),
        ):
            home = root / action
            home.mkdir()
            started = home / "started"
            proc = subprocess.Popen(
                [str(WRAPPER), "--seconds", str(seconds), "--", str(PYTHON), "-c", TREE, str(started), action],
                env=environment(home), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                wait_for(lambda: started.exists() or proc.poll() is not None, limit=seconds + 1)
                if not started.exists():
                    raise AssertionError(proc.communicate(timeout=2))
                pids = [int(value) for value in started.read_text().split()]
                if action != "exit":
                    assert all(runnable(pid) for pid in pids), pids
                    expect(call(home, "--status"), 75, "GPU lease is held")
                    assert (home / "bootstrap-energy.ledger").read_bytes().count(b"\treserve\t") == 1
                if action == "cancel":
                    proc.terminate()
                if action == "crash":
                    proc.kill()
                _, stderr = proc.communicate(timeout=6)
                assert proc.returncode == expected, stderr
                expect(call(home, "--status"), 0)
                assert not any(runnable(pid) for pid in pids), pids
                assert unrelated.poll() is None, "the wrapper touched an unrelated process"
                if action == "crash":
                    assert b"\tsettle\t" not in (home / "bootstrap-energy.ledger").read_bytes()
                assert not (home / "bootstrap-energy.active").exists()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.communicate(timeout=6)
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=2)


def main():
    with tempfile.TemporaryDirectory(prefix="lillm-gpu-run-test-") as temporary:
        root = Path(temporary)
        accounting(root)
        refusal_cases(root)
        containment(root)
    print("CPU wrapper checks passed")


if __name__ == "__main__":
    main()
