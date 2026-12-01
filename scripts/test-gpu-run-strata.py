#!/usr/bin/env python3
"""CPU-only Strata pause/restore checks against a fake systemctl on PATH.

No real systemd unit is changed: every `systemctl --user` call is intercepted.
Runs real contained CPU commands under real user scopes, but the Strata state
machine is simulated. Never run against the real Strata units."""

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

WRAPPER = Path(__file__).with_name("gpu-run.sh").resolve()
UNITS = ("strata.service", "strata-abliterated.service")

FAKE = r"""#!/usr/bin/env python3
import json, os, sys, time
args = sys.argv[2:]
if args and args[0] == "--no-ask-password": args = args[1:]
state_file = os.environ["FAKE_STATE"]
state = json.load(open(state_file))
log = open(os.environ["FAKE_LOG"], "a")
log.write(" ".join(args) + "\n"); log.flush()
if args[0] == "show" and "--property=Version" in args:
    print("260"); sys.exit(0)
if args[0] == "show":
    unit = args[-1]
    key = args[1].split("=", 1)[1].split(",")
    active = "active" if state.get(unit) else "inactive"
    props = {"Id": unit, "LoadState": "loaded", "ActiveState": active}
    print("\n".join(f"{k}={props[k]}" for k in key))
    if os.environ.get("FAKE_HANG_UNIT") == unit and os.environ.get("FAKE_HANG_ARMED"):
        os.environ.pop("FAKE_HANG_ARMED"); time.sleep(30)
    sys.exit(0)
verb = next((a for a in args if a in ("stop", "start")), None)
if verb:
    units = [a for a in args if a.endswith(".service")]
    if os.environ.get("FAKE_FAIL") == verb:
        sys.exit(1)
    for u in units: state[u] = verb == "start"
    json.dump(state, open(state_file, "w"))
    sys.exit(0)
sys.exit(0)
"""


def env_for(root, home, state_file, log, **extra):
    bin_dir = root / "bin"
    env = os.environ.copy()
    env.pop("LILLM_BOOTSTRAP_CONFIG", None)
    env.update(
        LILLM_HOME=str(home), PATH=f"{bin_dir}:{os.environ['PATH']}",
        FAKE_STATE=str(state_file), FAKE_LOG=str(log), **extra,
    )
    return env


def systemctl_calls(log):
    return [next(w for w in line.split(" ")[1:] if w in ("stop", "start")) + ":"
            + ",".join(w for w in line.split(" ")[1:] if w.endswith(".service"))
            for line in log.read_text().splitlines() if not line.startswith("show")]


def main():
    assert os.uname().nodename.split(".")[0].lower() == "zeus", "hostname gate"
    root = Path(tempfile.mkdtemp(prefix="lillm-strata-test."))
    (root / "bin").mkdir()
    fake = root / "bin" / "systemctl"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    state_file, log = root / "state.json", root / "calls.log"
    log.touch()
    home = root / "home"
    home.mkdir()
    true = shutil.which("true")

    def run(*args, **kw):
        return subprocess.run([str(WRAPPER), *args], capture_output=True, text=True,
                              timeout=60, **kw)

    results = []

    # 1. Success: both units running -> stopped before command, restored after.
    state_file.write_text(json.dumps({u: True for u in UNITS}))
    r = run("--pause-strata", "--seconds", "5", "--label", "ok", "--", true,
            env=env_for(root, home, state_file, log))
    assert r.returncode == 0, r.stderr
    calls = systemctl_calls(log)
    assert calls == ["stop:strata.service,strata-abliterated.service",
                     "start:strata.service,strata-abliterated.service"], calls
    assert json.loads(state_file.read_text()) == {u: True for u in UNITS}
    assert not (home / "bootstrap-energy.active").exists()
    ledger = (home / "bootstrap-energy.ledger").read_text()
    assert ledger.count("reserve") == 1 and ledger.count("settle") == 1, ledger
    results.append("success: stop before, start after, both units active again")

    # 2. Only previously running units are restored; inactive ones are never touched.
    log.write_text("")
    state_file.write_text(json.dumps({UNITS[0]: True, UNITS[1]: False}))
    r = run("--pause-strata", "--seconds", "5", "--label", "partial", "--", true,
            env=env_for(root, home, state_file, log))
    assert r.returncode == 0, r.stderr
    calls = systemctl_calls(log)
    assert calls == ["stop:strata.service", "start:strata.service"], calls
    assert json.loads(state_file.read_text()) == {UNITS[0]: True, UNITS[1]: False}
    results.append("partial: inactive unit untouched, only the running one restored")

    # 3. Command fails: restore still happens, command's exit code propagates.
    log.write_text("")
    state_file.write_text(json.dumps({u: True for u in UNITS}))
    r = run("--pause-strata", "--seconds", "5", "--label", "fail", "--",
            "/bin/sh", "-c", "exit 7", env=env_for(root, home, state_file, log))
    assert r.returncode == 7, (r.returncode, r.stderr)
    assert "start:strata.service,strata-abliterated.service" in systemctl_calls(log)
    assert json.loads(state_file.read_text()) == {u: True for u in UNITS}
    results.append("failure: command exit 7 propagated, Strata restored")

    # 4. Cancellation (SIGTERM to wrapper): managed tree stops, Strata restored.
    log.write_text("")
    r = subprocess.Popen([str(WRAPPER), "--pause-strata", "--seconds", "30", "--label", "cancel",
                          "--", "/bin/sleep", "30"],
                         env=env_for(root, home, state_file, log),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    deadline = time.time() + 10
    while not any(c.startswith("stop:") for c in systemctl_calls(log)) and time.time() < deadline:
        time.sleep(0.05)
    assert any(c.startswith("stop:") for c in systemctl_calls(log)), "Strata was never stopped"
    time.sleep(0.3)
    r.send_signal(signal.SIGTERM)
    out, err = r.communicate(timeout=15)
    assert r.returncode == 143, (r.returncode, err)
    assert "start:strata.service,strata-abliterated.service" in systemctl_calls(log)
    assert json.loads(state_file.read_text()) == {u: True for u in UNITS}
    assert not (home / "bootstrap-energy.active").exists()
    results.append("cancel: SIGTERM -> 143, managed sleep killed, Strata restored")

    # 5. Restore fails: recovery record survives, admission is blocked until --recover succeeds.
    log.write_text("")
    state_file.write_text(json.dumps({u: True for u in UNITS}))
    r = run("--pause-strata", "--seconds", "5", "--label", "restorefail", "--", true,
            env=env_for(root, home, state_file, log, FAKE_FAIL="start"))
    assert r.returncode == 74, (r.returncode, r.stderr)
    assert "Strata restore failed" in r.stderr, r.stderr
    assert (home / "bootstrap-energy.active").exists(), "recovery record must survive"
    assert json.loads(state_file.read_text()) == {u: False for u in UNITS}, "units still stopped"
    r2 = run("--seconds", "5", "--", true, env=env_for(root, home, state_file, log))
    assert r2.returncode == 75 and "needs recovery" in r2.stderr, (r2.returncode, r2.stderr)
    # A recover that still cannot restore must fail and keep the record.
    r3 = run("--recover", env=env_for(root, home, state_file, log, FAKE_FAIL="start"))
    assert r3.returncode == 74 and "Strata restore failed" in r3.stderr, (r3.returncode, r3.stderr)
    assert (home / "bootstrap-energy.active").exists(), "record must survive a failed --recover"
    assert json.loads(state_file.read_text()) == {u: False for u in UNITS}, "units still stopped"
    log.write_text("")
    r4 = run("--recover", env=env_for(root, home, state_file, log))  # FAKE_FAIL unset -> works
    assert r4.returncode == 0, (r4.returncode, r4.stderr)
    assert "start:strata.service,strata-abliterated.service" in systemctl_calls(log)
    assert json.loads(state_file.read_text()) == {u: True for u in UNITS}
    assert not (home / "bootstrap-energy.active").exists()
    r5 = run("--seconds", "5", "--", true, env=env_for(root, home, state_file, log))
    assert r5.returncode == 0, r5.stderr
    results.append("restore failure: record kept, admission blocked (75), --recover retries then unblocks")

    # 6. Strata refuses to stop: no command is started, and the unit is left as-is.
    log.write_text("")
    state_file.write_text(json.dumps({u: True for u in UNITS}))
    marker = home / "started"
    r = run("--pause-strata", "--seconds", "5", "--label", "nostop", "--",
            "/bin/sh", "-c", f"touch {marker}", env=env_for(root, home, state_file, log, FAKE_FAIL="stop"))
    assert r.returncode == 74, (r.returncode, r.stderr)
    assert "stop" in r.stderr, r.stderr
    assert not marker.exists(), "command must not start when Strata is still running"
    assert json.loads(state_file.read_text()) == {u: True for u in UNITS}
    results.append("stop refused: command never started, units untouched")

    shutil.rmtree(root)
    for line in results:
        print("PASS", line)
    print("Strata pause/restore checks passed (fake systemctl; real units untouched)")


if __name__ == "__main__":
    sys.exit(main())
