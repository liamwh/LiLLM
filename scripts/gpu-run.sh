#!/usr/bin/env bash
# Keep stdin available to the managed command. Python handles fsync, flock,
# signal delivery and cgroup inspection with no third-party dependencies.
exec python3 -I /dev/fd/3 "$0" "$@" 3<<'PY'
import argparse
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import pwd
import re
import select
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import uuid


ALLOWANCE = 1_500_000
MAX_SECONDS = 300
MARGIN_SECONDS = 30
UINT64_MAX = (1 << 64) - 1
INPUT_FLOORS = {
    "BOOTSTRAP_WALL_BOUND_W": 1000,
    "BOOTSTRAP_TARIFF_MICRO_EUR_PER_KWH": 600_000,
}
CGROUP_ROOT = Path("/sys/fs/cgroup")
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
STRATA = ("strata.service", "strata-abliterated.service")
SYSTEMCTL_QUERY_SECONDS = 8
STRATA_JOB_SECONDS = 120
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)
FILE_FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK
TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
ROW_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
FIELD = re.compile(r"[^\x00-\x1f\x7f]+")
BOOT_FORMAT = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
SCOPE_NAME = re.compile(r"lillm-gpu-[0-9a-f]{32}\.scope")
STRATA_JOB_MODE = "--job-mode=ignore-requirements"
SCRIPT = Path(sys.argv[1]).resolve()

# systemd-run --scope execs this in place after enrolling its own PID. Keep
# the workload gated until the guardian independently confirms that enrollment.
GATE = """
import os, sys
fd = int(sys.argv[1])
if os.read(fd, 1) != b"1":
    sys.exit(125)
os.close(fd)
with open("/proc/self/cgroup") as groups:
    if not any(line.startswith("0::") and line.rstrip().endswith("/" + sys.argv[2])
               for line in groups):
        sys.exit(125)
try:
    os.execvpe(sys.argv[3], sys.argv[3:], os.environ)
except OSError as error:
    print(f"gpu-run: {error}", file=sys.stderr)
    sys.exit(127)
"""


class Refusal(Exception):
    def __init__(self, message, code=78):
        super().__init__(message)
        self.code = code


def note(message):
    # A caller that closed its logs must not prevent cleanup.
    with suppress(BrokenPipeError):
        print(f"gpu-run: {message}", file=sys.stderr, flush=True)


def decimal(value, low, high):
    if len(value) > len(str(high)) or not re.fullmatch(r"0|[1-9][0-9]*", value):
        raise ValueError(f"expected a decimal integer in {low}..{high}")
    number = int(value)
    if not low <= number <= high:
        raise ValueError(f"expected a decimal integer in {low}..{high}")
    return number


def config():
    path = Path(os.environ.get(
        "LILLM_BOOTSTRAP_CONFIG", SCRIPT.parent.parent / "configs/bootstrap-energy.env"
    ))
    values = {}
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, _, value = line.partition("=")
            if key not in INPUT_FLOORS or key in values:
                raise Refusal(f"{path}:{line_no}: unknown or duplicate assumption")
            try:
                values[key] = decimal(value, INPUT_FLOORS[key], UINT64_MAX)
            except ValueError as error:
                raise Refusal(f"{path}:{line_no}: {key}: {error}") from error
    if values.keys() != INPUT_FLOORS.keys():
        raise Refusal(f"{path}: missing power or tariff assumption")
    return tuple(values[key] for key in INPUT_FLOORS)


def canonical_home():
    path = Path(os.environ.get("LILLM_HOME", ""))
    if not path.is_absolute():
        raise Refusal("set LILLM_HOME to the existing absolute LiLLM state directory")
    home = path.resolve(strict=True)
    if not home.is_dir():
        raise Refusal("LILLM_HOME is not a directory")
    os.environ["LILLM_HOME"] = str(home)
    return home


def exists(path):
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


@contextmanager
def regular_file(path, flags, mode, buffering=-1):
    fd = os.open(path, flags | FILE_FLAGS, 0o600)
    with os.fdopen(fd, mode, buffering) as file:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise Refusal(f"{path}: expected a regular file")
        yield file


@contextmanager
def gpu_lease(home):
    locks = home / "locks"
    locks.mkdir(mode=0o700, exist_ok=True)
    if locks.is_symlink():
        raise Refusal(f"{locks}: refusing a symlinked lock directory")
    # Never replace or unlink this inode. Rust uses the same flock.
    with regular_file(locks / "gpu.lock", os.O_RDWR | os.O_CREAT, "rb+") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise Refusal("GPU lease is held by another job; not waiting or interfering", 75) from error
        yield


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def money(micro):
    return f"{micro // 1_000_000}.{micro % 1_000_000:06d}"


def cost(seconds, watts, tariff):
    return (seconds * watts * tariff + 3_599_999) // 3_600_000


def ledger_state(path):
    held, rows = 0, {}
    if not exists(path):
        return held, rows
    with regular_file(path, os.O_RDONLY, "rb") as file:
        for line_no, raw in enumerate(file, 1):
            try:
                if not raw.endswith(b"\n"):
                    raise ValueError("unterminated row")
                stamp, row_id, kind, micro, seconds, label, user = raw[:-1].decode("utf-8").split("\t")
                if not TIMESTAMP.fullmatch(stamp):
                    raise ValueError("invalid UTC timestamp")
                datetime.fromisoformat(stamp[:-1])
                if not ROW_ID.fullmatch(row_id) or not FIELD.fullmatch(label) or not FIELD.fullmatch(user):
                    raise ValueError("invalid ID, label or user")
                micro = decimal(micro, 1, ALLOWANCE)
                if kind == "reserve":
                    decimal(seconds, 1, MAX_SECONDS)
                    if row_id in rows:
                        raise ValueError("duplicate reservation")
                    rows[row_id] = (micro, label, user)
                    held += micro
                    if held > ALLOWANCE:
                        raise ValueError("history exceeds the bootstrap allowance")
                elif kind == "settle":
                    decimal(seconds, 0, UINT64_MAX)
                    reserve = rows.get(row_id)
                    if reserve is None or micro > reserve[0] or (label, user) != reserve[1:]:
                        raise ValueError("settlement does not match an open reservation")
                    held += micro - reserve[0]
                    rows[row_id] = None
                else:
                    raise ValueError("unknown row kind")
            except ValueError as error:
                raise Refusal(f"{path}:{line_no}: invalid ledger: {error}") from error
    return held, rows


def reservation(held, interval, assumptions):
    maximum = cost(interval, *assumptions)
    if held + maximum > ALLOWANCE:
        raise Refusal(f"reserving {money(maximum)} EUR would exceed the allowance "
                      f"({money(held)} of {money(ALLOWANCE)} EUR held/spent)")
    return maximum


def append(path, row_id, kind, micro, seconds, label, user):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    row = f"{now}\t{row_id}\t{kind}\t{micro}\t{seconds}\t{label}\t{user}\n".encode()
    with regular_file(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, "wb", 0) as file:
        if file.write(row) != len(row):
            raise Refusal(f"{path}: short ledger write", 74)
        os.fsync(file.fileno())
    sync_dir(path.parent)


def systemctl(*args, timeout=SYSTEMCTL_QUERY_SECONDS):
    return subprocess.run(
        ["systemctl", "--user", "--no-ask-password", *args],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, check=True,
    ).stdout


def containment_preflight():
    try:
        if not (CGROUP_ROOT / "cgroup.controllers").is_file() or not shutil.which("systemd-run"):
            raise OSError("requires systemd-run and unified cgroup v2")
        if not systemctl("show", "--property=Version", "--value").strip():
            raise OSError("could not identify the systemd user manager")
    except (OSError, subprocess.SubprocessError) as error:
        raise Refusal(f"containment unavailable: {error}", 69) from error


def short_hostname():
    return socket.gethostname().partition(".")[0].lower()


def strata_state(unit):
    state = dict(line.split("=", 1) for line in systemctl(
        "show", "--property=Id,LoadState,ActiveState", unit
    ).splitlines())
    load, active = state.get("LoadState"), state.get("ActiveState")
    if state.get("Id") != unit:
        raise Refusal(f"refusing to change an alias of {unit}", 69)
    return load, active


def strata_running(unit):
    load, active = strata_state(unit)
    if (load, active) == ("loaded", "active"):
        return True
    if load in ("loaded", "not-found", "masked") and active in ("inactive", "failed"):
        return False
    raise Refusal(f"cannot determine stable Strata state for {unit} ({load}/{active})", 69)


def restore_strata(units):
    errors, ready = [], []
    for unit in units:
        try:
            strata_state(unit)
            ready.append(unit)
        except (OSError, ValueError, subprocess.SubprocessError, Refusal) as error:
            errors.append(f"{unit}: {error}")
    if ready:
        try:
            # A start supersedes a pending stop. Ignore requirement edges
            # so these operations do not start or stop dependencies.
            systemctl(STRATA_JOB_MODE, "start", *ready, timeout=STRATA_JOB_SECONDS)
        except (OSError, subprocess.SubprocessError) as error:
            errors.append(str(error))
    for unit in ready:
        try:
            if not strata_running(unit):
                raise Refusal(f"{unit} is not active after restore", 74)
        except (OSError, ValueError, subprocess.SubprocessError, Refusal) as error:
            errors.append(f"{unit}: {error}")
    if errors:
        raise Refusal(f"Strata restore failed; run --recover: {'; '.join(errors)}", 74)


def save_active(path, record):
    fd, temporary = tempfile.mkstemp(prefix=".bootstrap-energy.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(record, file)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        sync_dir(path.parent)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary)


def restore_active(path, record):
    if record["strata"]:
        # A failed restore can now be replayed safely, even on the same boot.
        record["group"] = None
        save_active(path, record)
        restore_strata(record["strata"])


def clear_active(path):
    path.unlink()
    sync_dir(path.parent)


def recover(path):
    if not exists(path):
        return
    with regular_file(path, os.O_RDONLY, "rb") as file:
        record = json.load(file)
    if (
        not isinstance(record, dict)
        or set(record) != {"boot", "host", "uid", "cgroup_ns", "group", "strata"}
        or not isinstance(record["boot"], str)
        or not BOOT_FORMAT.fullmatch(record["boot"])
        or record["host"] != short_hostname()
        or type(record["uid"]) is not int
        or record["uid"] != os.getuid()
        or type(record["cgroup_ns"]) is not int
        or (record["group"] is not None and not valid_scope(record["group"]))
        or not isinstance(record["strata"], list)
        or record["strata"] != [unit for unit in STRATA if unit in record["strata"]]
        or (record["strata"] and short_hostname() != "zeus")
    ):
        raise Refusal(f"{path}: invalid recovery record or wrong host/user")
    if record["group"] is not None and record["boot"] == BOOT_ID.read_text().strip():
        if record["cgroup_ns"] != cgroup_namespace() or populated(Path(record["group"])):
            raise Refusal("previous managed cgroup cannot be proven empty; not releasing recovery gate", 75)
    restore_active(path, record)
    clear_active(path)


def boot_time_ns():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def cgroup_namespace():
    return os.stat("/proc/self/ns/cgroup").st_ino


def valid_scope(value):
    if not isinstance(value, str):
        return False
    path = Path(value)
    return path.is_relative_to(CGROUP_ROOT) and ".." not in path.parts and SCOPE_NAME.fullmatch(path.name)


def scope_path(pid, unit):
    try:
        with open(f"/proc/{pid}/cgroup", encoding="ascii") as groups:
            for entry in groups:
                if entry.startswith("0::"):
                    group = Path(entry[3:].strip())
                    if group.is_absolute() and ".." not in group.parts and group.name == unit:
                        return CGROUP_ROOT / group.relative_to("/")
    except FileNotFoundError:
        pass
    return None


def populated(group):
    try:
        entries = (group / "cgroup.events").read_text(encoding="ascii").splitlines()
    except FileNotFoundError:
        if (CGROUP_ROOT / "cgroup.controllers").is_file() and not exists(group):
            return False
        raise
    if "populated 1" in entries:
        return True
    if "populated 0" in entries:
        return False
    raise Refusal(f"{group}: cannot read cgroup population", 74)


def drain(leader, group, unit):
    if group is None:
        # No authorization byte was sent. Only the launcher can be alive.
        if leader.poll() is None:
            leader.kill()
    else:
        try:
            # Kernel cgroup.kill targets this subtree atomically even if a
            # descendant forks or creates a separate process group.
            if populated(group):
                (group / "cgroup.kill").write_text("1")
        except (OSError, Refusal):
            try:
                systemctl("stop", unit)
            except (OSError, subprocess.SubprocessError) as error:
                note(f"could not stop {unit}: {error}; retaining the GPU lease")
        reported = False
        while True:
            try:
                if not populated(group):
                    break
            except (OSError, Refusal) as error:
                if not reported:
                    note(f"cannot confirm {unit} is empty: {error}; retaining the GPU lease")
                    reported = True
            time.sleep(0.05)
    leader.wait()


class Cancellation:
    def __init__(self, fd):
        self.fd = fd
        self.code = None

    def poll(self):
        if self.code is None and select.select([self.fd], [], [], 0)[0]:
            data = os.read(self.fd, 1)
            self.code = 128 + data[0] if data else 125
        return self.code

    def signal(self, signum, _frame):
        self.code = 128 + signum


def run_scope(unit, seconds, command, cancel, active, record):
    gate_read, gate_write = os.pipe()
    leader, group = None, None
    started = False
    deadline = boot_time_ns() + seconds * 1_000_000_000
    try:
        try:
            leader = subprocess.Popen(
                ["systemd-run", "--user", "--scope", "--quiet", "--no-ask-password",
                 "--description=LiLLM bounded development workload",
                 "--expand-environment=no", f"--unit={unit}",
                 f"--property=RuntimeMaxSec={seconds}s", "--property=KillMode=control-group",
                 "--property=KillSignal=SIGKILL", "--property=Delegate=no", "--",
                 sys.executable, "-I", "-c", GATE, str(gate_read), unit, *command],
                pass_fds=(gate_read,), start_new_session=True,
            )
        except OSError as error:
            raise Refusal(f"containment unavailable: {error}", 69) from error
        finally:
            os.close(gate_read)
        while True:
            interrupted = cancel.poll()
            if interrupted:
                return interrupted
            if boot_time_ns() >= deadline:
                if not started:
                    raise Refusal("containment unavailable: enrollment did not finish in time", 69)
                note(f"stopped at the {seconds}s limit")
                return 124
            rc = leader.poll()
            if rc is not None:
                if not started:
                    raise Refusal("containment unavailable: scope launcher did not enroll", 69)
                return rc if rc >= 0 else 128 - rc
            if not started:
                try:
                    group = scope_path(leader.pid, unit)
                    enrolled = group is not None and populated(group)
                except (OSError, Refusal) as error:
                    raise Refusal(f"containment unavailable: {error}", 69) from error
                if enrolled:
                    # Preserve the exact cgroup before allowing any workload.
                    # If the guardian itself dies, --recover can prove it empty.
                    record["group"] = str(group)
                    save_active(active, record)
                    if cancel.poll() or boot_time_ns() >= deadline:
                        continue
                    try:
                        os.write(gate_write, b"1")
                    except BrokenPipeError as error:
                        raise Refusal("containment unavailable: enrolled launcher lost its start gate", 69) from error
                    started = True
            time.sleep(0.02)
    finally:
        os.close(gate_write)
        if leader is not None:
            drain(leader, group if started else None, unit)
        record["group"] = None


def operate(args, home, cancel=None):
    ledger = home / "bootstrap-energy.ledger"
    active = home / "bootstrap-energy.active"
    retired = home / "bootstrap-energy.retired"
    with gpu_lease(home):
        if args.recover:
            recover(active)
            return 0
        if args.status:
            held, _ = ledger_state(ledger)
            state = "retired" if exists(retired) else "active"
            if exists(active):
                state += ", recovery pending"
            print(f"allowance {money(ALLOWANCE)} EUR; held/spent {money(held)} EUR; "
                  f"remaining {money(ALLOWANCE - held)} EUR; bootstrap {state}", flush=True)
            return 0
        if exists(retired):
            raise Refusal("bootstrap accounting is retired; use the production ledger")
        if exists(active):
            raise Refusal("previous managed run needs recovery; run --recover", 75)
        if args.pause_strata and short_hostname() != "zeus":
            raise Refusal("--pause-strata is only authorized on Zeus")
        assumptions = config()
        held, rows = ledger_state(ledger)
        interval = args.seconds + MARGIN_SECONDS
        maximum = reservation(held, interval, assumptions)
        containment_preflight()
        strata = [unit for unit in STRATA if strata_running(unit)] if args.pause_strata else []
        if strata:
            # One stop and one start transaction, plus one stop check and two
            # restore checks for each unit. All have fixed client deadlines.
            interval += 2 * STRATA_JOB_SECONDS + 3 * len(strata) * SYSTEMCTL_QUERY_SECONDS
            maximum = reservation(held, interval, assumptions)
        interrupted = cancel.poll()
        if interrupted:
            return interrupted
        row_id = uuid.uuid4().hex
        while row_id in rows:
            row_id = uuid.uuid4().hex
        unit = f"lillm-gpu-{row_id}.scope"
        user = pwd.getpwuid(os.getuid()).pw_name
        if not FIELD.fullmatch(user):
            raise Refusal("the local account name is not a valid accounting field")
        watts, tariff = assumptions
        label = f"{args.label} [unverified wall={watts}W tariff={tariff}micro-EUR/kWh]"
        record = {"boot": BOOT_ID.read_text().strip(), "host": short_hostname(),
                  "uid": os.getuid(), "cgroup_ns": cgroup_namespace(), "group": None, "strata": strata}
        # Both durable writes precede any Strata changes or command startup.
        append(ledger, row_id, "reserve", maximum, args.seconds, label, user)
        save_active(active, record)
        start = boot_time_ns()
        note(f"{row_id} reserved {money(maximum)} EUR using unverified assumptions "
             f"of {assumptions[0]} W and {assumptions[1]} micro-EUR/kWh")
        completed = False
        try:
            if strata:
                systemctl(STRATA_JOB_MODE, "stop", *strata, timeout=STRATA_JOB_SECONDS)
                if any(strata_running(unit) for unit in strata):
                    raise Refusal("Strata did not stop; no command was started", 74)
            interrupted = cancel.poll()
            rc = interrupted or run_scope(unit, args.seconds, args.command, cancel, active, record)
            completed = True
            return rc
        finally:
            if record["group"] is None:
                restore_active(active, record)
                if completed:
                    elapsed = (boot_time_ns() - start + 999_999_999) // 1_000_000_000
                    if cancel.poll() == 125:
                        note(f"{row_id} caller disappeared; full reservation remains held")
                    elif elapsed > interval:
                        note(f"{row_id} exceeded the reserved accounting interval; full reservation remains held")
                    else:
                        settled = cost(min(elapsed + MARGIN_SECONDS, interval), *assumptions)
                        append(ledger, row_id, "settle", settled, elapsed, label, user)
                        note(f"{row_id} settled {money(settled)} EUR for {elapsed}s")
                clear_active(active)


def run_operation(args, home, cancel=None):
    try:
        return operate(args, home, cancel)
    except Refusal as error:
        note(error)
        return error.code
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        note(error)
        return 74


def guarded(args, home):
    # The guardian keeps the flock if the CLI is killed. EOF on the signal
    # pipe cancels the work even on SIGKILL; neither the scope nor its command
    # inherits a copy of the lease or of the pipe's write end.
    read_end, write_end = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)

    def forward(signum, _frame):
        with suppress(BrokenPipeError, BlockingIOError):
            os.write(write_end, bytes([signum]))

    for sig in SIGNALS:
        signal.signal(sig, forward)
    pid = os.fork()
    if pid == 0:
        os.close(write_end)
        os.setsid()
        cancel = Cancellation(read_end)
        for sig in SIGNALS:
            signal.signal(sig, cancel.signal)
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        os._exit(run_operation(args, home, cancel))
    os.close(read_end)
    signal.pthread_sigmask(signal.SIG_SETMASK, mask)
    _, status = os.waitpid(pid, 0)
    code = os.waitstatus_to_exitcode(status)
    return code if code >= 0 else 128 - code


def main(argv):
    parser = argparse.ArgumentParser(
        prog="gpu-run.sh", allow_abbrev=False,
        usage="%(prog)s [--seconds N] [--label TEXT] [--pause-strata] -- COMMAND [ARG...]\n"
              "       %(prog)s --status | --recover",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="show bootstrap accounting without running a job")
    mode.add_argument("--recover", action="store_true", help="restore interrupted wrapper state without running a job")
    parser.add_argument("--seconds", help="runtime in whole seconds (default and maximum: 300)")
    parser.add_argument("--label", help="accounting label")
    parser.add_argument("--pause-strata", action="store_true", help="stop and restore prior running Strata units on Zeus")
    delimiter = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:delimiter])
    args.command = argv[delimiter + 1:]
    if args.status or args.recover:
        if args.command or delimiter < len(argv) or args.seconds is not None or args.label is not None or args.pause_strata:
            parser.error("--status and --recover take no other arguments")
    elif not args.command:
        parser.error("use -- before the command")
    try:
        args.seconds = MAX_SECONDS if args.seconds is None else decimal(args.seconds, 1, MAX_SECONDS)
        args.label = "unlabelled" if args.label is None else args.label
        if not FIELD.fullmatch(args.label):
            raise Refusal("--label must be nonempty and contain no ASCII controls", 64)
        args.label.encode("utf-8")
        home = canonical_home()
        return run_operation(args, home) if args.status else guarded(args, home)
    except Refusal as error:
        note(error)
        return error.code
    except (OSError, ValueError) as error:
        note(error)
        return 78


sys.exit(main(sys.argv[2:]))
PY
