#!/usr/bin/env bash
# Bounded autonomous GPU execution (ADR-028 owner amendment, 2026-11-30).
#
#   scripts/gpu-run.sh [--seconds N] [--label TEXT] -- COMMAND [ARGS...]
#   scripts/gpu-run.sh --status
#
# Every autonomous GPU compute run (CUDA tests, CPU/GPU parity, smoke tests,
# micro-benchmarks) goes through this wrapper until the production energy
# ledger is operational. It:
#   * takes the shared GPU lease ($LILLM_HOME/locks/gpu.lock, the same flock the
#     Rust GpuLock uses) without waiting, so it never contends with or
#     interrupts another GPU job;
#   * reserves the worst-case cost of the invocation in a persistent, append-only
#     ledger before starting, and refuses if the cumulative allowance (across
#     agents, invocations and restarts) would be exceeded;
#   * stops the command at the duration limit;
#   * settles the cost at the conservative wall-power bound x elapsed time (plus
#     margin). An unsettled reservation (killed wrapper, power loss) stays held
#     at its full reserved cost and is never released.
#
# It never changes GPU power limits or clocks and never stops other processes.
# Substantial training, spend beyond the allowance, power-limit changes and
# contingency releases need explicit owner approval and do not go through here.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cfg="${LILLM_BOOTSTRAP_CONFIG:-$root/configs/bootstrap-energy.env}"
# shellcheck disable=SC1090
source "$cfg"

for v in BOOTSTRAP_ALLOWANCE_MICRO_EUR BOOTSTRAP_WALL_BOUND_W \
  BOOTSTRAP_TARIFF_MICRO_EUR_PER_KWH BOOTSTRAP_MAX_SECONDS BOOTSTRAP_SHUTDOWN_MARGIN_S; do
  [[ "${!v:-}" =~ ^[0-9]+$ ]] || { echo "gpu-run: $v missing or not an integer in $cfg" >&2; exit 78; }
done
: "${LILLM_HOME:?gpu-run: LILLM_HOME must be set (fail closed)}"

locks="$LILLM_HOME/locks"
ledger="$LILLM_HOME/bootstrap-energy.ledger"
mkdir -p "$locks"
touch "$ledger"

fmt_eur() { printf '%d.%06d' "$(($1 / 1000000))" "$(($1 % 1000000))"; }
# Held cost: settled cost where settled, full reservation otherwise.
spent_micro() {
  awk -F'\t' '$3=="reserve"{r[$2]=$4} $3=="settle"{s[$2]=$4}
    END{t=0; for(i in r) t+=(i in s)?s[i]:r[i]; print t}' "$ledger"
}
# ceil(W * seconds * tariff / 3_600_000): W*s is Ws; 1 kWh = 3.6e6 Ws... x1000 W/kW.
cost_micro() {
  local ws=$((BOOTSTRAP_WALL_BOUND_W * $1))
  echo $(((ws * BOOTSTRAP_TARIFF_MICRO_EUR_PER_KWH + 3599999) / 3600000))
}
uptime_ms() { awk '{printf "%d", $1 * 1000}' /proc/uptime; }
append() { printf '%s\n' "$*" >>"$ledger"; }

if [[ "${1:-}" == "--status" ]]; then
  s="$(spent_micro)"
  echo "allowance $(fmt_eur "$BOOTSTRAP_ALLOWANCE_MICRO_EUR") EUR; held/spent $(fmt_eur "$s") EUR; remaining $(fmt_eur "$((BOOTSTRAP_ALLOWANCE_MICRO_EUR - s))") EUR"
  exit 0
fi

secs="$BOOTSTRAP_MAX_SECONDS"
label="unlabelled"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seconds) secs="${2:?--seconds needs a value}"; shift 2 ;;
    --label) label="${2:?--label needs a value}"; shift 2 ;;
    --) shift; break ;;
    *) echo "gpu-run: unknown argument '$1' (use -- before the command)" >&2; exit 64 ;;
  esac
done
[[ $# -gt 0 ]] || { echo "gpu-run: no command given" >&2; exit 64; }
[[ "$secs" =~ ^[0-9]+$ && "$secs" -ge 1 ]] || { echo "gpu-run: --seconds must be a positive integer" >&2; exit 64; }
if ((secs > BOOTSTRAP_MAX_SECONDS)); then
  echo "gpu-run: ${secs}s exceeds the ${BOOTSTRAP_MAX_SECONDS}s autonomous limit; longer runs need explicit owner approval" >&2
  exit 78
fi
label="${label//[$'\t\n']/ }"

# 1. GPU lease: never wait, never interrupt.
exec {lease_fd}>>"$locks/gpu.lock"
if ! flock -n "$lease_fd"; then
  echo "gpu-run: GPU lease is held by another job; not waiting or interfering" >&2
  exit 75
fi

# 2. Reserve worst-case cost under the ledger lock.
id="$(date -u +%Y%m%dT%H%M%SZ)-$$"
max_cost="$(cost_micro "$((secs + BOOTSTRAP_SHUTDOWN_MARGIN_S))")"
exec {ledger_fd}>>"$ledger.lock"
flock "$ledger_fd"
spent="$(spent_micro)"
if ((spent + max_cost > BOOTSTRAP_ALLOWANCE_MICRO_EUR)); then
  echo "gpu-run: refused; reserving $(fmt_eur "$max_cost") EUR would exceed the allowance ($(fmt_eur "$spent") of $(fmt_eur "$BOOTSTRAP_ALLOWANCE_MICRO_EUR") EUR held/spent). Further GPU spend needs explicit owner approval." >&2
  exit 78
fi
now="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
append "$now"$'\t'"$id"$'\treserve\t'"$max_cost"$'\t'"$secs"$'\t'"$label"$'\t'"${USER:-unknown}"
exec {ledger_fd}>&-

# Informational only: report other GPU users, never touch them.
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "gpu-run: other GPU processes (left untouched):" >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader >&2 || true
fi
echo "gpu-run: $id reserved $(fmt_eur "$max_cost") EUR for <=${secs}s ($label)" >&2

# 3. Run with a hard duration limit; settle on every exit path we can handle.
settled=0
start_ms="$(uptime_ms)"
settle() {
  ((settled == 0)) || return 0
  settled=1
  local elapsed=$((($(uptime_ms) - start_ms + 999) / 1000))
  local cost
  cost="$(cost_micro "$((elapsed + BOOTSTRAP_SHUTDOWN_MARGIN_S))")"
  exec {ledger_fd}>>"$ledger.lock"
  flock "$ledger_fd"
  append "$(date -u +%Y-%m-%dT%H:%M:%SZ)"$'\t'"$id"$'\tsettle\t'"$cost"$'\t'"$elapsed"$'\t'"$label"$'\t'"${USER:-unknown}"
  exec {ledger_fd}>&-
  echo "gpu-run: $id settled $(fmt_eur "$cost") EUR for ${elapsed}s" >&2
}
trap settle EXIT

set +e
timeout --kill-after=10 "${secs}s" "$@"
rc=$?
set -e
if ((rc == 124)); then
  echo "gpu-run: stopped at the ${secs}s limit" >&2
fi
exit "$rc"
