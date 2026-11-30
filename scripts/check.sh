#!/usr/bin/env bash
# LiLLM repo gate. Uses only tools in the Nix dev shell (cargo, clippy, rustfmt,
# cargo-nextest, cargo-deny) plus a version-pinned `bunx` markdownlint, so it is
# reproducible under `nix develop` with no global installs.
#
# CPU-only (ADR-029): never runs CUDA/GPU tests. Run those through
# scripts/gpu-run.sh (shared GPU lease, five-minute limit, ledgered within the
# autonomous development allowance, ADR-028).
#
# Blocking: rustfmt, clippy, cargo-deny, nextest. Advisory (reported, never
# failing): markdownlint and source line counts.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

fail=0
run() {
  local label="$1"
  shift
  echo "==> ${label}"
  if "$@"; then
    echo "    ok: ${label}"
  else
    echo "    FAIL: ${label}" >&2
    fail=1
  fi
}

run "rustfmt --check" cargo fmt --all -- --check
run "clippy -D warnings" cargo clippy --workspace --all-targets -- -D warnings
run "cargo-deny" cargo deny check
run "nextest (CPU)" cargo nextest run --workspace

echo "==> markdownlint (advisory)"
if ! bunx -y markdownlint-cli2@0.24.2 --config .markdownlint-cli2.jsonc; then
  echo "    note: markdownlint findings are advisory; fix opportunistically." >&2
fi

echo "==> source line counts (advisory)"
bash scripts/check-source-line-limit.sh

exit "$fail"
