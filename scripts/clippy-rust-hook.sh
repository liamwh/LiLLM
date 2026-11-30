#!/usr/bin/env bash
# Clippy for the crates touched by staged Rust changes, plus their reverse
# dependency closure. Runs the whole workspace when a manifest, the lockfile,
# the rust-toolchain pin or .cargo config changes.
#
# Requires cargo-clippy; skips (exit 0) when absent so commits are not blocked
# on machines without the Rust toolchain. Features are not force-enabled: the
# CUDA feature set is qualified on the 3090 only (ADR-009).
set -uo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT" || exit 1

if ! command -v cargo-clippy >/dev/null 2>&1; then
  echo "⏭️  cargo-clippy not installed; skipping clippy"
  exit 0
fi

CHANGED=$(git diff --cached --name-only --diff-filter=ACMR)

if printf '%s\n' "$CHANGED" | grep -Eq '(^|/)Cargo\.toml$|(^|/)Cargo\.lock$|(^|/)rust-toolchain(\.toml)?$|^\.cargo/'; then
  echo "🦀 Running clippy for the whole workspace..."
  ARGS=(--workspace --all-targets)
else
  PACKAGES=$(python3 scripts/rust_hook_targets.py 2>/dev/null)
  if [[ -z "$PACKAGES" ]]; then
    echo "🦀 No Rust package sources changed; skipping clippy"
    exit 0
  fi
  echo "🦀 Running clippy for packages: $PACKAGES"
  ARGS=()
  for package in $PACKAGES; do
    ARGS+=(--package "$package")
  done
  ARGS+=(--all-targets)
fi

if cargo clippy "${ARGS[@]}" -- -D warnings; then
  echo "✅ Clippy checks passed"
  exit 0
fi

cat >&2 <<'EOF'

❌ Clippy found issues

💡 Fix:
  1) Review the clippy output above.
  2) Fix the issues, or add #[expect(...)] with a stated reason.
  3) Stage the changes: git add <files>
EOF
exit 1
