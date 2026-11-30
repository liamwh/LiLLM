#!/usr/bin/env bash
# nix flake check when flake.nix is staged.
#
# The flake is deferred until CUDA/toolchain compatibility is qualified on the
# target machine (ADR-029, nix/README.md), so this hook is a no-op until the file
# exists and nix is installed.
set -uo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT" || exit 1

if [[ ! -f flake.nix ]]; then
  echo "⏭️  No flake.nix yet; skipping Nix flake check"
  exit 0
fi

if ! command -v nix >/dev/null 2>&1; then
  echo "⏭️  nix not installed; skipping Nix flake check"
  exit 0
fi

echo "❄️  Checking Nix flake..."
if nix flake check --all-systems; then
  echo "✅ Nix flake check passed"
  exit 0
fi

echo "❌ Nix flake check failed" >&2
exit 1
