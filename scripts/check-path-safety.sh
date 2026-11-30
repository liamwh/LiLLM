#!/usr/bin/env bash
# Validate cross-platform-safe repository paths.
#
# `--mode auto` picks the path source from the hook context: staged paths for a
# pre-commit run, HEAD for a pre-push run, the working tree for manual runs.
set -euo pipefail

if command -v python3 >/dev/null 2>&1; then
  PYTHON_CMD=(python3)
elif command -v python >/dev/null 2>&1; then
  PYTHON_CMD=(python)
elif command -v py >/dev/null 2>&1; then
  PYTHON_CMD=(py -3)
else
  echo "❌ Python is required to run path safety checks." >&2
  exit 1
fi

if [[ $# -eq 0 ]]; then
  if [[ -n "${PRE_COMMIT_REMOTE_NAME:-}" || -n "${PRE_COMMIT_REMOTE_URL:-}" ]]; then
    MODE="head"
  else
    MODE="staged"
  fi
  exec "${PYTHON_CMD[@]}" scripts/check-path-safety.py --mode "${MODE}"
fi

exec "${PYTHON_CMD[@]}" scripts/check-path-safety.py "$@"
