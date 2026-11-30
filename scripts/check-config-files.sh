#!/usr/bin/env bash
# Parse-check the configuration formats this repository uses.
#   - TOML (Cargo manifests, configs/, flake-adjacent tooling) via Python tomllib
#   - YAML (.pre-commit-config.yaml, future CI/Nix-adjacent YAML) via yamllint when present
#   - JSON via Biome when installed (formatting check is owned by the check-json hook)
#
# Missing optional tools are reported and skipped: the hook must not block commits
# on machines that have not installed the full toolchain.
set -uo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT" || exit 1

failures=0

staged_matching() {
  local pattern="$1"
  git diff --cached --name-only --diff-filter=ACMR | grep -E "$pattern" || true
}

TOML_FILES="$(staged_matching '\.toml$')"
if [[ -n "$TOML_FILES" ]]; then
  echo "🔧 Parsing TOML..."
  # shellcheck disable=SC2086
  if python3 - $TOML_FILES <<'PY'
import sys
import tomllib

failures = []
for path in sys.argv[1:]:
    try:
        with open(path, "rb") as handle:
            tomllib.load(handle)
    except Exception as error:  # noqa: BLE001 - report any parse failure
        failures.append(f"{path}: {error}")

for failure in failures:
    print(f"INVALID_TOML: {failure}", file=sys.stderr)

sys.exit(1 if failures else 0)
PY
  then
    echo "✅ TOML parses"
  else
    failures=1
  fi
fi

YAML_FILES="$(staged_matching '\.ya?ml$')"
if [[ -n "$YAML_FILES" ]]; then
  if command -v yamllint >/dev/null 2>&1; then
    echo "🔧 Linting YAML..."
    # shellcheck disable=SC2086
    if yamllint -d '{extends: default, rules: {line-length: disable, document-start: disable}}' $YAML_FILES; then
      echo "✅ YAML lint passed"
    else
      failures=1
    fi
  else
    echo "⏭️  yamllint not installed; skipping YAML lint"
  fi
fi

if [[ -n "$TOML_FILES$YAML_FILES" && $failures -eq 0 ]]; then
  echo "✅ Configuration files valid"
fi

exit "$failures"
