#!/usr/bin/env bash
# Rewrite the Cargo workspace version during `cog bump`.
#
# cocogitto owns the version: the tag is the source of truth, and every crate
# inherits `version.workspace = true`, so only the root manifest carries it.
# Cargo.lock is refreshed afterwards so the bump commit is self-consistent
# (pre-bump hook changes are committed with the version commit).
#
# Usage: bump-cargo-version.sh <version>   # e.g. 0.2.0 or 0.2.0-alpha.1
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $(basename "$0") <version>" >&2
  exit 2
fi

VERSION="$1"

if [[ ! "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([-.+][0-9A-Za-z.+-]*)?$ ]]; then
  echo "invalid semver: $VERSION" >&2
  exit 2
fi

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT" || exit 1
MANIFEST="Cargo.toml"

if [[ ! -f "$MANIFEST" ]]; then
  echo "no root Cargo.toml in $ROOT" >&2
  exit 1
fi

python3 - "$MANIFEST" "$VERSION" <<'PY'
import re
import sys
import tomllib
from pathlib import Path

path, version = Path(sys.argv[1]), sys.argv[2]
text = path.read_text(encoding="utf-8")

# Only the [workspace.package] table carries the version; crates inherit it.
pattern = re.compile(
    r"(\[workspace\.package\][^\[]*?\nversion\s*=\s*)\"[^\"]*\"",
    re.DOTALL,
)
updated, count = pattern.subn(rf'\g<1>"{version}"', text, count=1)

if count != 1:
    print(f"no [workspace.package] version key found in {path}", file=sys.stderr)
    sys.exit(1)

# Fail before writing if the result would not parse.
tomllib.loads(updated)
path.write_text(updated, encoding="utf-8")
print(f"[bump-cargo-version] {path} -> {version}")
PY

# Refresh Cargo.lock so the version commit is internally consistent.
if command -v cargo >/dev/null 2>&1; then
  cargo metadata --format-version 1 >/dev/null
  echo "[bump-cargo-version] Cargo.lock refreshed"
else
  echo "[bump-cargo-version] cargo not installed; Cargo.lock left untouched" >&2
fi
