#!/usr/bin/env bash
# Repository hygiene gate for staged files:
#   - no git merge conflict markers
#   - no trailing whitespace (Markdown exempt: two trailing spaces are a hard break)
#   - text files end with a single newline
#
# Binary files are detected by content (NUL byte) and skipped.
set -uo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT" || exit 1

python3 - <<'PY'
from __future__ import annotations

import re
import subprocess
import sys

CONFLICT = re.compile(rb"^(<{7} .*|={7}|>{7} .*)$", re.MULTILINE)
TRAILING = re.compile(rb"[ \t]+$", re.MULTILINE)
MARKDOWN = re.compile(r"\.(md|markdown)$")

staged = subprocess.check_output(
    ["git", "diff", "--cached", "--name-only", "-z", "--diff-filter=ACM"],
).split(b"\0")

failures = 0
for raw in staged:
    if not raw:
        continue
    path = raw.decode("utf-8", errors="replace")
    try:
        blob = subprocess.check_output(["git", "show", f":{path}"])
    except subprocess.CalledProcessError:
        continue

    if b"\0" in blob:  # binary
        continue

    matched = CONFLICT.search(blob)
    if matched:
        line = blob[: matched.start()].count(b"\n") + 1
        print(f"CONFLICT_MARKERS: {path}:{line} git merge conflict marker", file=sys.stderr)
        failures += 1

    if not MARKDOWN.search(path):
        for match in TRAILING.finditer(blob):
            line = blob[: match.start()].count(b"\n") + 1
            print(f"TRAILING_WHITESPACE: {path}:{line}", file=sys.stderr)
            failures += 1

    if blob and not blob.endswith(b"\n"):
        print(f"MISSING_NEWLINE: {path} does not end with a newline", file=sys.stderr)
        failures += 1

if failures:
    print(
        "\nRequired action:\n"
        "  - Remove conflict markers and resolve the merge.\n"
        "  - Strip trailing whitespace (Markdown hard breaks are exempt).\n"
        "  - End text files with a single newline.",
        file=sys.stderr,
    )

sys.exit(1 if failures else 0)
PY
