#!/usr/bin/env python3
"""Validate repository paths for cross-platform safety.

Enforces Windows-safe path rules so the repository stays usable on Windows,
macOS and Linux, and rejects paths that collide case-insensitively (Git on
case-insensitive filesystems cannot represent both).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

INVALID_FILENAME_CHARS = set('<>:"/\\|?*')
RESERVED_WINDOWS_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *{f"COM{i}" for i in range(1, 10)},
    *{f"LPT{i}" for i in range(1, 10)},
}

# Generated output and dependency trees are not repository paths.
WORKING_TREE_EXCLUSIONS = {
    ".git",
    ".direnv",
    ".svelte-kit",
    ".turbo",
    ".vite",
    ".venv",
    "build",
    "dist",
    "node_modules",
    "result",
    "target",
}


@dataclass(frozen=True)
class PathIssue:
    path: str
    reason: str
    suggested_path: str


def run_git_command(arguments: list[str]) -> bytes:
    try:
        return subprocess.check_output(arguments)
    except subprocess.CalledProcessError as error:
        print(
            f"[path-safety] Failed to execute {' '.join(arguments)} (exit {error.returncode}).",
            file=sys.stderr,
        )
        raise


def tracked_paths_from_head() -> Iterable[str]:
    output = run_git_command(["git", "ls-tree", "-r", "-z", "--name-only", "HEAD"])
    for entry in output.split(b"\0"):
        if entry:
            yield entry.decode("utf-8", errors="replace")


def staged_paths() -> Iterable[str]:
    output = run_git_command(
        [
            "git",
            "diff",
            "--cached",
            "--name-only",
            "-z",
            "--diff-filter=ACMR",
        ]
    )
    for entry in output.split(b"\0"):
        if entry:
            yield entry.decode("utf-8", errors="replace")


def index_paths() -> Iterable[str]:
    output = run_git_command(["git", "ls-files", "-z"])
    for entry in output.split(b"\0"):
        if entry:
            yield entry.decode("utf-8", errors="replace")


def working_tree_paths() -> Iterable[str]:
    repository_root = Path(".").resolve()
    for root, directories, filenames in os.walk(repository_root):
        directories[:] = [d for d in directories if d not in WORKING_TREE_EXCLUSIONS]
        root_path = Path(root)
        for filename in filenames:
            file_path = root_path / filename
            yield file_path.relative_to(repository_root).as_posix()


def slugify_segment(segment: str) -> str:
    normalised = segment.lower()
    normalised = re.sub(r"[<>:\"/\\|?*]+", "-", normalised)
    normalised = re.sub(r"\s+", "-", normalised)
    normalised = re.sub(r"[^a-z0-9._-]+", "-", normalised)
    normalised = re.sub(r"-{2,}", "-", normalised)
    normalised = normalised.strip(" .-_")
    if not normalised:
        return "unnamed"
    stem = normalised.split(".", 1)[0].upper()
    if stem in RESERVED_WINDOWS_NAMES:
        return f"{normalised}-file"
    return normalised


def suggest_safe_path(path: str) -> str:
    return "/".join(slugify_segment(segment) for segment in path.split("/"))


def inspect_path(path: str) -> list[PathIssue]:
    issues: list[PathIssue] = []
    segments = path.split("/")
    if any(segment == "" for segment in segments):
        issues.append(
            PathIssue(
                path=path,
                reason="contains empty path segment",
                suggested_path=suggest_safe_path(path),
            )
        )
        return issues

    for segment in segments:
        invalid_chars = sorted({c for c in segment if c in INVALID_FILENAME_CHARS})
        if invalid_chars:
            issues.append(
                PathIssue(
                    path=path,
                    reason=(
                        "contains Windows-invalid filename characters: "
                        + "".join(invalid_chars)
                    ),
                    suggested_path=suggest_safe_path(path),
                )
            )
            break

        if segment.endswith(" ") or segment.endswith("."):
            issues.append(
                PathIssue(
                    path=path,
                    reason="contains a segment ending with a space or dot",
                    suggested_path=suggest_safe_path(path),
                )
            )
            break

        segment_stem = segment.split(".", 1)[0].upper()
        if segment_stem in RESERVED_WINDOWS_NAMES:
            issues.append(
                PathIssue(
                    path=path,
                    reason=f"uses reserved Windows device name '{segment_stem}'",
                    suggested_path=suggest_safe_path(path),
                )
            )
            break

    return issues


def case_collision_issues(paths: Iterable[str]) -> list[PathIssue]:
    """Report paths that differ only by case; case-insensitive checkouts collide."""
    by_key: dict[str, set[str]] = defaultdict(set)
    for path in paths:
        by_key[path.lower()].add(path)

    issues: list[PathIssue] = []
    for key in sorted(by_key):
        variants = sorted(by_key[key])
        if len(variants) > 1:
            issues.append(
                PathIssue(
                    path=", ".join(variants),
                    reason=f"paths collide case-insensitively as '{key}'",
                    suggested_path=variants[0],
                )
            )
    return issues


def gather_paths(mode: str) -> list[str]:
    if mode == "auto":
        if os.getenv("PRE_COMMIT_REMOTE_NAME") or os.getenv("PRE_COMMIT_REMOTE_URL"):
            return list(tracked_paths_from_head())
        if os.getenv("PRE_COMMIT"):
            return list(staged_paths())
        return list(working_tree_paths())
    if mode == "head":
        return list(tracked_paths_from_head())
    if mode == "index":
        return list(index_paths())
    if mode == "staged":
        return list(staged_paths())
    if mode == "working-tree":
        return list(working_tree_paths())
    if mode == "all":
        combined: set[str] = set()
        combined.update(tracked_paths_from_head())
        combined.update(index_paths())
        combined.update(staged_paths())
        combined.update(working_tree_paths())
        return sorted(combined)
    raise ValueError(f"Unsupported mode: {mode}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate repository paths for Windows-safe cross-platform naming."
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "head", "index", "staged", "working-tree", "all"],
        default="auto",
        help=(
            "Path source to validate. "
            "'auto' chooses an appropriate source for local/manual vs hook contexts, "
            "'head' checks tracked files in HEAD, "
            "'index' checks currently tracked paths in the Git index (what would be committed), "
            "'staged' checks staged additions/renames, "
            "'working-tree' checks files on disk, "
            "'all' runs every source."
        ),
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    paths = gather_paths(arguments.mode)

    if not paths:
        print(f"[path-safety] No paths found for mode '{arguments.mode}'.")
        return 0

    all_issues: list[PathIssue] = []
    for path in paths:
        all_issues.extend(inspect_path(path))
    all_issues.extend(case_collision_issues(paths))

    if not all_issues:
        print(f"[path-safety] OK: validated {len(paths)} path(s) in mode '{arguments.mode}'.")
        return 0

    print(
        f"[path-safety] Found {len(all_issues)} invalid path(s) in mode '{arguments.mode}':",
        file=sys.stderr,
    )
    for issue in all_issues:
        print(
            f"  - {issue.path}\n"
            f"    reason: {issue.reason}\n"
            f"    suggested safe path: {issue.suggested_path}",
            file=sys.stderr,
        )

    print(
        "[path-safety] Rename offending paths to cross-platform-safe names.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    sys.exit(main())
