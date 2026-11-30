#!/usr/bin/env python3
"""Print the Cargo packages that staged Rust changes affect.

Selection: a package is affected when a staged file lives under its manifest
directory, and so is every package that transitively depends on it (reverse
dependency closure), because a changed library can break its consumers.

Output: space-separated package names on stdout, sorted. Empty output means no
Rust package source changed.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path


def staged_paths() -> list[str]:
    output = subprocess.check_output(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"]
    )
    return [line for line in output.decode("utf-8").splitlines() if line]


def workspace_packages() -> tuple[dict[str, Path], dict[str, set[str]]]:
    metadata = json.loads(
        subprocess.check_output(["cargo", "metadata", "--format-version", "1", "--offline"])
    )
    roots: dict[str, Path] = {}
    dependencies: dict[str, set[str]] = defaultdict(set)
    workspace_members = set(metadata["workspace_members"])

    for package in metadata["packages"]:
        if package["id"] not in workspace_members:
            continue
        roots[package["name"]] = Path(package["manifest_path"]).parent
        for dependency in package["dependencies"]:
            # Only workspace-internal edges matter for the closure.
            if dependency["kind"] in (None, "runtime", "dev", "build"):
                dependencies[dependency["name"]].add(package["name"])

    return roots, dependencies


def direct_packages(paths: list[str], roots: dict[str, Path]) -> set[str]:
    cwd = Path.cwd().resolve()
    touched: set[str] = set()
    for path in paths:
        absolute = (cwd / path).resolve()
        for name, root in roots.items():
            if absolute == root.resolve() or str(absolute).startswith(
                str(root.resolve()) + "/"
            ):
                touched.add(name)
    return touched


def reverse_closure(seeds: set[str], dependencies: dict[str, set[str]]) -> set[str]:
    """Every package that (transitively) depends on a seed package."""
    affected = set(seeds)
    queue = deque(seeds)
    while queue:
        package = queue.popleft()
        for consumer in dependencies.get(package, set()):
            if consumer not in affected:
                affected.add(consumer)
                queue.append(consumer)
    return affected


def main() -> int:
    paths = staged_paths()
    if not paths:
        return 0

    roots, dependencies = workspace_packages()
    seeds = direct_packages(paths, roots)
    if not seeds:
        return 0

    print(" ".join(sorted(reverse_closure(seeds, dependencies))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
