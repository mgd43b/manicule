"""Choose the recovery cases before CI partitions pytest's collection.

Run with the runner's Python before installing project dependencies. Only a successful
comparison can opt out of scale tests. No checkout of the old revision is necessary.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Any

_GIT = shutil.which("git") or "git"
_SENSITIVE = (
    "src/manicule/storage/",
    "src/manicule/ingest/",
    "src/manicule/connectors/",
    "src/manicule/core/",
    "src/manicule/app/",
    "src/manicule/config/",
    "src/manicule/container/",
    "src/manicule/cli/",
    "src/manicule/chunking/",
    "src/manicule/parsers/",
    "src/manicule/embedding/",
    "src/manicule/plugins/",
    "tests/ingest/",
    "tests/connectors/",
    "tests/app/",
    "tests/test_storage",
    "tests/benchmarks/test_acquisition",
    "tests/benchmarks/acquisition",
    "tests/conftest.py",
    "tests/fakes.py",
    "tests/storage_helpers.py",
    "tests/test_ci",
    "tests/ci_recovery.py",
    ".github/workflows/",
    ".ci/",
    "alembic.ini",
)


def _git(*args: str) -> str:
    return subprocess.check_output(  # noqa: S603 - fixed commands and validated Git object ids
        [_GIT, *args], text=True
    )


def _inputs(revision: str) -> tuple[object, ...]:
    """Compare the resolved data path and test runner, ignoring unrelated package updates."""
    project = tomllib.loads(_git("show", f"{revision}:pyproject.toml"))
    lock = tomllib.loads(_git("show", f"{revision}:uv.lock"))
    # uv can resolve multiple versions of a package for different Python versions.
    packages: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for package in lock.pop("package"):
        packages[package["name"]].append(package)
    (root,) = packages["manicule"]
    extras = root["optional-dependencies"]
    roots = [*root["dependencies"], *extras["storage"], *extras["ingest"], *extras["connectors"]]
    pending = {item["name"] for item in roots}
    pending.update(name for name in packages if name.startswith("pytest") or name == "coverage")
    relevant: dict[str, object] = {}
    while pending:
        name = pending.pop()
        if name in relevant:
            continue
        variants = packages[name]
        if not variants:
            raise ValueError(f"unresolved dependency {name}")
        relevant[name] = variants
        for variant in variants:
            pending.update(dep["name"] for dep in variant.get("dependencies", ()))
            for optional in variant.get("optional-dependencies", {}).values():
                pending.update(dep["name"] for dep in optional)
    tool = project["tool"]
    return lock, roots, relevant, tool["pytest"], tool["coverage"], tool["uv"]


def compact_allowed(base: str, head: str) -> bool:
    """Compare the full PR or push, including both sides of moves and deletions."""
    if not all(re.fullmatch("[0-9a-f]{40}", sha) for sha in (base, head)):
        return False
    try:
        paths = _git("diff", "--no-renames", "--name-only", "-z", base, head, "--").split("\0")
        if any(path.startswith(_SENSITIVE) for path in paths):
            return False
        if "uv.lock" in paths or "pyproject.toml" in paths:
            return _inputs(base) == _inputs(head)
    except (subprocess.CalledProcessError, KeyError, TypeError, ValueError, OSError) as exc:
        print(f"Full recovery required. Comparison failed ({type(exc).__name__}).")  # noqa: T201
        return False
    return True


if __name__ == "__main__":
    compact = compact_allowed(os.environ.get("BASE", ""), os.environ["GITHUB_SHA"])
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        print(f"compact={str(compact).lower()}", file=output)
    print("Compact recovery" if compact else "Compact and full-scale recovery")  # noqa: T201
