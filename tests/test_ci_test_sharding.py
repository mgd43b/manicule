"""The shard count, which is one decision written in two places that cannot see each other.

The test job splits the suite across runners with ``pytest-split``: the job's ``pytest`` command
passes ``--splits N``, and the matrix lists the groups to run. Nothing in GitHub Actions ties
those together — ``strategy:`` cannot read the ``env`` context, so the count cannot be named once
and referenced twice — and the two can disagree in either direction:

- ``--splits`` **larger than the matrix**: the extra groups are never dispatched. ``--splits 4``
  against a three-entry matrix runs three quarters of the suite, and all six jobs pass. This is
  the one that matters, and it is the ordinary result of raising the count for speed and
  forgetting the list — or of a merge that took one side of each.
- ``--splits`` **smaller than the matrix**: ``--group`` is 1-indexed and bounded, so the surplus
  entry fails outright rather than going green. Caught here anyway, because a job that cannot
  run is still cheaper to find in a test than in a CI log.

So this is the same defect ``tests/test_ci_switches.py`` exists for, arriving through the split
rather than through a switch: a job that reports green having run less than it claims.

**Read out of the parsed workflow, never out of its text.** ``tests/test_ci_grammar_cache.py``
records two guards that were caught passing on prose — a flag discussed in a comment kept a
substring check true after the flag itself was deleted — and the commentary around this job
names ``--splits 4`` in the course of explaining what it would break. A search over the raw YAML
would find that and be satisfied by it. The safe loader drops comments, so reading
``step["run"]`` is prose-free by construction rather than by care.

**What this does not catch, said plainly.** That ``.test_durations`` is *accurate*. Existence and
shape are checked below; freshness is not, and cannot be cheaply — it would mean collecting the
suite and comparing node IDs, and the answer would still only be "these tests were once measured"
rather than "these measurements are still true". The failure mode that leaves is bounded and
loud in the right way: an unmeasured test is given the average duration rather than dropped, so
stale durations cost *balance* and can never cost coverage. A shard drifting slow says so in the
``--durations=25`` output the job already prints.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest

from tests.ci_recovery import compact_allowed

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
DURATIONS = REPO_ROOT / ".test_durations"


def _workflow() -> dict[str, Any]:
    """The workflow, parsed. ``ruamel.yaml`` because it is the YAML reader already declared."""
    from ruamel.yaml import YAML  # noqa: PLC0415 - test-only, see tests/test_ci_switches.py

    return cast(
        "dict[str, Any]",
        YAML(typ="safe").load(WORKFLOW.read_text(encoding="utf-8")),  # pyright: ignore[reportUnknownMemberType]
    )


def suite_job() -> dict[str, Any]:
    """The matrix job that runs the suite."""
    jobs = cast("dict[str, Any]", _workflow()["jobs"])
    assert "test" in jobs, (
        "no `test` job in .github/workflows/ci.yml. If the suite is run by a job under another "
        "name now, this module is describing something gone"
    )
    return cast("dict[str, Any]", jobs["test"])


def carries(command: list[str], name: str) -> bool:
    """Whether ``command`` passes ``name``, in either spelling :func:`flag` reads.

    The pair below has to agree about what "the command carries ``--splits``" means. Finding the
    step tested for the standalone token only while reading its value accepted ``--splits=3`` as
    well, so the equals form would have found *no* sharded command and failed the search rather
    than the check — the assertion below would report "found 0" about a workflow that shards
    correctly. Loud rather than silent, but wrong about which thing is broken, and the fix is to
    ask one question in one place.
    """
    return name in command or any(word.startswith(f"{name}=") for word in command)


def split_command() -> list[str]:
    """The job's ``pytest`` invocation, as words.

    The step is found by the flag it carries rather than by its ``name``, so renaming the step
    cannot quietly turn this module into a check of nothing.
    """
    steps = cast("list[dict[str, Any]]", suite_job()["steps"])
    commands = [shlex.split(str(step.get("run", ""))) for step in steps]
    sharded = [words for words in commands if carries(words, "--splits")]
    assert len(sharded) == 1, (
        f"expected exactly one `--splits` command in the test job, found {len(sharded)}. The "
        f"shard count is asserted against the matrix below, and neither zero commands nor two "
        f"of them leaves that assertion meaning anything"
    )
    return sharded[0]


def flag(command: list[str], name: str) -> str:
    """The value of ``name`` in ``command``, in either the ``--flag value`` or ``--flag=value``."""
    for index, word in enumerate(command):
        if word == name and index + 1 < len(command):
            return command[index + 1]
        if word.startswith(f"{name}="):
            return word.split("=", 1)[1]
    message = f"no {name} in the test job's pytest command: {' '.join(command)}"
    raise AssertionError(message)


@pytest.mark.parametrize(
    "command",
    [["pytest", "--splits", "3"], ["pytest", "--splits=3"]],
    ids=["separate", "equals"],
)
def test_finding_the_sharded_command_accepts_both_spellings_reading_it_does(
    command: list[str],
) -> None:
    """The two halves of this module have to agree about what carrying a flag means.

    ``flag()`` documents accepting ``--splits 3`` and ``--splits=3`` alike, and both are valid
    ``pytest``. Finding the step tested membership of the word list, which is only the first —
    so switching the workflow to the equals form would have made ``split_command()`` find zero
    sharded commands and assert "found 0" about a job that shards perfectly well. A guard that
    fails for a reason it names wrongly sends the next person to the wrong file.

    Asserted on the pair rather than on either alone: the property is agreement, and each half
    passes its own spelling on its own.
    """
    assert carries(command, "--splits")
    assert flag(command, "--splits") == "3"


def test_the_split_count_and_the_shard_matrix_are_the_same_number() -> None:
    """The disagreement that runs part of the suite and reports green.

    ``--splits`` decides how many pieces the suite is cut into; the matrix decides how many of
    those pieces anybody runs. Raising one without the other is not a broken workflow — it is a
    working one that silently stops running the remainder.
    """
    shards = cast("list[int]", suite_job()["strategy"]["matrix"]["shard"])
    splits = int(flag(split_command(), "--splits"))

    assert splits == len(shards), (
        f"the test job splits the suite into {splits} groups and its matrix runs {len(shards)} "
        f"of them ({shards}). Every group must be dispatched by exactly one matrix entry, or "
        f"the shards that are missing simply never run and every job still passes"
    )


def test_every_group_is_run_exactly_once() -> None:
    """The count agreeing is not the same as the groups being the right ones.

    ``[1, 2, 2]`` is three entries against three splits and runs two thirds of the suite while
    doing a third of it twice. ``[0, 1, 2]`` is three entries that pass the count check and
    fail at run time, because ``--group`` is 1-indexed. Both are what a hand-edited list looks
    like after somebody changed the number.
    """
    shards = cast("list[int]", suite_job()["strategy"]["matrix"]["shard"])
    splits = int(flag(split_command(), "--splits"))

    assert sorted(shards) == list(range(1, splits + 1)), (
        f"the shard matrix is {shards}; for --splits {splits} it has to be "
        f"{list(range(1, splits + 1))}. `--group` is 1-indexed, so a duplicate runs one shard "
        f"twice and leaves another unrun, and a 0 fails the job outright"
    )


def test_the_durations_the_split_balances_on_are_committed() -> None:
    """Without the file the split still works, and stops being worth doing.

    ``pytest-split`` gives an unmeasured test the average duration, so with no durations at all
    every test looks identical and the split degrades to equal *test counts*. For this suite
    the large recovery cases can dominate whichever shard happens to receive them.
    Nothing fails, CI just quietly goes back to being as slow as the slowest third.
    """
    assert DURATIONS.is_file(), (
        f"{DURATIONS.name} is missing. The test job balances its shards on it; without it the "
        f"split falls back to equal test counts, which for this suite means one shard gets the "
        f"largest recoveries and the sharding buys nothing. Regenerate it with "
        f"`uv run pytest --store-durations`"
    )

    parsed: object = json.loads(DURATIONS.read_text(encoding="utf-8"))

    assert isinstance(parsed, dict), (
        f"{DURATIONS.name} is not an object of test id to seconds, so pytest-split will read no "
        f"durations from it and balance on nothing"
    )
    recorded = cast("dict[str, object]", parsed)
    assert recorded, (
        f"{DURATIONS.name} is empty, which pytest-split treats exactly as a missing file: every "
        f"test gets the same assumed duration and the split becomes an equal-count one"
    )
    assert all(isinstance(seconds, (int, float)) for seconds in recorded.values()), (
        f"{DURATIONS.name} has non-numeric durations in it"
    )


def test_recovery_scope_compares_whole_trees_and_defaults_to_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the actual workflow script with Git trees, including a rename out of storage."""
    job = _workflow()["jobs"]["test-scope"]
    checkout, step = job["steps"]
    assert checkout["with"]["fetch-depth"] >= 2
    assert step["env"]["BASE"] == "${{ github.event.pull_request.base.sha || github.event.before }}"
    assert job["outputs"]["compact"] == "${{ steps.scope.outputs.compact }}"
    assert step["id"] == "scope"
    assert step["run"] == "python3 tests/ci_recovery.py"
    monkeypatch.chdir(tmp_path)
    git = shutil.which("git")
    assert git

    def run(*args: str) -> str:
        return subprocess.run(  # noqa: S603 - fixture repository and fixed commands
            [git, *args], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout.strip()

    run("init", "--quiet")
    empty = run("write-tree")

    def tree(path: str) -> str:
        run("read-tree", "--empty")
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("same content\n")
        run("add", "--force", path)
        return run("write-tree")

    def dependencies(version: str, tool: str, transitive: str) -> str:
        run("read-tree", "--empty")
        Path("pyproject.toml").write_text(
            f'[project]\nversion = "{version}"\n[tool.uv]\n[tool.pytest]\n[tool.coverage]\n'
        )
        Path("uv.lock").write_text(f"""
            [[package]]
            name = "manicule"
            version = "{version}"
            dependencies = []
            [package.optional-dependencies]
            ingest = []
            connectors = []
            storage = [{{ name = "sqlalchemy" }}]
            [[package]]
            name = "sqlalchemy"
            dependencies = [{{ name = "greenlet" }}]
            [[package]]
            name = "greenlet"
            version = "{transitive}"
            [[package]]
            name = "ruff"
            version = "{tool}"
        """)
        run("add", "uv.lock", "pyproject.toml")
        return run("write-tree")

    original = dependencies("1", "1", "1")
    assert compact_allowed(original, dependencies("2", "1", "1"))
    assert compact_allowed(original, dependencies("1", "2", "1"))
    assert not compact_allowed(original, dependencies("1", "1", "2"))

    docs = tree("docs/notes.md")
    assert compact_allowed(empty, docs)
    assert compact_allowed(empty, tree("src/manicule/retrieval/lexical.py"))
    assert not compact_allowed("", docs)
    assert not compact_allowed("0" * 40, docs)
    for path in (
        "src/manicule/storage/migrations/versions/change.py",
        "src/manicule/ingest/pipeline.py",
        "src/manicule/app/served.py",
        "src/manicule/core/acquisition.py",
        "src/manicule/connectors/filesystem.py",
        "tests/ingest/test_storage_integration.py",
        "tests/test_storage_acquisition.py",
        "tests/conftest.py",
        ".github/workflows/ci.yml",
        "tests/ci_recovery.py",
        "uv.lock",
    ):
        sensitive = tree(path)
        assert not compact_allowed(empty, sensitive), path
        assert not compact_allowed(sensitive, docs), path


def test_recovery_selection_reaches_every_required_shard_and_the_nightly_run() -> None:
    from ruamel.yaml import YAML  # noqa: PLC0415

    job = suite_job()
    assert job["needs"] == "test-scope"
    assert job["if"] == "${{ !cancelled() }}"
    assert job["name"] == "test (${{ matrix.python }}, shard ${{ matrix.shard }})"
    assert job["strategy"]["matrix"] == {"python": ["3.14"], "shard": [1, 2, 3]}
    assert flag(split_command(), "-m") == "$TEST_MARKERS"
    step = next(step for step in job["steps"] if "--splits" in step.get("run", ""))
    assert step["env"]["TEST_MARKERS"] == (
        "${{ needs.test-scope.result == 'success' && needs.test-scope.outputs.compact == 'true' "
        "&& 'not recovery_scale' || '' }}"
    )

    nightly = WORKFLOW.with_name("recovery-qualification.yml")
    workflow = cast(
        "dict[str, Any]",
        YAML(typ="safe").load(nightly.read_text()),  # pyright: ignore[reportUnknownMemberType] - untyped YAML loader
    )
    assert workflow["on"]["schedule"]
    assert "workflow_dispatch" in workflow["on"]
    steps = workflow["jobs"]["recovery"]["steps"]
    command = shlex.split(next(step["run"] for step in steps if "pytest" in step.get("run", "")))
    assert flag(command, "-m") == "recovery_scale"
    assert "tests/ingest/test_storage_integration.py" in command
    assert "--splits" not in command
