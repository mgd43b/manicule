"""The composition root, against a real database rather than a fake of one.

The property that matters most here is the one nothing else in the suite could have noticed:
**a default configuration starts.** Every other test in this project registers the components
it needs, so a manicule that could not assemble itself from its own defaults would have passed
all of them.

No embedding model is loaded. Every operation exercised here — diagnosis, listing, counting,
resetting, backing up — is one an operator runs on an installation that is not working, and
none of them has any business loading a multi-gigabyte model to answer.
"""

from __future__ import annotations

import asyncio
import os
import stat
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, override

import pytest

from manicule.app.runtime import (
    ARCHIVE_VERSION,
    ArchiveEntry,
    ArchiveManifest,
    AssemblyError,
    Runtime,
    _Ingestion,  # pyright: ignore[reportPrivateUsage] - direct runtime boundary test
    _Maintenance,  # pyright: ignore[reportPrivateUsage] - lifecycle ordering boundary
    _recover_reembed_runs,  # pyright: ignore[reportPrivateUsage]
)
from manicule.app.service import ApplicationService, pre_upgrade_destination
from manicule.config.settings import Settings
from manicule.container import keys
from manicule.container.container import build_container, check_wiring
from manicule.core.errors import InsecureTargetError, ManiculeError, PolicyError
from manicule.core.lifecycle import HealthReport
from manicule.generation.config import GENERATOR_NAME
from manicule.ingest.capacity import CapacityDiagnostic, CapacityRefusedError, CapacityResource
from manicule.plugins import ENTRY_POINT_GROUP, installed_entry_points
from manicule.plugins.manifest import ComponentKind
from manicule.plugins.registry import discover
from manicule.storage.config import DOC_STORE_NAME, VECTOR_STORE_NAME
from tests.ingest import fakes

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Sequence

    from manicule.core.embedding import Vector

STALE_INSTALL = (
    "an entry point declared in pyproject.toml is missing from the installed distribution. "
    "Run `uv sync --reinstall-package manicule` and try again."
)


async def test_reembed_restart_recovery_continues_after_one_run_refuses() -> None:
    attempted: list[str] = []

    async def resume(run_id: str) -> None:
        attempted.append(run_id)
        if run_id == "private-corrupt-id":
            raise RuntimeError("synthetic private failure with /private/path")

    outcome = await _recover_reembed_runs(("private-corrupt-id", "private-healthy-id"), resume)

    assert attempted == ["private-corrupt-id", "private-healthy-id"]
    assert outcome.recovered == 1
    assert outcome.failures == 1
    assert outcome.failure_types == ("RuntimeError",)
    assert "private" not in repr(outcome)


async def test_reembed_restart_recovery_deduplicates_failure_classes() -> None:
    async def resume(_run_id: str) -> None:
        raise RuntimeError("synthetic private failure")

    outcome = await _recover_reembed_runs(("private-one", "private-two"), resume)

    assert outcome.recovered == 0
    assert outcome.failures == 2
    assert outcome.failure_types == ("RuntimeError",)


async def test_reset_commits_visibility_and_joins_cleanup_on_cancellation(
    manicule_environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    settled = asyncio.Event()

    opened = Runtime.open(data_dir=manicule_environment / "data")
    async with opened:
        lifecycle = cast("Any", await opened.documents())
        original_prepare = lifecycle.prepare_reset_derived
        original_finish = lifecycle.finish_reset_identity

        async def prepare() -> object:
            result = await original_prepare()
            entered.set()  # the authoritative visibility transaction has committed
            await release.wait()
            return result

        async def finish() -> bool:
            result = await original_finish()
            settled.set()
            return result

        monkeypatch.setattr(lifecycle, "prepare_reset_derived", prepare)
        monkeypatch.setattr(lifecycle, "finish_reset_identity", finish)
        maintenance = _Maintenance(opened)
        task = asyncio.create_task(
            maintenance._reset_derived_joined(lifecycle)  # pyright: ignore[reportPrivateUsage]
        )
        await entered.wait()
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert settled.is_set(), (
            "cancellation escaped before owned cleanup reached a terminal state"
        )


async def test_reembed_restart_recovery_does_not_swallow_cancellation() -> None:
    async def resume(_run_id: str) -> None:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await _recover_reembed_runs(("private-run-id",), resume)


@pytest.fixture
async def runtime(manicule_environment: Path) -> AsyncIterator[Runtime]:
    """A whole manicule over a temporary data directory."""
    opened = Runtime.open(data_dir=manicule_environment / "data")
    async with opened:
        yield opened


# --- a default installation assembles ---------------------------------------------------------


def test_a_default_configuration_names_only_components_that_are_installed() -> None:
    """The check that had never been run: manicule against its own defaults.

    Until the storage plugin existed, ``storage.db = "sqlite"`` named a component nothing
    provided, so no installation could get past ``check_wiring``. Until ``llm.generator`` was
    separated from ``llm.provider``, the same was true of the generator: ``provider`` names a
    *vendor* and the registered component is one implementation that reaches all of them.
    """
    problems = check_wiring(Settings(), discover().registry)
    assert problems == []


def test_the_storage_plugin_registers_through_the_public_entry_point() -> None:
    """The same route a third-party plugin takes. There is no shorter internal one."""
    found = {point.name: point.value for point in installed_entry_points(ENTRY_POINT_GROUP)}
    assert found.get("storage") == "manicule.storage.plugin:PLUGIN", STALE_INSTALL

    registry = discover().registry
    assert registry.has(ComponentKind.DOC_STORE, DOC_STORE_NAME)
    assert registry.has(ComponentKind.VECTOR_STORE, VECTOR_STORE_NAME)


def test_the_generator_setting_names_the_component_the_plugin_registers() -> None:
    """``llm.generator``'s default and the registered name are two strings that must agree.

    They live in different packages — configuration cannot import the generation plugin
    without inverting the dependency — so this is the guard against them drifting.
    """
    assert Settings().llm.generator == GENERATOR_NAME


def test_a_container_can_be_built_from_nothing_but_defaults(manicule_environment: Path) -> None:
    """No configuration file, no environment, no arguments."""
    container = build_container(Settings(data_dir=manicule_environment / "data"))
    assert container.registry.names(ComponentKind.DOC_STORE) == [DOC_STORE_NAME]


# --- the runtime, end to end -------------------------------------------------------------------


class CountingContainer:
    """Just enough container to observe the caching policy: what exists, and how it is.

    A real container would work and would also make the assertion about sweep *counts* depend
    on component construction, which is not what is under test here.
    """

    def __init__(self) -> None:
        self.sweeps = 0
        self.constructed = ["middleware:remote"]

    def describe(self) -> list[str]:
        return list(self.constructed)

    async def health(self) -> HealthReport:
        self.sweeps += 1
        await asyncio.sleep(0)
        return HealthReport.rollup({"remote": HealthReport.healthy("answered")})


def _runtime_over(container: CountingContainer, environment: Path) -> Runtime:
    built = Runtime(Settings(data_dir=environment / "data"))
    built._container = cast("Any", container)  # pyright: ignore[reportPrivateUsage]
    return built


async def test_a_recent_component_sweep_answers_again_and_says_how_old_it_is(
    manicule_environment: Path,
) -> None:
    """The remote part of ``doctor`` is the part ordinary navigation asks for repeatedly.

    A dashboard, the refresh after it and the settings page beside it are three requests for
    the same fleet-wide question within a few seconds, and answering each by going out to
    every configured source is how a local page came to cost seconds.

    What makes reuse honest is that it is declared. A cached check says how long ago it was
    observed and that it was not measured just now — because the failure mode of a cache in a
    diagnostic is not staleness, it is a green that somebody reads as current.
    """
    container = CountingContainer()
    runtime = _runtime_over(container, manicule_environment)

    first = await runtime.component_checks()
    second = await runtime.component_checks()

    assert container.sweeps == 1, "the second read went back out to every component"
    assert [check.name for check in first] == ["component:remote"]
    assert first[0].facts["freshly_measured"] is True
    assert second[0].facts["freshly_measured"] is False
    assert "observed" in second[0].detail, "a cached check that reads as fresh is the whole risk"
    assert cast("float", second[0].facts["observed_seconds_ago"]) >= 0.0
    assert second[0].state == first[0].state


async def test_two_panels_asking_at_once_produce_one_sweep_between_them(
    manicule_environment: Path,
) -> None:
    """A page runs its panels together now, which is what makes this reachable.

    Without the lock the dashboard's own panels would race: both would find nothing cached,
    both would sweep, and the cache would be filled twice by exactly the work it exists to
    avoid.
    """
    container = CountingContainer()
    runtime = _runtime_over(container, manicule_environment)

    await asyncio.gather(runtime.component_checks(), runtime.component_checks())

    assert container.sweeps == 1


async def test_a_component_built_since_the_last_sweep_is_not_answered_for(
    manicule_environment: Path,
) -> None:
    """Components are built lazily, so the set worth asking about grows during a process.

    An observation taken before a connector existed is not an observation of a healthy
    connector. Reusing it would report health for something nobody ever asked, which is worse
    than the latency the cache was added to remove.
    """
    container = CountingContainer()
    runtime = _runtime_over(container, manicule_environment)

    await runtime.component_checks()
    container.constructed.append("connector:synthetic-wiki")
    after = await runtime.component_checks()

    assert container.sweeps == 2
    assert after[0].facts["freshly_measured"] is True


async def test_the_database_is_migrated_before_it_is_read(runtime: Runtime) -> None:
    """A query against an un-migrated database fails at whichever statement happens to run."""
    maintenance = await runtime.maintenance()
    assert await maintenance.schema_revision() is not None


async def test_doctor_is_healthy_on_a_fresh_installation(runtime: Runtime) -> None:
    """The first thing anybody runs, on the installation they have just made."""
    diagnosis = await ApplicationService(runtime).doctor()
    failing = [check for check in diagnosis.checks if check.state == "failing"]
    assert failing == [], failing
    assert diagnosis.state == "ok"


async def test_doctor_reads_orphaned_lance_metadata_when_sql_identity_is_absent(
    manicule_environment: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.fakes import HashEmbedder  # noqa: PLC0415

    configured = HashEmbedder(model_id="fake/configured-doctor")
    stale = HashEmbedder(model_id="fake/orphaned-doctor").fingerprint
    async with _runtime_with_a_buildable_pipeline(
        manicule_environment, embedder=configured
    ) as opened:
        await (await opened.vectors()).ensure_ready(stale)
        assert (await (await opened.documents()).index_fingerprints()).is_empty

        async def configured_fingerprints() -> tuple[str, str]:
            return configured.fingerprint.canonical(), ""

        monkeypatch.setattr(
            await opened.ingestion(),
            "configured_index_fingerprints",
            configured_fingerprints,
        )

        diagnosis = await ApplicationService(opened).doctor()
        index = next(check for check in diagnosis.checks if check.name == "index")

        assert index.state == "degraded", index
        assert index.facts["stale_empty_identity"] is True
        assert index.facts["physical_fingerprint_mismatch"] is True
        assert index.remedy == "manicule reset-index --yes"


async def test_an_empty_index_reports_itself_as_empty_rather_than_broken(
    runtime: Runtime,
) -> None:
    service = ApplicationService(runtime)
    status = await service.index_status()
    assert status.documents == 0
    assert status.embed_fingerprint is None
    assert (await service.stats()).documents == 0


async def test_the_workspace_row_exists_after_the_store_is_opened(runtime: Runtime) -> None:
    """Everything relational hangs off it, so it is created when the handle is."""
    maintenance = await runtime.maintenance()
    assert [row[0] for row in await maintenance.workspaces()] == ["default"]


async def test_capacity_settings_reach_both_durable_storage_boundaries(
    manicule_environment: Path,
) -> None:
    """Validated settings must not stop at the composition root and merely look enabled."""
    from manicule.storage.blobs import BlobStore  # noqa: PLC0415
    from manicule.storage.docstore import SqliteDocStore  # noqa: PLC0415

    settings = Settings(
        data_dir=manicule_environment / "data",
        ingest={
            "max_journal_records": 11,
            "max_journal_metadata_bytes": 22,
            "max_acquired_blob_backlog_bytes": 33,
            "min_disk_headroom_bytes": 44,
        },  # pyright: ignore[reportArgumentType]
    )
    async with Runtime(settings) as opened:
        documents = await opened.documents()
        blobs = await opened.blobs()

        assert isinstance(documents, SqliteDocStore)
        assert documents._max_journal_records == 11  # pyright: ignore[reportPrivateUsage]
        assert documents._max_journal_metadata_bytes == 22  # pyright: ignore[reportPrivateUsage]
        assert documents._max_acquired_blob_backlog_bytes == 33  # pyright: ignore[reportPrivateUsage]
        assert isinstance(blobs, BlobStore)
        assert blobs._min_disk_headroom_bytes == 44  # pyright: ignore[reportPrivateUsage]
        assert blobs._max_acquired_blob_backlog_bytes == 33  # pyright: ignore[reportPrivateUsage]


async def test_direct_force_and_archive_import_return_typed_capacity_refusals(
    tmp_path: Path,
) -> None:
    refusal = CapacityRefusedError(
        CapacityDiagnostic(
            resource=CapacityResource.DISK_HEADROOM_BYTES,
            limit=100,
            used=90,
            requested=20,
        )
    )

    class RefusingPipeline:
        async def ingest_raw(self, *args: object, **kwargs: object) -> list[object]:
            del args, kwargs
            raise refusal

    class RefusingRuntime:
        async def pipeline(self) -> RefusingPipeline:
            return RefusingPipeline()

    ingestion = _Ingestion(cast("Runtime", RefusingRuntime()))
    private_path = tmp_path / "private-title-cinder.txt"
    private_path.write_text("private body cinder")
    forced = await ingestion.index_path(private_path, name="private-source", force=True)

    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "private.blob").write_bytes(b"private archive body cinder")
    (archive / "manicule-export.json").write_text(
        ArchiveManifest(
            version=ARCHIVE_VERSION,
            documents=(
                ArchiveEntry(
                    source="private-source",
                    source_id="private-archive-id",
                    uri="https://private.invalid/doc?token=fake-secret-cinder",
                    title="private archive title",
                    media_type="text/plain",
                    blob="private.blob",
                ),
            ),
        ).model_dump_json()
    )
    imported = await ingestion.import_archive(archive)

    for report in (forced, imported):
        assert report.error_type == "CapacityRefusedError"
        assert report.enumeration_completed is False
        assert report.watermark_advanced is False
        rendered = repr(report.as_metadata())
        assert "disk_headroom_bytes" in rendered
        for private in (
            "private-title-cinder",
            "private body cinder",
            "private-archive-id",
            "private.invalid",
            "fake-secret-cinder",
        ):
            assert private not in rendered


async def test_planning_a_corpus_re_parse_builds_no_pipeline_and_loads_no_model(
    runtime: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--dry-run`` surveys rows, so it must not construct the machinery of a run.

    Building the pipeline constructs a chunker, an embedder and a pool of parse worker
    subprocesses, and then **refuses outright** if the index's recorded fingerprints disagree
    with any of them. Both halves are wrong for a plan: an operator surveying an installation
    that will not ingest is exactly the operator who needs to see what is stale, and none of it
    is used by a pass that parses nothing.

    Asserted by making ``pipeline`` fail rather than by timing it, because a construction that
    happens to be fast today is still a construction — and this file's own premise is that no
    embedding model is loaded anywhere in it.
    """

    async def refuse() -> object:
        pytest.fail("a dry run built the ingest pipeline")

    monkeypatch.setattr(runtime, "pipeline", refuse)

    report = await ApplicationService(runtime).document_reindex_stale(dry_run=True)

    assert report.dry_run is True
    assert report.selected == 0, "an empty index has nothing stale in it"
    assert report.reparsed == 0


async def test_planning_a_re_embed_builds_no_pipeline_and_loads_no_model(
    runtime: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan reads rows, for the reason the re-parse plan above does.

    It matters more here. The run is refused outright when the configured model's fingerprint
    disagrees with the index, and an operator deciding between this and ``manicule reembed`` is
    exactly the one who needs the price of both.
    """

    async def refuse() -> object:
        pytest.fail("a dry run built the ingest pipeline")

    monkeypatch.setattr(runtime, "pipeline", refuse)

    report = await ApplicationService(runtime).document_reembed(dry_run=True)

    assert report.dry_run is True
    assert (report.selected, report.chunks) == (0, 0), "an empty index has nothing to re-embed"


async def test_resetting_an_empty_index_is_not_an_error(runtime: Runtime) -> None:
    """A reset has to be safe to run on an installation whose state nobody is sure of."""
    reset = await ApplicationService(runtime).reset_index()
    assert reset.documents == 0
    assert reset.vectors_removed is False


class _UnwrappedBackendRuntime:
    """A runtime whose vector handle is whatever a test hands it, rather than what it would build.

    The reset path resolves four things from a runtime — the document store, the vector handle,
    the vector directory and the derived-mutation guard — so a fake of exactly those drives it
    honestly, and is the only way to present a handle the container would never have built. Which
    is the case under test: a plugin registered under a backend's name, and a backend that is not
    the embedded one.
    """

    def __init__(
        self,
        documents: object,
        vectors: object,
        directory: Path,
        *,
        vector_db: str = VECTOR_STORE_NAME,
    ) -> None:
        self.settings = (
            Settings()
            if vector_db == VECTOR_STORE_NAME
            else Settings.model_validate(
                {"storage": {"vector_db": vector_db, "vector_db_url": "http://127.0.0.1:6333"}}
            )
        )
        self._documents = documents
        self._vectors = vectors
        self._directory = directory
        self.invalidated = False

    @asynccontextmanager
    async def derived_mutation_guard(self, _operation: str = "") -> AsyncGenerator[None]:
        yield

    async def documents(self) -> object:
        return self._documents

    async def vectors(self) -> object:
        return self._vectors

    async def vector_directory(self) -> Path:
        return self._directory

    async def invalidate_derived_runtime(self) -> None:
        self.invalidated = True


class _SweepRecordingVectors(fakes.MemoryVectors):
    """Records the row ids a reset asked it to delete, and nothing else about them."""

    def __init__(self) -> None:
        super().__init__()
        self.swept: list[str] = []

    @override
    async def delete_chunks(self, chunk_ids: list[str]) -> None:
        self.swept.extend(chunk_ids)
        await super().delete_chunks(chunk_ids)


async def test_a_plugin_handle_under_the_built_in_name_resets_without_reaching_lance_storage(
    runtime: Runtime,
    tmp_path: Path,
) -> None:
    """The two halves of the gate disagree here, and the reset runs on the half that is true.

    ``storage.vector_db`` names the embedded backend and the handle is not the
    publication-following one — a store some plugin registered under that name. That used to
    refuse the reset outright, which is #377: the one operation an operator reaches for when a
    derived index needs rebuilding was the operation an alternative backend could not run.

    What must still hold is the half that was worth holding. No shadow generation tree is opened
    and no directory is removed, because neither belongs to this store; the rows go through the
    same deletion by row id a vector sweep uses.
    """
    from tests.storage_helpers import make_chunk, make_document  # noqa: PLC0415

    store = cast("Any", await runtime.documents())
    document = make_document(source_id="plugin-handle-reset")
    await store.upsert_document(document)
    await store.replace_chunks(document.id, [make_chunk(document, 0, "sweep me")])

    vectors = _SweepRecordingVectors()
    directory = tmp_path / "custom-vectors"
    backend = _UnwrappedBackendRuntime(store, vectors, directory)

    outcome = await _Maintenance(cast("Runtime", backend)).reset_index()

    assert outcome.chunks == 1
    assert outcome.vector_rows == 1, "the tombstoned row was not offered to the store"
    assert vectors.swept, "the reset deleted no rows through the backend-agnostic surface"
    assert outcome.vector_store_removed is False, (
        "this store offers no way to discard its storage, and the report has to say so"
    )
    assert not directory.exists(), "a directory belonging to no configured backend was created"
    assert await store.count_chunks() == 0
    assert backend.invalidated


async def test_a_publication_shaped_store_on_a_non_lance_backend_is_swept_rather_than_bound(
    runtime: Runtime,
    tmp_path: Path,
) -> None:
    """Satisfying the protocol is not enough; the bound deletion belongs to the configured backend.

    ``isinstance`` against a ``runtime_checkable`` protocol checks that methods exist by name and
    nothing about what they do, so a third-party store offering a publication surface of its own
    matches ``PublicationBoundVectorStore`` structurally. The ``vector_table`` those deletions
    take is Lance's live generation, read off SQLite's pointer — a name that means nothing to a
    store which never wrote one, and everything to the handle that did.

    So the shape does not license the bound call. The reset still happens; it happens through the
    row-id deletion every backend has, and the store here is deliberately a *good* structural
    match so that the assertion is about the configured name and not about a missing method.
    """
    from manicule.core.protocols import PublicationBoundVectorStore  # noqa: PLC0415
    from tests.storage_helpers import make_chunk, make_document  # noqa: PLC0415

    store = cast("Any", await runtime.documents())
    document = make_document(source_id="publication-shaped-swept")
    await store.upsert_document(document)
    await store.replace_chunks(document.id, [make_chunk(document, 0, "sweep me too")])

    class PublicationShapedStore(_SweepRecordingVectors):
        """Every method ``PublicationBoundVectorStore`` declares, and none of Lance's storage."""

        def __init__(self) -> None:
            super().__init__()
            self.bound: list[object] = []

        async def teardown(self) -> None: ...
        async def publication_row_count(self, publication_id: str) -> int: ...
        async def delete_publication(self, publication_id: str) -> int: ...
        async def prepare_publication_validation(self, publication_id: str) -> None: ...
        async def publication_is_complete(self, *args: Any, **kwargs: Any) -> bool: ...
        async def publication_page_is_complete(self, *args: Any, **kwargs: Any) -> bool: ...
        async def copy_publication(self, *args: Any, **kwargs: Any) -> None: ...

        async def delete_bound_chunks(self, *args: Any, **kwargs: Any) -> int:
            self.bound.append(args)
            return 0

        async def delete_bound_publication(self, *args: Any, **kwargs: Any) -> int:
            self.bound.append(args)
            return 0

    vectors = PublicationShapedStore()
    assert isinstance(vectors, PublicationBoundVectorStore), (
        "this store must match the protocol, or the test is asserting the wrong thing"
    )

    backend = _UnwrappedBackendRuntime(
        store, vectors, tmp_path / "qdrant-configured-vectors", vector_db="qdrant"
    )
    outcome = await _Maintenance(cast("Runtime", backend)).reset_index()

    assert outcome.chunks == 1
    assert vectors.bound == [], "a structural match licensed a deletion naming Lance's generation"
    assert vectors.swept, "the rows were not deleted by the surface every backend has"
    assert await store.count_chunks() == 0


async def test_a_backend_that_cannot_delete_a_row_is_refused_before_anything_is_retired(
    runtime: Runtime,
    tmp_path: Path,
) -> None:
    """The one reset that still refuses, and it refuses while the index is intact.

    A store with no deletion by row id cannot have its derived index reset at all, and the order
    is the point: retiring relational visibility first and discovering that afterwards would
    leave an emptied catalog in front of a full vector store — a worse position than either
    outcome the operator could have been given.
    """
    from tests.storage_helpers import make_chunk, make_document  # noqa: PLC0415

    store = cast("Any", await runtime.documents())
    document = make_document(source_id="undeletable-backend")
    await store.upsert_document(document)
    await store.replace_chunks(document.id, [make_chunk(document, 0, "preserve me")])

    class UndeletableStore:
        """A plugin's store that can be written to and never selectively emptied."""

        async def ensure_ready(self, *args: Any, **kwargs: Any) -> None: ...
        async def fingerprint(self) -> None: ...
        async def upsert(self, *args: Any, **kwargs: Any) -> None: ...
        async def stored_vectors(self, *args: Any, **kwargs: Any) -> dict[str, Any]: ...
        async def search(self, *args: Any, **kwargs: Any) -> list[Any]: ...
        async def count(self) -> int: ...

    backend = _UnwrappedBackendRuntime(
        store, UndeletableStore(), tmp_path / "undeletable-vectors", vector_db="qdrant"
    )
    with pytest.raises(ManiculeError, match="no deletion by row id"):
        await _Maintenance(cast("Runtime", backend)).reset_index()

    assert await store.get_document(document.id) is not None
    assert await store.count_chunks() == 1


async def test_a_reset_discards_the_storage_the_rows_were_deleted_from(
    runtime: Runtime,
    tmp_path: Path,
) -> None:
    """Deleting the rows is not the whole of a reset on a backend manicule only holds a client to.

    What a tombstone cannot name is the storage around the rows — on a server backend, the
    collection and the fingerprint recorded beside it. Leaving the record standing is what made
    the next ingest under a different model refuse against an index the reset had emptied, so a
    reset that swept the rows and stopped there was not a reset an operator could use (#377).
    """
    from tests.storage_helpers import make_chunk, make_document  # noqa: PLC0415

    store = cast("Any", await runtime.documents())
    document = make_document(source_id="discarded-storage")
    await store.upsert_document(document)
    await store.replace_chunks(document.id, [make_chunk(document, 0, "and then the collection")])

    class DiscardableStore(_SweepRecordingVectors):
        """A store that owns storage the caller cannot reach, and can be asked to drop it."""

        def __init__(self) -> None:
            super().__init__()
            self.discarded = 0

        async def reset_storage(self) -> bool:
            self.discarded += 1
            return True

    vectors = DiscardableStore()
    backend = _UnwrappedBackendRuntime(
        store, vectors, tmp_path / "server-backed-vectors", vector_db="qdrant"
    )
    outcome = await _Maintenance(cast("Runtime", backend)).reset_index()

    assert vectors.discarded == 1, "the storage the rows lived in was left standing"
    assert vectors.swept, "the rows should still go individually; the discard is what follows"
    assert outcome.vector_store_removed is True
    assert outcome.chunks == 1
    assert await store.count_chunks() == 0


async def _stage_obsolete_generation(runtime: Runtime, publication_id: str) -> None:
    """Leave one failed rebuild generation behind, with vectors of its own to retire.

    Written straight into the tables because the shape is the point and not the route: a
    generation whose rebuild failed is obsolete, and its staged publication is rows a cleanup
    still has to remove. Driving a rebuild to failure would establish the same two columns and
    take a snapshot, a corpus and an embedder to do it.
    """
    from datetime import UTC, datetime  # noqa: PLC0415

    from manicule.core.acquisition import AcquisitionRunState  # noqa: PLC0415
    from manicule.core.rebuild import RebuildState  # noqa: PLC0415
    from manicule.storage import models  # noqa: PLC0415
    from manicule.storage.engine import session_factory  # noqa: PLC0415

    await runtime.documents()
    now = datetime.now(UTC)
    async with session_factory(runtime.require_engine()).begin() as session:
        session.add(
            models.Connector(
                id="staged", workspace_id=runtime.workspace, name="staged", type="fs", config={}
            )
        )
        await session.flush()
        session.add(
            models.AcquisitionRun(
                id="staged-snapshot",
                workspace_id=runtime.workspace,
                connector_id="staged",
                connector_name="staged",
                source_scope="all",
                scope_fingerprint="scope-v1",
                state=AcquisitionRunState.SETTLED,
                promoted_at=now,
                acquisition_completed_at=now,
                membership_hash="members",
            )
        )
        await session.flush()
        session.add(
            models.DerivedGeneration(
                id="abandoned",
                workspace_id=runtime.workspace,
                snapshot_run_id="staged-snapshot",
                snapshot_membership_hash="members",
                expected_item_count=0,
                target_digest="abandoned",
                publication_identity_digest="abandoned",
                target={},
                state=RebuildState.FAILED,
                vector_publication_id=publication_id,
            )
        )


async def test_generation_cleanup_on_a_backend_with_no_publications_finds_nothing_to_refuse(
    runtime: Runtime,
    tmp_path: Path,
) -> None:
    """A capability nothing needs is not a capability worth refusing over.

    Obsolete generations are written by an offline rebuild, so an installation that has never
    run one has none — and the check that used to run before the walk refused the operation, and
    every derived reset that calls it, over work that did not exist. The same shape as the bind
    policy that refused commands which never bind (#375).
    """
    vectors = _SweepRecordingVectors()
    backend = _UnwrappedBackendRuntime(
        await runtime.documents(), vectors, tmp_path / "unpublished", vector_db="qdrant"
    )

    outcome = await _Maintenance(cast("Runtime", backend)).cleanup_derived_generations()

    assert outcome.removed_items == 0
    assert outcome.released_bytes == 0


async def test_generation_cleanup_refuses_the_publication_it_cannot_actually_retire(
    runtime: Runtime,
    tmp_path: Path,
) -> None:
    """And when there *is* one, the refusal is still there and says which backend it is about.

    Moving a check from before the walk to the row that needs it is only correct if the check
    still fires. This is the half that proves the first test is about timing rather than about a
    guard somebody deleted.
    """
    await _stage_obsolete_generation(runtime, "abandoned-vectors")
    backend = _UnwrappedBackendRuntime(
        await runtime.documents(),
        _SweepRecordingVectors(),
        tmp_path / "unpublished",
        vector_db="qdrant",
    )

    with pytest.raises(ManiculeError, match="delete a publication by name"):
        await _Maintenance(cast("Runtime", backend)).cleanup_derived_generations()


async def test_a_reset_discards_storage_rather_than_retiring_publications_first(
    runtime: Runtime,
    tmp_path: Path,
) -> None:
    """The reset does not need the capability the standalone cleanup does, and must not ask.

    Its next act is to discard the whole of this workspace's vector storage, which takes the
    generation's rows with it. Asking for each publication by name first would be requests made
    to a collection about to stop existing — and would put a refusal in front of the one
    operation that was supposed to get an installation unstuck.
    """
    await _stage_obsolete_generation(runtime, "abandoned-vectors")

    class DiscardingStore(_SweepRecordingVectors):
        async def reset_storage(self) -> bool:
            return True

    backend = _UnwrappedBackendRuntime(
        await runtime.documents(), DiscardingStore(), tmp_path / "server", vector_db="qdrant"
    )

    outcome = await _Maintenance(cast("Runtime", backend)).reset_index()

    assert outcome.publications == 1, "the obsolete generation was not cleaned up relationally"
    assert outcome.vector_store_removed is True


async def test_a_reset_that_cannot_discard_storage_keeps_the_ledger_naming_what_survives(
    runtime: Runtime,
    tmp_path: Path,
) -> None:
    """The mirror of the test above, and why one answer decides both halves.

    Leaving a publication to the discard is only safe because the storage it lives in is about
    to go. A backend that can neither retire a publication by name nor be asked to drop its own
    storage gets neither deal: the generation's ledger row is the last thing that knows those
    rows exist, and deleting it while they survive turns a cleanup somebody could still run into
    a corpus of vectors nothing will ever name again.
    """
    await _stage_obsolete_generation(runtime, "abandoned-vectors")
    backend = _UnwrappedBackendRuntime(
        await runtime.documents(),
        _SweepRecordingVectors(),
        tmp_path / "unresettable",
        vector_db="qdrant",
    )

    outcome = await _Maintenance(cast("Runtime", backend)).reset_index()

    assert outcome.publications == 0
    assert outcome.vector_store_removed is False
    still_eligible = await _Maintenance(cast("Runtime", backend)).plan_derived_generation_cleanup()
    assert still_eligible.eligible_items == 1, (
        "the obsolete generation was forgotten by a reset that could not remove its rows"
    )


def test_an_offline_rebuild_refuses_a_backend_that_groups_no_publications(
    tmp_path: Path,
) -> None:
    """Named before the run, rather than found by an ``AttributeError`` in the middle of one.

    A rebuild stages a whole generation into a publication of its own and proves that
    publication complete before anything is made live, so on a store holding one row per chunk
    the first validation reached for a method that was not there — after the corpus had been
    parsed and embedded. The capability rather than the configured name, because nothing
    downstream of this reaches into a particular backend's storage.
    """
    backend = _UnwrappedBackendRuntime(
        None, _SweepRecordingVectors(), tmp_path / "unpublished", vector_db="qdrant"
    )
    ingestion = _Ingestion(cast("Runtime", backend))

    with pytest.raises(ManiculeError, match="no publication to count, validate or copy"):
        ingestion._require_publication_inventory(  # pyright: ignore[reportPrivateUsage]
            cast("Any", _SweepRecordingVectors())
        )


async def test_a_publication_shaped_third_party_store_is_handed_back_unwrapped(
    manicule_environment: Path,
) -> None:
    """``_build_vectors`` wraps for the configured backend, not for whatever matches the shape.

    The wrapper it would otherwise construct is ``PublishedLanceVectorStore``, which resolves a
    *Lance directory* and follows SQLite's publication pointer into it. Handing it a store that
    merely answers the same method names means every read and write meant for that backend goes
    to a directory it never wrote — silently, because the store the container actually built is
    discarded at that point.

    ``isinstance`` against a ``runtime_checkable`` protocol cannot tell the two apart: it matches
    on method names and nothing else, and the plugin API accepts third-party ``VectorStore``
    factories. So the configured name is the half that decides, and this is the test that holds
    it — the real Qdrant store cannot, because it does not implement the publication surface at
    all and would be refused by the protocol check on its own.
    """
    from manicule.core.protocols import PublicationAwareVectorStore  # noqa: PLC0415

    class PublicationShapedStore:
        """Structurally publication-aware, and not Lance. The case the name check exists for."""

        async def ensure_ready(self, *args: Any, **kwargs: Any) -> None: ...
        async def fingerprint(self) -> None: ...
        async def upsert(self, *args: Any, **kwargs: Any) -> None: ...
        async def stored_vectors(self, *args: Any, **kwargs: Any) -> dict[str, Any]: ...
        async def search(self, *args: Any, **kwargs: Any) -> list[Any]: ...
        async def delete_document(self, document_id: str) -> None: ...
        async def count(self) -> int: ...
        async def teardown(self) -> None: ...
        async def publication_row_count(self, publication_id: str) -> int: ...
        async def delete_publication(self, publication_id: str) -> int: ...
        async def prepare_publication_validation(self, publication_id: str) -> None: ...
        async def publication_is_complete(self, *args: Any, **kwargs: Any) -> bool: ...
        async def publication_page_is_complete(self, *args: Any, **kwargs: Any) -> bool: ...
        async def copy_publication(self, *args: Any, **kwargs: Any) -> None: ...

    built = PublicationShapedStore()
    assert isinstance(built, PublicationAwareVectorStore), (
        "this store must match the protocol, or the test is not asserting what it claims"
    )

    discovery = discover()
    discovery.registry.bind("third-party").add(keys.VECTOR_STORE.named("memory"), lambda _: built)

    settings = Settings(data_dir=manicule_environment / "data")
    # Not a `Literal` member: a third-party backend is exactly what this guards, and the field
    # only enumerates the two that ship. `tests/retrieval/test_retriever.py` does the same.
    settings.storage.vector_db = "memory"  # pyright: ignore[reportAttributeAccessIssue]

    async with Runtime(settings, discovery=discovery) as opened:
        assert await opened.vectors() is built


async def test_a_backup_is_taken_and_names_what_it_contains(
    runtime: Runtime, manicule_environment: Path
) -> None:
    report = await ApplicationService(runtime).backup(manicule_environment / "backup")
    assert report.schema_revision is not None
    assert (manicule_environment / "backup").is_dir()


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes are what is being checked")
async def test_a_backup_into_a_pre_existing_exposed_directory_is_refused_end_to_end(
    runtime: Runtime, manicule_environment: Path
) -> None:
    """The whole stack, not a fake of it: service, runtime, storage, one real ``stat``.

    ``docs/storage.md`` §7.1 promised this refusal and nothing implemented it (#60), which is
    the kind of gap only a test that goes all the way down can close. The directory exists
    *before* the call, because that is the case ``mkdir(mode=0o700, exist_ok=True)`` never
    reaches.
    """
    target = manicule_environment / "shared"
    target.mkdir()
    target.chmod(0o755)
    service = ApplicationService(runtime)

    with pytest.raises(InsecureTargetError, match="group or other permissions") as refusal:
        await service.backup(target)
    assert str(target) in str(refusal.value)
    assert not any(target.iterdir()), "a refused backup leaves the corpus where it was"

    report = await service.backup(target, allow_insecure_target=True)
    assert report.files, "the escape hatch is an escape hatch, not a second refusal"


async def _retain_one_document(runtime: Runtime, data_dir: Path) -> None:
    """Put one document with retained source bytes into a real runtime's stores.

    Export copies retained bytes and nothing else, so an empty corpus exercises the manifest
    and none of the files that actually carry the documents.
    """
    from manicule.storage.blobs import BlobStore, StoredBlob  # noqa: PLC0415
    from manicule.storage.docstore import SqliteDocStore  # noqa: PLC0415
    from tests.storage_helpers import make_document  # noqa: PLC0415

    # Resolving the document store is what opens the engine; asking for the engine first is
    # the out-of-order call the runtime refuses.
    await runtime.documents()
    engine = runtime.require_engine()
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    body = b"# Auth\n\nthe service handles authentication"
    stored = await BlobStore(engine, data_dir).put(body, "text/markdown")
    assert isinstance(stored, StoredBlob)
    document = make_document(body=body).model_copy(update={"original_ref": stored.hash})
    await store.upsert_document(document)


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes are what is being checked")
async def test_an_export_is_private_by_default_down_to_the_files(
    runtime: Runtime, manicule_environment: Path
) -> None:
    """An archive is written in order to be carried, so its files carry their own modes.

    The directory being ``0700`` is what stops another account reading it *here*. It stops
    nothing once a file is copied out, and copying it out is the entire purpose of an export
    (#68). Every file in it is asserted, not just the manifest.
    """
    await _retain_one_document(runtime, manicule_environment / "data")
    target = manicule_environment / "archive"

    report = await ApplicationService(runtime).export_corpus(target)

    assert report.documents == 1, "an export of nothing would assert nothing"
    assert stat.S_IMODE(target.stat().st_mode) == 0o700
    written = [path for path in target.rglob("*") if path.is_file()]
    assert written, "the archive is empty; this test would pass on a broken export"
    for path in written:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, path
    for directory in (path for path in target.rglob("*") if path.is_dir()):
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700, directory


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes are what is being checked")
async def test_an_export_into_a_pre_existing_exposed_directory_is_refused_end_to_end(
    runtime: Runtime, manicule_environment: Path
) -> None:
    """Same refusal as `backup`, from the same function, reached by a different command."""
    await _retain_one_document(runtime, manicule_environment / "data")
    target = manicule_environment / "shared-archive"
    target.mkdir()
    target.chmod(0o755)
    service = ApplicationService(runtime)

    with pytest.raises(InsecureTargetError, match="group or other permissions") as refusal:
        await service.export_corpus(target)
    assert str(target) in str(refusal.value)
    assert str(refusal.value).startswith("export target "), "the message names this command"
    assert not any(target.iterdir()), "a refused export writes nothing"

    report = await service.export_corpus(target, allow_insecure_target=True)
    assert report.documents == 1, "the escape hatch is an escape hatch, not a second refusal"
    manifest = target / "manicule-export.json"
    assert stat.S_IMODE(manifest.stat().st_mode) == 0o600, (
        "consenting to a reachable directory is the case where the file's own mode is the "
        "only thing left protecting it"
    )


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes are what is being checked")
async def test_re_exporting_over_yesterdays_archive_does_not_keep_yesterdays_modes(
    runtime: Runtime, manicule_environment: Path
) -> None:
    """The trap again, one level down: a mode passed to ``open`` applies only on creation.

    An archive written by a build without this fix, re-exported by one with it, would keep
    its ``0644`` files and look repaired.
    """
    await _retain_one_document(runtime, manicule_environment / "data")
    target = manicule_environment / "archive"
    service = ApplicationService(runtime)
    await service.export_corpus(target)
    for path in target.rglob("*"):
        if path.is_file():
            path.chmod(0o644)

    await service.export_corpus(target)

    for path in target.rglob("*"):
        if path.is_file():
            assert stat.S_IMODE(path.stat().st_mode) == 0o600, path


async def test_upgrade_takes_its_backup_somewhere_the_backup_guard_accepts(
    runtime: Runtime, manicule_environment: Path
) -> None:
    """The default form of `upgrade`, against a real runtime, which is what #66 needed.

    It targeted ``<data_dir>/backups/…`` and `create_backup` refuses to snapshot a directory
    into itself, so every `manicule upgrade` failed unless the operator passed
    ``--skip-backup`` — which skips the part the command exists to do. The service test
    covering `upgrade` ran against a fake whose ``backup`` resolved no paths at all.
    """
    from manicule.storage.backup import verify_backup  # noqa: PLC0415
    from manicule.storage.engine import exposure  # noqa: PLC0415

    data_dir = manicule_environment / "data"
    report = await ApplicationService(runtime).upgrade()

    assert report.backup is not None, "the default form takes a backup"
    written = Path(report.backup)
    assert data_dir not in written.parents, "a snapshot inside the data directory copies itself"
    # Not merely "a directory appeared": every inventoried file, hashed against the manifest.
    verify_backup(written)
    assert exposure(written) == 0, "nobody chose this path, so manicule owes it 0700"


def test_the_pre_upgrade_destination_is_a_sibling_of_the_data_directory() -> None:
    """Path arithmetic, asserted without running an upgrade, because it is a decision.

    Derived from the data directory's name so two installations on one machine do not write
    into each other's, and outside it so the snapshot is not part of what it snapshots.
    """
    destination = pre_upgrade_destination(Path("/srv/corpus"), moment=1234567890)
    assert destination == Path("/srv/corpus-backups/pre-upgrade-1234567890")
    assert Path("/srv/corpus") not in destination.parents


async def test_the_vector_store_is_prepared_before_anything_writes_a_vector(
    manicule_environment: Path,
) -> None:
    """``ensure_ready`` is called by the runtime, and by nothing else.

    Without it the store never learns which vector space it holds: the first upsert raises,
    the document is recorded ``failed`` at the ``store`` stage, and nothing in that message
    says the index was never prepared. Both paths that touch vectors for real — ingest and
    retrieval — go through :meth:`Runtime.prepared_vectors`.

    A fake embedder, because this is about the *wiring*: the real one loads a model, and the
    question here is whether anybody calls the method at all.
    """
    from tests.fakes import HashEmbedder  # noqa: PLC0415 - a fake, local to this assertion

    found = discover()
    # Named ``local`` rather than something invented: provider names are also what the
    # credential policy reads, and anything outside the keyless set is required to carry an
    # API key. A stand-in that tripped that check would be testing the wrong thing.
    found.registry.bind("test").add(keys.EMBEDDER.named("local"), lambda _: HashEmbedder())
    settings = Settings(
        data_dir=manicule_environment / "data",
        embedding={"provider": "local"},  # pyright: ignore[reportArgumentType]
    )
    async with Runtime(settings, discovery=found) as opened:
        unprepared = await opened.vectors()
        assert await unprepared.fingerprint() is None, "the store was ready before anyone asked"

        prepared = await opened.prepared_vectors()
        held = await prepared.fingerprint()
        assert held is not None
        assert held.dimension == HashEmbedder().fingerprint.dimension


async def test_retrieval_uses_the_same_published_vector_handle_as_ingest(
    manicule_environment: Path,
) -> None:
    """The dense plugin must not retain the undecorated, unprepared Lance store.

    The runtime wraps Lance with the generation-following handle used by ingestion.  Retrieval
    stages are assembled by the plugin container, whose dense factory initially sees the
    underlying store.  A real index followed by a real search catches any failure to rebind
    that stage: the underlying handle refuses the query because nobody prepared it.
    """
    source = manicule_environment / "published-handle.md"
    source.write_text("# Durable snapshots\n\nOffline rebuilds retain durable source bytes.")

    async with _runtime_with_a_buildable_pipeline(manicule_environment) as opened:
        service = ApplicationService(opened)
        indexed = await service.index_path(source)
        found = await service.search("durable source", limit=1)

    assert indexed.ingested == 1
    assert len(found.hits) == 1
    assert found.hits[0].title == source.name


async def test_the_runtime_disposes_its_engine_on_the_way_out(
    manicule_environment: Path,
) -> None:
    """A pool left open holds file handles on the database somebody is about to restore over."""
    opened = Runtime.open(data_dir=manicule_environment / "data")
    async with opened:
        await opened.documents()
        assert opened.require_engine() is not None
    with pytest.raises(Exception, match="engine has not been opened"):
        opened.require_engine()


# --- the implementations the HTTP surface added, against a real database ----------------------


async def test_the_runtime_satisfies_every_port_the_service_asks_for(runtime: Runtime) -> None:
    """Structurally, at run time, against the real objects.

    The service is written against protocols, and every suite that drives it drives fakes of
    them. That proves the *service*; it proves nothing about the objects a running manicule
    actually hands it. A missing method here would be an ``AttributeError`` from inside a
    route on somebody's installation, and green everywhere in this repository.
    """
    from manicule.app.ports import (  # noqa: PLC0415 - only this assertion needs them
        Conversing,
        DocumentSurface,
        Keys,
        Organizing,
        Telemetry,
    )

    assert isinstance(await runtime.documents(), DocumentSurface)
    assert isinstance(await runtime.organization(), Organizing)
    assert isinstance(await runtime.conversations(), Conversing)
    assert isinstance(await runtime.telemetry(), Telemetry)
    assert isinstance(await runtime.keys(), Keys)


async def test_the_conversation_store_is_one_handle_rather_than_two(runtime: Runtime) -> None:
    """The answer path and the surfaces share it.

    Two stores over one engine would be two places a share link can be minted from and two
    opinions about what has been deleted.
    """
    assert await runtime.conversations() is await runtime.conversations()


async def test_a_conversation_round_trips_through_the_real_store(runtime: Runtime) -> None:
    """Create, list, read, rename, delete — the SQL the surface depends on, executed.

    ``list_conversations`` and ``get_conversation`` were written for this surface, and their
    correlated subquery has never run anywhere else in the suite.
    """
    store = await runtime.conversations()
    identifier = await store.create_conversation(title="First")
    listed = await store.list_conversations()
    assert [record.id for record in listed] == [identifier]
    assert listed[0].messages == 0

    assert await store.rename_conversation(identifier, "Renamed")
    record = await store.get_conversation(identifier)
    assert record is not None
    assert record.title == "Renamed"

    assert await store.soft_delete_conversation(identifier)
    assert await store.get_conversation(identifier) is None
    assert await store.list_conversations() == []
    assert not await store.rename_conversation(identifier, "Again"), (
        "a deleted conversation was renamed, so the soft-delete predicate is missing"
    )


async def test_query_telemetry_round_trips_through_the_real_store(runtime: Runtime) -> None:
    """The SQL behind ``GET /admin/query-logs``, executed rather than faked."""
    telemetry = await runtime.telemetry()
    await telemetry.record_query(
        "retry policy", profile="balanced", chunk_ids=["a", "b"], confidence=0.5, elapsed_ms=12
    )
    rows, total = await telemetry.query_logs(limit=10)
    assert total == 1
    assert rows[0]["query"] == "retry policy"
    assert rows[0]["chunks"] == 2, "the chunk ids were stored but not counted back"
    assert rows[0]["confidence"] == 0.5


async def test_recording_a_query_does_not_wait_for_the_database_writer(runtime: Runtime) -> None:
    """A search must not sit behind a sync to write the row that describes it.

    The insert used to run on the response path, outside the writer queue, so with another
    writer holding SQLite it waited up to ``busy_timeout`` — five seconds added to a search
    whose answer was already computed. Here another connection holds SQLite's write lock for
    the whole call, the way a sync's transaction does.
    """
    telemetry = await runtime.telemetry()
    engine = runtime.require_engine()
    async with engine.connect() as holder:
        await holder.exec_driver_sql("BEGIN IMMEDIATE")
        await asyncio.wait_for(
            telemetry.record_query(
                "retry policy", profile="balanced", chunk_ids=["a"], confidence=None, elapsed_ms=3
            ),
            timeout=1.0,
        )
        await holder.rollback()
    rows, total = await telemetry.query_logs(limit=10)
    assert total == 1, "the queued row never landed once the writer let go"
    assert rows[0]["query"] == "retry policy"


async def test_a_page_of_query_logs_is_not_held_behind_a_stuck_write(runtime: Runtime) -> None:
    """Reading telemetry waits briefly for this process's queued rows, and no longer.

    A write queued behind another writer can wait as long as that writer holds SQLite. The
    admin page asked for meanwhile answers with what is stored rather than waiting with it.
    """
    telemetry = await runtime.telemetry()
    engine = runtime.require_engine()
    async with engine.connect() as holder:
        await holder.exec_driver_sql("BEGIN IMMEDIATE")
        await telemetry.record_query(
            "stuck", profile="balanced", chunk_ids=[], confidence=None, elapsed_ms=1
        )
        _, total = await asyncio.wait_for(telemetry.query_logs(limit=10), timeout=3.0)
        assert total == 0, "the page waited for a write that could not land"
        await holder.rollback()
    await telemetry.settle()
    assert (await telemetry.query_logs(limit=10))[1] == 1


async def test_a_failed_query_log_write_does_not_log_the_query(
    runtime: Runtime, caplog: pytest.LogCaptureFixture
) -> None:
    """The insert's own error message carries its bound parameters, the query text among them."""
    telemetry = await runtime.telemetry()
    engine = runtime.require_engine()
    async with engine.begin() as connection:
        await connection.exec_driver_sql("DROP TABLE query_logs")
    with caplog.at_level("WARNING"):
        await telemetry.record_query(
            "a confidential question",
            profile="balanced",
            chunk_ids=[],
            confidence=None,
            elapsed_ms=1,
        )
        await telemetry.settle()
    assert "could not record query telemetry" in caplog.text
    assert "confidential" not in caplog.text


async def test_a_queued_query_row_lands_before_the_runtime_closes(
    manicule_environment: Path,
) -> None:
    """Closing the runtime settles queued writes before disposing the engine they use."""
    async with Runtime.open(data_dir=manicule_environment / "data") as first:
        await (await first.telemetry()).record_query(
            "retry policy", profile="balanced", chunk_ids=[], confidence=None, elapsed_ms=1
        )
    async with Runtime.open(data_dir=manicule_environment / "data") as reopened:
        assert (await (await reopened.telemetry()).query_logs())[1] == 1


async def test_warming_builds_retrieval_and_embeds_without_searching(
    runtime: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What ``serve`` runs before its first request, so that request does not pay for it.

    The model is loaded and one query embedding is computed, through the prefix a search uses;
    nothing is searched, so no ``query_logs`` row is written and no ranking is cached for the
    first real search to hit.
    """
    embedder = await runtime.embedder()
    embedded: list[str] = []
    real = embedder.embed

    async def recording(texts: Sequence[str]) -> list[Vector]:
        embedded.extend(texts)
        return await real(texts)

    monkeypatch.setattr(embedder, "embed", recording)

    await runtime.warm()

    assert embedded == [embedder.fingerprint.prefix_scheme.query("warm-up")]
    assert "retriever" in runtime._slots, "warming did not build retrieval"  # pyright: ignore[reportPrivateUsage]
    assert (await (await runtime.telemetry()).query_logs())[1] == 0


async def test_the_audit_trail_round_trips_and_filters(runtime: Runtime) -> None:
    """Including the ``event_type`` filter, which is a second statement nothing else runs."""
    telemetry = await runtime.telemetry()
    await telemetry.record_audit("conversation.shared", details={"conversation_id": "c1"})
    await telemetry.record_audit("api_key.created", details={"name": "widget"})

    rows, total = await telemetry.audit_logs(limit=10)
    assert total == 2
    assert [row["event_type"] for row in rows] == ["api_key.created", "conversation.shared"], (
        "the audit trail is not newest-first"
    )
    filtered, count = await telemetry.audit_logs(event_type="api_key.created")
    assert count == 1
    assert filtered[0]["details"] == {"name": "widget"}


async def test_an_issued_key_verifies_and_a_revoked_one_stops(runtime: Runtime) -> None:
    """``verify`` is what every authenticated request runs, and it is four predicates in SQL.

    Nothing else in the suite executes it. A wrong column name would be an authentication path
    that always refuses — or, worse, one whose workspace predicate silently does nothing.
    """
    store = await runtime.keys()
    summary, secret = await store.issue("widget", role="member")

    verified = await store.verify(secret)
    assert verified is not None
    assert verified.id == summary.id
    assert verified.role == "member"
    assert verified.workspace == runtime.workspace

    assert await store.verify("mnk_not_a_key") is None
    assert await store.verify("") is None

    await store.revoke("widget")
    assert await store.verify(secret) is None, "a revoked key still authenticates"


async def test_a_key_minted_in_one_workspace_does_not_authenticate_in_another(
    manicule_environment: Path,
) -> None:
    """The predicate that makes a key an identity **in a tenant** rather than in an install.

    Two runtimes over the **same data directory**, differing only in workspace — which is what
    a second workspace on one machine actually is. Without this, the workspace clause in
    ``verify`` could be deleted and every other test in this repository would still pass: the
    fixtures only ever hold one tenant, so there is no foreign key to present.

    A key that resolved across the boundary would let anybody holding one workspace's
    credential read another's corpus, which is the whole thing the design is for.
    """
    data_dir = manicule_environment / "data"
    async with Runtime.open(data_dir=data_dir, workspace="alpha") as alpha:
        _, secret = await (await alpha.keys()).issue("shared-name", role="admin")
        assert await (await alpha.keys()).verify(secret) is not None, "the control failed"

    async with Runtime.open(data_dir=data_dir, workspace="beta") as beta:
        assert await (await beta.keys()).verify(secret) is None, (
            "a key minted in 'alpha' authenticated in 'beta'"
        )
        # And the listing does not show it either, so the two are separate in both directions.
        assert await (await beta.keys()).list_keys() == []


async def test_an_expired_key_stops_verifying(runtime: Runtime) -> None:
    """The expiry predicate, driven by writing a past expiry the issuing path cannot produce.

    ``issue`` only ever writes a future one, so without reaching into the row this predicate
    would be present and never evaluated — which is indistinguishable from absent.
    """
    from datetime import timedelta  # noqa: PLC0415 - only this test needs them

    from sqlalchemy import update  # noqa: PLC0415

    from manicule.storage import models  # noqa: PLC0415
    from manicule.storage.engine import session_factory  # noqa: PLC0415
    from manicule.storage.types import utcnow  # noqa: PLC0415

    store = await runtime.keys()
    summary, secret = await store.issue("temporary", role="viewer", expires_days=30)
    assert await store.verify(secret) is not None

    sessions = session_factory(runtime.require_engine())
    async with sessions.begin() as session:
        await session.execute(
            update(models.ApiKey)
            .where(models.ApiKey.id == summary.id)
            .values(expires_at=utcnow() - timedelta(seconds=1))
        )
    assert await store.verify(secret) is None, "an expired key still authenticates"


async def test_collections_and_tags_reach_the_real_store(runtime: Runtime) -> None:
    """The organization handle is the document store, and the surface needs both halves."""
    store = await runtime.organization()
    collection = await store.create_collection("Runbooks", description="Operational")
    assert [item.id for item in await store.list_collections()] == [collection.id]

    tag = await store.ensure_tag("urgent")
    assert (await store.ensure_tag("urgent")).id == tag.id, "ensure_tag is not idempotent"
    assert [item.id for item in await store.list_tags()] == [tag.id]

    await store.delete_collection(collection.id)
    assert await store.list_collections() == []


async def test_the_pipeline_stamps_exactly_what_the_glossary_repair_looks_for(
    manicule_environment: Path,
) -> None:
    """One fingerprint, four readers, and the failure if they disagree is total.

    ``status`` reports it, ``doctor`` counts the documents that differ from it, the repair writes
    it, and the pipeline stamps it at ingest. Two of those computing it separately is not a
    subtle bug: every freshly ingested document would be reported stale, the repair would write
    a value ``doctor`` still called wrong, and the sweep would never converge.

    Asserted through the real runtime rather than by reading the two call sites, because what
    could drift is *how each one reads configuration* — and both going through
    :meth:`Runtime.middleware` is exactly what this checks.
    """
    async with _runtime_with_a_buildable_pipeline(manicule_environment) as opened:
        declared = await (await opened.ingestion()).glossary_fingerprint()
        pipeline = await opened.pipeline()

        assert declared.detects
        assert pipeline.glossary_lineage == declared.canonical()


async def test_the_runtime_wires_the_durable_offline_indexing_path(
    manicule_environment: Path,
) -> None:
    """Production connectors must not silently fall back to live-source derivation."""
    async with _runtime_with_a_buildable_pipeline(manicule_environment) as opened:
        pipeline = await opened.pipeline()

        assert pipeline._acquisitions is not None  # pyright: ignore[reportPrivateUsage]


async def test_retention_refuses_a_store_without_durable_acquisition_at_assembly(
    manicule_environment: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A third-party store missing the journal fails before any ingest work can start."""
    async with _runtime_with_a_buildable_pipeline(manicule_environment) as opened:

        async def incomplete_documents() -> object:
            return object()

        monkeypatch.setattr(opened, "documents", incomplete_documents)

        with pytest.raises(AssemblyError, match="does not provide durable source acquisition"):
            await opened.pipeline()


async def test_retention_disabled_runtime_uses_the_supported_live_derivation_path(
    manicule_environment: Path,
) -> None:
    """Turning retention off remains functional instead of creating permanent journal retries."""
    from tests.ingest.fakes import DictConnector  # noqa: PLC0415

    async with _runtime_with_a_buildable_pipeline(
        manicule_environment, retain_source_bytes=False
    ) as opened:
        pipeline = await opened.pipeline()
        connector = DictConnector(
            {"public-no-retention": "public source body"}, name="no-retention-source"
        )
        connector.media_types["public-no-retention"] = "text/plain"

        report = await pipeline.run(connector)
        assert report.indexed == 1
        assert not report.retry_required
        store = cast("Any", await opened.documents())
        stored = await store.find_document(connector.name, "public-no-retention")
        assert stored is not None
        assert stored.original_ref is None


async def test_connector_retention_transitions_apply_at_run_boundaries(
    manicule_environment: Path,
) -> None:
    """Enabling fills a missing original; disabling leaves prior blobs uncollected."""
    from tests.ingest.fakes import DictConnector  # noqa: PLC0415

    async with _runtime_with_a_buildable_pipeline(manicule_environment) as opened:
        pipeline = await opened.pipeline()
        store = cast("Any", await opened.documents())
        connector = DictConnector({"page": "first body"}, name="policy-transition")
        connector.media_types["page"] = "text/plain"

        first = await pipeline.run(connector, retain_source_bytes=False)
        without_original = await store.find_document(connector.name, "page")
        assert first.indexed == 1
        assert without_original is not None
        assert without_original.original_ref is None

        enabled = await pipeline.run(connector, retain_source_bytes=True)
        with_original = await store.find_document(connector.name, "page")
        assert enabled.indexed == 1
        assert with_original is not None
        assert with_original.original_ref is not None
        assert connector.fetches == ["page", "page"], (
            "missing retained bytes must defeat token skip"
        )

        retained_ref = with_original.original_ref
        connector.documents["page"] = "second body"
        disabled = await pipeline.run(connector, retain_source_bytes=False)
        newest = await store.find_document(connector.name, "page")
        assert disabled.indexed == 1
        assert newest is not None
        assert newest.original_ref is None
        assert await (await opened.blobs()).get(retained_ref) == b"first body"


async def test_acquire_only_refuses_a_connector_run_with_retention_disabled(
    manicule_environment: Path,
) -> None:
    from tests.ingest.fakes import DictConnector  # noqa: PLC0415

    async with _runtime_with_a_buildable_pipeline(manicule_environment) as opened:
        with pytest.raises(RuntimeError, match="acquire-only requires"):
            await (await opened.acquisition_pipeline()).run(
                DictConnector({"page": "body"}, name="no-acquire"),
                acquire_only=True,
                retain_source_bytes=False,
            )


async def test_concurrent_connector_runs_keep_their_own_retention_policy(
    manicule_environment: Path,
) -> None:
    """A shared pipeline may retain one site while directly indexing another."""
    from manicule.ingest.pipeline import (  # noqa: PLC0415
        _unlocked_derived_mutation,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.ingest import fakes  # noqa: PLC0415

    gate = fakes.Gate()

    class GatedConnector(fakes.DictConnector):
        @override
        async def fetch(self, ref: Any) -> Any:
            raw = await super().fetch(ref)
            await gate.pass_through()
            return raw

    async with _runtime_with_a_buildable_pipeline(manicule_environment) as opened:
        pipeline = await opened.pipeline()
        store = cast("Any", await opened.documents())
        # The runtime's reset/publication barrier is orthogonal to this pipeline-level test;
        # served syncs share the pipeline beneath that barrier, as the concurrency suite proves.
        # Two non-authoring sources share one slot, so the leases are dropped along with the
        # exclusive guard rather than left to queue the second run behind the first.
        pipeline._mutation_guard = _unlocked_derived_mutation  # pyright: ignore[reportPrivateUsage]
        pipeline._source_guard = None  # pyright: ignore[reportPrivateUsage]
        pipeline._publication_guard = None  # pyright: ignore[reportPrivateUsage]
        retained = GatedConnector({"retained": "private body"}, name="private-site")
        direct = GatedConnector({"direct": "public body"}, name="public-site")
        retained.media_types["retained"] = "text/plain"
        direct.media_types["direct"] = "text/plain"

        retained_task = asyncio.create_task(pipeline.run(retained, retain_source_bytes=True))
        direct_task = asyncio.create_task(pipeline.run(direct, retain_source_bytes=False))
        try:
            await gate.wait_for(2)
        finally:
            gate.open()
        reports = await asyncio.gather(retained_task, direct_task)

        private_document = await store.find_document(retained.name, "retained")
        public_document = await store.find_document(direct.name, "direct")
        assert all(report.indexed == 1 for report in reports)
        assert private_document is not None
        assert private_document.original_ref is not None
        assert public_document is not None
        assert public_document.original_ref is None


async def test_turning_detection_off_in_configuration_reaches_the_pipeline(
    manicule_environment: Path,
) -> None:
    """``rag.glossary.detect_on_ingest`` had never been read by anything outside settings.

    It shipped with #87 documented as the switch an operator throws while investigating a
    detector that is producing rubbish, and ``_build_pipeline`` did not pass it — so a
    configuration saying ``detect_on_ingest = false`` detected on ingest anyway. Measured on
    ``35742f9``: ``grep -rn detect_on_ingest src/`` returned one line, its own declaration.

    It has to reach the pipeline now, because the glossary fingerprint records enablement, and a
    column recording a state configuration cannot actually reach would be a lie told in the
    schema rather than a setting quietly doing nothing.
    """
    from manicule.core.fingerprints import DETECTION_DISABLED  # noqa: PLC0415

    async with _runtime_with_a_buildable_pipeline(
        manicule_environment, detect_on_ingest=False
    ) as opened:
        declared = await (await opened.ingestion()).glossary_fingerprint()
        pipeline = await opened.pipeline()

        assert declared.detector == DETECTION_DISABLED
        assert pipeline.glossary_lineage == declared.canonical(), (
            "the pipeline detected on ingest against a configuration that says not to"
        )


async def test_reset_reprepares_a_new_fingerprint_in_the_same_runtime(  # noqa: PLR0915
    manicule_environment: Path,
) -> None:
    from manicule.app import control  # noqa: PLC0415
    from manicule.app.results import ResetReport  # noqa: PLC0415
    from manicule.app.served import ControlHandler  # noqa: PLC0415
    from manicule.connectors.sessions import SessionVault  # noqa: PLC0415
    from manicule.core.errors import VectorStoreStateError  # noqa: PLC0415
    from manicule.storage.vectors import LanceVectorStore  # noqa: PLC0415
    from tests.fakes import HashEmbedder  # noqa: PLC0415
    from tests.ingest.fakes import DictConnector  # noqa: PLC0415
    from tests.storage_helpers import make_chunk, make_document  # noqa: PLC0415

    embedder = HashEmbedder(model_id="fake/before-reset")
    async with _runtime_with_a_buildable_pipeline(
        manicule_environment, embedder=embedder
    ) as opened:
        first = await opened.pipeline()
        before = DictConnector({"before": "old index body"}, name="before")
        before.media_types["before"] = "text/plain"
        initial = await first.run(before)
        assert initial.indexed == 1
        vector_directory = await opened.vector_directory()
        assert vector_directory.exists()
        shadow_directory = vector_directory / "generations" / "non-live-shadow"
        shadow = LanceVectorStore(shadow_directory)
        await shadow.ensure_ready(embedder.fingerprint)
        shadow_document = make_document(source_id="non-live-shadow")
        shadow_chunk = make_chunk(shadow_document, 0, "non-live shadow vector")
        await shadow.upsert([shadow_chunk], [[0.0] * embedder.fingerprint.dimension])
        await shadow.teardown()
        assert shadow_directory.exists()

        socket = control.socket_path(manicule_environment / "data")
        server = control.ControlServer(
            socket, ControlHandler(ApplicationService(opened), SessionVault())
        )
        await server.start()
        try:
            response = cast(
                "dict[str, Any]",
                await control.connect(
                    socket,
                    control.Invoke(op="reset_index"),
                    on_progress=lambda _message: None,
                ),
            )
            assert response["ok"] is True
            reset = ResetReport.model_validate(response["data"])
        finally:
            await server.aclose()

        assert reset.documents == 1
        assert reset.chunks == 1
        assert reset.fingerprints_cleared
        assert reset.runtime_cache_invalidated
        assert reset.vector_store_removed
        assert not vector_directory.exists()
        assert not shadow_directory.exists()
        with pytest.raises(VectorStoreStateError, match="does not exist"):
            await LanceVectorStore(shadow_directory).open_existing()
        status = await ApplicationService(opened).index_status()
        assert status.documents == 0
        assert status.chunks == 0

        embedder.fingerprint = HashEmbedder(dimension=7, model_id="fake/after-reset").fingerprint
        second = await opened.pipeline()
        assert second is not first
        after = DictConnector({"after": "fresh index body"}, name="after")
        after.media_types["after"] = "text/plain"
        fresh = await second.run(after)
        assert fresh.indexed == 1
        fingerprints = await (await opened.documents()).index_fingerprints()
        assert fingerprints.embed == embedder.fingerprint
        assert await (await opened.prepared_vectors()).count() == 1


async def test_reset_old_identity_with_no_live_documents_and_orphaned_chunks_then_ingests(
    manicule_environment: Path,
) -> None:
    from sqlalchemy import text  # noqa: PLC0415

    from tests.fakes import HashEmbedder  # noqa: PLC0415
    from tests.ingest.fakes import DictConnector  # noqa: PLC0415

    embedder = HashEmbedder(model_id="fake/orphan-before-reset")
    async with _runtime_with_a_buildable_pipeline(
        manicule_environment, embedder=embedder
    ) as opened:
        source = DictConnector({"orphan": "old orphan chunk"}, name="orphan-source")
        source.media_types["orphan"] = "text/plain"
        assert (await (await opened.pipeline()).run(source)).indexed == 1
        async with opened.require_engine().begin() as connection:
            await connection.execute(
                text("UPDATE documents SET deleted_at = datetime('now') WHERE source_id = 'orphan'")
            )
        store = cast("Any", await opened.documents())
        assert await store.count_documents() == 0
        assert await store.count_chunks() == 1

        reset = await ApplicationService(opened).reset_index()
        assert reset.documents == 0
        assert reset.chunks == 1
        assert reset.fingerprints_cleared

        embedder.fingerprint = HashEmbedder(
            dimension=7, model_id="fake/orphan-after-reset"
        ).fingerprint
        fresh = DictConnector({"fresh": "new derived index"}, name="fresh-source")
        fresh.media_types["fresh"] = "text/plain"
        assert (await (await opened.pipeline()).run(fresh)).indexed == 1
        assert (await store.index_fingerprints()).embed == embedder.fingerprint


async def test_reset_derived_returns_the_full_cleanup_envelope(
    manicule_environment: Path,
) -> None:
    from tests.ingest.fakes import DictConnector  # noqa: PLC0415

    async with _runtime_with_a_buildable_pipeline(manicule_environment) as opened:
        source = DictConnector({"full-envelope": "derived cleanup envelope"}, name="envelope")
        source.media_types["full-envelope"] = "text/plain"
        assert (await (await opened.pipeline()).run(source)).indexed == 1

        outcome = await (await opened.maintenance()).reset_derived()

        assert outcome.documents_retired == 1
        assert outcome.chunks_removed == 1
        assert outcome.vector_rows_removed == 1
        assert outcome.vector_store_removed
        assert outcome.fingerprints_cleared
        assert outcome.runtime_cache_invalidated


async def test_pipeline_captured_before_reset_is_fenced_before_any_new_write(
    manicule_environment: Path,
) -> None:
    from manicule.core.content import RawDocument  # noqa: PLC0415
    from manicule.core.errors import DerivedResetFenceLostError  # noqa: PLC0415
    from tests.ingest.fakes import DictConnector  # noqa: PLC0415

    async with _runtime_with_a_buildable_pipeline(manicule_environment) as opened:
        stale = await opened.pipeline()
        reset = await ApplicationService(opened).reset_index()
        assert reset.fingerprints_cleared

        connector = DictConnector({"late": "must never publish"}, name="late-source")
        connector.media_types["late"] = "text/plain"
        with pytest.raises(DerivedResetFenceLostError, match="workspace was reset"):
            await stale.run(connector)
        with pytest.raises(DerivedResetFenceLostError, match="workspace was reset"):
            await stale.ingest_raw(
                RawDocument(
                    source_id="late-direct",
                    uri="memory://late-direct",
                    media_type="text/plain",
                    content=b"must never publish directly",
                ),
                source="late-direct-source",
            )

        store = cast("Any", await opened.documents())
        assert await store.count_documents() == 0
        assert await store.count_chunks() == 0
        assert (await store.index_fingerprints()).embed is None


async def test_identity_absent_vector_handle_queued_behind_reset_epoch_is_refused(
    manicule_environment: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from manicule.storage import vectors as vector_storage  # noqa: PLC0415
    from manicule.storage.vectors import VectorStoreReprepareRequiredError  # noqa: PLC0415
    from tests.fakes import HashEmbedder  # noqa: PLC0415

    async with _runtime_with_a_buildable_pipeline(manicule_environment) as opened:
        stale = await opened.vectors()
        store = cast("Any", await opened.documents())
        assert (await store.index_fingerprints()).embed is None
        entered_cleanup = asyncio.Event()
        release_cleanup = asyncio.Event()
        original_reset_directory = vector_storage.reset_vector_directory

        async def blocked_reset_directory(*args: Any, **kwargs: Any) -> bool:
            entered_cleanup.set()
            await release_cleanup.wait()
            return await original_reset_directory(*args, **kwargs)

        monkeypatch.setattr(vector_storage, "reset_vector_directory", blocked_reset_directory)
        resetting = asyncio.create_task(ApplicationService(opened).reset_index())
        await entered_cleanup.wait()
        queued = asyncio.create_task(stale.ensure_ready(HashEmbedder().fingerprint))
        await asyncio.sleep(0.05)
        assert not queued.done(), "the stale handle did not queue behind reset's exclusive pin"
        release_cleanup.set()
        await resetting
        with pytest.raises(VectorStoreReprepareRequiredError, match="reset epoch changed"):
            await queued
        assert (await store.index_fingerprints()).embed is None


async def test_reset_waits_across_vector_upsert_and_relational_publication(
    manicule_environment: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reset cannot return inside the external-vector to SQLite publication gap."""
    from tests.ingest.fakes import DictConnector  # noqa: PLC0415

    async with _runtime_with_a_buildable_pipeline(manicule_environment) as opened:
        vectors = await opened.prepared_vectors()
        pipeline = await opened.pipeline()
        original_upsert = vectors.upsert
        vector_written = asyncio.Event()
        release_publication = asyncio.Event()

        async def pause_after_vector(*args: Any, **kwargs: Any) -> None:
            await original_upsert(*args, **kwargs)
            vector_written.set()
            await release_publication.wait()

        monkeypatch.setattr(vectors, "upsert", pause_after_vector)
        connector = DictConnector({"racing": "vector then relational"}, name="racing-source")
        connector.media_types["racing"] = "text/plain"
        ingesting = asyncio.create_task(pipeline.run(connector))
        await vector_written.wait()

        resetting = asyncio.create_task(ApplicationService(opened).reset_index())
        await asyncio.sleep(0.05)
        assert not resetting.done(), "reset returned while a derived publication was in flight"
        release_publication.set()
        report = await ingesting
        assert report.indexed == 1
        reset = await resetting
        assert reset.documents == 1
        assert reset.chunks == 1

        store = cast("Any", await opened.documents())
        assert await store.count_documents() == 0
        assert await store.count_chunks() == 0
        assert (await store.index_fingerprints()).embed is None


async def test_reset_isolated_workspace_preserves_foreign_vectors_and_identity(
    manicule_environment: Path,
) -> None:
    from tests.fakes import HashEmbedder  # noqa: PLC0415
    from tests.ingest.fakes import DictConnector  # noqa: PLC0415

    beta_embedder = HashEmbedder(dimension=6, model_id="fake/beta")
    async with _runtime_with_a_buildable_pipeline(
        manicule_environment, workspace="beta", embedder=beta_embedder
    ) as beta:
        beta_source = DictConnector({"beta-doc": "beta private body"}, name="beta-source")
        beta_source.media_types["beta-doc"] = "text/plain"
        report = await (await beta.pipeline()).run(beta_source)
        assert report.indexed == 1
        beta_directory = await beta.vector_directory()
        beta_identity = await (await beta.documents()).index_fingerprints()
        beta_vector = (await beta_embedder.embed(["beta private body"]))[0]
        assert await (await beta.prepared_vectors()).count() == 1

    alpha_embedder = HashEmbedder(dimension=4, model_id="fake/alpha")
    async with _runtime_with_a_buildable_pipeline(
        manicule_environment, workspace="alpha", embedder=alpha_embedder
    ) as alpha:
        alpha_source = DictConnector({"alpha-doc": "alpha private body"}, name="alpha-source")
        alpha_source.media_types["alpha-doc"] = "text/plain"
        report = await (await alpha.pipeline()).run(alpha_source)
        assert report.indexed == 1
        alpha_directory = await alpha.vector_directory()
        assert alpha_directory != beta_directory
        reset = await ApplicationService(alpha).reset_index()
        assert reset.documents == 1
        assert not alpha_directory.exists()
        assert beta_directory.exists()

    async with _runtime_with_a_buildable_pipeline(
        manicule_environment, workspace="beta", embedder=beta_embedder
    ) as beta:
        assert await (await beta.documents()).index_fingerprints() == beta_identity
        vectors = await beta.prepared_vectors()
        assert await vectors.count() == 1
        candidates = await vectors.search(beta_vector, 5)
        assert len(candidates) == 1
        assert candidates[0].chunk.text == "beta private body"


async def test_simultaneous_workspaces_publish_different_vector_fingerprints(
    manicule_environment: Path,
) -> None:
    from manicule.core.embedding import IndexFingerprints  # noqa: PLC0415
    from manicule.storage.docstore import SqliteDocStore  # noqa: PLC0415
    from manicule.storage.engine import VECTORS_DIRNAME, create_engine  # noqa: PLC0415
    from manicule.storage.migrator import upgrade  # noqa: PLC0415
    from manicule.storage.vectors import (  # noqa: PLC0415
        PublishedLanceVectorStore,
        workspace_vector_directory,
    )
    from tests.fakes import HashEmbedder  # noqa: PLC0415
    from tests.storage_helpers import make_chunk, make_document  # noqa: PLC0415

    data_dir = manicule_environment / "data"
    engine = create_engine(data_dir)
    try:
        await upgrade(engine)
        alpha_store = SqliteDocStore(engine, workspace_id="alpha")
        beta_store = SqliteDocStore(engine, workspace_id="beta")
        await alpha_store.ensure_workspace()
        await beta_store.ensure_workspace()
        root = data_dir / VECTORS_DIRNAME
        alpha_vectors = PublishedLanceVectorStore(
            workspace_vector_directory(root, "alpha"),
            engine,
            workspace_id="alpha",
            expected_reset_epoch=0,
        )
        beta_vectors = PublishedLanceVectorStore(
            workspace_vector_directory(root, "beta"),
            engine,
            workspace_id="beta",
            expected_reset_epoch=0,
        )
        alpha_fp = HashEmbedder(dimension=4, model_id="fake/simultaneous-alpha").fingerprint
        beta_fp = HashEmbedder(dimension=7, model_id="fake/simultaneous-beta").fingerprint
        await asyncio.gather(
            alpha_vectors.ensure_ready(alpha_fp), beta_vectors.ensure_ready(beta_fp)
        )
        await asyncio.gather(
            alpha_store.record_index_fingerprints(
                IndexFingerprints(embed=alpha_fp), expected_reset_epoch=0
            ),
            beta_store.record_index_fingerprints(
                IndexFingerprints(embed=beta_fp), expected_reset_epoch=0
            ),
        )
        alpha_chunk = make_chunk(make_document(source_id="sim-alpha"), 0, "alpha")
        beta_chunk = make_chunk(make_document(source_id="sim-beta"), 0, "beta")
        await asyncio.gather(
            alpha_vectors.upsert([alpha_chunk], [[1.0] * alpha_fp.dimension]),
            beta_vectors.upsert([beta_chunk], [[1.0] * beta_fp.dimension]),
        )

        assert await alpha_vectors.fingerprint() == alpha_fp
        assert await beta_vectors.fingerprint() == beta_fp
        assert await alpha_vectors.count() == 1
        assert await beta_vectors.count() == 1
        await alpha_vectors.teardown()
        await beta_vectors.teardown()
    finally:
        await engine.dispose()


async def test_upgraded_shared_legacy_reset_preserves_foreign_workspace_until_last_consumer(  # noqa: PLR0915
    manicule_environment: Path,
) -> None:
    from manicule.storage import models  # noqa: PLC0415
    from manicule.storage.docstore import SqliteDocStore  # noqa: PLC0415
    from manicule.storage.engine import VECTORS_DIRNAME, create_engine  # noqa: PLC0415
    from manicule.storage.migrator import upgrade  # noqa: PLC0415
    from manicule.storage.vector_schema import space_name  # noqa: PLC0415
    from manicule.storage.vectors import LanceVectorStore  # noqa: PLC0415
    from tests.fakes import HashEmbedder  # noqa: PLC0415
    from tests.storage_helpers import make_chunk, make_document  # noqa: PLC0415

    data_dir = manicule_environment / "data"
    engine = create_engine(data_dir)
    fingerprint = HashEmbedder(model_id="fake/upgraded-shared").fingerprint
    alpha_document = make_document(source="alpha", source_id="alpha-legacy")
    beta_document = make_document(source="beta", source_id="beta-legacy")
    alpha_chunk = make_chunk(alpha_document, 0, "alpha shared legacy vector")
    beta_chunk = make_chunk(beta_document, 0, "beta shared legacy vector")
    try:
        await upgrade(engine)
        alpha = SqliteDocStore(engine, workspace_id="alpha")
        beta = SqliteDocStore(engine, workspace_id="beta")
        await alpha.ensure_workspace()
        await beta.ensure_workspace()
        await alpha.upsert_document(alpha_document)
        await alpha.replace_chunks(alpha_document.id, [alpha_chunk])
        await beta.upsert_document(beta_document)
        await beta.replace_chunks(beta_document.id, [beta_chunk])
        async with alpha.sessions.begin() as session:
            for workspace in ("alpha", "beta"):
                session.add(
                    models.IndexState(
                        workspace_id=workspace,
                        vector_namespace="legacy",
                        vector_table=space_name(fingerprint),
                        embed_fingerprint=fingerprint.model_dump_json(),
                    )
                )
        root = data_dir / VECTORS_DIRNAME
        shared = LanceVectorStore(root)
        await shared.ensure_ready(fingerprint)
        await shared.upsert(
            [alpha_chunk, beta_chunk],
            [[1.0] * fingerprint.dimension, [2.0] * fingerprint.dimension],
        )
        await shared.teardown()
    finally:
        await engine.dispose()

    async with _runtime_with_a_buildable_pipeline(
        manicule_environment,
        workspace="alpha",
        embedder=HashEmbedder(model_id="fake/upgraded-shared"),
    ) as alpha_runtime:
        reset = await ApplicationService(alpha_runtime).reset_index()
        assert reset.documents == 1
        assert root.exists(), "the shared root still has a foreign legacy consumer"

    check_engine = create_engine(data_dir)
    try:
        beta = SqliteDocStore(check_engine, workspace_id="beta")
        assert await beta.get_document(beta_document.id) is not None
        assert await beta.count_chunks() == 1
        async with beta.sessions() as session:
            beta_identity = await session.get(models.IndexState, "beta")
            assert beta_identity is not None
            assert beta_identity.vector_namespace == "legacy"
            assert beta_identity.embed_fingerprint == fingerprint.model_dump_json()
        shared = LanceVectorStore(root)
        assert await shared.count() == 1
        await shared.teardown()
    finally:
        await check_engine.dispose()

    async with _runtime_with_a_buildable_pipeline(
        manicule_environment,
        workspace="beta",
        embedder=HashEmbedder(model_id="fake/upgraded-shared"),
    ) as beta_runtime:
        reset = await ApplicationService(beta_runtime).reset_index()
        assert reset.documents == 1
        assert reset.vector_store_removed
        assert not root.exists()


async def test_reset_physical_failure_is_retryable_and_never_reports_success(
    manicule_environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from manicule.storage.vectors import PublishedLanceVectorStore  # noqa: PLC0415
    from tests.fakes import HashEmbedder  # noqa: PLC0415
    from tests.ingest.fakes import DictConnector  # noqa: PLC0415

    embedder = HashEmbedder(model_id="fake/retry-reset")
    async with _runtime_with_a_buildable_pipeline(
        manicule_environment, embedder=embedder
    ) as opened:
        source = DictConnector({"retry": "retryable vector body"}, name="retry-source")
        source.media_types["retry"] = "text/plain"
        assert (await (await opened.pipeline()).run(source)).indexed == 1
        vectors = await opened.vectors()
        assert isinstance(vectors, PublishedLanceVectorStore)
        original_delete = vectors.delete_bound_chunks
        attempts = 0

        async def fail_once(vector_table: str | None, vector_ids: list[str]) -> int:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise OSError("synthetic physical cleanup failure")
            return await original_delete(vector_table, vector_ids)

        monkeypatch.setattr(vectors, "delete_bound_chunks", fail_once)
        with pytest.raises(OSError, match="physical cleanup failure"):
            await ApplicationService(opened).reset_index()

        # The relational retirement is committed, while both the identity and bound cleanup
        # ledger remain durable so the same command can finish rather than falsely succeeding.
        assert await (await opened.documents()).count_chunks() == 0
        assert (await (await opened.documents()).index_fingerprints()).embed == embedder.fingerprint

        retried = await ApplicationService(opened).reset_index()
        assert retried.vector_rows_removed == 1
        assert retried.fingerprints_cleared
        again = await ApplicationService(opened).reset_index()
        assert again.documents == 0
        assert again.chunks == 0
        assert again.vector_rows_removed == 0


def _runtime_with_a_buildable_pipeline(
    environment: Path,
    *,
    detect_on_ingest: bool = True,
    retain_source_bytes: bool = True,
    workspace: str = "default",
    embedder: Any | None = None,
) -> Runtime:
    """A runtime whose ``pipeline()`` can actually be resolved.

    Both components are bound rather than stubbed past. The chunker is the reason: a real one
    counts tokens with a stand-in vocabulary until an embedder is bound, and ingest refuses a
    provisional fingerprint outright — correctly, and unhelpfully for a test about a different
    fingerprint entirely. Binding a chunker whose boundaries are already measured lets the
    pipeline build so that what it stamps can be read off it.
    """
    from tests.fakes import HashEmbedder  # noqa: PLC0415
    from tests.ingest.fakes import BlockChunker  # noqa: PLC0415 - fakes, local to this harness

    found = discover()
    bound = found.registry.bind("test")
    # Named ``local`` rather than something invented: provider names are what the credential
    # policy reads, and anything outside the keyless set is required to carry an API key.
    selected_embedder = HashEmbedder() if embedder is None else embedder
    bound.add(keys.EMBEDDER.named("local"), lambda _: selected_embedder)
    bound.add(keys.CHUNKER.named("block"), lambda _: BlockChunker())
    settings = Settings(
        data_dir=environment / "data",
        workspace=workspace,
        embedding={"provider": "local"},  # pyright: ignore[reportArgumentType]
        storage={"retain_source_bytes": retain_source_bytes},  # pyright: ignore[reportArgumentType]
        rag={  # pyright: ignore[reportArgumentType]
            "chunker": "block",
            "glossary": {"detect_on_ingest": detect_on_ingest},
        },
    )
    return Runtime(settings, discovery=found)


async def test_a_forced_run_that_stops_at_the_limit_says_so() -> None:
    """`--limit` on a forced run is a bounded ending, not a complete one.

    `RunReport` defaults `enumeration_completed` to True and `limited` to False, and `_forced`
    set neither: the limit was a bare `break`, and only the capacity arm ever touched
    `enumeration_completed`. So a forced run that indexed the first five of five hundred
    documents reported an enumeration that had finished and a run that was not limited — which
    `_ingest_payload` turns into `outcome: "complete"`. A partial index, reported as a whole one,
    on the command whose entire purpose is to bound the work.

    `_discover_into` on the non-forced path states all three endings explicitly — False up
    front, `limited` on the break, True only in the `for/else`. This asserts the forced path
    now agrees with it, including the third ending: an *unlimited* forced run really did
    enumerate to the end, and must still say so.
    """

    class _Discovered:
        def __init__(self, number: int) -> None:
            self.ref = f"doc-{number}"
            self.source_id = f"doc-{number}"
            self.version_token = None
            self.title = f"Document {number}"

    class _Connector:
        name = "fake"

        async def discover(self, _watermark: object) -> AsyncIterator[_Discovered]:
            for number in range(10):
                yield _Discovered(number)

        async def fetch(self, ref: object) -> object:
            return ref

    class _Pipeline:
        async def ingest_raw(self, *args: object, **kwargs: object) -> list[object]:
            from manicule.core.content import DocumentStatus  # noqa: PLC0415
            from manicule.ingest.pipeline import DocumentOutcome  # noqa: PLC0415

            del args, kwargs
            return [
                DocumentOutcome(document_id="d", source_id="doc", status=DocumentStatus.INDEXED)
            ]

    ingestion = _Ingestion(cast("Runtime", object()))

    bounded = await ingestion._forced(  # pyright: ignore[reportPrivateUsage]
        cast("Any", _Connector()), cast("Any", _Pipeline()), limit=3
    )
    assert bounded.limited is True
    assert bounded.enumeration_completed is False

    whole = await ingestion._forced(  # pyright: ignore[reportPrivateUsage]
        cast("Any", _Connector()), cast("Any", _Pipeline()), limit=None
    )
    assert whole.limited is False
    assert whole.enumeration_completed is True, "an unlimited run still reaches the end"


# --- the backup lock, from the runtime's side ---------------------------------------------------


async def test_the_maintenance_window_yields_empty_when_held_and_a_reason_when_a_backup_runs(
    runtime: Runtime,
) -> None:
    """The contract the deletion-detection pass relies on, both ways round."""
    from manicule.storage.backup_lock import (  # noqa: PLC0415
        MaintenanceBusyError,
        MaintenanceHold,
        backup_lock,
    )

    data_dir = runtime.settings.data_dir
    async with runtime.maintenance_window() as blocked:
        assert blocked == ""
        probe = MaintenanceHold(data_dir)
        assert probe.acquire() == "", "windows are shared; they do not exclude each other"
        probe.release()
        with pytest.raises(MaintenanceBusyError, match="maintenance pass"):
            async with backup_lock(data_dir, wait_s=0.1, poll_s=0.02):
                pytest.fail("a backup got in while the window was held")

    async with backup_lock(data_dir, wait_s=0.0), runtime.maintenance_window() as blocked:
        assert "backup is running" in blocked

    async with runtime.maintenance_window() as blocked:
        assert blocked == "", "and it is released on exit, however the last holder left"


async def test_the_scheduled_sweep_declines_while_a_backup_runs_and_collects_blobs_after(
    runtime: Runtime,
) -> None:
    """Through the runtime, with the real stores: the gate, the hold and the collection.

    The blob is unreferenced and old, which is what a purged document's bytes look like once
    nothing names them; the first pass is made while the lock is held exclusively and must
    neither run nor delete it.
    """
    from datetime import UTC, datetime, timedelta  # noqa: PLC0415

    from sqlalchemy import update  # noqa: PLC0415

    from manicule.storage import models  # noqa: PLC0415
    from manicule.storage.backup_lock import backup_lock  # noqa: PLC0415
    from manicule.storage.blobs import BlobStore  # noqa: PLC0415
    from manicule.storage.engine import session_factory  # noqa: PLC0415

    await runtime.documents()
    blobs = await runtime.blobs()
    assert isinstance(blobs, BlobStore)
    stored = await blobs.retain(b"bytes nothing references any more", "text/plain")
    assert stored.ref is not None
    fresh = await blobs.retain(b"bytes a publication is about to reference", "text/plain")
    assert fresh.ref is not None
    async with session_factory(runtime.require_engine()).begin() as session:
        await session.execute(
            update(models.Blob)
            .where(models.Blob.hash == stored.ref)
            .values(created_at=datetime.now(UTC) - timedelta(days=3))
        )
    ingestion = _Ingestion(runtime)

    async with backup_lock(runtime.settings.data_dir, wait_s=0.0):
        declined = await ingestion.sweep_vectors(batch=10, soft_delete_grace_s=3600.0)
    assert not declined.ran
    assert "backup" in declined.blocked_by
    assert blobs.path_for(stored.ref).exists(), "a declined pass deletes nothing"

    ran = await ingestion.sweep_vectors(batch=10, soft_delete_grace_s=3600.0)
    assert ran.ran
    assert ran.blobs_collected == 1, "only the old blob: the fresh one is inside the age floor"
    assert not blobs.path_for(stored.ref).exists()
    assert blobs.path_for(fresh.ref).exists()


async def test_the_scheduled_sweep_holds_the_backup_lock_until_its_collection_is_done(
    runtime: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hold spans the whole pass, not a probe at its start.

    A check that took the lock and dropped it would still pass the test above, and would leave a
    window in which a backup starts halfway through a purge. Observed from inside the pass, at
    its last step — the blob collection, the step that deletes files.
    """
    from manicule.storage.backup_lock import (  # noqa: PLC0415
        MaintenanceBusyError,
        backup_lock,
    )
    from manicule.storage.blobs import BlobStore  # noqa: PLC0415

    await runtime.documents()
    refused_during_collection: list[bool] = []
    original = BlobStore.collect_garbage

    async def observing(self: BlobStore, *, min_age_s: float = 0.0) -> Sequence[str]:
        try:
            async with backup_lock(runtime.settings.data_dir, wait_s=0.0):
                refused_during_collection.append(False)
        except MaintenanceBusyError:
            refused_during_collection.append(True)
        return await original(self, min_age_s=min_age_s)

    monkeypatch.setattr(BlobStore, "collect_garbage", observing)

    outcome = await _Ingestion(runtime).sweep_vectors(batch=10, soft_delete_grace_s=3600.0)

    assert outcome.ran
    assert refused_during_collection == [True], "a backup could have started mid-collection"
    async with backup_lock(runtime.settings.data_dir, wait_s=0.0):
        pass  # and the hold was given back when the pass ended


# --- a sensitive source stays sensitive across export and import -------------------------------


async def test_an_export_marks_the_entries_of_a_sensitive_source(
    runtime: Runtime, manicule_environment: Path
) -> None:
    """The archive carries the fact, because the configuration that implied it stays behind."""
    from manicule.storage.docstore import SqliteDocStore  # noqa: PLC0415

    await _retain_one_document(runtime, manicule_environment / "data")
    store = SqliteDocStore(runtime.require_engine())
    await store.mark_source_sensitive("fs")  # the source `make_document` uses
    target = manicule_environment / "archive"

    await ApplicationService(runtime).export_corpus(target)

    manifest = ArchiveManifest.model_validate_json((target / "manicule-export.json").read_text())
    assert [entry.sensitive for entry in manifest.documents] == [True]


async def test_an_export_of_nothing_sensitive_writes_no_new_field(
    runtime: Runtime, manicule_environment: Path
) -> None:
    """So an archive without mail is byte-for-byte what it was, and older builds still read it."""
    await _retain_one_document(runtime, manicule_environment / "data")
    target = manicule_environment / "archive"

    await ApplicationService(runtime).export_corpus(target)

    assert "sensitive" not in (target / "manicule-export.json").read_text()


async def test_an_import_marks_a_source_the_archive_says_was_sensitive(tmp_path: Path) -> None:
    """Otherwise mail exported from one installation arrives in another that serves it open."""
    marked: list[str] = []

    class Documents:
        async def mark_source_sensitive(self, source: str) -> None:
            marked.append(source)

    class Pipeline:
        async def ingest_raw(self, *args: object, **kwargs: object) -> list[object]:
            del args, kwargs
            return []

    class StubRuntime:
        settings = Settings(security={"auth": {"mode": "api_key"}})  # pyright: ignore[reportArgumentType]

        async def documents(self) -> Documents:
            return Documents()

        async def pipeline(self) -> Pipeline:
            return Pipeline()

    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "a.blob").write_bytes(b"body")
    entries = tuple(
        ArchiveEntry(
            source=source,
            source_id=f"id-{position}",
            uri=f"https://example.org/{position}",
            media_type="text/plain",
            blob="a.blob",
            sensitive=sensitive,
        )
        for position, (source, sensitive) in enumerate(
            [("mail", True), ("mail", True), ("wiki", False)]
        )
    )
    (archive / "manicule-export.json").write_text(
        ArchiveManifest(version=ARCHIVE_VERSION, documents=entries).model_dump_json()
    )

    await _Ingestion(cast("Runtime", StubRuntime())).import_archive(archive)

    assert marked == ["mail"]


async def test_an_import_of_a_sensitive_source_is_refused_whole_by_an_unauthenticated_server(
    tmp_path: Path,
) -> None:
    """A running server that started without mail was never refused; the import must refuse.

    Otherwise mail would be readable by whoever can reach the port until the next restart, which
    is when the mark would finally be read.
    """
    written: list[object] = []

    class Pipeline:
        async def ingest_raw(self, *args: object, **kwargs: object) -> list[object]:
            written.append((args, kwargs))
            return []

    class StubRuntime:
        settings = Settings()

        async def pipeline(self) -> Pipeline:
            return Pipeline()

    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "a.blob").write_bytes(b"body")
    entries = tuple(
        ArchiveEntry(
            source=source,
            source_id=f"id-{position}",
            uri=f"https://example.org/{position}",
            media_type="text/plain",
            blob="a.blob",
            sensitive=sensitive,
        )
        for position, (source, sensitive) in enumerate([("wiki", False), ("mail", True)])
    )
    (archive / "manicule-export.json").write_text(
        ArchiveManifest(version=ARCHIVE_VERSION, documents=entries).model_dump_json()
    )

    with pytest.raises(PolicyError, match="'mail'"):
        await _Ingestion(cast("Runtime", StubRuntime())).import_archive(archive)

    assert written == [], "the unmarked entry must not have been written either"
