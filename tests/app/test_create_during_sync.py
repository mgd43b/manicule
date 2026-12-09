"""Authoring while a sync is running: the shipped runtime, the real pipeline, SQLite and Lance.

``document_create`` promises that on success the file, the indexed document and its collection
membership are durable and immediately searchable. These tests hold that promise against a
background sync of another source that is parked **inside its fetch**, which is the shape of a
real sync waiting on a server and the one that used to stall every write in the process.

Only the embedder and the chunker are doubles. Every pause is an event, so each assertion is
about arrival order and none can pass by being slow or fail on a loaded machine; the gate of
every test is opened in a ``finally`` so a failing assertion cannot leave a run hanging.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, override

import pytest
from sqlalchemy import text

from manicule.app import service as app_service
from manicule.app.runtime import Runtime
from manicule.app.served import Scheduler, SchedulerConfiguration
from manicule.app.service import ApplicationService
from manicule.config.settings import AuthoringSettings, ConnectorSettings, Settings
from manicule.connectors.sidecar import manifest_path_for
from manicule.container import keys
from manicule.core.errors import PolicyError
from manicule.core.ids import document_id
from manicule.plugins.registry import discover
from manicule.storage import acquisition
from manicule.storage.engine import writer_slot
from tests.api.live import serving
from tests.fakes import HashEmbedder
from tests.ingest import fakes

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Awaitable
    from pathlib import Path

    from fastmcp import Client

    from manicule.app.results import VectorSweepReport
    from manicule.core.write_timing import WriteTiming

WORKSPACE = "alpha"
AUTHORED = "authored"
MAIL = "mail"
WIKI = "wiki"
PATIENCE_S = 20.0
"""How long a test waits for something that must happen. A failure to finish inside it is the
stall itself, so it is reported as a failure naming what was waiting rather than as a hang."""


class _GatedConnector(fakes.DictConnector):
    """A connector whose fetch parks until the test lets it go: a source waiting on a server."""

    def __init__(self, documents: dict[str, str], *, name: str, gate: fakes.Gate) -> None:
        super().__init__(documents, name=name)
        self.gate = gate
        for source_id in documents:
            self.media_types[source_id] = "text/plain"

    @override
    async def fetch(self, ref: Any) -> Any:
        raw = await super().fetch(ref)
        await self.gate.pass_through()
        return raw


def _runtime(environment: Path, *, collections: tuple[str, ...] = ("memories",)) -> Runtime:
    from tests.ingest.fakes import BlockChunker  # noqa: PLC0415 - fakes, local to this harness

    found = discover()
    bound = found.registry.bind("test")
    bound.add(keys.EMBEDDER.named("local"), lambda _: HashEmbedder())
    bound.add(keys.CHUNKER.named("block"), lambda _: BlockChunker())
    authored = environment / AUTHORED
    authored.mkdir(exist_ok=True)
    settings = Settings(
        data_dir=environment / "data",
        workspace=WORKSPACE,
        connectors={
            AUTHORED: ConnectorSettings(type="filesystem", options={"root": str(authored)})
        },
        authoring=AuthoringSettings(source=AUTHORED, collections=collections),
        embedding={"provider": "local"},  # pyright: ignore[reportArgumentType]
        rag={"chunker": "block"},  # pyright: ignore[reportArgumentType]
        # A run parked in its fetch is canceled by waiting out this grace, so a test that
        # cancels one should not wait out the shipped default.
        ingest={"shutdown_grace_s": 0.5},  # pyright: ignore[reportArgumentType]
    )
    return Runtime(settings, discovery=found)


@pytest.fixture
async def opened(manicule_environment: Path) -> AsyncIterator[Runtime]:
    async with _runtime(manicule_environment, collections=("memories", "archive")) as running:
        yield running


@pytest.fixture
async def service(opened: Runtime) -> ApplicationService:
    service = ApplicationService(opened)
    await service.collection_create("memories")
    await service.collection_create("archive")
    # Warm, so every test starts from the steady state of a served process: the pipeline built
    # once by the first write, which is the case the stall was measured in.
    await service.document_create(collection="memories", slug="warm", body="warm up the index")
    return service


@asynccontextmanager
async def _backgrounds(
    runtime: Runtime, *sources: tuple[str, fakes.Gate]
) -> AsyncGenerator[list[asyncio.Task[Any]]]:
    """Syncs of the named sources, in order, each parked in its fetch on its own gate.

    Every gate is opened before any task is awaited: a later source queues behind an earlier
    one's slot, so waiting for it while the earlier gate is still shut would hang the teardown.
    """
    tasks: list[asyncio.Task[Any]] = []
    for name, gate in sources:
        connector = _GatedConnector({"page": f"{name} body"}, name=name, gate=gate)

        async def sync(connector: _GatedConnector = connector) -> Any:
            async with runtime.leased_pipeline(connector.name) as pipeline:
                return await pipeline.run(connector)

        tasks.append(asyncio.create_task(sync(), name=f"sync:{name}"))
    try:
        yield tasks
    finally:
        for _, gate in sources:
            gate.open()
        await asyncio.gather(*tasks, return_exceptions=True)


@asynccontextmanager
async def _background(
    runtime: Runtime, name: str, gate: fakes.Gate
) -> AsyncGenerator[asyncio.Task[Any]]:
    """A sync of ``name`` running the way the scheduler runs one, parked in its fetch."""
    async with _backgrounds(runtime, (name, gate)) as tasks:
        yield tasks[0]


async def _within(awaitable: Any, doing: str) -> Any:
    try:
        async with asyncio.timeout(PATIENCE_S):
            return await awaitable
    except TimeoutError:
        pytest.fail(f"{doing} did not finish while the other source was parked")


async def _active_stage(service: ApplicationService, operation: str, stage: str) -> WriteTiming:
    async with asyncio.timeout(PATIENCE_S):
        while True:
            for timing in service.authoring_admission().timings:
                if timing.operation == operation and timing.stage == stage and timing.in_flight:
                    return timing
            await asyncio.sleep(0)


async def _with_deadline[T](work: Awaitable[T], armed: asyncio.Future[asyncio.Timeout]) -> T:
    async with asyncio.timeout(None) as timeout:
        armed.set_result(timeout)
        return await work


async def _mcp_authoring_state(
    client: Client[Any], slug: str, *, file_present: bool
) -> dict[str, Any]:
    async with asyncio.timeout(PATIENCE_S):
        while True:
            result = await client.call_tool(
                "document_authoring_status", {"collection": "memories", "slug": slug}
            )
            envelope = dict(result.structured_content or {})
            assert envelope["ok"], envelope
            state = dict(envelope["data"])
            if state["in_progress"] and state["file_present"] is file_present:
                return state


class _GatedRun:
    """A run that is not parked, to prove a slot is free."""

    def __init__(self, runtime: Runtime, name: str) -> None:
        self._runtime = runtime
        self._connector = _GatedConnector(
            {"page": f"{name} body"}, name=name, gate=fakes.Gate(opened=True)
        )

    async def run(self) -> Any:
        async with self._runtime.leased_pipeline(self._connector.name) as pipeline:
            return await pipeline.run(self._connector)


# --- the contract, held against a parked sync -----------------------------------------------


async def test_a_created_document_is_searchable_while_another_source_is_parked_in_its_fetch(
    opened: Runtime, service: ApplicationService
) -> None:
    gate = fakes.Gate()
    async with _background(opened, MAIL, gate):
        await gate.wait_for(1)

        created = await _within(
            service.document_create(
                collection="memories", slug="dawn", body="the lighthouse keeper rises at dawn"
            ),
            "the write",
        )
        found = await _within(
            service.search("lighthouse keeper", collections=["memories"], limit=5), "the search"
        )

        assert gate.inside == 1, "the other source really was parked in its fetch throughout"

    assert created.indexed
    assert created.member
    assert created.chunks >= 1
    assert created.document_id in {hit.document_id for hit in found.hits}, (
        "success means immediately searchable, with the other source's fetch still unreleased"
    )


async def test_a_second_background_source_cannot_take_the_neighbor_slot(
    opened: Runtime, service: ApplicationService
) -> None:
    """Two parked background runs would have filled the barrier and put the stall back."""
    mail_gate, wiki_gate = fakes.Gate(), fakes.Gate()
    async with _backgrounds(opened, (MAIL, mail_gate), (WIKI, wiki_gate)):
        await mail_gate.wait_for(1)
        for _ in range(20):
            await asyncio.sleep(0)
        assert wiki_gate.entries == 0, "the second background source waits for the first"

        created = await _within(
            service.document_create(collection="memories", slug="tide", body="tide tables"),
            "the write",
        )
        mail_gate.open()
        await _within(wiki_gate.wait_for(1), "the second background source after the first")

    assert created.indexed


async def test_acquisition_maintenance_drains_multiple_pages(
    opened: Runtime, service: ApplicationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    connector = fakes.DictConnector({f"page-{i}": "lighthouse keeper" for i in range(3)}, name=MAIL)
    for source_id in connector.documents:
        connector.media_types[source_id] = "text/plain"
    async with opened.leased_pipeline(MAIL) as pipeline:
        report = await pipeline.run(connector)
    assert report.indexed == 3

    engine = opened.require_engine()
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "UPDATE acquisition_runs SET updated_at = '2000-01-01' WHERE connector_name = :name"
            ),
            {"name": MAIL},
        )
        records = await connection.scalar(
            text(
                "SELECT count(*) FROM acquisition_records r JOIN acquisition_runs a "
                "ON a.id = r.run_id WHERE a.connector_name = :name"
            ),
            {"name": MAIL},
        )
    assert records == 3
    monkeypatch.setattr(acquisition, "MAX_CLEANUP_RECORDS", 1)

    await service.drain_acquisition_history()

    async with engine.connect() as connection:
        remaining = await connection.scalar(
            text("SELECT count(*) FROM acquisition_runs WHERE connector_name = :name"),
            {"name": MAIL},
        )
    assert remaining == 0


async def test_a_sync_of_the_authoring_source_itself_still_queues_the_write(
    opened: Runtime, service: ApplicationService
) -> None:
    """The residual: one source never races itself, so a write waits for its own source's run."""
    gate = fakes.Gate()
    async with _background(opened, AUTHORED, gate):
        await gate.wait_for(1)
        write = asyncio.create_task(
            service.document_create(collection="memories", slug="queued", body="queued body")
        )
        for _ in range(30):
            await asyncio.sleep(0)
        assert not write.done()
        gate.open()
        created = await _within(write, "the write after its own source finished")

    assert created.indexed


# --- cancellation ----------------------------------------------------------------------------


async def test_a_canceled_sync_releases_its_slot(
    opened: Runtime, service: ApplicationService
) -> None:
    gate = fakes.Gate()
    async with _background(opened, MAIL, gate) as sync:
        await gate.wait_for(1)
        sync.cancel()
        await asyncio.gather(sync, return_exceptions=True)

        queued = asyncio.create_task(
            _GatedRun(opened, WIKI).run(), name="sync:wiki-after-the-cancel"
        )
        report = await _within(queued, "a source that queued behind the canceled one")

    assert report.indexed == 1
    assert not opened.derived_barrier.maintenance_pending


async def test_a_canceled_write_does_not_wedge_the_authoring_slot(
    opened: Runtime, service: ApplicationService
) -> None:
    gate = fakes.Gate()
    async with _background(opened, AUTHORED, gate):
        await gate.wait_for(1)
        write = asyncio.create_task(
            service.document_create(collection="memories", slug="abandoned", body="abandoned")
        )
        for _ in range(30):
            await asyncio.sleep(0)
        write.cancel()
        await asyncio.gather(write, return_exceptions=True)
        gate.open()

    created = await _within(
        service.document_create(collection="memories", slug="after", body="after the cancel"),
        "a write after a canceled one",
    )
    assert created.indexed


async def test_deadline_while_waiting_for_the_authoring_mutex_leaves_no_file(
    opened: Runtime, service: ApplicationService
) -> None:
    gate = fakes.Gate()
    async with _background(opened, AUTHORED, gate):
        await gate.wait_for(1)
        holder = asyncio.create_task(
            service.document_create(collection="memories", slug="holder", body="the first write")
        )
        await _active_stage(service, "document_create", "source_lease_admission")
        armed: asyncio.Future[asyncio.Timeout] = asyncio.get_running_loop().create_future()
        queued = asyncio.create_task(
            _with_deadline(
                service.document_create(
                    collection="memories", slug="queued", body="the next write"
                ),
                armed,
            )
        )
        try:
            timing = await _active_stage(service, "document_create", "authoring_mutex")
            assert timing.blocker == "document_create"
            status = await service.document_authoring_status(collection="memories", slug="queued")
            assert status.in_progress
            assert not status.file_present

            (await armed).reschedule(asyncio.get_running_loop().time())
            with pytest.raises(TimeoutError):
                await queued
            status = await service.document_authoring_status(collection="memories", slug="queued")
            assert not status.in_progress
            assert not status.file_present
            assert not status.index_present
            gate.open()
            await _within(holder, "the original write")
        finally:
            holder.cancel()
            queued.cancel()
            await asyncio.gather(holder, queued, return_exceptions=True)

    result = await service.document_create(
        collection="memories", slug="queued", body="the retry after checking"
    )
    assert result.indexed


async def test_deadline_after_overwrite_reports_new_file_and_stale_index(
    opened: Runtime, service: ApplicationService
) -> None:
    collection, slug, revision = "memories", "revised", "the copper bridge repair"
    await service.document_create(collection=collection, slug=slug, body="the old wood bridge")
    gate = fakes.Gate()
    async with _background(opened, AUTHORED, gate):
        await gate.wait_for(1)
        armed: asyncio.Future[asyncio.Timeout] = asyncio.get_running_loop().create_future()
        overwrite = asyncio.create_task(
            _with_deadline(
                service.document_create(
                    collection=collection, slug=slug, body=revision, overwrite=True
                ),
                armed,
            )
        )
        try:
            timing = await _active_stage(service, "document_create", "source_lease_admission")
            assert timing.blocker == "source_sync"
            (await armed).reschedule(asyncio.get_running_loop().time())
            with pytest.raises(TimeoutError):
                await overwrite
            status = await service.document_authoring_status(
                collection=collection, slug=slug, expected_body=revision
            )
            assert not status.in_progress
            assert status.file_present
            assert status.matches_expected_body
            assert status.index_present
            assert not status.indexed_current_file
        finally:
            overwrite.cancel()
            await asyncio.gather(overwrite, return_exceptions=True)

    result = await service.document_create(
        collection=collection, slug=slug, body=revision, overwrite=True
    )
    status = await service.document_authoring_status(
        collection=collection, slug=slug, expected_body=revision
    )
    assert result.indexed
    assert status.indexed_current_file
    assert status.member


async def test_canceling_a_started_file_write_keeps_same_slug_operations_serialized(
    service: ApplicationService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()
    write_file = app_service._write_authored  # pyright: ignore[reportPrivateUsage]

    def slow_file(target: Path, content: str, *, replace: bool) -> None:
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(PATIENCE_S)
        write_file(target, content, replace=replace)

    monkeypatch.setattr(app_service, "_write_authored", slow_file)
    first = asyncio.create_task(
        service.document_create(collection="memories", slug="file-in-flight", body="synthetic")
    )
    await _within(entered.wait(), "the filesystem worker starting")
    first.cancel()
    second = asyncio.create_task(
        service.document_remove(collection="memories", slug="file-in-flight")
    )
    try:
        waiting = await _active_stage(service, "document_remove", "authoring_mutex")
        assert waiting.blocker == "document_create"
        assert not first.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        removed = await _within(second, "the serialized remove")
    assert removed.file_removed


async def test_deadline_after_unlink_can_be_checked_and_index_removal_retried(
    opened: Runtime, service: ApplicationService
) -> None:
    collection, slug = "memories", "removed"
    await service.document_create(collection=collection, slug=slug, body="temporary synthetic data")
    armed: asyncio.Future[asyncio.Timeout] = asyncio.get_running_loop().create_future()
    async with writer_slot(opened.require_engine(), "synthetic_writer"):
        remove = asyncio.create_task(
            _with_deadline(service.document_remove(collection=collection, slug=slug), armed)
        )
        try:
            timing = await _active_stage(service, "document_remove", "sqlite_writer_admission")
            assert timing.blocker == "synthetic_writer"
            (await armed).reschedule(asyncio.get_running_loop().time())
            with pytest.raises(TimeoutError):
                await remove
            status = await service.document_authoring_status(collection=collection, slug=slug)
            assert not status.in_progress
            assert not status.file_present
            assert status.index_present
        finally:
            remove.cancel()
            await asyncio.gather(remove, return_exceptions=True)

    repaired = await service.document_remove(collection=collection, slug=slug)
    assert repaired.index_removed
    status = await service.document_authoring_status(collection=collection, slug=slug)
    assert not status.file_present
    assert not status.index_present


async def test_remove_waits_for_the_authoring_sources_sync_before_unlinking(
    opened: Runtime, service: ApplicationService
) -> None:
    collection, slug = "memories", "serialized-remove"
    await service.document_create(collection=collection, slug=slug, body="synthetic placeholder")
    gate = fakes.Gate()
    async with _background(opened, AUTHORED, gate), asyncio.TaskGroup() as tasks:
        await gate.wait_for(1)
        removal = tasks.create_task(service.document_remove(collection=collection, slug=slug))
        try:
            wait = await _active_stage(service, "document_remove", "source_lease_admission")
            assert wait.blocker == "source_sync"
            state = await service.document_authoring_status(collection=collection, slug=slug)
            assert state.file_present
            assert state.in_progress
        finally:
            gate.open()
        removed = await _within(removal, "removing the file once its source releases the lease")
        assert removed.file_removed
        assert removed.index_removed


async def test_status_ignores_an_unrelated_slug_completing_during_its_read(
    service: ApplicationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()
    started, release = asyncio.Event(), threading.Event()
    read = app_service._authored_file_state  # pyright: ignore[reportPrivateUsage]

    def scan(target: Path) -> tuple[str | None, str]:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(PATIENCE_S)
        return read(target)

    monkeypatch.setattr(app_service, "_authored_file_state", scan)
    pending = asyncio.create_task(
        service.document_authoring_status(collection="memories", slug="quiet")
    )
    try:
        await _within(started.wait(), "the file status probe")
        created = await service.document_create(
            collection="memories", slug="elsewhere", body="unrelated synthetic note"
        )
        assert created.indexed
    finally:
        release.set()
        observed = await _within(pending, "the status probe after another slug changed")
    assert not observed.in_progress
    assert not observed.file_present


@pytest.mark.parametrize("via_sync", [False, True])
async def test_authoring_resolves_canonical_sidecars_to_their_local_file(
    opened: Runtime, service: ApplicationService, manicule_environment: Path, via_sync: bool
) -> None:
    collection, slug, body = "memories", "a-mirror", "A synthetic canonical memory"
    target = manicule_environment / AUTHORED / collection / f"{slug}.md"
    manifest = json.dumps(
        {
            "source_id": "mirror-page",
            "canonical_uri": "https://example.test/mirror",
            "snapshot_path": f"{collection}/{slug}.md",
        }
    )
    await asyncio.to_thread(manifest_path_for(target).write_text, manifest, encoding="utf-8")
    if via_sync:
        await asyncio.to_thread(target.write_text, body + "\n", encoding="utf-8")
        connector = await opened.connector(AUTHORED)
        async with opened.leased_pipeline(AUTHORED) as pipeline:
            await pipeline.run(connector)
    else:
        created = await service.document_create(collection=collection, slug=slug, body=body)
        assert created.indexed
        assert created.member
    status = await service.document_authoring_status(
        collection=collection, slug=slug, expected_body=body
    )
    assert status.file_present
    assert status.indexed_current_file
    assert not status.index_path_unverified
    removed = await service.document_remove(collection=collection, slug=slug)
    assert removed.document_id == document_id(WORKSPACE, AUTHORED, "mirror-page")
    assert removed.file_removed
    assert removed.index_removed


async def test_mcp_deadlines_on_both_sides_of_the_file_write(
    opened: Runtime, service: ApplicationService
) -> None:
    del service  # Warm the runtime first. The server owns its own service and its mutex.
    gate = fakes.Gate()
    async with (
        _background(opened, AUTHORED, gate),
        serving(opened, web=False, allow_unauthenticated=True) as live,
        live.mcp() as first_client,
        live.mcp() as second_client,
        live.mcp() as observer,
    ):
        await gate.wait_for(1)
        loop = asyncio.get_running_loop()
        first_deadline: asyncio.Future[asyncio.Timeout] = loop.create_future()
        second_deadline: asyncio.Future[asyncio.Timeout] = loop.create_future()
        first = asyncio.create_task(
            _with_deadline(
                first_client.call_tool(
                    "document_create",
                    {
                        "collection": "memories",
                        "slug": "file-kept",
                        "body": "the retained revision",
                    },
                ),
                first_deadline,
            )
        )
        try:
            await _mcp_authoring_state(observer, "file-kept", file_present=True)
            second = asyncio.create_task(
                _with_deadline(
                    second_client.call_tool(
                        "document_create",
                        {
                            "collection": "memories",
                            "slug": "still-queued",
                            "body": "the queued revision",
                        },
                    ),
                    second_deadline,
                )
            )
            try:
                await _mcp_authoring_state(observer, "still-queued", file_present=False)
                (await second_deadline).reschedule(loop.time())
                with pytest.raises(TimeoutError):
                    await second
                (await first_deadline).reschedule(loop.time())
                with pytest.raises(TimeoutError):
                    await first
            finally:
                gate.open()
                second.cancel()
                await asyncio.gather(second, return_exceptions=True)

            result = await observer.call_tool(
                "document_authoring_status",
                {
                    "collection": "memories",
                    "slug": "file-kept",
                    "expected_body": "the retained revision",
                },
            )
            envelope = dict(result.structured_content or {})
            assert envelope["ok"], envelope
            assert envelope["data"]["file_present"]
            assert envelope["data"]["matches_expected_body"]
        finally:
            gate.open()
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)


# --- maintenance -----------------------------------------------------------------------------


async def test_due_vector_maintenance_preserves_authoring_and_runs_after_sync(
    opened: Runtime, service: ApplicationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    tick, requested, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    sweep = service.sweep_vectors

    async def sleep(interval: float) -> None:
        task = asyncio.current_task()
        if task is not None and task.get_name() == "schedule:vector-sweep":
            await tick.wait()
            tick.clear()
        else:
            await asyncio.Event().wait()

    async def observed(**options: bool) -> VectorSweepReport:
        requested.set()
        result = await sweep(**options)
        finished.set()
        return result

    monkeypatch.setattr(service, "sweep_vectors", observed)
    scheduler = Scheduler(
        service,
        SchedulerConfiguration({}, lifecycle_interval_s=None, sweep_interval_s=60),
        sleep=sleep,
    )
    gate = fakes.Gate()
    async with _background(opened, MAIL, gate):
        await gate.wait_for(1)
        scheduler.start()
        try:
            tick.set()
            await _within(requested.wait(), "the scheduled vector sweep becoming due")
            assert not opened.derived_barrier.maintenance_pending
            created = await _within(
                service.document_create(
                    collection="memories", slug="copper", body="Copper telescope gears"
                ),
                "authoring while maintenance is due",
            )
            found = await service.search("copper telescope", collections=["memories"], limit=5)
            assert created.document_id in {hit.document_id for hit in found.hits}
            assert gate.inside == 1
            assert not finished.is_set()
            gate.open()
            await _within(finished.wait(), "vector maintenance after the sync")
            assert scheduler.sweeps is not None
            assert scheduler.sweeps.runs == 1
        finally:
            await scheduler.aclose()


async def test_automatic_reconciliation_can_enumerate_alongside_authoring(
    opened: Runtime, service: ApplicationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    connector = fakes.DictConnector({"page": "a synthetic source document"}, name=MAIL)
    connector.media_types["page"] = "text/plain"
    async with opened.leased_pipeline(MAIL) as pipeline:
        assert (await pipeline.run(connector)).indexed == 1

    opened.settings.connectors[MAIL] = ConnectorSettings(
        type="filesystem", options={"root": str(opened.settings.data_dir)}
    )
    resolve = opened.connector
    gate = fakes.Gate()

    async def configured(name: str) -> Any:
        return connector if name == MAIL else await resolve(name)

    async def reconcile() -> AsyncIterator[str]:
        await gate.pass_through()
        yield "page"

    monkeypatch.setattr(opened, "connector", configured)
    monkeypatch.setattr(connector, "reconcile", reconcile)
    task = asyncio.create_task(service.reconcile_if_due(MAIL))
    try:
        await _within(gate.wait_for(1), "the remote inventory starting")
        created = await _within(
            service.document_create(
                collection="memories", slug="adjacent", body="Adjacent inventory"
            ),
            "authoring during remote reconciliation",
        )
        assert created.indexed
        assert gate.inside == 1
    finally:
        gate.open()
        result = await _within(task, "the automatic reconciliation after its inventory")
    assert result is not None


async def test_explicit_reset_keeps_priority_and_names_the_blocker(
    opened: Runtime, service: ApplicationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested = asyncio.Event()
    guard = opened.derived_mutation_guard

    @asynccontextmanager
    async def observed(
        operation: str = "exclusive_maintenance", *, opportunistic: bool = False
    ) -> AsyncGenerator[None]:
        if operation == "reset":
            requested.set()
        async with guard(operation, opportunistic=opportunistic):
            yield

    monkeypatch.setattr(opened, "derived_mutation_guard", observed)
    gate = fakes.Gate()
    async with _background(opened, MAIL, gate), asyncio.TaskGroup() as tasks:
        await gate.wait_for(1)
        reset = tasks.create_task(service.reset_index())
        try:
            await _within(requested.wait(), "the reset asking for the barrier")
            assert opened.derived_barrier.maintenance_pending
            create = tasks.create_task(
                service.document_create(
                    collection="memories", slug="after-reset", body="after reset"
                )
            )
            timing = await _active_stage(service, "document_create", "source_lease_admission")
            assert timing.blocker == "reset"
            assert not reset.done()
        finally:
            gate.open()
        await _within(reset, "the explicit reset")
        created = await _within(create, "authoring after reset")
        assert created.indexed


async def test_pending_maintenance_queues_a_write_and_the_write_then_succeeds(
    opened: Runtime, service: ApplicationService
) -> None:
    """The documented cost: a write queues behind maintenance that is itself waiting on a sync."""
    gate = fakes.Gate()
    entered, leave = asyncio.Event(), asyncio.Event()

    async def maintenance() -> None:
        async with opened.derived_mutation_guard():
            entered.set()
            await leave.wait()

    async with _background(opened, MAIL, gate):
        await gate.wait_for(1)
        reset = asyncio.create_task(maintenance())
        for _ in range(30):
            await asyncio.sleep(0)
        assert not entered.is_set(), "maintenance waits for the running source"
        write = asyncio.create_task(
            service.document_create(collection="memories", slug="behind", body="behind reset")
        )
        for _ in range(30):
            await asyncio.sleep(0)
        assert not write.done(), "admission is closed while maintenance waits"

        gate.open()
        await _within(entered.wait(), "maintenance after the source drained")
        assert not write.done(), "and stays closed while maintenance runs"
        leave.set()
        await reset
        created = await _within(write, "the write after maintenance")

    assert created.indexed


async def test_a_pipeline_fetched_across_a_reset_is_the_rebuilt_one(opened: Runtime) -> None:
    """A run must not be handed a pipeline built against the identity a reset just retired."""
    before = await opened.pipeline()
    leased: list[object] = []

    async def lease() -> None:
        async with opened.leased_pipeline(AUTHORED) as pipeline:
            leased.append(pipeline)

    async with opened.derived_mutation_guard():
        # A fresh context: a task created here would inherit the maintenance hold, as a worker
        # of the maintenance task should, and would not be the independent caller under test.
        waiting = asyncio.create_task(lease(), context=contextvars.Context())
        for _ in range(30):
            await asyncio.sleep(0)
        assert not leased, "the lease queues behind the maintenance that is running"
        await opened.invalidate_derived_runtime()
    await _within(waiting, "the lease after maintenance")

    assert leased
    assert leased[0] is not before
    assert leased[0] is await opened.pipeline()


async def test_a_built_pipeline_is_returned_without_waiting_for_a_running_source(
    opened: Runtime, service: ApplicationService
) -> None:
    del service
    gate = fakes.Gate()
    async with _background(opened, MAIL, gate):
        await gate.wait_for(1)
        pipeline = await _within(opened.pipeline(), "pipeline()")
        vectors = await _within(opened.prepared_vectors(), "prepared_vectors()")

    assert pipeline is await opened.pipeline()
    assert vectors is await opened.prepared_vectors()


# --- authoring contract ----------------------------------------------------------------------


async def test_overlapping_creates_of_one_slug_never_overwrite_silently(
    opened: Runtime, service: ApplicationService, manicule_environment: Path
) -> None:
    gate = fakes.Gate()
    async with _background(opened, MAIL, gate):
        await gate.wait_for(1)
        outcomes = await _within(
            asyncio.gather(
                service.document_create(collection="memories", slug="same", body="first writer"),
                service.document_create(collection="memories", slug="same", body="second writer"),
                return_exceptions=True,
            ),
            "the overlapping writes",
        )

    created = [outcome for outcome in outcomes if not isinstance(outcome, BaseException)]
    refused = [outcome for outcome in outcomes if isinstance(outcome, PolicyError)]
    assert len(created) == 1
    assert len(refused) == 1, "the loser is told the slug is taken, not given a silent overwrite"
    written = (manicule_environment / AUTHORED / "memories" / "same.md").read_text()
    assert ("first writer" in written) != ("second writer" in written), (
        "the file holds exactly one writer's body, never a blend"
    )


async def test_unrelated_creates_overlap_without_interference(
    opened: Runtime, service: ApplicationService
) -> None:
    results = await _within(
        asyncio.gather(
            *(
                service.document_create(
                    collection="memories", slug=f"note-{number}", body=f"note number {number}"
                )
                for number in range(4)
            )
        ),
        "four unrelated writes",
    )

    assert all(result.indexed and result.member for result in results)
    assert len({result.document_id for result in results}) == 4


async def test_a_create_does_not_count_placement_and_an_explicit_index_still_does(
    opened: Runtime, service: ApplicationService, manicule_environment: Path
) -> None:
    placements: list[str] = []
    original = service._placement  # pyright: ignore[reportPrivateUsage]

    async def counting(source: str) -> Any:
        placements.append(source)
        return await original(source)

    service._placement = counting  # type: ignore[method-assign]

    created = await service.document_create(
        collection="memories", slug="quiet", body="quiet document"
    )
    assert created.indexed
    assert placements == [], "authoring reads only the run's error and its own readback"

    directory = manicule_environment / "elsewhere"
    directory.mkdir()
    (directory / "page.md").write_text("an explicit path\n")
    report = await service.index_path(directory, source="elsewhere")

    assert placements == ["elsewhere"], "index_path still reports source-wide placement"
    assert report.collected is not None
    assert report.uncollected is not None


async def test_a_failed_index_still_names_the_kept_file(
    opened: Runtime,
    service: ApplicationService,
    manicule_environment: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ingestion = await service._backend.ingestion()  # pyright: ignore[reportPrivateUsage]

    async def explode(*args: object, **kwargs: object) -> Any:
        del args, kwargs
        msg = "the index is unavailable"
        raise PolicyError(msg)

    monkeypatch.setattr(ingestion, "index_authored_path", explode)

    created = await service.document_create(
        collection="memories", slug="kept", body="a file that is kept"
    )

    assert not created.indexed
    assert created.path == str(manicule_environment / AUTHORED / "memories" / "kept.md")
    assert (manicule_environment / AUTHORED / "memories" / "kept.md").exists()
    assert document_id(WORKSPACE, AUTHORED, created.path) == created.document_id


async def test_a_move_re_indexes_inside_the_authoring_lock(
    opened: Runtime, service: ApplicationService
) -> None:
    """A removal of the destination must not land between the forced pass's read and publish."""
    await service.document_create(collection="memories", slug="travels", body="a traveling fact")
    held_during: list[bool] = []

    async def reclaim(path: Any, source: str) -> None:
        del path, source
        held_during.append(service._authoring.locked())  # pyright: ignore[reportPrivateUsage]

    service._reclaim = reclaim  # type: ignore[method-assign]

    moved = await service.document_move(
        slug="travels", from_collection="memories", to_collection="archive"
    )

    assert moved.moved.indexed
    assert held_during == [True]


async def test_move_reclaims_its_slug_while_an_unrelated_sync_is_parked(
    opened: Runtime, service: ApplicationService
) -> None:
    await service.document_create(collection="memories", slug="travels", body="a traveling memory")
    gate = fakes.Gate()
    async with _background(opened, MAIL, gate):
        await gate.wait_for(1)
        moved = await _within(
            service.document_move(
                slug="travels", from_collection="memories", to_collection="archive"
            ),
            "a move and its forced publication",
        )
        assert moved.moved.indexed
        assert moved.removed is not None
        assert moved.removed.index_removed
        assert gate.inside == 1
