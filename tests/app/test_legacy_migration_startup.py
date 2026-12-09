"""Serving does not depend on the legacy retained-source ownership migration.

The migration used to run while a writer's store opened, so readiness, search and every tool
call waited for a pass that takes hours on a large corpus, and a restart that met another
process's migration lease refused to start. It now runs afterwards, as a background job a
served process owns. These tests use a real :class:`~manicule.app.runtime.Runtime` because the
property is about *opening* it: a fake backend cannot say what opening the store does.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from manicule.app.runtime import Runtime
from manicule.app.service import ApplicationService
from manicule.storage import legacy_snapshots
from manicule.storage.blobs import BlobStore, StoredBlob
from manicule.storage.docstore import SqliteDocStore
from manicule.storage.legacy_snapshots import LegacySnapshotMigration, legacy_snapshot_status
from tests.storage_helpers import make_document

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractAsyncContextManager
    from pathlib import Path


async def _legacy_document(runtime: Runtime, source_id: str = "page-1") -> None:
    """A published document whose original is retained but has no source-ownership record."""
    store = await runtime.documents()
    assert isinstance(store, SqliteDocStore)
    blobs = BlobStore(runtime.require_engine(), runtime.settings.data_dir)
    body = f"legacy body {source_id}".encode()
    retained = await blobs.put(body, "text/markdown")
    assert isinstance(retained, StoredBlob)
    document = make_document(
        source="wiki", source_id=source_id, body=body, workspace_id=store.workspace_id
    ).model_copy(
        update={
            "original_ref": retained.hash,
            "version_token": f"version-{source_id}",
            "metadata": {
                "citation": "synthetic",
                "_source": {
                    "provider": "wiki",
                    "provider_url": "https://wiki.example.test",
                    "source_id": source_id,
                },
            },
        }
    )
    await store.upsert_document(document)


async def test_a_slow_legacy_migration_does_not_delay_opening_the_store(
    manicule_environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even one that would never finish cannot hold readiness, because nothing calls it."""
    release = asyncio.Event()
    started = asyncio.Event()

    async def blocked(*_args: object, **_kwargs: object) -> LegacySnapshotMigration:
        started.set()
        await release.wait()
        return LegacySnapshotMigration()

    monkeypatch.setattr(legacy_snapshots, "migrate_legacy_snapshots", blocked)
    async with Runtime.open(data_dir=manicule_environment / "data") as runtime:
        await asyncio.wait_for(runtime.documents(), timeout=5)
        assert await asyncio.wait_for(ApplicationService(runtime).ready(), timeout=5) is True
        assert not started.is_set()
    release.set()


async def test_a_deferred_legacy_migration_no_longer_refuses_to_serve(
    manicule_environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replaces the assertion that a writer refused to start while another process held a lease.

    That refusal was a crashloop on restart. Another process holding the migration lease is now
    reported to the scheduler as ``deferred`` and retried, and has no say over opening.
    """

    async def deferred(*_args: object, **_kwargs: object) -> LegacySnapshotMigration:
        return LegacySnapshotMigration(connectors=1, deferred=1)

    monkeypatch.setattr(legacy_snapshots, "migrate_legacy_snapshots", deferred)
    async with Runtime.open(data_dir=manicule_environment / "data") as runtime:
        await asyncio.wait_for(runtime.documents(), timeout=5)
        service = ApplicationService(runtime)
        assert await asyncio.wait_for(service.ready(), timeout=5) is True

        outcome = await asyncio.wait_for(service.migrate_legacy_snapshots(), timeout=5)

        assert outcome.deferred == 1


async def test_opening_the_store_never_runs_the_migration(
    manicule_environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        msg = "opening the store must not run the legacy ownership migration"
        raise AssertionError(msg)

    monkeypatch.setattr(legacy_snapshots, "migrate_legacy_snapshots", forbidden)
    async with Runtime.open(data_dir=manicule_environment / "data") as runtime:
        assert isinstance(await runtime.documents(), SqliteDocStore)


async def test_a_writer_runs_the_migration_on_request_and_a_second_pass_finds_nothing(
    manicule_environment: Path,
) -> None:
    async with Runtime.open(data_dir=manicule_environment / "data") as runtime:
        await _legacy_document(runtime)
        store = await runtime.documents()
        assert isinstance(store, SqliteDocStore)
        assert (await legacy_snapshot_status(store)).pending_connectors == 1
        ingestion = await runtime.ingestion()

        first = await ingestion.migrate_legacy_snapshots()
        second = await ingestion.migrate_legacy_snapshots()

        assert first.connectors == 1
        assert first.deferred == 0
        assert (await legacy_snapshot_status(store)).complete
        assert second == LegacySnapshotMigration()


async def test_the_migration_does_not_hold_the_exclusive_derived_guard(
    manicule_environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Held for hours it would stop every sync and publication; the source lease is the fence."""
    async with Runtime.open(data_dir=manicule_environment / "data") as runtime:
        leases: list[tuple[str, str]] = []
        source_lease = runtime.derived_source_lease

        def traced(
            source: str, *, operation: str = "source_sync"
        ) -> AbstractAsyncContextManager[None]:
            leases.append((source, operation))
            return source_lease(source, operation=operation)

        async def observe(
            *_args: object,
            lease: Callable[[str], AbstractAsyncContextManager[None]],
            **_kwargs: object,
        ) -> LegacySnapshotMigration:
            assert not runtime.derived_barrier.holds()
            async with lease("wiki"):
                assert runtime.derived_barrier.holds()
                assert not runtime.derived_barrier.maintenance_pending
            return LegacySnapshotMigration()

        monkeypatch.setattr(runtime, "derived_source_lease", traced)
        monkeypatch.setattr(legacy_snapshots, "migrate_legacy_snapshots", observe)
        ingestion = await runtime.ingestion()
        await ingestion.migrate_legacy_snapshots()

        assert leases == [("wiki", "legacy_snapshot_migration")]


async def test_a_reader_never_runs_the_migration(
    manicule_environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = manicule_environment / "data"
    async with Runtime.open(data_dir=data_dir) as writer:
        await _legacy_document(writer)

    def forbidden(*_args: object, **_kwargs: object) -> None:
        msg = "a reader must not run the legacy ownership migration"
        raise AssertionError(msg)

    monkeypatch.setattr(legacy_snapshots, "migrate_legacy_snapshots", forbidden)
    async with Runtime.open(data_dir=data_dir, writer=False) as reader:
        outcome = await (await reader.ingestion()).migrate_legacy_snapshots()
        store = await reader.documents()
        assert isinstance(store, SqliteDocStore)

        assert outcome == LegacySnapshotMigration()
        assert (await legacy_snapshot_status(store)).pending_connectors == 1
