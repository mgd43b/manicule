"""``doctor``'s ``legacy-snapshot-migration`` check: the background pass's durable progress.

The pass that gives pre-snapshot retained originals an owner runs in the background of a served
writer and never gates readiness, so being mid-way is ordinary and must not be amber. Only work
that remains with nothing doing it is. The state is read from durable rows, so these tests use a
real :class:`SqliteDocStore` rather than a fake: what a separate reader process would see.
"""

from __future__ import annotations

import re
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from sqlalchemy import select

from manicule.app import results as r
from manicule.app.service import ApplicationService
from manicule.core.acquisition import SnapshotPromotionPolicy
from manicule.storage import models
from manicule.storage.blobs import BlobStore, StoredBlob
from manicule.storage.docstore import SqliteDocStore
from manicule.storage.legacy_snapshots import (
    LEGACY_SCOPE,
    legacy_scope_fingerprint,
    legacy_snapshot_run_id,
    migrate_legacy_snapshots,
)
from manicule.storage.types import utcnow
from tests.app.fakes import FakeBackend
from tests.storage_helpers import make_document

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine

NAME = "legacy-snapshot-migration"
SURFACES = Path(__file__).resolve().parents[2] / "docs" / "surfaces.md"


def _check(diagnosis: r.Diagnosis, name: str = NAME) -> r.Check:
    for check in diagnosis.checks:
        if check.name == name:
            return check
    offered = ", ".join(sorted(c.name for c in diagnosis.checks))
    message = f"no check named {name!r}; the diagnosis carried: {offered}"
    raise AssertionError(message)


def _service(store: SqliteDocStore) -> ApplicationService:
    backend = FakeBackend()
    backend.store = cast("Any", store)
    return ApplicationService(backend)


async def _legacy_document(
    store: SqliteDocStore, blobs: BlobStore, source_id: str, *, source: str = "wiki"
) -> None:
    """A published document that owns a retained original but no snapshot manifest yet."""
    body = f"synthetic body for {source_id}".encode()
    retained = await blobs.put(body, "text/markdown")
    assert isinstance(retained, StoredBlob)
    document = make_document(
        source=source, source_id=source_id, body=body, workspace_id=store.workspace_id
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


async def _store_with_legacy_document(engine: AsyncEngine, data_dir: Path) -> SqliteDocStore:
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    await _legacy_document(store, BlobStore(engine, data_dir), "page-1")
    return store


async def test_a_store_with_nothing_to_migrate_is_ok(engine: AsyncEngine) -> None:
    store = SqliteDocStore(engine)
    await store.ensure_workspace()

    check = _check(await _service(store).doctor())

    assert check.state == "ok"
    assert check.facts == {"pending_connectors": 0, "running": False, "journaled": 0}
    assert "no retained original is waiting for snapshot ownership" in check.detail
    assert not check.remedy


async def test_a_finished_migration_is_ok(engine: AsyncEngine, data_dir: Path) -> None:
    store = await _store_with_legacy_document(engine, data_dir)
    await migrate_legacy_snapshots(store, BlobStore(engine, data_dir))

    check = _check(await _service(store).doctor())

    assert check.state == "ok"
    assert check.facts["pending_connectors"] == 0
    assert check.facts["running"] is False


async def test_a_pass_in_progress_is_ok_and_says_how_far_it_has_got(
    engine: AsyncEngine, data_dir: Path
) -> None:
    """Amber is for a state that is never right; mid-pass after an upgrade is the expected one."""
    store = await _store_with_legacy_document(engine, data_dir)
    run_id = legacy_snapshot_run_id(store.workspace_id, "wiki")
    await store.create_acquisition_run(
        run_id,
        "wiki",
        source_scope=LEGACY_SCOPE,
        scope_fingerprint=legacy_scope_fingerprint(store.workspace_id, "wiki"),
        scope_inventory_complete=False,
        promotion_policy=SnapshotPromotionPolicy.ALLOW_OMISSIONS,
    )
    now = utcnow()
    claimed = await store.claim_acquisition_run(
        run_id, "serving-writer", now=now, expires_at=now + timedelta(minutes=5)
    )
    assert claimed is not None

    check = _check(await _service(store).doctor())

    assert check.state == "ok"
    assert check.facts == {"pending_connectors": 1, "running": True, "journaled": 0}
    assert "background pass" in check.detail
    assert "0 document(s) are recorded so far" in check.detail
    assert "unaffected" in check.detail
    assert not check.remedy


async def test_pending_work_with_nothing_running_it_is_degraded_with_a_remedy(
    engine: AsyncEngine, data_dir: Path
) -> None:
    store = await _store_with_legacy_document(engine, data_dir)

    check = _check(await _service(store).doctor())

    assert check.state == "degraded"
    assert check.facts == {"pending_connectors": 1, "running": False, "journaled": 0}
    assert "waits for a serving writer" in check.detail
    assert check.remedy is not None
    assert "manicule serve" in check.remedy
    assert "nothing blocks reads meanwhile" in check.remedy


async def test_an_expired_lease_is_not_running(engine: AsyncEngine, data_dir: Path) -> None:
    """A writer that died mid-pass leaves a lease behind; once it lapses the work is idle again."""
    store = await _store_with_legacy_document(engine, data_dir)
    run_id = legacy_snapshot_run_id(store.workspace_id, "wiki")
    await store.create_acquisition_run(
        run_id,
        "wiki",
        source_scope=LEGACY_SCOPE,
        scope_fingerprint=legacy_scope_fingerprint(store.workspace_id, "wiki"),
        scope_inventory_complete=False,
        promotion_policy=SnapshotPromotionPolicy.ALLOW_OMISSIONS,
    )
    past = utcnow() - timedelta(minutes=30)
    claimed = await store.claim_acquisition_run(
        run_id, "dead-process", now=past, expires_at=past + timedelta(minutes=5)
    )
    assert claimed is not None

    check = _check(await _service(store).doctor())

    assert check.state == "degraded"
    assert check.facts["running"] is False


async def test_the_check_names_no_connector_source_or_path(
    engine: AsyncEngine, data_dir: Path
) -> None:
    store = await _store_with_legacy_document(engine, data_dir)
    async with store.sessions() as session:
        document = (await session.execute(select(models.Document))).scalars().one()

    check = _check(await _service(store).doctor())

    rendered = f"{check.detail} {check.facts} {check.remedy}"
    for private in (document.source, document.source_id, document.uri, str(data_dir)):
        assert private not in rendered


async def test_a_failure_to_read_the_state_names_the_class_and_never_the_message(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``doctor`` is reachable through the read-only MCP tool; a driver message is not for it."""
    from manicule.storage import legacy_snapshots  # noqa: PLC0415 - the seam the check imports from

    async def unreadable(store: SqliteDocStore) -> object:
        del store
        message = "unable to open database file /Users/someone/.local/share/manicule/db.sqlite"
        raise OSError(message)

    monkeypatch.setattr(legacy_snapshots, "legacy_snapshot_status", unreadable)
    store = SqliteDocStore(engine)
    await store.ensure_workspace()

    check = _check(await _service(store).doctor())

    assert check.state == "unknown"
    assert "OSError" in check.detail
    assert "someone" not in f"{check.detail} {check.facts} {check.remedy}"


async def test_a_store_that_is_not_the_sqlite_store_is_ok_and_not_applicable() -> None:
    check = _check(await ApplicationService(FakeBackend()).doctor())

    assert check.state == "ok"
    assert "not applicable" in check.detail
    assert check.facts == {"applicable": False}


async def test_the_check_is_emitted_after_the_index_group_in_the_documented_order() -> None:
    """``docs/surfaces.md`` lists the checks in emission order; a monitor may read that order."""
    emitted = [
        check.name
        for check in (await ApplicationService(FakeBackend()).doctor()).checks
        if not check.name.startswith("component:")
    ]
    section = SURFACES.read_text().split("Checks, in the order `doctor` emits them:", 1)[1]
    listing = section.split("`component:<kind>:<name>`", 1)[0]
    documented = re.findall(r"`([^`]+)`", listing)

    assert emitted == documented
    assert emitted.index(NAME) == emitted.index("vector_backend") + 1
