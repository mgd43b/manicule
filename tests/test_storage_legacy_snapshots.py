"""Legacy published originals become honest, source-free snapshot manifests."""

from __future__ import annotations

import asyncio
import shutil
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from sqlalchemy import func, select, text, update

from manicule.core.acquisition import (
    MAX_DISCOVERY_BATCH,
    AcquiredSource,
    AcquisitionFailureCode,
    AcquisitionRecord,
    AcquisitionRecordState,
    AcquisitionRun,
    AcquisitionRunState,
    AcquisitionSource,
    SnapshotCompleteness,
    SnapshotItemOutcome,
    SnapshotPromotionPolicy,
)
from manicule.core.content import DocumentStatus
from manicule.core.errors import StorageBusyError
from manicule.core.sources import DocRef
from manicule.storage import acquisition, models
from manicule.storage.acquisition import MAX_TRANSITION_BATCH, RecordEdge
from manicule.storage.blobs import BlobStore, StoredBlob
from manicule.storage.docstore import SqliteDocStore
from manicule.storage.engine import create_engine, database_path, prepare_data_dir
from manicule.storage.legacy_snapshots import (
    LEASE_DURATION,
    LEGACY_SCOPE,
    LEGACY_SCOPE_PREFIX,
    LegacySnapshotMigration,
    legacy_scope_fingerprint,
    legacy_snapshot_run_id,
    legacy_snapshot_status,
    migrate_legacy_snapshots,
)
from manicule.storage.migrator import upgrade
from manicule.storage.types import utcnow
from tests.storage_helpers import make_document

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from sqlalchemy.ext.asyncio import AsyncEngine


async def _legacy_document(
    store: SqliteDocStore,
    blobs: BlobStore,
    source_id: str,
    body: bytes,
    *,
    source: str = "wiki",
    version_token: str | None = None,
) -> tuple[models.Document, StoredBlob]:
    retained = await blobs.put(body, "text/markdown")
    assert isinstance(retained, StoredBlob)
    document = make_document(
        source=source, source_id=source_id, body=body, workspace_id=store.workspace_id
    ).model_copy(
        update={
            "original_ref": retained.hash,
            "version_token": version_token or f"version-{source_id}",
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
    async with store.sessions() as session:
        row = (
            await session.execute(select(models.Document).where(models.Document.id == document.id))
        ).scalar_one()
    return row, retained


async def _pre_journal_document(
    engine: AsyncEngine,
    store: SqliteDocStore,
    blobs: BlobStore,
    source_id: str,
    body: bytes,
    *,
    source: str = "wiki",
) -> None:
    """:func:`_legacy_document`, written in SQL so it can run against an older schema.

    Every column here exists at ``6e31b7d592ac``; the ones added since are left to their
    defaults, which is what a row written then would have. The metadata block is the same one
    ``_legacy_document`` writes, because :func:`migrate_legacy_snapshots` reads it.
    """
    # Admitting a blob reads the unpublished-blob total, whose table did not exist then. A stub
    # marked inexact makes admission scan, as it does for any total it cannot trust, and goes
    # again before the migration under test creates the real one.
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "CREATE TABLE IF NOT EXISTS blob_backlog_totals (id INTEGER PRIMARY KEY, "
                "unpublished_bytes INTEGER, unsized_rows INTEGER, gc_pending_rows INTEGER, "
                "inexact INTEGER)"
            )
        )
        await connection.execute(
            text("INSERT OR REPLACE INTO blob_backlog_totals VALUES (1, 0, 0, 0, 1)")
        )
    try:
        retained = await blobs.put(body, "text/markdown")
    finally:
        async with engine.begin() as connection:
            await connection.execute(text("DROP TABLE blob_backlog_totals"))
    assert isinstance(retained, StoredBlob)
    document = make_document(source=source, source_id=source_id, body=body)
    metadata = (
        '{"citation": "synthetic", "_source": {"provider": "wiki", '
        '"provider_url": "https://wiki.example.test", "source_id": "' + source_id + '"}}'
    )
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "INSERT INTO documents (id, publication_id, workspace_id, source, source_id, "
                "uri, title, media_type, content_hash, version_token, original_ref, status, "
                "metadata, created_at, updated_at) VALUES (:id, 'legacy', :workspace, :source, "
                ":source_id, :uri, :title, :media_type, :content_hash, :token, :ref, 'indexed', "
                ":metadata, :now, :now)"
            ),
            {
                "id": document.id,
                "workspace": store.workspace_id,
                "source": source,
                "source_id": source_id,
                "uri": document.uri,
                "title": document.title,
                "media_type": document.media_type,
                "content_hash": document.content_hash,
                "token": f"version-{source_id}",
                "ref": retained.hash,
                "metadata": metadata,
                "now": utcnow().isoformat(),
            },
        )


async def _legacy_run(store: SqliteDocStore, connector: str) -> AcquisitionRun:
    async with store.sessions() as session:
        run_id = (
            await session.execute(
                select(models.AcquisitionRun.id).where(
                    models.AcquisitionRun.workspace_id == store.workspace_id,
                    models.AcquisitionRun.connector_name == connector,
                    models.AcquisitionRun.scope_fingerprint.like(f"{LEGACY_SCOPE_PREFIX}%"),
                )
            )
        ).scalar_one()
    run = await store.get_acquisition_run(run_id)
    assert run is not None
    return run


async def _promote_current_document(
    store: SqliteDocStore, row: models.Document, retained: StoredBlob, *, run_id: str
) -> None:
    created = await store.create_acquisition_run(run_id, row.source, scope_fingerprint="all")
    now = utcnow()
    claimed = await store.claim_acquisition_run(
        created.id, "worker", now=now, expires_at=now + LEASE_DURATION
    )
    assert claimed is not None
    await store.append_acquisition_record(
        claimed.id,
        0,
        AcquisitionSource(
            ref=DocRef(source_id=row.source_id, uri=row.uri),
            version_token=row.version_token,
            media_type=row.media_type,
        ),
        lease_owner="worker",
        lease_generation=claimed.lease_generation,
        now=utcnow(),
    )
    await store.complete_acquisition_enumeration(
        claimed.id,
        None,
        lease_owner="worker",
        lease_generation=claimed.lease_generation,
        now=utcnow(),
    )
    await store.transition_acquisition_record(
        claimed.id,
        row.source_id,
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.ACQUIRING,
        lease_owner="worker",
        lease_generation=claimed.lease_generation,
        now=utcnow(),
    )
    await store.transition_acquisition_record(
        claimed.id,
        row.source_id,
        AcquisitionRecordState.ACQUIRING,
        AcquisitionRecordState.ACQUIRED,
        lease_owner="worker",
        lease_generation=claimed.lease_generation,
        now=utcnow(),
        blob_ref=retained.hash,
        acquired_source=AcquiredSource(
            source_id=row.source_id,
            uri=row.uri,
            media_type=row.media_type,
            encoding="utf-8",
            text_content=False,
            content_hash=retained.hash,
            byte_length=retained.size_bytes,
        ),
        fetched_version_token=row.version_token,
    )
    await store.complete_snapshot_acquisition(
        claimed.id,
        lease_owner="worker",
        lease_generation=claimed.lease_generation,
        now=utcnow(),
    )
    await store.promote_snapshot_and_commit_watermark(
        claimed.id,
        expected_scope_fingerprint="all",
        lease_owner="worker",
        lease_generation=claimed.lease_generation,
        now=utcnow(),
    )


async def test_pruned_legacy_run_defers_migration_until_its_id_is_free(
    engine: AsyncEngine, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    await _legacy_document(store, blobs, "first", b"first")
    await _legacy_document(store, blobs, "second", b"second")
    assert (await migrate_legacy_snapshots(store, blobs)).promoted == 1
    assert (await legacy_snapshot_status(store)).complete

    monkeypatch.setattr(acquisition, "MAX_CLEANUP_RECORDS", 1)
    cutoff = utcnow() + timedelta(days=1)
    assert await store.prune_acquisition_history_page(cutoff) == (0, 1)
    assert (await legacy_snapshot_status(store)).pending_connectors == 1
    assert (await migrate_legacy_snapshots(store, blobs)).deferred == 1

    assert await store.prune_acquisition_history_page(cutoff) == (1, 1)
    assert (await migrate_legacy_snapshots(store, blobs)).promoted == 1
    assert (await legacy_snapshot_status(store)).complete


@pytest.mark.contract
async def test_retained_missing_and_corrupt_originals_migrate_without_changing_publication(
    engine: AsyncEngine, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    retained_row, retained = await _legacy_document(store, blobs, "a-retained", b"alpha")
    missing_row, missing = await _legacy_document(store, blobs, "b-missing", b"beta")
    corrupt_row, corrupt = await _legacy_document(store, blobs, "c-corrupt", b"gamma")
    blobs.path_for(corrupt.hash).write_bytes(b"not gamma")
    get_blob = blobs.get

    async def race_safe_get(ref: str) -> bytes | None:
        if ref == missing.hash:
            raise FileNotFoundError
        return await get_blob(ref)

    monkeypatch.setattr(blobs, "get", race_safe_get)

    before = {
        row.id: (row.publication_id, row.status, row.content_hash)
        for row in (retained_row, missing_row, corrupt_row)
    }
    result = await migrate_legacy_snapshots(store, blobs, page_size=1)

    assert (result.retained, result.missing, result.corrupt, result.promoted) == (1, 1, 1, 1)
    run = await _legacy_run(store, "wiki")
    assert run.scope_inventory_complete is False
    assert run.completeness is SnapshotCompleteness.PARTIAL
    assert run.promoted_at is not None
    assert run.watermark_committed_at is None
    assert run.candidate_watermark is None
    assert run.lease_owner is None
    assert run.lease_expires_at is None
    assert run.omission_count == 2
    assert run.omission_reasons == {"missing_body": 1, "corrupt_body": 1}

    records = await store.list_acquisition_records(run.id, limit=10)
    assert [record.snapshot_outcome for record in records] == [
        SnapshotItemOutcome.RETAINED,
        SnapshotItemOutcome.OMITTED,
        SnapshotItemOutcome.OMITTED,
    ]
    assert records[0].source.version_token == "version-a-retained"  # noqa: S105 - source token
    assert records[0].fetched_version_token == "version-a-retained"  # noqa: S105 - source token
    assert records[0].acquired_source is not None
    assert records[0].acquired_source.byte_length == len(b"alpha")
    assert records[0].acquired_source.metadata["citation"] == "synthetic"
    assert records[1].snapshot_diagnostic is not None
    assert records[1].snapshot_diagnostic.code is AcquisitionFailureCode.MISSING_BODY
    assert records[2].snapshot_diagnostic is not None
    assert records[2].snapshot_diagnostic.code is AcquisitionFailureCode.CORRUPT_BODY
    assert await store.verify_snapshot_manifest(run.id)

    async with store.sessions() as session:
        rows = (
            (await session.execute(select(models.Document).where(models.Document.id.in_(before))))
            .scalars()
            .all()
        )
    assert {row.id: (row.publication_id, row.status, row.content_hash) for row in rows} == before
    assert all(row.status is DocumentStatus.INDEXED for row in rows)

    # Snapshot ownership, not the derived publication, now keeps the healthy original alive.
    await store.delete_document(retained_row.id)
    assert retained.hash not in await blobs.collect_garbage()


@pytest.mark.contract
async def test_interruption_resumes_and_rerun_deduplicates_manifest_rows(
    engine: AsyncEngine, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    await _legacy_document(store, blobs, "a", b"alpha")
    await _legacy_document(store, blobs, "b", b"beta")
    get = blobs.get
    calls = 0

    async def interrupted(digest: str) -> bytes | None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise asyncio.CancelledError
        return await get(digest)

    monkeypatch.setattr(blobs, "get", interrupted)
    with pytest.raises(asyncio.CancelledError):
        await migrate_legacy_snapshots(store, blobs, page_size=1)
    monkeypatch.setattr(blobs, "get", get)

    resumed = await migrate_legacy_snapshots(store, blobs, page_size=1)
    rerun = await migrate_legacy_snapshots(store, blobs, page_size=1)
    run = await _legacy_run(store, "wiki")
    async with store.sessions() as session:
        counts = (
            await session.execute(
                select(
                    func.count(func.distinct(models.AcquisitionRun.id)),
                    func.count(models.AcquisitionRecord.id),
                )
                .select_from(models.AcquisitionRun)
                .join(
                    models.AcquisitionRecord,
                    models.AcquisitionRecord.run_id == models.AcquisitionRun.id,
                )
                .where(models.AcquisitionRun.id == run.id)
            )
        ).one()
    assert resumed.resumed == 1
    assert rerun.promoted == 0
    assert counts == (1, 2)
    assert await store.verify_snapshot_manifest(run.id)


@pytest.mark.contract
async def test_interruption_after_promotion_resumes_settlement(
    engine: AsyncEngine, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    await _legacy_document(store, blobs, "published-before-interrupt", b"durable")
    promote = store.promote_snapshot_and_commit_watermark

    async def interrupt_after_promotion(
        run_id: str,
        *,
        expected_scope_fingerprint: str,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
    ) -> AcquisitionRun:
        await promote(
            run_id,
            expected_scope_fingerprint=expected_scope_fingerprint,
            lease_owner=lease_owner,
            lease_generation=lease_generation,
            now=now,
        )
        raise asyncio.CancelledError

    monkeypatch.setattr(store, "promote_snapshot_and_commit_watermark", interrupt_after_promotion)
    with pytest.raises(asyncio.CancelledError):
        await migrate_legacy_snapshots(store, blobs)
    promoted = await _legacy_run(store, "wiki")
    assert promoted.promoted_at is not None
    assert promoted.state is AcquisitionRunState.ACQUIRING

    monkeypatch.setattr(store, "promote_snapshot_and_commit_watermark", promote)
    resumed = await migrate_legacy_snapshots(store, blobs)
    settled = await _legacy_run(store, "wiki")
    assert resumed.resumed == 1
    assert settled.state is AcquisitionRunState.SETTLED


@pytest.mark.contract
async def test_migration_is_workspace_and_connector_isolated(
    engine: AsyncEngine, data_dir: Path
) -> None:
    first = SqliteDocStore(engine, workspace_id="first")
    second = SqliteDocStore(engine, workspace_id="second")
    await first.ensure_workspace()
    await second.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    await _legacy_document(first, blobs, "shared-id", b"first", source="wiki")
    await _legacy_document(first, blobs, "drive-id", b"drive", source="drive")
    await _legacy_document(second, blobs, "shared-id", b"second", source="wiki")

    migrated = await migrate_legacy_snapshots(first, blobs, page_size=1)
    assert (migrated.connectors, migrated.promoted) == (2, 2)
    async with first.sessions() as session:
        first_runs = (
            (
                await session.execute(
                    select(models.AcquisitionRun).where(
                        models.AcquisitionRun.workspace_id == "first"
                    )
                )
            )
            .scalars()
            .all()
        )
        second_runs = (
            (
                await session.execute(
                    select(models.AcquisitionRun).where(
                        models.AcquisitionRun.workspace_id == "second"
                    )
                )
            )
            .scalars()
            .all()
        )
    assert {run.connector_name for run in first_runs} == {"wiki", "drive"}
    assert second_runs == []

    await migrate_legacy_snapshots(second, blobs, page_size=1)
    second_run = await _legacy_run(second, "wiki")
    records = await second.list_acquisition_records(second_run.id)
    first_records = await first.list_acquisition_records((await _legacy_run(first, "wiki")).id)
    assert len(records) == 1
    assert len(first_records) == 1
    assert records[0].acquired_source is not None
    assert first_records[0].acquired_source is not None
    assert records[0].acquired_source.content_hash != first_records[0].acquired_source.content_hash


@pytest.mark.contract
async def test_a_real_promoted_inventory_is_not_shadowed_by_a_legacy_manifest(
    engine: AsyncEngine, data_dir: Path
) -> None:
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    row, retained = await _legacy_document(store, blobs, "already-covered", b"covered")
    created = await store.create_acquisition_run("real-run", "wiki", scope_fingerprint="all")
    now = utcnow()
    claimed = await store.claim_acquisition_run(
        created.id, "worker", now=now, expires_at=now + LEASE_DURATION
    )
    assert claimed is not None
    await store.append_acquisition_record(
        claimed.id,
        0,
        AcquisitionSource(
            ref=DocRef(source_id=row.source_id, uri=row.uri),
            version_token=row.version_token,
            media_type=row.media_type,
        ),
        lease_owner="worker",
        lease_generation=claimed.lease_generation,
        now=utcnow(),
    )
    await store.complete_acquisition_enumeration(
        claimed.id,
        None,
        lease_owner="worker",
        lease_generation=claimed.lease_generation,
        now=utcnow(),
    )
    await store.transition_acquisition_record(
        claimed.id,
        row.source_id,
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.ACQUIRING,
        lease_owner="worker",
        lease_generation=claimed.lease_generation,
        now=utcnow(),
    )
    await store.transition_acquisition_record(
        claimed.id,
        row.source_id,
        AcquisitionRecordState.ACQUIRING,
        AcquisitionRecordState.ACQUIRED,
        lease_owner="worker",
        lease_generation=claimed.lease_generation,
        now=utcnow(),
        blob_ref=retained.hash,
        acquired_source=AcquiredSource(
            source_id=row.source_id,
            uri=row.uri,
            media_type=row.media_type,
            encoding="utf-8",
            text_content=False,
            content_hash=retained.hash,
            byte_length=len(b"covered"),
        ),
        fetched_version_token=row.version_token,
    )
    await store.complete_snapshot_acquisition(
        claimed.id,
        lease_owner="worker",
        lease_generation=claimed.lease_generation,
        now=utcnow(),
    )
    await store.promote_snapshot_and_commit_watermark(
        claimed.id,
        expected_scope_fingerprint="all",
        lease_owner="worker",
        lease_generation=claimed.lease_generation,
        now=utcnow(),
    )

    migrated = await migrate_legacy_snapshots(store, blobs)
    assert migrated.connectors == 0
    async with store.sessions() as session:
        legacy = (
            await session.execute(
                select(func.count())
                .select_from(models.AcquisitionRun)
                .where(models.AcquisitionRun.scope_inventory_complete.is_(False))
            )
        ).scalar_one()
    assert legacy == 0
    # A connector every document of which a promoted manifest already covers owes nothing, so
    # it is not "pending": no legacy run is ever created for it, and `doctor` must not report a
    # finished migration as waiting for a writer for ever.
    assert (await legacy_snapshot_status(store)).complete


@pytest.mark.contract
async def test_manifest_coverage_scans_matching_history_in_bounded_keyset_pages(
    engine: AsyncEngine, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from manicule.storage import legacy_snapshots  # noqa: PLC0415 - page-size test hook

    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    row, retained = await _legacy_document(store, blobs, "long-history", b"covered")
    run_ids = ["history-a", "history-b", "history-c"]
    for run_id in run_ids:
        await _promote_current_document(store, row, retained, run_id=run_id)
    async with store.sessions.begin() as session:
        await session.execute(
            update(models.AcquisitionRun)
            .where(models.AcquisitionRun.id.in_(run_ids[:2]))
            .values(membership_hash="invalid")
        )
    assert await store.verify_snapshot_manifest(run_ids[-1])

    page_lengths: list[int] = []
    cache_lengths: list[int] = []
    original_page = getattr(  # noqa: B009 - avoids a private-use type-check diagnostic
        legacy_snapshots, "_candidate_run_page"
    )
    original_remember = getattr(  # noqa: B009 - bounded-cache test hook
        legacy_snapshots, "_remember_manifest_verification"
    )

    async def tracked_page(
        store_arg: SqliteDocStore,
        connector_arg: str,
        *,
        after_run_id: str | None,
        page_size: int,
    ) -> list[str]:
        page = await original_page(
            store_arg,
            connector_arg,
            after_run_id=after_run_id,
            page_size=page_size,
        )
        page_lengths.append(len(page))
        return page

    def tracked_remember(cache: OrderedDict[str, bool], run_id: str, verified: bool) -> None:
        original_remember(cache, run_id, verified)
        cache_lengths.append(len(cache))

    monkeypatch.setattr(legacy_snapshots, "MANIFEST_CANDIDATE_PAGE_SIZE", 2)
    monkeypatch.setattr(legacy_snapshots, "MANIFEST_VERIFICATION_CACHE_SIZE", 2)
    monkeypatch.setattr(legacy_snapshots, "_candidate_run_page", tracked_page)
    monkeypatch.setattr(legacy_snapshots, "_remember_manifest_verification", tracked_remember)
    migrated = await migrate_legacy_snapshots(store, blobs)

    assert migrated.connectors == 0
    assert page_lengths == [2, 1]
    assert cache_lengths == [1, 2, 2]


@pytest.mark.contract
async def test_a_superseded_promoted_manifest_does_not_cover_legacy_ownership(
    engine: AsyncEngine, data_dir: Path
) -> None:
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    row, retained = await _legacy_document(store, blobs, "superseded", b"still needs ownership")
    run_id = "superseded-real-run"
    await _promote_current_document(store, row, retained, run_id=run_id)
    assert await store.verify_snapshot_manifest(run_id)

    async with store.sessions.begin() as session:
        await session.execute(
            update(models.AcquisitionRun)
            .where(models.AcquisitionRun.id == run_id)
            .values(superseded_at=utcnow())
        )

    # A superseded run can still have a valid evidence digest, but cleanup may delete it.
    assert await store.verify_snapshot_manifest(run_id)
    migrated = await migrate_legacy_snapshots(store, blobs)

    assert (migrated.connectors, migrated.retained, migrated.promoted) == (1, 1, 1)
    legacy = await _legacy_run(store, "wiki")
    assert legacy.id != run_id
    assert await store.verify_snapshot_manifest(legacy.id)


@pytest.mark.contract
async def test_an_old_promoted_version_does_not_cover_the_current_retained_original(
    engine: AsyncEngine, data_dir: Path
) -> None:
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    old_row, old_blob = await _legacy_document(store, blobs, "changed", b"old bytes")
    await _promote_current_document(store, old_row, old_blob, run_id="old-real-run")

    current_row, current_blob = await _legacy_document(
        store,
        blobs,
        "changed",
        b"new bytes",
        version_token="version-changed-new",  # noqa: S106 - source revision, not a credential
    )
    assert current_blob.hash != old_blob.hash
    migrated = await migrate_legacy_snapshots(store, blobs)

    assert (migrated.retained, migrated.promoted) == (1, 1)
    records = await store.list_acquisition_records((await _legacy_run(store, "wiki")).id)
    assert len(records) == 1
    assert records[0].blob_ref == current_blob.hash
    assert records[0].fetched_version_token == current_row.version_token


@pytest.mark.contract
async def test_retained_documents_attach_ownership_to_a_connector_tombstone(
    engine: AsyncEngine, data_dir: Path
) -> None:
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    await _legacy_document(store, blobs, "survivor", b"survives connector deletion")
    seed = await store.create_acquisition_run("pre-delete-run", "wiki")
    async with store.sessions.begin() as session:
        await session.execute(
            update(models.Connector)
            .where(models.Connector.id == seed.connector_id)
            .values(deleted_at=utcnow())
        )

    migrated = await migrate_legacy_snapshots(store, blobs)

    assert (migrated.retained, migrated.promoted) == (1, 1)
    run = await _legacy_run(store, "wiki")
    assert run.connector_id == seed.connector_id
    async with store.sessions() as session:
        tombstone = await session.get(models.Connector, seed.connector_id)
    assert tombstone is not None
    assert tombstone.deleted_at is not None


@pytest.mark.contract
async def test_a_leased_run_remains_discoverable_after_its_document_disappears(
    engine: AsyncEngine, data_dir: Path
) -> None:
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    row, _ = await _legacy_document(store, blobs, "leased", b"owned only after resume")
    run_id = legacy_snapshot_run_id(store.workspace_id, "wiki")
    run = await store.create_acquisition_run(
        run_id,
        "wiki",
        source_scope=LEGACY_SCOPE,
        scope_fingerprint=legacy_scope_fingerprint(store.workspace_id, "wiki"),
        scope_inventory_complete=False,
        promotion_policy=SnapshotPromotionPolicy.ALLOW_OMISSIONS,
    )
    now = utcnow()
    claimed = await store.claim_acquisition_run(
        run.id, "dead-process", now=now, expires_at=now + timedelta(minutes=5)
    )
    assert claimed is not None
    deferred = await migrate_legacy_snapshots(store, blobs)
    assert deferred.deferred == 1

    await store.delete_document(row.id)
    await store.release_acquisition_lease(
        run.id, "dead-process", claimed.lease_generation, now=utcnow()
    )
    resumed = await migrate_legacy_snapshots(store, blobs)

    assert (resumed.connectors, resumed.resumed, resumed.missing, resumed.promoted) == (1, 1, 0, 1)
    settled = await store.get_acquisition_run(run.id)
    assert settled is not None
    assert settled.state is AcquisitionRunState.SETTLED


@pytest.mark.contract
async def test_slow_validation_is_kept_alive_by_an_independent_lease_heartbeat(
    engine: AsyncEngine,
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from manicule.storage import legacy_snapshots  # noqa: PLC0415

    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    await _legacy_document(store, blobs, "slow", b"slow but still owned")

    # **Slow the read where the read actually happens.** This used to patch `Path.read_bytes`,
    # which was right when it was written and stopped being right in #219 (c08122d8), where
    # `BlobStore` moved to `os.open`/`os.fdopen` descriptors. Nothing failed: the patch simply
    # stopped matching, no validation was ever slowed, the heartbeat was never exercised, and
    # the test passed for nothing across every release since. Sabotaging the heartbeat to sleep
    # ten times the lease instead of renewing still left it green, in 0.4s.
    #
    # `_read_blob` is the seam because it *is* the blocking filesystem read — `get` hands it to
    # `asyncio.to_thread` precisely to keep that latency off the event loop, which is the same
    # property this test depends on: the delay must occupy a worker thread and leave the loop
    # free for the heartbeat. A `time.sleep` on the loop would prove nothing except that a
    # blocked loop cannot renew a lease.
    #
    # It patches every call rather than matching one path. Path matching is what rotted the
    # first time, and it was fragile even before #219: `get` resolves through
    # `_authoritative_path`, which returns an evidence pin when one exists and the sharded path
    # otherwise, so `path_for` was only ever one of two right answers.
    #
    # This migration makes exactly one blob read today — measured, not assumed — so "every call"
    # is no broader than "the validation read". A second read appearing later would be slowed
    # too, which costs runtime and changes nothing this test asserts. So the guard below checks
    # that a read was intercepted *at all*, which is the property the test depends on, rather
    # than pinning a count that would fail on an unrelated change and prove nothing here.
    #
    # The ratios carry the meaning; the absolute scale only has to survive a loaded CI runner.
    # Validation outlasts one whole lease, and the heartbeat renews at LEASE_DURATION/3, so a
    # correct implementation renews at least twice during the read and a broken one loses the
    # lease.
    #
    # **The slack per renewal is `lease - lease/3`, and that is the number that flakes.** The
    # scale was 60 ms, then 600 ms, which left 400 ms: enough on a quiet runner, and not on the
    # two-core one where this shard runs `-n auto --cov` beside tests that take 55 and 120
    # seconds. It failed there once (run 39810189119, shard 3, a pull request that changed no
    # code) with the heartbeat's renewal reporting the lease already gone. The cause was not
    # reproduced — sixteen cores at three times oversubscription never lost it — so this widens
    # the slack rather than claiming to have found a stall. Three seconds leaves two.
    #
    # **The read ends on what it is waiting for, not on a clock.** It used to sleep for twice the
    # lease. That is the cost of a test like this, and it was paid whether or not the renewals
    # happened. The read now waits until the heartbeat has renewed twice *and* a full lease and a
    # quarter have passed, which is the assertion: it outlasted the lease and the heartbeat kept
    # it. The long timeout is only so that a heartbeat that never renews fails the test by losing
    # the lease rather than hanging the suite.
    lease = timedelta(seconds=3)
    outlast = lease.total_seconds() * 1.25
    renewals_required = 2

    reads: list[Path] = []
    renewed = threading.Event()
    renewals = 0
    # Reaching a private static method is the point: it is the seam where the blocking read
    # happens, and a public wrapper would not be one.
    original_read_blob = BlobStore._read_blob  # pyright: ignore[reportPrivateUsage]
    original_renew = store.renew_acquisition_lease
    busy_injected = False

    def slow_read_blob(path: Path, compression: str) -> bytes:
        reads.append(path)
        started = time.monotonic()
        renewed.wait(timeout=lease.total_seconds() * 4)
        remaining = outlast - (time.monotonic() - started)
        if remaining > 0:
            time.sleep(remaining)
        return original_read_blob(path, compression)

    async def transient_heartbeat_busy(
        run_id: str,
        owner: str,
        generation: int,
        *,
        now: datetime,
        expires_at: datetime,
    ) -> bool:
        nonlocal busy_injected, renewals
        task = asyncio.current_task()
        is_heartbeat = task is not None and task.get_name().endswith("-lease-heartbeat")
        if is_heartbeat and not busy_injected:
            busy_injected = True
            raise StorageBusyError
        result = await original_renew(
            run_id,
            owner,
            generation,
            now=now,
            expires_at=expires_at,
        )
        if is_heartbeat and result:
            renewals += 1
            if renewals >= renewals_required:
                renewed.set()
        return result

    monkeypatch.setattr(legacy_snapshots, "LEASE_DURATION", lease)
    monkeypatch.setattr(BlobStore, "_read_blob", staticmethod(slow_read_blob))
    monkeypatch.setattr(store, "renew_acquisition_lease", transient_heartbeat_busy)
    migrated = await migrate_legacy_snapshots(store, blobs)

    # **The guard against this test going quiet again.** Everything below passes whether or not
    # validation was slow, so without this the suite cannot tell "the heartbeat held the lease"
    # from "no read was ever delayed". That distinction is the entire test.
    assert reads, (
        "no blob read was intercepted, so validation was never slowed and the lease heartbeat "
        "was not exercised — this test is asserting nothing. BlobStore's read path has moved "
        "again; re-point the patch at it rather than deleting this assertion."
    )
    assert busy_injected, "the heartbeat contention fault was never exercised"
    assert renewals >= renewals_required, (
        f"the heartbeat renewed {renewals} times during a read that outlasted the lease; "
        f"{renewals_required} are what LEASE_DURATION/3 promises"
    )
    assert (migrated.retained, migrated.promoted, migrated.deferred) == (1, 1, 0)
    assert await store.verify_snapshot_manifest((await _legacy_run(store, "wiki")).id)


@pytest.mark.contract
async def test_pre_journal_schema_upgrades_then_gains_legacy_snapshot_ownership(
    data_dir: Path,
) -> None:
    """A document retained before the journal existed gains ownership after the upgrade.

    The row is seeded in **SQL** rather than through ``SqliteDocStore``, unlike every other test
    in this file, and the pinned revision is why: the ORM's mapping is the current one, so a
    column added to ``documents`` after ``6e31b7d592ac`` is in the ``SELECT`` it emits and in no
    row it is reading. Writing it after the upgrade instead would not be a pre-journal document,
    which is the whole subject.
    """
    engine = create_engine(data_dir)
    try:
        await upgrade(engine, revision="6e31b7d592ac")
        old_store = SqliteDocStore(engine)
        await old_store.ensure_workspace()
        blobs = BlobStore(engine, data_dir)
        await _pre_journal_document(engine, old_store, blobs, "pre-journal", b"survives upgrade")

        await upgrade(engine)
        upgraded = SqliteDocStore(engine)
        migrated = await migrate_legacy_snapshots(upgraded, blobs, page_size=1)
        assert (migrated.retained, migrated.promoted) == (1, 1)
        run = await _legacy_run(upgraded, "wiki")
        assert run.scope_inventory_complete is False
        assert await upgraded.verify_snapshot_manifest(run.id)
    finally:
        await engine.dispose()


# --- The page-at-a-time sweep ----------------------------------------------------------------


@asynccontextmanager
async def _database(
    tmp_path: Path, migrated_template: Path, name: str
) -> AsyncGenerator[tuple[AsyncEngine, SqliteDocStore, BlobStore]]:
    """A fresh migrated database, so one corpus can be migrated under several page sizes."""
    directory = tmp_path / name
    prepare_data_dir(directory)
    shutil.copy2(migrated_template, database_path(directory))
    built = create_engine(directory)
    try:
        made = SqliteDocStore(built)
        await made.ensure_workspace()
        yield built, made, BlobStore(built, directory)
    finally:
        await built.dispose()


async def _recount(store: SqliteDocStore, run_id: str) -> dict[str, int]:
    """The run aggregates recomputed from its records, independent of the stored counters."""
    records = await store.list_acquisition_records(run_id, limit=10_000)
    in_acquired_family = {
        AcquisitionRecordState.ACQUIRED,
        AcquisitionRecordState.INDEXING,
        AcquisitionRecordState.SETTLED,
    }
    return {
        "acquired_count": sum(record.state in in_acquired_family for record in records),
        "indexed_count": sum(
            record.state is AcquisitionRecordState.SETTLED and record.blob_ref is not None
            for record in records
        ),
        "unchanged_count": sum(
            record.state is AcquisitionRecordState.UNCHANGED for record in records
        ),
        "reused_count": sum(
            record.snapshot_outcome is SnapshotItemOutcome.REUSED for record in records
        ),
        "retry_count": sum(record.state is AcquisitionRecordState.RETRY for record in records),
    }


async def _connector_outcome(store: SqliteDocStore, connector: str) -> dict[str, object]:
    run = await _legacy_run(store, connector)
    records = await store.list_acquisition_records(run.id, limit=10_000)
    recount = await _recount(store, run.id)
    stored = {name: getattr(run, name) for name in recount}
    assert stored == recount, "stored aggregates must equal a recount from the records"
    return {
        "state": run.state,
        "promoted": run.promoted_at is not None,
        "verified": await store.verify_snapshot_manifest(run.id),
        "counters": stored,
        "acquired_blob_bytes": run.acquired_blob_bytes,
        "records": [
            (
                record.sequence,
                record.source.source_id,
                record.state,
                record.snapshot_outcome,
                record.blob_ref,
                record.attempts,
            )
            for record in records
        ],
    }


@pytest.mark.contract
@pytest.mark.parametrize("page_size", [1, 3])
async def test_a_small_page_size_migrates_exactly_what_one_big_page_does(
    tmp_path: Path, migrated_template: Path, page_size: int
) -> None:
    """Paging only bounds memory and writer time; it must never change the manifest."""
    layout = {"wiki": 4, "drive": 3}
    outcomes: dict[int, tuple[LegacySnapshotMigration, dict[str, dict[str, object]]]] = {}
    for size in (page_size, 1000):
        async with _database(tmp_path, migrated_template, f"page-{size}") as (_, store, blobs):
            for connector, total in layout.items():
                for index in range(total):
                    await _legacy_document(
                        store,
                        blobs,
                        f"{connector}-{index:02d}",
                        f"{connector} body {index}".encode(),
                        source=connector,
                    )
            result = await migrate_legacy_snapshots(store, blobs, page_size=size)
            outcomes[size] = (
                result,
                {connector: await _connector_outcome(store, connector) for connector in layout},
            )

    small_result, small = outcomes[page_size]
    big_result, big = outcomes[1000]
    assert small_result == big_result
    assert (big_result.connectors, big_result.retained, big_result.promoted) == (2, 7, 2)
    assert (big_result.missing, big_result.corrupt) == (0, 0)
    assert small == big
    for connector, total in layout.items():
        assert big[connector]["state"] is AcquisitionRunState.SETTLED
        assert big[connector]["verified"] is True
        assert big[connector]["counters"] == {
            "acquired_count": total,
            "indexed_count": total,
            "unchanged_count": 0,
            "reused_count": 0,
            "retry_count": 0,
        }


@pytest.mark.contract
async def test_missing_and_corrupt_originals_among_many_are_counted_exactly(
    engine: AsyncEngine, data_dir: Path
) -> None:
    """Failures found inside a batch are tallied per kind and park only their own records."""
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    expected: dict[str, AcquisitionFailureCode | None] = {}
    for index in range(12):
        source_id = f"doc-{index:02d}"
        _, retained = await _legacy_document(
            store, blobs, source_id, f"original number {index}".encode()
        )
        if index % 5 == 1:  # 1, 6, 11
            blobs.path_for(retained.hash).unlink()
            expected[source_id] = AcquisitionFailureCode.MISSING_BODY
        elif index % 5 == 3:  # 3, 8
            blobs.path_for(retained.hash).write_bytes(b"not the original")
            expected[source_id] = AcquisitionFailureCode.CORRUPT_BODY
        else:
            expected[source_id] = None

    result = await migrate_legacy_snapshots(store, blobs, page_size=4)

    assert (result.retained, result.missing, result.corrupt) == (7, 3, 2)
    assert (result.connectors, result.promoted) == (1, 1)
    run = await _legacy_run(store, "wiki")
    assert run.state is AcquisitionRunState.SETTLED
    assert run.omission_reasons == {"missing_body": 3, "corrupt_body": 2}
    records = await store.list_acquisition_records(run.id, limit=100)
    assert [record.source.source_id for record in records] == sorted(expected)
    assert [record.sequence for record in records] == list(range(12))
    for record in records:
        failure = expected[record.source.source_id]
        if failure is None:
            assert record.state is AcquisitionRecordState.SETTLED
            assert record.snapshot_outcome is SnapshotItemOutcome.RETAINED
            assert record.blob_ref is not None
        else:
            # The failing records never reach ACQUIRED, so they cannot be settled as retained.
            assert record.state is not AcquisitionRecordState.SETTLED
            assert record.snapshot_outcome is SnapshotItemOutcome.OMITTED
            assert record.snapshot_diagnostic is not None
            assert record.snapshot_diagnostic.code is failure
    assert await store.verify_snapshot_manifest(run.id)


class _RecordingLease:
    """A per-connector lease factory that records when each connector's lease is held."""

    def __init__(self) -> None:
        self.entered: list[str] = []
        self.exited: list[str] = []
        self.held: str | None = None

    def __call__(self, connector: str) -> _RecordedLease:
        return _RecordedLease(self, connector)


class _RecordedLease:
    def __init__(self, owner: _RecordingLease, connector: str) -> None:
        self._owner = owner
        self._connector = connector

    async def __aenter__(self) -> None:
        assert self._owner.held is None, "leases are never held concurrently"
        self._owner.held = self._connector
        self._owner.entered.append(self._connector)

    async def __aexit__(self, *exc_info: object) -> None:
        self._owner.held = None
        self._owner.exited.append(self._connector)


async def _two_connector_corpus(store: SqliteDocStore, blobs: BlobStore) -> dict[str, str]:
    """Two connectors, three documents each; returns blob hash -> owning connector."""
    owners: dict[str, str] = {}
    for connector in ("wiki", "drive"):
        for index in range(3):
            _, retained = await _legacy_document(
                store,
                blobs,
                f"{connector}-{index}",
                f"{connector} {index}".encode(),
                source=connector,
            )
            owners[retained.hash] = connector
    return owners


@pytest.mark.contract
async def test_the_lease_is_held_around_each_connectors_sweep(
    engine: AsyncEngine, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sync of the same connector must wait for the whole sweep, and only for its own."""
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    owners = await _two_connector_corpus(store, blobs)
    lease = _RecordingLease()
    get = blobs.get
    reads: list[str | None] = []

    async def guarded_get(ref: str) -> bytes | None:
        reads.append(lease.held)
        assert lease.held == owners[ref], "a connector's originals are read under its own lease"
        return await get(ref)

    monkeypatch.setattr(blobs, "get", guarded_get)

    result = await migrate_legacy_snapshots(store, blobs, lease=lease)

    assert (result.connectors, result.retained) == (2, 6)
    assert lease.entered == ["drive", "wiki"]
    assert lease.exited == ["drive", "wiki"]
    assert lease.held is None
    assert sorted(str(held) for held in reads) == ["drive"] * 3 + ["wiki"] * 3


@pytest.mark.contract
async def test_the_lease_is_released_when_the_sweep_raises(
    engine: AsyncEngine, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed sweep must not leave the connector's sync locked out."""
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    await _two_connector_corpus(store, blobs)
    lease = _RecordingLease()

    async def broken(ref: str) -> bytes | None:
        del ref
        raise RuntimeError("synthetic disk failure")

    monkeypatch.setattr(blobs, "get", broken)

    with pytest.raises(RuntimeError, match="synthetic disk failure"):
        await migrate_legacy_snapshots(store, blobs, lease=lease)

    # The first connector failed, so the second was never entered, and the first was exited.
    assert lease.entered == ["drive"]
    assert lease.exited == ["drive"]
    assert lease.held is None


async def test_an_isolated_failure_costs_only_its_connector(
    engine: AsyncEngine, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry that starts in the same order must get past a connector that always fails."""
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    await _two_connector_corpus(store, blobs)
    lease = _RecordingLease()
    get = blobs.get

    async def broken_for_drive(ref: str) -> bytes | None:
        if lease.held == "drive":
            raise RuntimeError("synthetic disk failure at /private/path")
        return await get(ref)

    monkeypatch.setattr(blobs, "get", broken_for_drive)

    migrated = await migrate_legacy_snapshots(store, blobs, lease=lease, isolate_failures=True)

    assert (migrated.failed, migrated.failure_types) == (1, ("RuntimeError",))
    assert (migrated.promoted, migrated.retained) == (1, 3)
    assert lease.entered == ["drive", "wiki"]
    assert lease.held is None
    wiki = await _legacy_run(store, "wiki")
    assert wiki.state is AcquisitionRunState.SETTLED
    still_pending = await legacy_snapshot_status(store)
    assert not still_pending.complete, "the failed connector is still owed, not forgotten"


@pytest.mark.contract
@pytest.mark.parametrize(
    ("page_size", "fail_on_read"),
    [(100, 4), (2, 5)],
    ids=["all-journaled-before-any-transition", "first-pages-already-acquired"],
)
async def test_a_crash_between_batches_resumes_every_document_exactly_once(
    engine: AsyncEngine,
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    page_size: int,
    fail_on_read: int,
) -> None:
    """Records journaled before a crash are picked up again, never duplicated or skipped."""
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    for index in range(6):
        await _legacy_document(store, blobs, f"doc-{index}", f"body {index}".encode())
    get = blobs.get
    reads = 0

    async def failing(ref: str) -> bytes | None:
        nonlocal reads
        reads += 1
        if reads == fail_on_read:
            raise RuntimeError("synthetic crash")
        return await get(ref)

    monkeypatch.setattr(blobs, "get", failing)
    with pytest.raises(RuntimeError, match="synthetic crash"):
        await migrate_legacy_snapshots(store, blobs, page_size=page_size)
    monkeypatch.setattr(blobs, "get", get)

    interrupted = await _legacy_run(store, "wiki")
    assert interrupted.state is AcquisitionRunState.ENUMERATING
    assert interrupted.lease_owner is None, "the crashed sweep released its lease"
    journaled = await store.list_acquisition_records(interrupted.id, limit=100)
    assert journaled, "the crash left journaled work to resume"
    assert any(record.state is AcquisitionRecordState.DISCOVERED for record in journaled)

    resumed = await migrate_legacy_snapshots(store, blobs, page_size=page_size)

    assert resumed.resumed == 1
    run = await _legacy_run(store, "wiki")
    assert run.state is AcquisitionRunState.SETTLED
    records = await store.list_acquisition_records(run.id, limit=100)
    assert [record.sequence for record in records] == list(range(6))
    assert [record.source.source_id for record in records] == [f"doc-{i}" for i in range(6)]
    assert {record.state for record in records} == {AcquisitionRecordState.SETTLED}
    assert await store.verify_snapshot_manifest(run.id)
    assert (await _connector_outcome(store, "wiki"))["counters"] == {
        "acquired_count": 6,
        "indexed_count": 6,
        "unchanged_count": 0,
        "reused_count": 0,
        "retry_count": 0,
    }


@pytest.mark.contract
async def test_status_tracks_pending_running_and_journaled_progress(
    engine: AsyncEngine, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Status is read from durable rows, so any process sees what the migrating one is doing."""
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    for index in range(3):
        await _legacy_document(store, blobs, f"doc-{index}", f"body {index}".encode())

    before = await legacy_snapshot_status(store)
    assert (before.pending_connectors, before.running, before.journaled) == (1, False, 0)
    assert not before.complete

    complete_acquisition = store.complete_snapshot_acquisition
    during = None

    async def observe_then_crash(*args: object, **kwargs: object) -> AcquisitionRun:
        nonlocal during
        during = await legacy_snapshot_status(store)
        raise RuntimeError("synthetic crash after journaling")

    monkeypatch.setattr(store, "complete_snapshot_acquisition", observe_then_crash)
    with pytest.raises(RuntimeError, match="synthetic crash"):
        await migrate_legacy_snapshots(store, blobs)
    monkeypatch.setattr(store, "complete_snapshot_acquisition", complete_acquisition)

    assert during is not None
    assert (during.pending_connectors, during.running, during.journaled) == (1, True, 3)
    interrupted = await legacy_snapshot_status(store)
    assert (interrupted.pending_connectors, interrupted.running, interrupted.journaled) == (
        1,
        False,
        3,
    )
    assert not interrupted.complete

    await migrate_legacy_snapshots(store, blobs)
    after = await legacy_snapshot_status(store)
    assert (after.pending_connectors, after.running, after.journaled) == (0, False, 0)
    assert after.complete


@pytest.mark.contract
async def test_status_reports_running_only_while_a_lease_is_live(
    engine: AsyncEngine, data_dir: Path
) -> None:
    """A dead process's expired lease is a stalled migration, not a running one."""
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    await _legacy_document(store, blobs, "leased", b"owned only after resume")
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
    live = await store.claim_acquisition_run(
        run_id, "worker", now=now, expires_at=now + timedelta(minutes=5)
    )
    assert live is not None
    assert (await legacy_snapshot_status(store)).running

    await store.release_acquisition_lease(run_id, "worker", live.lease_generation, now=utcnow())
    assert not (await legacy_snapshot_status(store)).running

    past = utcnow() - timedelta(minutes=10)
    stalled = await store.claim_acquisition_run(
        run_id, "dead-process", now=past, expires_at=past + timedelta(minutes=5)
    )
    assert stalled is not None
    status = await legacy_snapshot_status(store)
    assert (status.pending_connectors, status.running) == (1, False)


@pytest.mark.contract
async def test_a_page_larger_than_one_discovery_batch_is_chunked_without_gaps(
    engine: AsyncEngine, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One page of uncovered documents may exceed what one journal append or one writer
    transaction may carry; the chunks must still be contiguous and lose nothing."""
    total = MAX_DISCOVERY_BATCH + 10
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    for index in range(total):
        await _legacy_document(store, blobs, f"doc-{index:04d}", f"b{index}".encode())

    appended: list[int] = []
    transitioned: list[int] = []
    append = store.append_acquisition_records
    transition = store.transition_acquisition_records

    async def tracked_append(
        run_id: str,
        sequence: int,
        sources: Sequence[AcquisitionSource],
        **kwargs: Any,
    ) -> Sequence[AcquisitionRecord]:
        appended.append(len(sources))
        return await append(run_id, sequence, sources, **kwargs)

    async def tracked_transition(
        run_id: str,
        edges: Sequence[RecordEdge],
        **kwargs: Any,
    ) -> Sequence[AcquisitionRecord]:
        transitioned.append(len(edges))
        return await transition(run_id, edges, **kwargs)

    monkeypatch.setattr(store, "append_acquisition_records", tracked_append)
    monkeypatch.setattr(store, "transition_acquisition_records", tracked_transition)

    result = await migrate_legacy_snapshots(store, blobs, page_size=total)

    assert (result.connectors, result.retained, result.promoted) == (1, total, 1)
    assert appended == [MAX_DISCOVERY_BATCH, 10]
    assert max(transitioned) <= MAX_TRANSITION_BATCH
    assert sum(transitioned) == 2 * total
    run = await _legacy_run(store, "wiki")
    assert run.state is AcquisitionRunState.SETTLED
    records = await store.list_acquisition_records(run.id, limit=total + 1)
    assert [record.sequence for record in records] == list(range(total))
    assert {record.state for record in records} == {AcquisitionRecordState.SETTLED}
    assert await store.verify_snapshot_manifest(run.id)
    assert await _recount(store, run.id) == {
        "acquired_count": total,
        "indexed_count": total,
        "unchanged_count": 0,
        "reused_count": 0,
        "retry_count": 0,
    }


@pytest.mark.contract
async def test_a_finished_migration_leaves_no_acquired_blob_capacity_pinned(
    engine: AsyncEngine, data_dir: Path
) -> None:
    """Admission compares the global backlog total with its limit, so a settled migration
    that still counts its originals would starve every later sync of capacity."""
    store = SqliteDocStore(engine)
    await store.ensure_workspace()
    blobs = BlobStore(engine, data_dir)
    for index in range(5):
        await _legacy_document(store, blobs, f"doc-{index}", f"body {index}".encode())

    await migrate_legacy_snapshots(store, blobs, page_size=2)

    async with store.sessions() as session:
        capacity = await session.scalar(
            text("SELECT acquired_blob_bytes FROM acquisition_backlog_capacity WHERE id = 1")
        )
        pinned = await session.scalar(text("SELECT count(*) FROM acquisition_blob_backlog"))
    assert (capacity, pinned) == (0, 0)
