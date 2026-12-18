"""The durable source-acquisition boundary against migrated SQLite."""

from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict

import pytest
from pydantic import ValidationError
from sqlalchemy import event, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import object_session

from manicule.core.acquisition import (
    AcquiredSource,
    AcquisitionDiagnostic,
    AcquisitionFailureCode,
    AcquisitionInventoryState,
    AcquisitionRecordState,
    AcquisitionRun,
    AcquisitionRunState,
    AcquisitionSource,
    AcquisitionStage,
    ManifestVerdicts,
    SnapshotCompleteness,
    SnapshotItemOutcome,
    SnapshotPromotionPolicy,
)
from manicule.core.content import Metadata, RawDocument
from manicule.core.errors import StorageBusyError, UnknownEntityError
from manicule.core.provenance import PROVENANCE_KEY
from manicule.core.sources import DiscoveredDoc, DocRef, Watermark
from manicule.ingest.capacity import CapacityRefusedError, CapacityResource
from manicule.storage import acquisition as acquisition_storage
from manicule.storage.acquisition import (
    MAX_TRANSITION_BATCH,
    AcquisitionConflictError,
    AcquisitionCoverageError,
    AcquisitionWatermarkConflictError,
    InvalidAcquisitionTransitionError,
    RecordEdge,
)
from manicule.storage.blobs import BlobStore, StoredBlob
from manicule.storage.docstore import SqliteDocStore
from manicule.storage.engine import create_engine, database_path, prepare_data_dir
from manicule.storage.migrator import current, downgrade, head_revision, upgrade
from tests.storage_helpers import make_document

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession


def _watermark(value: str) -> Watermark:
    return Watermark(value=value, observed_at=datetime(2026, 8, 15, tzinfo=UTC))


def _source(
    source_id: str = "page-1",
    *,
    uri: str | None = None,
    version_token: str = "v1",  # noqa: S107 - source revision, not a credential
) -> AcquisitionSource:
    discovered = DiscoveredDoc(
        ref=DocRef(
            source_id=source_id,
            uri=uri or f"https://example.test/pages/{source_id}",
            metadata={"opaque_id": source_id},
        ),
        version_token=version_token,
        title="A durable title",
        media_type="text/html",
        size_bytes=12,
        metadata={"space": "docs"},
    )
    return AcquisitionSource.from_discovered(
        discovered,
        source_modified_at=datetime(2026, 8, 15, 12, tzinfo=UTC),
        provenance={"source_kind": "synthetic"},
    )


def test_discovered_citation_provenance_is_copied_into_the_durable_manifest() -> None:
    provenance: Metadata = {
        "source": {"title": "Canonical title", "uri": "https://source.test/p/1"}
    }
    discovered = DiscoveredDoc(
        ref=DocRef(source_id="page-1", uri="https://cache.test/page-1"),
        version_token="v1",  # noqa: S106 - source revision, not a credential
        title="Local title",
        media_type="text/html",
        metadata={PROVENANCE_KEY: provenance},
    )

    source = AcquisitionSource.from_discovered(discovered)

    assert source.provenance == provenance
    assert source.metadata[PROVENANCE_KEY] == provenance


def _acquired(data: bytes, source_id: str = "page-1") -> AcquiredSource:
    return AcquiredSource.from_raw(
        RawDocument(
            source_id=source_id,
            uri=f"https://example.test/pages/{source_id}",
            media_type="text/html",
            content=data,
        )
    )


_NOW = datetime(2026, 8, 15, 13, tzinfo=UTC)


async def _retain_record(
    store: SqliteDocStore,
    engine: AsyncEngine,
    data_dir: Path,
    run: AcquisitionRun,
    *,
    source_id: str = "page-1",
    owner: str = "worker",
    version_token: str = "v1",  # noqa: S107 - source revision, not a credential
) -> str:
    body = f"retained {source_id}".encode()
    blob = await BlobStore(engine, data_dir).put(body, "text/html")
    assert isinstance(blob, StoredBlob)
    await store.transition_acquisition_record(
        run.id,
        source_id,
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.ACQUIRING,
        lease_owner=owner,
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_record(
        run.id,
        source_id,
        AcquisitionRecordState.ACQUIRING,
        AcquisitionRecordState.ACQUIRED,
        lease_owner=owner,
        lease_generation=run.lease_generation,
        now=_NOW,
        blob_ref=blob.hash,
        acquired_source=_acquired(body, source_id),
        fetched_version_token=version_token,
    )
    return blob.hash


async def _claimed_run(
    store: SqliteDocStore,
    run_id: str = "run",
    connector: str = "wiki",
    owner: str = "worker",
) -> AcquisitionRun:
    await store.create_acquisition_run(run_id, connector)
    claimed = await store.claim_acquisition_run(
        run_id, owner, now=_NOW, expires_at=_NOW + timedelta(minutes=1)
    )
    assert claimed is not None
    return claimed


async def test_append_is_durable_idempotent_and_run_scoped(store: SqliteDocStore) -> None:
    run = await _claimed_run(store, "run-1")
    first = await store.append_acquisition_record(
        run.id,
        0,
        _source(),
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    repeated = await store.append_acquisition_record(
        run.id,
        99,
        _source(),
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )

    assert first == repeated
    persisted = await store.get_acquisition_run(run.id)
    assert persisted is not None
    assert persisted.discovered_count == 1
    assert [record.source.source_id for record in await store.list_acquisition_records(run.id)] == [
        "page-1"
    ]

    with pytest.raises(AcquisitionConflictError, match="different data"):
        await store.append_acquisition_record(
            run.id,
            1,
            _source(uri="https://example.test/moved"),
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )


async def test_dependency_force_marks_an_admitted_record_without_rewriting_its_evidence(
    store: SqliteDocStore,
) -> None:
    """An include invalidation bypasses token skipping without losing the actual source token."""
    run = await _claimed_run(store, "dependency-force")
    appended = await store.append_acquisition_record(
        run.id,
        0,
        _source(version_token="v7"),  # noqa: S106 - a source revision, not a credential
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )

    forced = await store.mark_acquisition_force_fetch(
        run.id,
        appended.source.source_id,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )

    assert forced.source.force_fetch
    assert forced.source.version_token == "v7"  # noqa: S105 - source revision, not a credential
    assert forced.source.ref == appended.source.ref


async def test_batch_append_is_atomic_contiguous_and_replay_safe(store: SqliteDocStore) -> None:
    run = await _claimed_run(store, "batch-run")
    first_page = tuple(_source(f"page-{number}") for number in range(3))

    first = await store.append_acquisition_records(
        run.id,
        0,
        first_page,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    replay = await store.append_acquisition_records(
        run.id,
        3,
        (first_page[0], _source("page-3"), _source("page-3")),
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )

    assert [record.sequence for record in first] == [0, 1, 2]
    assert [record.sequence for record in replay] == [0, 3, 3]
    persisted = await store.get_acquisition_run(run.id)
    assert persisted is not None
    assert persisted.discovered_count == 4
    assert [
        record.sequence for record in await store.list_acquisition_records(run.id, limit=10)
    ] == [0, 1, 2, 3]


async def test_batch_replay_mismatches_are_typed_before_any_novel_insert(
    store: SqliteDocStore,
) -> None:
    """Both replay paths validate stored source data before returning or appending."""
    run = await _claimed_run(store, "batch-mismatch")
    existing = (_source("page-a"), _source("page-b"))
    await store.append_acquisition_records(
        run.id,
        0,
        existing,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    changed = _source("page-a", uri="https://example.test/moved")

    with pytest.raises(AcquisitionConflictError, match="different data"):
        await store.append_acquisition_records(
            run.id,
            2,
            (changed, existing[1]),
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
    with pytest.raises(AcquisitionConflictError, match="different data"):
        await store.append_acquisition_records(
            run.id,
            2,
            (changed, _source("page-c")),
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )

    persisted = await store.get_acquisition_run(run.id)
    assert persisted is not None
    assert persisted.discovered_count == 2
    assert [record.source.source_id for record in await store.list_acquisition_records(run.id)] == [
        "page-a",
        "page-b",
    ]


async def test_batch_conflict_and_capacity_refusal_acknowledge_no_partial_page(
    engine: AsyncEngine,
) -> None:
    limited = SqliteDocStore(engine, max_journal_records=2)
    await limited.ensure_workspace()
    run = await _claimed_run(limited, "batch-refusal")

    with pytest.raises(CapacityRefusedError) as refused:
        await limited.append_acquisition_records(
            run.id,
            0,
            tuple(_source(f"page-{number}") for number in range(3)),
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
    assert refused.value.diagnostic.resource is CapacityResource.JOURNAL_RECORDS
    assert refused.value.diagnostic.requested == 3
    persisted = await limited.get_acquisition_run(run.id)
    assert persisted is not None
    assert persisted.discovered_count == 0
    assert await limited.list_acquisition_records(run.id) == []

    conflicting = _source("same", uri="https://example.test/changed")
    with pytest.raises(AcquisitionConflictError, match="different data"):
        await limited.append_acquisition_records(
            run.id,
            0,
            (_source("same"), conflicting),
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
    assert await limited.list_acquisition_records(run.id) == []


async def test_records_page_forward_by_sequence_without_loading_the_run(
    store: SqliteDocStore,
) -> None:
    run = await _claimed_run(store)
    for sequence in range(5):
        await store.append_acquisition_record(
            run.id,
            sequence,
            _source(f"page-{sequence}"),
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )

    first = await store.list_acquisition_records(run.id, limit=2)
    second = await store.list_acquisition_records(
        run.id, after_sequence=first[-1].sequence, limit=2
    )
    third = await store.list_acquisition_records(
        run.id, after_sequence=second[-1].sequence, limit=2
    )

    assert [[record.sequence for record in page] for page in (first, second, third)] == [
        [0, 1],
        [2, 3],
        [4],
    ]


async def test_large_manifest_hash_and_iterator_each_use_one_bounded_select(
    store: SqliteDocStore,
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = await store.create_acquisition_run(
        "large-streamed-manifest",
        "wiki",
        source_scope="space:large",
        scope_fingerprint="large",
        promotion_policy=SnapshotPromotionPolicy.ALLOW_OMISSIONS,
    )
    run = await store.claim_acquisition_run(
        created.id, "worker", now=_NOW, expires_at=_NOW + timedelta(minutes=5)
    )
    assert run is not None
    count = 64
    diagnostic = AcquisitionDiagnostic(
        stage=AcquisitionStage.ACQUISITION,
        code=AcquisitionFailureCode.AUTHENTICATION,
    )
    for sequence in range(count):
        source_id = f"page-{sequence:04d}"
        await store.append_acquisition_record(
            run.id,
            sequence,
            _source(source_id),
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.transition_acquisition_record(
            run.id,
            source_id,
            AcquisitionRecordState.DISCOVERED,
            AcquisitionRecordState.RETRY,
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
            diagnostic=diagnostic,
        )
    await store.complete_acquisition_enumeration(
        run.id,
        _watermark("large"),
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    await store.complete_snapshot_acquisition(
        run.id,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    await store.promote_snapshot_and_commit_watermark(
        run.id,
        expected_scope_fingerprint="large",
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )

    record_selects = 0

    def count_record_selects(*args: object) -> None:
        nonlocal record_selects
        statement = args[2]
        if (
            isinstance(statement, str)
            and statement.lstrip().upper().startswith("SELECT")
            and "FROM acquisition_records" in statement
        ):
            record_selects += 1

    original_member = acquisition_storage._manifest_member  # pyright: ignore[reportPrivateUsage]

    def assert_one_resident_record(row: object) -> dict[str, object]:
        session = object_session(row)
        assert session is not None
        resident = sum(
            isinstance(value, acquisition_storage.models.AcquisitionRecord)
            for value in session.identity_map.values()
        )
        assert resident == 1
        return original_member(row)  # type: ignore[arg-type]

    monkeypatch.setattr(acquisition_storage, "_manifest_member", assert_one_resident_record)
    event.listen(engine.sync_engine, "before_cursor_execute", count_record_selects)
    try:
        assert await store.verify_snapshot_manifest(run.id)
        assert record_selects == 1
        record_selects = 0
        sequences = [record.sequence async for record in store.iter_acquisition_records(run.id)]
        assert sequences == list(range(count))
        assert record_selects == 1
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", count_record_selects)


async def test_concurrent_journal_reservations_cannot_exceed_the_record_limit(
    engine: AsyncEngine,
) -> None:
    limited = SqliteDocStore(engine, max_journal_records=1)
    await limited.ensure_workspace()
    run = await _claimed_run(limited)

    outcomes = await asyncio.gather(
        *(
            limited.append_acquisition_record(
                run.id,
                sequence,
                _source(f"page-{sequence}"),
                lease_owner="worker",
                lease_generation=run.lease_generation,
                now=_NOW,
            )
            for sequence in range(2)
        ),
        return_exceptions=True,
    )

    assert sum(not isinstance(outcome, BaseException) for outcome in outcomes) == 1
    refused = [outcome for outcome in outcomes if isinstance(outcome, CapacityRefusedError)]
    assert len(refused) == 1
    assert refused[0].diagnostic.resource is CapacityResource.JOURNAL_RECORDS
    persisted = await limited.get_acquisition_run(run.id)
    assert persisted is not None
    assert persisted.discovered_count == 1
    assert len(await limited.list_acquisition_records(run.id)) == 1


async def test_metadata_refusal_acknowledges_nothing_and_exposes_only_aggregates(
    engine: AsyncEngine,
) -> None:
    limited = SqliteDocStore(engine, max_journal_metadata_bytes=1)
    await limited.ensure_workspace()
    run = await _claimed_run(limited)
    private_title = "private roadmap cinder"
    private_url = "https://example.test/page?token=fake-secret-cinder"
    source = _source(uri=private_url).model_copy(update={"title": private_title})

    with pytest.raises(CapacityRefusedError) as caught:
        await limited.append_acquisition_record(
            run.id,
            0,
            source,
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
    rendered = f"{caught.value!s}\n{caught.value!r}\n{caught.value.diagnostic.as_metadata()!r}"
    assert private_title not in rendered
    assert private_url not in rendered
    assert "fake-secret-cinder" not in rendered
    assert caught.value.diagnostic.resource is CapacityResource.JOURNAL_METADATA_BYTES
    persisted = await limited.get_acquisition_run(run.id)
    assert persisted is not None
    assert persisted.discovered_count == 0
    assert persisted.metadata_bytes == 0
    assert await limited.list_acquisition_records(run.id) == []


async def test_journal_disk_headroom_refuses_before_acknowledgment(
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limited = SqliteDocStore(engine, min_disk_headroom_bytes=8)
    await limited.ensure_workspace()
    run = await _claimed_run(limited)

    def nearly_full(path: object) -> SimpleNamespace:
        del path
        return SimpleNamespace(total=100, used=90, free=10)

    monkeypatch.setattr("manicule.storage.acquisition.shutil.disk_usage", nearly_full)

    with pytest.raises(CapacityRefusedError) as caught:
        await limited.append_acquisition_record(
            run.id,
            0,
            _source(),
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )

    assert caught.value.diagnostic.resource is CapacityResource.DISK_HEADROOM_BYTES
    persisted = await limited.get_acquisition_run(run.id)
    assert persisted is not None
    assert persisted.discovered_count == 0
    assert await limited.list_acquisition_records(run.id) == []


async def test_below_floor_recovery_and_idempotency_can_shrink_or_settle_backlog(
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limited = SqliteDocStore(engine, min_disk_headroom_bytes=8)
    await limited.ensure_workspace()
    lease = await _claimed_run(limited)
    source = _source()
    record = await limited.append_acquisition_record(
        lease.id,
        0,
        source,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )

    def below_floor(path: object) -> SimpleNamespace:
        del path
        return SimpleNamespace(total=100, used=99, free=1)

    monkeypatch.setattr("manicule.storage.acquisition.shutil.disk_usage", below_floor)

    assert await limited.create_acquisition_run(lease.id, "wiki")
    assert (
        await limited.append_acquisition_record(
            lease.id,
            0,
            source,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )
    ) == record
    assert await limited.renew_acquisition_lease(
        lease.id,
        "worker",
        lease.lease_generation,
        now=_NOW,
        expires_at=_NOW + timedelta(minutes=2),
    )
    await limited.complete_acquisition_enumeration(
        lease.id,
        _watermark("settled-below-floor"),
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    await limited.transition_acquisition_record(
        lease.id,
        "page-1",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.UNCHANGED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    assert await limited.commit_acquisition_watermark(
        lease.id,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    settled = await limited.transition_acquisition_run(
        lease.id,
        AcquisitionRunState.ACQUIRING,
        AcquisitionRunState.SETTLED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    assert settled.state is AcquisitionRunState.SETTLED


@pytest.mark.parametrize("force_locked_recheck", [False, True])
async def test_exact_snapshot_run_identity_is_idempotent_before_headroom(
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    *,
    force_locked_recheck: bool,
) -> None:
    store = SqliteDocStore(engine, min_disk_headroom_bytes=8)
    await store.ensure_workspace()
    created = await store.create_acquisition_run(
        "snapshot-identity",
        "wiki",
        source_scope="space:ENG",
        scope_fingerprint="scope-eng-v1",
        promotion_policy=SnapshotPromotionPolicy.ALLOW_OMISSIONS,
    )

    if force_locked_recheck:

        async def miss_fast_path(session: AsyncSession, run_id: str) -> AcquisitionRun | None:
            del session, run_id
            return None

        monkeypatch.setattr(store, "_run_row", miss_fast_path)

    def unexpected_headroom(path: object) -> SimpleNamespace:
        del path
        raise AssertionError("an exact idempotent identity must not perform a growth check")

    monkeypatch.setattr("manicule.storage.acquisition.shutil.disk_usage", unexpected_headroom)

    repeated = await store.create_acquisition_run(
        created.id,
        "wiki",
        source_scope="space:ENG",
        scope_fingerprint="scope-eng-v1",
        promotion_policy=SnapshotPromotionPolicy.ALLOW_OMISSIONS,
    )

    assert repeated == created


@pytest.mark.parametrize("force_locked_recheck", [False, True])
@pytest.mark.parametrize(
    ("source_scope", "scope_fingerprint", "promotion_policy"),
    [
        ("space:OTHER", "scope-eng-v1", SnapshotPromotionPolicy.ALLOW_OMISSIONS),
        ("space:ENG", "scope-other-v1", SnapshotPromotionPolicy.ALLOW_OMISSIONS),
        ("space:ENG", "scope-eng-v1", SnapshotPromotionPolicy.REQUIRE_COMPLETE),
    ],
    ids=("source-scope", "scope-fingerprint", "promotion-policy"),
)
async def test_changed_snapshot_run_identity_conflicts_before_headroom(
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    source_scope: str,
    scope_fingerprint: str,
    promotion_policy: SnapshotPromotionPolicy,
    *,
    force_locked_recheck: bool,
) -> None:
    store = SqliteDocStore(engine, min_disk_headroom_bytes=8)
    await store.ensure_workspace()
    await store.create_acquisition_run(
        "snapshot-identity-conflict",
        "wiki",
        source_scope="space:ENG",
        scope_fingerprint="scope-eng-v1",
        promotion_policy=SnapshotPromotionPolicy.ALLOW_OMISSIONS,
    )

    if force_locked_recheck:

        async def miss_fast_path(session: AsyncSession, run_id: str) -> AcquisitionRun | None:
            del session, run_id
            return None

        monkeypatch.setattr(store, "_run_row", miss_fast_path)

    def unexpected_headroom(path: object) -> SimpleNamespace:
        del path
        raise AssertionError("identity conflicts must be reported before a growth check")

    monkeypatch.setattr("manicule.storage.acquisition.shutil.disk_usage", unexpected_headroom)

    with pytest.raises(AcquisitionConflictError, match="requested run identity"):
        await store.create_acquisition_run(
            "snapshot-identity-conflict",
            "wiki",
            source_scope=source_scope,
            scope_fingerprint=scope_fingerprint,
            promotion_policy=promotion_policy,
        )


async def test_concurrent_idempotent_writers_recheck_before_the_disk_floor(
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = SqliteDocStore(engine, min_disk_headroom_bytes=8)
    second = SqliteDocStore(engine, min_disk_headroom_bytes=8)
    await first.ensure_workspace()

    async def race_once(*operations: Awaitable[object]) -> list[object]:
        disk_checks = 0

        def falling_headroom(path: object) -> SimpleNamespace:
            nonlocal disk_checks
            del path
            disk_checks += 1
            return SimpleNamespace(
                total=1_000,
                used=500 if disk_checks == 1 else 999,
                free=500 if disk_checks == 1 else 1,
            )

        monkeypatch.setattr("manicule.storage.acquisition.shutil.disk_usage", falling_headroom)
        outcomes = await asyncio.gather(*operations)
        assert disk_checks == 1, "the idempotent loser performed a growth-only floor check"
        return list(outcomes)

    created = await race_once(
        first.create_acquisition_run("raced-run", "wiki"),
        second.create_acquisition_run("raced-run", "wiki"),
    )
    assert created[0] == created[1]
    lease = await first.claim_acquisition_run(
        "raced-run", "worker", now=_NOW, expires_at=_NOW + timedelta(minutes=1)
    )
    assert lease is not None

    appended = await race_once(
        first.append_acquisition_record(
            lease.id,
            0,
            _source(),
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        ),
        second.append_acquisition_record(
            lease.id,
            99,
            _source(),
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        ),
    )
    assert appended[0] == appended[1]


async def test_run_identity_and_records_do_not_cross_workspaces(
    engine: AsyncEngine,
) -> None:
    first = SqliteDocStore(engine, workspace_id="one")
    second = SqliteDocStore(engine, workspace_id="two")
    await first.ensure_workspace()
    await second.ensure_workspace()

    run = await _claimed_run(first, "same-run")
    private_title = "private cross-workspace title cinder"
    private_url = "https://example.test/private?token=fake-secret-cinder"
    private_source = _source(uri=private_url).model_copy(update={"title": private_title})
    await first.append_acquisition_record(
        "same-run",
        0,
        private_source,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )

    assert await second.get_acquisition_run("same-run") is None
    with pytest.raises(AcquisitionConflictError, match="requested run identity"):
        await second.create_acquisition_run("same-run", "wiki")
    with pytest.raises(UnknownEntityError) as cross_workspace:
        await second.append_acquisition_record(
            "same-run",
            0,
            private_source,
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
    with pytest.raises(AcquisitionConflictError) as wrong_lease:
        await first.append_acquisition_record(
            "same-run",
            0,
            private_source,
            lease_owner="other-worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
    rendered = f"{cross_workspace.value!s}\n{wrong_lease.value!s}"
    assert private_title not in rendered
    assert private_url not in rendered
    assert "fake-secret-cinder" not in rendered


async def test_candidate_watermark_is_not_committed_until_coverage(
    store: SqliteDocStore,
) -> None:
    await store.set_watermark("wiki", _watermark("base"))
    lease = await _claimed_run(store)
    assert lease.base_watermark == _watermark("base")
    await store.append_acquisition_record(
        "run",
        0,
        _source(),
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    completed = await store.complete_acquisition_enumeration(
        "run",
        _watermark("candidate"),
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )

    assert completed.candidate_watermark == _watermark("candidate")
    assert completed.enumeration_completed_at is not None
    assert completed.watermark_committed_at is None
    assert await store.get_watermark("wiki") == _watermark("base")

    with pytest.raises(AcquisitionCoverageError, match="durable source coverage"):
        await store.commit_acquisition_watermark(
            "run",
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )

    await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.UNCHANGED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    committed = await store.commit_acquisition_watermark(
        "run",
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    assert committed
    persisted = await store.get_acquisition_run("run")
    assert persisted is not None
    assert persisted.watermark_committed_at is not None
    assert await store.get_watermark("wiki") == _watermark("candidate")


async def test_unchanged_coverage_cannot_lose_its_provenance(
    store: SqliteDocStore,
) -> None:
    lease = await _claimed_run(store)
    await store.append_acquisition_record(
        "run",
        0,
        _source(),
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    unchanged = await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.UNCHANGED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )

    assert unchanged.state is AcquisitionRecordState.UNCHANGED
    persisted = await store.get_acquisition_run("run")
    assert persisted is not None
    assert persisted.unchanged_count == 1
    assert persisted.indexed_count == 0
    with pytest.raises(InvalidAcquisitionTransitionError, match=r"invalid.*transition"):
        await store.transition_acquisition_record(
            "run",
            "page-1",
            AcquisitionRecordState.UNCHANGED,
            AcquisitionRecordState.SETTLED,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )


async def test_completion_without_a_candidate_watermark_can_settle(
    store: SqliteDocStore,
) -> None:
    lease = await _claimed_run(store, connector="filesystem")
    completed = await store.complete_acquisition_enumeration(
        "run",
        None,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )

    assert completed.enumeration_completed_at is not None
    assert completed.candidate_watermark is None
    assert not await store.commit_acquisition_watermark(
        "run",
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    settled = await store.transition_acquisition_run(
        "run",
        AcquisitionRunState.ACQUIRING,
        AcquisitionRunState.SETTLED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    assert settled.state is AcquisitionRunState.SETTLED
    assert settled.watermark_committed_at is None
    assert await store.get_watermark("filesystem") is None
    assert not await store.renew_acquisition_lease(
        "run",
        "worker",
        lease.lease_generation,
        now=_NOW,
        expires_at=_NOW + timedelta(minutes=2),
    )
    with pytest.raises(AcquisitionConflictError, match="settled"):
        await store.transition_acquisition_record(
            "run",
            "not-present",
            AcquisitionRecordState.DISCOVERED,
            AcquisitionRecordState.ACQUIRING,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )


async def test_only_enumeration_completion_can_enter_acquiring(store: SqliteDocStore) -> None:
    lease = await _claimed_run(store)
    with pytest.raises(InvalidAcquisitionTransitionError):
        await store.transition_acquisition_run(
            "run",
            AcquisitionRunState.ENUMERATING,
            AcquisitionRunState.ACQUIRING,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )


async def test_lifecycle_edges_and_lease_generation_are_compare_and_swap_guarded(
    store: SqliteDocStore,
) -> None:
    now = datetime(2026, 8, 15, 13, tzinfo=UTC)
    await store.create_acquisition_run("run", "wiki")
    first = await store.claim_acquisition_run(
        "run", "first", now=now, expires_at=now + timedelta(seconds=10)
    )
    assert first is not None
    assert first.lease_generation == 1
    assert (
        await store.claim_acquisition_run(
            "run", "first", now=now, expires_at=now + timedelta(seconds=20)
        )
        is None
    )
    unchanged_generation = await store.get_acquisition_run("run")
    assert unchanged_generation is not None
    assert unchanged_generation.lease_generation == first.lease_generation
    await store.complete_acquisition_enumeration(
        "run",
        _watermark("end"),
        lease_owner="first",
        lease_generation=first.lease_generation,
        now=now,
    )
    assert (
        await store.claim_acquisition_run(
            "run", "second", now=now, expires_at=now + timedelta(seconds=20)
        )
        is None
    )
    second = await store.claim_acquisition_run(
        "run",
        "second",
        now=now + timedelta(seconds=11),
        expires_at=now + timedelta(seconds=30),
    )
    assert second is not None
    assert second.lease_generation == 2
    assert not await store.renew_acquisition_lease(
        "run",
        "first",
        first.lease_generation,
        now=now + timedelta(seconds=11),
        expires_at=now + timedelta(seconds=40),
    )

    with pytest.raises(InvalidAcquisitionTransitionError):
        await store.transition_acquisition_run(
            "run",
            AcquisitionRunState.ACQUIRING,
            AcquisitionRunState.ENUMERATING,
            lease_owner="second",
            lease_generation=second.lease_generation,
            now=now + timedelta(seconds=11),
        )
    moved = await store.transition_acquisition_run(
        "run",
        AcquisitionRunState.ACQUIRING,
        AcquisitionRunState.INDEXING,
        lease_owner="second",
        lease_generation=second.lease_generation,
        now=now + timedelta(seconds=11),
    )
    assert moved.state is AcquisitionRunState.INDEXING
    settled = await store.transition_acquisition_run(
        "run",
        AcquisitionRunState.INDEXING,
        AcquisitionRunState.SETTLED,
        lease_owner="second",
        lease_generation=second.lease_generation,
        now=now + timedelta(seconds=11),
    )
    assert settled.state is AcquisitionRunState.SETTLED


async def test_delayed_lease_renewal_cannot_move_expiry_backwards(
    store: SqliteDocStore,
) -> None:
    now = datetime(2026, 8, 15, 13, tzinfo=UTC)
    await store.create_acquisition_run("monotonic-lease", "wiki")
    claimed = await store.claim_acquisition_run(
        "monotonic-lease",
        "worker",
        now=now,
        expires_at=now + timedelta(seconds=10),
    )
    assert claimed is not None
    assert await store.renew_acquisition_lease(
        claimed.id,
        "worker",
        claimed.lease_generation,
        now=now + timedelta(seconds=1),
        expires_at=now + timedelta(seconds=40),
    )
    assert await store.renew_acquisition_lease(
        claimed.id,
        "worker",
        claimed.lease_generation,
        now=now + timedelta(seconds=2),
        expires_at=now + timedelta(seconds=20),
    )

    durable = await store.get_acquisition_run(claimed.id)
    assert durable is not None
    assert durable.lease_expires_at == now + timedelta(seconds=40)


async def test_claim_or_create_serializes_repeated_sync_requests(
    store: SqliteDocStore,
) -> None:
    """Two callers cannot both turn a missing run into independent enumerations."""
    expiry = _NOW + timedelta(minutes=1)
    first, second = await asyncio.gather(
        store.claim_or_create_acquisition_run(
            "wiki", "first", "owner-a", now=_NOW, expires_at=expiry
        ),
        store.claim_or_create_acquisition_run(
            "wiki", "second", "owner-b", now=_NOW, expires_at=expiry
        ),
    )

    winners = [run for run in (first, second) if run is not None]
    assert len(winners) == 1
    assert (await store.latest_unsettled_acquisition_run("wiki")) == winners[0]
    persisted = [
        await store.get_acquisition_run("first"),
        await store.get_acquisition_run("second"),
    ]
    assert sum(run is not None for run in persisted) == 1


async def test_source_deleted_claims_one_fenced_reenumeration_from_committed_position(
    store: SqliteDocStore,
) -> None:
    await store.set_watermark("wiki", _watermark("committed-position"))
    stale = await _claimed_run(store, "stale-inventory", "wiki", "stale-owner")
    await store.append_acquisition_record(
        stale.id,
        0,
        _source("deleted-after-discovery"),
        lease_owner="stale-owner",
        lease_generation=stale.lease_generation,
        now=_NOW,
    )
    await store.complete_acquisition_enumeration(
        stale.id,
        _watermark("uncommitted-candidate"),
        lease_owner="stale-owner",
        lease_generation=stale.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_record(
        stale.id,
        "deleted-after-discovery",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.RETRY,
        lease_owner="stale-owner",
        lease_generation=stale.lease_generation,
        now=_NOW,
        diagnostic=AcquisitionDiagnostic(
            stage=AcquisitionStage.ACQUISITION,
            code=AcquisitionFailureCode.SOURCE_DELETED,
        ),
    )

    marked = await store.get_acquisition_run(stale.id)
    assert marked is not None
    assert marked.inventory_state is AcquisitionInventoryState.REENUMERATION_REQUIRED

    first, second = await asyncio.gather(
        store.claim_or_create_acquisition_run(
            "wiki",
            "replacement-a",
            "replacement-owner-a",
            now=_NOW,
            expires_at=_NOW + timedelta(minutes=1),
        ),
        store.claim_or_create_acquisition_run(
            "wiki",
            "replacement-b",
            "replacement-owner-b",
            now=_NOW,
            expires_at=_NOW + timedelta(minutes=1),
        ),
    )

    winners = [run for run in (first, second) if run is not None]
    assert len(winners) == 1
    replacement = winners[0]
    assert replacement.base_watermark == _watermark("committed-position")
    assert replacement.candidate_watermark is None
    assert replacement.supersedes_run_id == stale.id
    assert replacement.inventory_state is AcquisitionInventoryState.REENUMERATING

    fenced = await store.get_acquisition_run(stale.id)
    assert fenced is not None
    assert fenced.superseded_by == replacement.id
    assert fenced.lease_generation == stale.lease_generation + 1
    assert fenced.lease_owner is None
    assert not await store.renew_acquisition_lease(
        stale.id,
        "stale-owner",
        stale.lease_generation,
        now=_NOW,
        expires_at=_NOW + timedelta(minutes=2),
    )

    # Cleanup cannot discard retained recovery evidence while the replacement still needs it.
    assert await store.cleanup_acquisition_history(datetime(2100, 1, 1, tzinfo=UTC), limit=10) == 0
    assert await store.get_acquisition_run(stale.id) is not None


async def test_current_omissions_exclude_active_records_until_they_need_retry(
    store: SqliteDocStore,
) -> None:
    run = await _claimed_run(store)
    await store.append_acquisition_record(
        run.id,
        0,
        _source(),
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )

    active = await store.latest_unsettled_acquisition_run("wiki")
    assert active is not None
    assert active.omission_count == 0

    await store.transition_acquisition_record(
        run.id,
        "page-1",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.RETRY,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    retryable = await store.latest_unsettled_acquisition_run("wiki")
    assert retryable is not None
    assert retryable.omission_count == 1
    assert retryable.omission_reasons == {AcquisitionFailureCode.UNKNOWN: 1}


async def test_claim_reconciles_every_legacy_overlap_to_one_authoritative_safe_run(
    store: SqliteDocStore,
) -> None:
    older = await _claimed_run(store, "older-safe", "wiki", "older-owner")
    newer = await _claimed_run(store, "newer-safe", "wiki", "newer-owner")

    blocked = await store.claim_or_create_acquisition_run(
        "wiki",
        "unused",
        "third-owner",
        now=_NOW,
        expires_at=_NOW + timedelta(minutes=1),
    )

    assert blocked is None, "the authoritative newer run still has a live owner"
    authoritative = await store.get_acquisition_run(newer.id)
    superseded = await store.get_acquisition_run(older.id)
    assert authoritative is not None
    assert authoritative.superseded_at is None
    assert superseded is not None
    assert superseded.superseded_by == authoritative.id
    assert superseded.lease_generation == older.lease_generation + 1
    assert (
        await store.renew_acquisition_lease(
            older.id,
            "older-owner",
            older.lease_generation,
            now=_NOW,
            expires_at=_NOW + timedelta(minutes=2),
        )
        is False
    )


@pytest.mark.parametrize("restart", [False, True])
async def test_an_active_connector_does_not_block_an_independent_connector(
    store: SqliteDocStore,
    restart: bool,
) -> None:
    expiry = _NOW + timedelta(minutes=1)
    first = await store.claim_or_create_acquisition_run(
        "wiki", "wiki-run", "wiki-owner", now=_NOW, expires_at=expiry
    )
    independent = await store.claim_or_create_acquisition_run(
        "drive", "drive-run", "drive-owner", now=_NOW, expires_at=expiry
    )
    blocked = await store.claim_or_create_acquisition_run(
        "wiki",
        "duplicate",
        "other-owner",
        now=_NOW,
        expires_at=expiry,
        restart_unpromoted_inventory=restart,
    )

    assert first is not None
    assert independent is not None
    assert independent.connector == "drive"
    assert blocked is None


async def test_takeover_normalizes_in_flight_records_to_their_durable_inputs(
    store: SqliteDocStore,
) -> None:
    run = await _claimed_run(store)
    await store.append_acquisition_record(
        run.id,
        0,
        _source("fetching"),
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_record(
        run.id,
        "fetching",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.ACQUIRING,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )

    takeover = await store.claim_or_create_acquisition_run(
        "wiki",
        "must-not-be-created",
        "successor",
        now=_NOW + timedelta(minutes=2),
        expires_at=_NOW + timedelta(minutes=3),
    )

    assert takeover is not None
    assert takeover.id == run.id
    assert takeover.lease_generation == run.lease_generation + 1
    record = (await store.list_acquisition_records(run.id))[0]
    assert record.state is AcquisitionRecordState.RETRY
    assert record.diagnostic is not None
    assert record.diagnostic.code.value == "interrupted"


async def test_recovery_supersedes_a_run_from_an_obsolete_connector_position(
    store: SqliteDocStore,
) -> None:
    obsolete = await _claimed_run(store, "obsolete", "wiki", "old-owner")
    winner = await _claimed_run(store, "winner", "wiki", "winning-owner")
    await store.complete_acquisition_enumeration(
        winner.id,
        _watermark("new-position"),
        lease_owner="winning-owner",
        lease_generation=winner.lease_generation,
        now=_NOW,
    )
    await store.commit_acquisition_watermark(
        winner.id,
        lease_owner="winning-owner",
        lease_generation=winner.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_run(
        winner.id,
        AcquisitionRunState.ACQUIRING,
        AcquisitionRunState.SETTLED,
        lease_owner="winning-owner",
        lease_generation=winner.lease_generation,
        now=_NOW,
    )

    recovered = await store.claim_or_create_acquisition_run(
        "wiki",
        "successor",
        "new-owner",
        now=_NOW,
        expires_at=_NOW + timedelta(minutes=1),
    )

    assert recovered is not None
    assert recovered.id == "successor"
    assert recovered.base_watermark == _watermark("new-position")
    superseded = await store.get_acquisition_run(obsolete.id)
    assert superseded is not None
    assert superseded.superseded_at is not None
    assert superseded.superseded_by == "successor"
    assert superseded.lease_generation == obsolete.lease_generation + 1
    with pytest.raises(AcquisitionConflictError, match="lease changed or expired"):
        await store.append_acquisition_record(
            obsolete.id,
            0,
            _source("stale-mutation"),
            lease_owner="old-owner",
            lease_generation=obsolete.lease_generation,
            now=_NOW,
        )
    assert (
        await store.claim_acquisition_run(
            obsolete.id,
            "reviver",
            now=_NOW + timedelta(minutes=2),
            expires_at=_NOW + timedelta(minutes=3),
        )
        is None
    )


async def test_cleanup_is_bounded_and_discards_only_superseded_retry_work(
    store: SqliteDocStore,
) -> None:
    settled = await _claimed_run(store, "settled", "finished")
    await store.complete_acquisition_enumeration(
        settled.id,
        None,
        lease_owner="worker",
        lease_generation=settled.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_run(
        settled.id,
        AcquisitionRunState.ACQUIRING,
        AcquisitionRunState.SETTLED,
        lease_owner="worker",
        lease_generation=settled.lease_generation,
        now=_NOW,
    )
    retry = await _claimed_run(store, "retry", "unfinished", "retry-owner")
    await store.append_acquisition_record(
        retry.id,
        0,
        _source("durable-retry"),
        lease_owner="retry-owner",
        lease_generation=retry.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_record(
        retry.id,
        "durable-retry",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.RETRY,
        lease_owner="retry-owner",
        lease_generation=retry.lease_generation,
        now=_NOW,
    )
    winner = await _claimed_run(store, "winner", "unfinished", "winner-owner")
    await store.complete_acquisition_enumeration(
        winner.id,
        _watermark("winner"),
        lease_owner="winner-owner",
        lease_generation=winner.lease_generation,
        now=_NOW,
    )
    await store.commit_acquisition_watermark(
        winner.id,
        lease_owner="winner-owner",
        lease_generation=winner.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_run(
        winner.id,
        AcquisitionRunState.ACQUIRING,
        AcquisitionRunState.SETTLED,
        lease_owner="winner-owner",
        lease_generation=winner.lease_generation,
        now=_NOW,
    )
    replacement = await store.claim_or_create_acquisition_run(
        "unfinished",
        "replacement",
        "replacement-owner",
        now=_NOW,
        expires_at=_NOW + timedelta(minutes=1),
    )
    assert replacement is not None
    await store.append_acquisition_record(
        replacement.id,
        0,
        _source("authoritative-retry"),
        lease_owner="replacement-owner",
        lease_generation=replacement.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_record(
        replacement.id,
        "authoritative-retry",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.RETRY,
        lease_owner="replacement-owner",
        lease_generation=replacement.lease_generation,
        now=_NOW,
    )
    retry = await store.get_acquisition_run(retry.id)
    assert retry is not None
    assert retry.superseded_at is not None

    removed = await store.cleanup_acquisition_history(datetime(2100, 1, 1, tzinfo=UTC), limit=1)

    assert removed == 1
    assert await store.get_acquisition_run(settled.id) is None
    assert await store.get_acquisition_run(retry.id) is not None
    records = await store.list_acquisition_records(retry.id)
    assert len(records) == 1
    assert records[0].state is AcquisitionRecordState.RETRY

    removed = await store.cleanup_acquisition_history(datetime(2100, 1, 1, tzinfo=UTC), limit=10)

    assert removed == 2
    assert await store.get_acquisition_run(retry.id) is None
    authoritative = await store.get_acquisition_run(replacement.id)
    assert authoritative is not None
    records = await store.list_acquisition_records(replacement.id)
    assert [record.state for record in records] == [AcquisitionRecordState.RETRY]


async def test_stale_generation_cannot_publish_connector_run_metadata(
    store: SqliteDocStore,
) -> None:
    stale = await _claimed_run(store, "diagnostic-run", "wiki", "stale-owner")
    successor = await store.claim_acquisition_run(
        stale.id,
        "successor-owner",
        now=_NOW + timedelta(minutes=2),
        expires_at=_NOW + timedelta(minutes=3),
    )
    assert successor is not None
    assert await store.record_acquisition_run_metadata(
        successor.id,
        "successor-owner",
        successor.lease_generation,
        now=_NOW + timedelta(minutes=2),
        updates={"last_run": {"outcome": "successor"}},
        release=False,
    )

    assert not await store.record_acquisition_run_metadata(
        stale.id,
        "stale-owner",
        stale.lease_generation,
        now=_NOW,
        updates={"last_run": {"outcome": "stale"}},
        release=True,
    )
    assert (await store.connector_metadata("wiki"))["last_run"] == {"outcome": "successor"}


async def test_orderly_release_is_generation_fenced_and_immediately_claimable(
    store: SqliteDocStore,
) -> None:
    run = await _claimed_run(store)

    assert not await store.release_acquisition_lease(
        run.id,
        "stale-worker",
        run.lease_generation,
        now=_NOW,
    )
    assert await store.release_acquisition_lease(
        run.id,
        "worker",
        run.lease_generation,
        now=_NOW,
    )
    released = await store.get_acquisition_run(run.id)
    assert released is not None
    assert released.lease_owner is None
    assert released.lease_expires_at is None

    replacement = await store.claim_acquisition_run(
        run.id,
        "replacement",
        now=_NOW,
        expires_at=_NOW + timedelta(minutes=1),
    )
    assert replacement is not None
    assert replacement.lease_generation == run.lease_generation + 1


async def test_expired_owner_cannot_append_or_complete(store: SqliteDocStore) -> None:
    lease = await _claimed_run(store)
    expired = _NOW + timedelta(minutes=1)

    with pytest.raises(AcquisitionConflictError, match="expired"):
        await store.append_acquisition_record(
            "run",
            0,
            _source(),
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=expired,
        )
    with pytest.raises(AcquisitionConflictError, match="expired"):
        await store.complete_acquisition_enumeration(
            "run",
            _watermark("end"),
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=expired,
        )
    assert await store.list_acquisition_records("run") == []


def test_invalid_source_validation_does_not_echo_source_shaped_input() -> None:
    sensitive_url = "https://example.test/private?token=do-not-log"
    with pytest.raises(ValidationError) as raised:
        AcquisitionSource.model_validate(
            {
                "ref": {
                    "source_id": "page",
                    "uri": "",
                    "metadata": {"sensitive": sensitive_url},
                },
                "metadata": {"title": sensitive_url},
            }
        )

    assert sensitive_url not in str(raised.value)


async def test_retry_blocks_settlement_and_attempts_increment_without_losing_version(
    store: SqliteDocStore,
) -> None:
    lease = await _claimed_run(store)
    await store.append_acquisition_record(
        "run",
        0,
        _source(),
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    await store.complete_acquisition_enumeration(
        "run",
        None,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    first = await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.ACQUIRING,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    assert first.attempts == 1
    retry = await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.ACQUIRING,
        AcquisitionRecordState.RETRY,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
        fetched_version_token="source-v1",  # noqa: S106 - revision, not a credential
    )
    second = await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.RETRY,
        AcquisitionRecordState.ACQUIRING,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    assert retry.fetched_version_token == "source-v1"  # noqa: S105
    assert second.fetched_version_token == "source-v1"  # noqa: S105
    assert second.attempts == 2
    await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.ACQUIRING,
        AcquisitionRecordState.RETRY,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    cleared = await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.RETRY,
        AcquisitionRecordState.ACQUIRING,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
        fetched_version_token=None,
    )
    assert cleared.fetched_version_token is None
    assert cleared.attempts == 3
    await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.ACQUIRING,
        AcquisitionRecordState.RETRY,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    with pytest.raises(AcquisitionConflictError, match="active records"):
        await store.transition_acquisition_run(
            "run",
            AcquisitionRunState.ACQUIRING,
            AcquisitionRunState.SETTLED,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )
    latest = await store.latest_unsettled_acquisition_run("wiki")
    assert latest is not None
    assert latest.id == "run"
    assert latest.retry_count == 1


async def test_watermark_commit_is_ordered_cas_and_replay_safe(store: SqliteDocStore) -> None:
    older = await _claimed_run(store, "older")
    newer = await _claimed_run(store, "newer", owner="new-worker")
    assert older.base_watermark is None
    assert newer.base_watermark is None
    await store.complete_acquisition_enumeration(
        "newer",
        _watermark("new"),
        lease_owner="new-worker",
        lease_generation=newer.lease_generation,
        now=_NOW,
    )
    await store.complete_acquisition_enumeration(
        "older",
        _watermark("old"),
        lease_owner="worker",
        lease_generation=older.lease_generation,
        now=_NOW,
    )

    assert await store.commit_acquisition_watermark(
        "newer",
        lease_owner="new-worker",
        lease_generation=newer.lease_generation,
        now=_NOW,
    )
    first_run = await store.get_acquisition_run("newer")
    first_metadata = await store.connector_metadata("wiki")
    assert first_run is not None
    with pytest.raises(AcquisitionWatermarkConflictError, match="changed"):
        await store.commit_acquisition_watermark(
            "older",
            lease_owner="worker",
            lease_generation=older.lease_generation,
            now=_NOW,
        )
    assert await store.get_watermark("wiki") == _watermark("new")

    assert await store.commit_acquisition_watermark(
        "newer",
        lease_owner="new-worker",
        lease_generation=newer.lease_generation,
        now=_NOW + timedelta(seconds=30),
    )
    replayed = await store.get_acquisition_run("newer")
    assert replayed is not None
    assert replayed.watermark_committed_at == first_run.watermark_committed_at
    assert await store.connector_metadata("wiki") == first_metadata


async def test_snapshot_promotion_rolls_back_its_marker_when_watermark_cas_loses(
    store: SqliteDocStore,
) -> None:
    older = await _claimed_run(store, "older-snapshot")
    newer = await _claimed_run(store, "newer-snapshot", owner="new-worker")
    for run, owner, candidate in (
        (older, "worker", "old"),
        (newer, "new-worker", "new"),
    ):
        await store.complete_acquisition_enumeration(
            run.id,
            _watermark(candidate),
            lease_owner=owner,
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.complete_snapshot_acquisition(
            run.id,
            lease_owner=owner,
            lease_generation=run.lease_generation,
            now=_NOW,
        )

    await store.promote_snapshot_and_commit_watermark(
        newer.id,
        expected_scope_fingerprint="",
        lease_owner="new-worker",
        lease_generation=newer.lease_generation,
        now=_NOW,
    )
    with pytest.raises(AcquisitionWatermarkConflictError, match="changed"):
        await store.promote_snapshot_and_commit_watermark(
            older.id,
            expected_scope_fingerprint="",
            lease_owner="worker",
            lease_generation=older.lease_generation,
            now=_NOW,
        )

    unpromoted = await store.get_acquisition_run(older.id)
    assert unpromoted is not None
    assert unpromoted.acquisition_completed_at is not None
    assert unpromoted.promoted_at is None
    assert unpromoted.watermark_committed_at is None
    assert await store.get_watermark("wiki") == _watermark("new")


async def test_failed_append_transaction_acknowledges_nothing(store: SqliteDocStore) -> None:
    lease = await _claimed_run(store)
    await store.append_acquisition_record(
        "run",
        0,
        _source("one"),
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )

    with pytest.raises(IntegrityError):
        await store.append_acquisition_record(
            "run",
            0,
            _source("two"),
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )

    records = await store.list_acquisition_records("run")
    assert [record.source.source_id for record in records] == ["one"]
    run = await store.get_acquisition_run("run")
    assert run is not None
    assert run.discovered_count == 1


async def test_acquired_blob_is_not_garbage_and_does_not_publish_a_document(
    store: SqliteDocStore,
    engine: AsyncEngine,
    data_dir: Path,
) -> None:
    blobs = BlobStore(engine, data_dir)
    stored = await blobs.put(b"new unpublished revision", "text/plain")
    assert isinstance(stored, StoredBlob)
    lease = await _claimed_run(store)
    await store.append_acquisition_record(
        "run",
        0,
        _source(),
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    await store.complete_acquisition_enumeration(
        "run",
        _watermark("end"),
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.ACQUIRING,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    acquired = await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.ACQUIRING,
        AcquisitionRecordState.ACQUIRED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
        blob_ref=stored.hash,
        acquired_source=_acquired(b"new unpublished revision"),
        fetched_version_token="v1",  # noqa: S106 - source revision, not a credential
    )

    assert acquired.blob_ref == stored.hash
    assert await store.find_document("wiki", "page-1") is None
    assert await blobs.collect_garbage() == []
    assert await blobs.get(stored.hash) == b"new unpublished revision"

    retry = await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.ACQUIRED,
        AcquisitionRecordState.RETRY,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    assert retry.blob_ref == stored.hash
    indexing = await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.RETRY,
        AcquisitionRecordState.INDEXING,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    assert indexing.blob_ref == stored.hash
    await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.INDEXING,
        AcquisitionRecordState.SETTLED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    persisted = await store.get_acquisition_run("run")
    assert persisted is not None
    assert persisted.indexed_count == 1


async def test_acquired_state_requires_a_retained_blob_reference(
    store: SqliteDocStore,
) -> None:
    lease = await _claimed_run(store)
    await store.append_acquisition_record(
        "run",
        0,
        _source(),
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.ACQUIRING,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )

    with pytest.raises(
        InvalidAcquisitionTransitionError,
        match="requires a retained blob reference",
    ):
        await store.transition_acquisition_record(
            "run",
            "page-1",
            AcquisitionRecordState.ACQUIRING,
            AcquisitionRecordState.ACQUIRED,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )

    records = await store.list_acquisition_records("run")
    assert len(records) == 1
    assert records[0].state is AcquisitionRecordState.ACQUIRING
    assert records[0].blob_ref is None


async def test_retry_requires_an_existing_or_new_blob_before_indexing(
    store: SqliteDocStore,
    engine: AsyncEngine,
    data_dir: Path,
) -> None:
    blobs = BlobStore(engine, data_dir)
    stored = await blobs.put(b"retried revision", "text/plain")
    assert isinstance(stored, StoredBlob)
    lease = await _claimed_run(store)
    await store.append_acquisition_record(
        "run",
        0,
        _source(),
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.RETRY,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )

    with pytest.raises(
        InvalidAcquisitionTransitionError,
        match="indexing record requires a retained blob reference",
    ):
        await store.transition_acquisition_record(
            "run",
            "page-1",
            AcquisitionRecordState.RETRY,
            AcquisitionRecordState.INDEXING,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )

    retry = (await store.list_acquisition_records("run"))[0]
    assert retry.state is AcquisitionRecordState.RETRY
    assert retry.blob_ref is None
    indexing = await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.RETRY,
        AcquisitionRecordState.INDEXING,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
        blob_ref=stored.hash,
    )
    assert indexing.state is AcquisitionRecordState.INDEXING
    assert indexing.blob_ref == stored.hash


async def test_settled_retry_does_not_require_a_blob(store: SqliteDocStore) -> None:
    lease = await _claimed_run(store)
    await store.append_acquisition_record(
        "run",
        0,
        _source(),
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.RETRY,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )

    settled = await store.transition_acquisition_record(
        "run",
        "page-1",
        AcquisitionRecordState.RETRY,
        AcquisitionRecordState.SETTLED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )

    assert settled.state is AcquisitionRecordState.SETTLED
    assert settled.blob_ref is None
    persisted = await store.get_acquisition_run("run")
    assert persisted is not None
    assert persisted.indexed_count == 0


@pytest.mark.parametrize(
    "state",
    [AcquisitionRecordState.ACQUIRED, AcquisitionRecordState.INDEXING],
)
async def test_database_requires_blobs_for_blob_backed_states(
    store: SqliteDocStore,
    engine: AsyncEngine,
    state: AcquisitionRecordState,
) -> None:
    lease = await _claimed_run(store)
    await store.append_acquisition_record(
        "run",
        0,
        _source(),
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )

    with pytest.raises(IntegrityError, match="blob_backed_acquisition_states_have_a_blob"):
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "UPDATE acquisition_records SET state = :state "
                    "WHERE run_id = 'run' AND source_id = 'page-1'"
                ),
                {"state": state.value},
            )

    record = (await store.list_acquisition_records("run"))[0]
    assert record.state is AcquisitionRecordState.DISCOVERED
    assert record.blob_ref is None


async def test_snapshot_markers_are_distinct_and_promotion_commits_watermark_atomically(
    store: SqliteDocStore,
    engine: AsyncEngine,
    data_dir: Path,
) -> None:
    run = await store.create_acquisition_run(
        "promote-run",
        "wiki",
        source_scope="space:ENG",
        scope_fingerprint="scope-eng-v1",
    )
    claimed = await store.claim_acquisition_run(
        run.id, "worker", now=_NOW, expires_at=_NOW + timedelta(minutes=1)
    )
    assert claimed is not None
    run = claimed
    await store.append_acquisition_record(
        run.id,
        0,
        _source(),
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    enumerated = await store.complete_acquisition_enumeration(
        run.id,
        _watermark("candidate"),
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    assert enumerated.enumeration_completed_at is not None
    assert enumerated.acquisition_completed_at is None
    assert enumerated.promoted_at is None
    retained = await _retain_record(store, engine, data_dir, run)

    acquired = await store.complete_snapshot_acquisition(
        run.id,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    assert acquired.acquisition_completed_at is not None
    assert acquired.membership_hash
    assert acquired.promoted_at is None
    assert await store.get_watermark("wiki") is None
    resumed_acquisition = await store.complete_snapshot_acquisition(
        run.id,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    assert resumed_acquisition.acquisition_completed_at == acquired.acquisition_completed_at
    assert resumed_acquisition.membership_hash == acquired.membership_hash

    promoted = await store.promote_snapshot_and_commit_watermark(
        run.id,
        expected_scope_fingerprint="scope-eng-v1",
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    assert promoted.promoted_at == promoted.watermark_committed_at
    assert promoted.completeness is SnapshotCompleteness.COMPLETE
    resumed_promotion = await store.promote_snapshot_and_commit_watermark(
        run.id,
        expected_scope_fingerprint="scope-eng-v1",
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    assert resumed_promotion.promoted_at == promoted.promoted_at
    assert resumed_promotion.watermark_committed_at == promoted.watermark_committed_at
    assert (await store.list_acquisition_records(run.id))[0].snapshot_outcome is (
        SnapshotItemOutcome.RETAINED
    )
    assert await store.get_watermark("wiki") == _watermark("candidate")
    assert await BlobStore(engine, data_dir).collect_garbage() == []
    assert await BlobStore(engine, data_dir).get(retained) is not None


async def test_strict_snapshot_omission_is_typed_resumable_and_unpromoted(
    store: SqliteDocStore,
) -> None:
    run = await _claimed_run(store, "strict-run")
    await store.append_acquisition_record(
        run.id,
        0,
        _source(),
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    await store.complete_acquisition_enumeration(
        run.id,
        _watermark("candidate"),
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_record(
        run.id,
        "page-1",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.RETRY,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
        diagnostic=AcquisitionDiagnostic(
            stage=AcquisitionStage.ACQUISITION,
            code=AcquisitionFailureCode.AUTHENTICATION,
        ),
    )

    with pytest.raises(AcquisitionCoverageError, match="1 required source records"):
        await store.complete_snapshot_acquisition(
            run.id,
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
    persisted = await store.get_acquisition_run(run.id)
    assert persisted is not None
    assert persisted.acquisition_completed_at is None
    assert persisted.promoted_at is None
    assert persisted.watermark_committed_at is None
    assert persisted.omission_count == 1
    assert persisted.omission_reasons == {AcquisitionFailureCode.AUTHENTICATION: 1}
    record = (await store.list_acquisition_records(run.id))[0]
    assert record.diagnostic is not None
    assert record.diagnostic.code is AcquisitionFailureCode.AUTHENTICATION
    assert record.snapshot_diagnostic == record.diagnostic
    assert await store.get_watermark("wiki") is None


async def test_manifest_verifier_rejects_revision_and_envelope_substitution(
    store: SqliteDocStore,
    engine: AsyncEngine,
    data_dir: Path,
) -> None:
    created = await store.create_acquisition_run(
        "verified-run", "wiki", source_scope="space:ENG", scope_fingerprint="eng"
    )
    run = await store.claim_acquisition_run(
        created.id, "worker", now=_NOW, expires_at=_NOW + timedelta(minutes=1)
    )
    assert run is not None
    await store.append_acquisition_record(
        run.id,
        0,
        _source(),
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    await store.complete_acquisition_enumeration(
        run.id,
        None,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    await _retain_record(store, engine, data_dir, run)
    await store.complete_snapshot_acquisition(
        run.id,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    await store.promote_snapshot_and_commit_watermark(
        run.id,
        expected_scope_fingerprint="eng",
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    assert await store.verify_snapshot_manifest(run.id)

    secret = "private-corrupt-diagnostic-do-not-print"  # noqa: S105 - redaction fixture
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "UPDATE acquisition_records SET snapshot_diagnostic = :diagnostic "
                "WHERE run_id = 'verified-run'"
            ),
            {"diagnostic": json.dumps(secret)},
        )
    corrupted = (await store.list_acquisition_records(run.id))[0]
    assert corrupted.snapshot_diagnostic is not None
    assert corrupted.snapshot_diagnostic.code is AcquisitionFailureCode.LEGACY_UNVERIFIED
    assert secret not in str(corrupted)
    assert not await store.verify_snapshot_manifest(run.id)
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "UPDATE acquisition_records SET snapshot_diagnostic = NULL "
                "WHERE run_id = 'verified-run'"
            )
        )
    assert await store.verify_snapshot_manifest(run.id)

    async with engine.begin() as connection:
        await connection.execute(
            text(
                "UPDATE acquisition_records SET fetched_version_token = 'substituted' "
                "WHERE run_id = 'verified-run'"
            )
        )
    assert not await store.verify_snapshot_manifest(run.id)
    assert await store.latest_promoted_snapshot("wiki", "eng") is None
    assert await store.reusable_snapshot_record("wiki", "eng", "page-1", "substituted") is None
    with pytest.raises(AcquisitionConflictError, match="evidence"):
        await store.promote_snapshot_and_commit_watermark(
            run.id,
            expected_scope_fingerprint="eng",
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )

    async with engine.begin() as connection:
        await connection.execute(
            text(
                "UPDATE acquisition_records SET fetched_version_token = 'v1', "
                "acquired_source = json_set(acquired_source, '$.byte_length', 999) "
                "WHERE run_id = 'verified-run'"
            )
        )
    assert not await store.verify_snapshot_manifest(run.id)


async def test_allow_omissions_promotes_partial_snapshot_with_aggregate_reasons(
    store: SqliteDocStore,
) -> None:
    run = await store.create_acquisition_run(
        "partial-run",
        "wiki",
        source_scope="space:ENG",
        scope_fingerprint="scope-eng-v1",
        promotion_policy=SnapshotPromotionPolicy.ALLOW_OMISSIONS,
    )
    claimed = await store.claim_acquisition_run(
        run.id, "worker", now=_NOW, expires_at=_NOW + timedelta(minutes=1)
    )
    assert claimed is not None
    run = claimed
    for sequence, source_id in enumerate(("missing-1", "missing-2")):
        await store.append_acquisition_record(
            run.id,
            sequence,
            _source(source_id),
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.transition_acquisition_record(
            run.id,
            source_id,
            AcquisitionRecordState.DISCOVERED,
            AcquisitionRecordState.RETRY,
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
            diagnostic=AcquisitionDiagnostic(
                stage=AcquisitionStage.ACQUISITION,
                code=AcquisitionFailureCode.AUTHENTICATION,
            ),
        )
    await store.complete_acquisition_enumeration(
        run.id,
        _watermark("partial"),
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    acquired = await store.complete_snapshot_acquisition(
        run.id,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    assert acquired.omission_count == 2
    assert acquired.omission_reasons == {AcquisitionFailureCode.AUTHENTICATION: 2}

    promoted = await store.promote_snapshot_and_commit_watermark(
        run.id,
        expected_scope_fingerprint="scope-eng-v1",
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    assert promoted.completeness is SnapshotCompleteness.PARTIAL
    assert {record.state for record in await store.list_acquisition_records(run.id)} == {
        AcquisitionRecordState.OMITTED
    }
    assert {record.snapshot_outcome for record in await store.list_acquisition_records(run.id)} == {
        SnapshotItemOutcome.OMITTED
    }
    assert {
        record.snapshot_diagnostic.code
        for record in await store.list_acquisition_records(run.id)
        if record.snapshot_diagnostic is not None
    } == {AcquisitionFailureCode.AUTHENTICATION}
    assert await store.get_watermark("wiki") == _watermark("partial")


@pytest.mark.parametrize(
    "raw_diagnostic",
    [
        '"private-current-scalar-do-not-print"',
        '["private-current-list-do-not-print"]',
        "null",
        None,
        '{"stage":"acquisition","code":"unknown","retryable":true,"private":"secret"}',
        '{"source_id":"private-source-shaped","uri":"https://private.invalid"}',
        '{"stage":"acquisition","code":"not-real","retryable":true}',
        '{"stage":"indexing","code":"unknown","retryable":true}',
    ],
    ids=(
        "scalar",
        "list",
        "json-null",
        "sql-null",
        "extra-private",
        "source-shaped",
        "unknown-code",
        "wrong-stage",
    ),
)
async def test_completion_canonicalizes_current_omission_diagnostics_before_promotion(
    store: SqliteDocStore,
    engine: AsyncEngine,
    raw_diagnostic: str | None,
) -> None:
    created = await store.create_acquisition_run(
        "canonical-current-run",
        "wiki",
        source_scope="space:canonical",
        scope_fingerprint="canonical",
        promotion_policy=SnapshotPromotionPolicy.ALLOW_OMISSIONS,
    )
    run = await store.claim_acquisition_run(
        created.id, "worker", now=_NOW, expires_at=_NOW + timedelta(minutes=1)
    )
    assert run is not None
    await store.append_acquisition_record(
        run.id,
        0,
        _source(),
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    await store.complete_acquisition_enumeration(
        run.id,
        None,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_record(
        run.id,
        "page-1",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.RETRY,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
        diagnostic=AcquisitionDiagnostic(
            stage=AcquisitionStage.ACQUISITION,
            code=AcquisitionFailureCode.UNKNOWN,
        ),
    )
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "UPDATE acquisition_records SET snapshot_diagnostic = :diagnostic "
                "WHERE run_id = 'canonical-current-run'"
            ),
            {"diagnostic": raw_diagnostic},
        )

    completed = await store.complete_snapshot_acquisition(
        run.id,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    assert completed.omission_reasons == {AcquisitionFailureCode.LEGACY_UNVERIFIED: 1}
    record = (await store.list_acquisition_records(run.id))[0]
    assert record.snapshot_diagnostic is not None
    assert record.snapshot_diagnostic.code is AcquisitionFailureCode.LEGACY_UNVERIFIED
    canonical = record.snapshot_diagnostic.model_dump(mode="json")
    async with engine.connect() as connection:
        stored_raw = (
            await connection.execute(
                text(
                    "SELECT snapshot_diagnostic FROM acquisition_records "
                    "WHERE run_id = 'canonical-current-run'"
                )
            )
        ).scalar_one()
    assert json.loads(stored_raw) == canonical
    assert "private" not in stored_raw

    await store.promote_snapshot_and_commit_watermark(
        run.id,
        expected_scope_fingerprint="canonical",
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    assert await store.verify_snapshot_manifest(run.id)
    assert await store.latest_promoted_snapshot("wiki", "canonical") is not None

    substituted = '{"source_id":"private-post-freeze","uri":"https://private.invalid"}'
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "UPDATE acquisition_records SET snapshot_diagnostic = :diagnostic "
                "WHERE run_id = 'canonical-current-run'"
            ),
            {"diagnostic": substituted},
        )
    assert not await store.verify_snapshot_manifest(run.id)
    assert await store.latest_promoted_snapshot("wiki", "canonical") is None


async def test_promotion_and_reuse_are_isolated_by_workspace_connector_and_scope(
    store: SqliteDocStore,
    engine: AsyncEngine,
    data_dir: Path,
) -> None:
    run = await store.create_acquisition_run(
        "scope-run", "wiki", source_scope="space:ENG", scope_fingerprint="eng"
    )
    claimed = await store.claim_acquisition_run(
        run.id, "worker", now=_NOW, expires_at=_NOW + timedelta(minutes=1)
    )
    assert claimed is not None
    run = claimed
    await store.append_acquisition_record(
        run.id,
        0,
        _source(),
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    await store.complete_acquisition_enumeration(
        run.id,
        None,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    await _retain_record(store, engine, data_dir, run)
    await store.complete_snapshot_acquisition(
        run.id,
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    with pytest.raises(AcquisitionConflictError, match="scope fingerprint"):
        await store.promote_snapshot_and_commit_watermark(
            run.id,
            expected_scope_fingerprint="other",
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
    await store.promote_snapshot_and_commit_watermark(
        run.id,
        expected_scope_fingerprint="eng",
        lease_owner="worker",
        lease_generation=run.lease_generation,
        now=_NOW,
    )
    assert await store.reusable_snapshot_record("wiki", "eng", "page-1", "v1") is not None
    assert await store.reusable_snapshot_record("wiki", "other", "page-1", "v1") is None
    assert await store.reusable_snapshot_record("other", "eng", "page-1", "v1") is None

    other = SqliteDocStore(engine, workspace_id="other-workspace")
    await other.ensure_workspace()
    assert await other.latest_promoted_snapshot("wiki", "eng") is None
    assert await other.reusable_snapshot_record("wiki", "eng", "page-1", "v1") is None


async def test_reuse_uses_the_same_run_id_tiebreaker_as_latest_promoted_snapshot(
    store: SqliteDocStore,
    engine: AsyncEngine,
    data_dir: Path,
) -> None:
    for run_id, owner in (("same-time-a", "worker-a"), ("same-time-z", "worker-z")):
        created = await store.create_acquisition_run(
            run_id,
            "wiki",
            source_scope="space:ENG",
            scope_fingerprint="same-scope",
        )
        run = await store.claim_acquisition_run(
            created.id,
            owner,
            now=_NOW,
            expires_at=_NOW + timedelta(minutes=1),
        )
        assert run is not None
        await store.append_acquisition_record(
            run.id,
            0,
            _source(),
            lease_owner=owner,
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.complete_acquisition_enumeration(
            run.id,
            None,
            lease_owner=owner,
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await _retain_record(store, engine, data_dir, run, owner=owner)
        await store.complete_snapshot_acquisition(
            run.id,
            lease_owner=owner,
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.promote_snapshot_and_commit_watermark(
            run.id,
            expected_scope_fingerprint="same-scope",
            lease_owner=owner,
            lease_generation=run.lease_generation,
            now=_NOW,
        )

    latest = await store.latest_promoted_snapshot("wiki", "same-scope")
    reusable = await store.reusable_snapshot_record("wiki", "same-scope", "page-1", "v1")

    assert latest is not None
    assert reusable is not None
    assert latest.id == "same-time-z"
    assert reusable.run_id == latest.id


async def test_reuse_never_falls_back_behind_the_authoritative_latest_snapshot(
    store: SqliteDocStore,
    engine: AsyncEngine,
    data_dir: Path,
) -> None:
    for run_id, owner, version_token in (
        ("a-older-v1", "worker-old", "v1"),
        ("z-newer-v2", "worker-new", "v2"),
    ):
        created = await store.create_acquisition_run(
            run_id,
            "wiki",
            source_scope="space:ENG",
            scope_fingerprint="versioned-scope",
        )
        run = await store.claim_acquisition_run(
            created.id,
            owner,
            now=_NOW,
            expires_at=_NOW + timedelta(minutes=1),
        )
        assert run is not None
        await store.append_acquisition_record(
            run.id,
            0,
            _source(version_token=version_token),
            lease_owner=owner,
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.complete_acquisition_enumeration(
            run.id,
            None,
            lease_owner=owner,
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await _retain_record(
            store,
            engine,
            data_dir,
            run,
            owner=owner,
            version_token=version_token,
        )
        await store.complete_snapshot_acquisition(
            run.id,
            lease_owner=owner,
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.promote_snapshot_and_commit_watermark(
            run.id,
            expected_scope_fingerprint="versioned-scope",
            lease_owner=owner,
            lease_generation=run.lease_generation,
            now=_NOW,
        )

    latest = await store.latest_promoted_snapshot("wiki", "versioned-scope")

    assert latest is not None
    assert latest.id == "z-newer-v2"
    assert await store.reusable_snapshot_record("wiki", "versioned-scope", "page-1", "v1") is None
    reusable = await store.reusable_snapshot_record("wiki", "versioned-scope", "page-1", "v2")
    assert reusable is not None
    assert reusable.run_id == latest.id


def _retained_source(source_id: str, version_token: str) -> AcquisitionSource:
    """A source whose declared size is the size ``_retain_record`` actually retains."""
    base = _source(source_id, version_token=version_token)
    size = len(f"retained {source_id}".encode())
    discovered = DiscoveredDoc(
        ref=base.ref,
        version_token=version_token,
        title=base.title,
        media_type="text/html",
        size_bytes=size,
        metadata=base.metadata,
    )
    return AcquisitionSource.from_discovered(
        discovered, source_modified_at=base.source_modified_at, provenance=base.provenance
    )


async def _promoted_run(
    store: SqliteDocStore,
    engine: AsyncEngine,
    data_dir: Path,
    run_id: str,
    records: list[tuple[str, str]],
    *,
    scope: str = "history-scope",
) -> None:
    """A promoted run holding ``(source_id, version_token)`` records with retained bytes."""
    created = await store.create_acquisition_run(
        run_id, "wiki", source_scope="space:ENG", scope_fingerprint=scope
    )
    owner = f"worker-{run_id}"
    run = await store.claim_acquisition_run(
        created.id, owner, now=_NOW, expires_at=_NOW + timedelta(minutes=1)
    )
    assert run is not None
    for sequence, (source_id, version_token) in enumerate(records):
        await store.append_acquisition_record(
            run.id,
            sequence,
            _retained_source(source_id, version_token),
            lease_owner=owner,
            lease_generation=run.lease_generation,
            now=_NOW,
        )
    await store.complete_acquisition_enumeration(
        run.id, None, lease_owner=owner, lease_generation=run.lease_generation, now=_NOW
    )
    for source_id, version_token in records:
        await _retain_record(
            store,
            engine,
            data_dir,
            run,
            source_id=source_id,
            owner=owner,
            version_token=version_token,
        )
    await store.complete_snapshot_acquisition(
        run.id, lease_owner=owner, lease_generation=run.lease_generation, now=_NOW
    )
    await store.promote_snapshot_and_commit_watermark(
        run.id,
        expected_scope_fingerprint=scope,
        lease_owner=owner,
        lease_generation=run.lease_generation,
        now=_NOW,
    )


async def test_history_reuse_finds_bytes_an_incremental_manifest_leaves_out(
    store: SqliteDocStore, engine: AsyncEngine, data_dir: Path
) -> None:
    """After a delta the newest manifest holds one document; the older run still holds the rest."""
    await _promoted_run(store, engine, data_dir, "a-full", [("page-1", "v1"), ("page-2", "v1")])
    await _promoted_run(store, engine, data_dir, "z-delta", [("page-3", "v1")])

    latest = await store.latest_promoted_snapshot("wiki", "history-scope")
    assert latest is not None
    assert latest.id == "z-delta"
    assert (
        await store.reusable_record_from_verified_snapshot(
            latest.id, _retained_source("page-1", "v1")
        )
        is None
    )

    found = await store.reusable_record_from_promoted_history(
        "wiki", "history-scope", _retained_source("page-1", "v1")
    )

    assert found is not None
    assert found.run_id != latest.id
    assert found.source.source_id == "page-1"


async def test_history_reuse_checks_each_manifest_once_per_memory(
    store: SqliteDocStore,
    engine: AsyncEngine,
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A walk of unchanged documents hashed the whole older manifest for every one of them."""
    await _promoted_run(
        store, engine, data_dir, "a-full", [(f"page-{n}", "v1") for n in range(1, 6)]
    )
    await _promoted_run(store, engine, data_dir, "z-delta", [("page-9", "v1")])
    checked: list[str] = []
    real = acquisition_storage._manifest_matches  # pyright: ignore[reportPrivateUsage]

    async def counting(session: AsyncSession, run_id: str, expected: str) -> bool:
        checked.append(run_id)
        return await real(session, run_id, expected)

    monkeypatch.setattr(acquisition_storage, "_manifest_matches", counting)
    verified = ManifestVerdicts()

    for number in range(1, 6):
        found = await store.reusable_record_from_promoted_history(
            "wiki", "history-scope", _retained_source(f"page-{number}", "v1"), verified
        )
        assert found is not None
    assert checked == ["a-full"]
    assert verified.known == {"a-full": True}

    # Without a memory every call still checks, which is the contract for a caller with none.
    checked.clear()
    for number in range(1, 3):
        await store.reusable_record_from_promoted_history(
            "wiki", "history-scope", _retained_source(f"page-{number}", "v1")
        )
    assert checked == ["a-full", "a-full"]


async def test_history_reuse_checks_a_manifest_once_for_workers_that_arrive_together(
    store: SqliteDocStore,
    engine: AsyncEngine,
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _promoted_run(
        store, engine, data_dir, "a-full", [(f"page-{n}", "v1") for n in range(1, 9)]
    )
    await _promoted_run(store, engine, data_dir, "z-delta", [("page-9", "v1")])
    checked: list[str] = []
    real = acquisition_storage._manifest_matches  # pyright: ignore[reportPrivateUsage]

    async def slow(session: AsyncSession, run_id: str, expected: str) -> bool:
        checked.append(run_id)
        await asyncio.sleep(0.05)
        return await real(session, run_id, expected)

    monkeypatch.setattr(acquisition_storage, "_manifest_matches", slow)
    verified = ManifestVerdicts()

    found = await asyncio.gather(
        *(
            store.reusable_record_from_promoted_history(
                "wiki", "history-scope", _retained_source(f"page-{number}", "v1"), verified
            )
            for number in range(1, 9)
        )
    )

    assert all(record is not None for record in found)
    assert checked == ["a-full"], "eight workers asked at once and the manifest was hashed once"


async def test_history_reuse_remembers_a_manifest_that_failed_its_check(
    store: SqliteDocStore,
    engine: AsyncEngine,
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _promoted_run(store, engine, data_dir, "a-full", [("page-1", "v1"), ("page-2", "v1")])
    await _promoted_run(store, engine, data_dir, "z-delta", [("page-9", "v1")])
    checked: list[str] = []

    async def failing(_session: AsyncSession, run_id: str, _expected: str) -> bool:
        checked.append(run_id)
        return False

    monkeypatch.setattr(acquisition_storage, "_manifest_matches", failing)
    verified = ManifestVerdicts()

    for number in (1, 2):
        assert (
            await store.reusable_record_from_promoted_history(
                "wiki", "history-scope", _retained_source(f"page-{number}", "v1"), verified
            )
            is None
        )
    assert checked == ["a-full"]
    assert verified.known == {"a-full": False}


async def test_history_reuse_never_falls_back_behind_a_newer_revision_or_another_scope(
    store: SqliteDocStore, engine: AsyncEngine, data_dir: Path
) -> None:
    await _promoted_run(store, engine, data_dir, "a-full", [("page-1", "v1")])
    await _promoted_run(store, engine, data_dir, "z-newer", [("page-1", "v2")])
    await _promoted_run(
        store, engine, data_dir, "m-elsewhere", [("page-9", "v1")], scope="another-scope"
    )

    behind = await store.reusable_record_from_promoted_history(
        "wiki", "history-scope", _retained_source("page-1", "v1")
    )
    current = await store.reusable_record_from_promoted_history(
        "wiki", "history-scope", _retained_source("page-1", "v2")
    )
    other_scope = await store.reusable_record_from_promoted_history(
        "wiki", "history-scope", _retained_source("page-9", "v1")
    )

    assert behind is None, "the newest manifest naming the page holds v2"
    assert current is not None
    assert other_scope is None


async def test_concurrent_blob_reservations_preserve_backlog_and_publications(
    engine: AsyncEngine,
    data_dir: Path,
) -> None:
    limited = SqliteDocStore(engine, max_acquired_blob_backlog_bytes=10)
    await limited.ensure_workspace()
    published = make_document(source="wiki", source_id="published-before-refusal")
    await limited.upsert_document(published)
    before = await limited.find_document("wiki", "published-before-refusal")
    blobs = BlobStore(engine, data_dir, min_disk_headroom_bytes=1)
    stored = [
        await blobs.put(payload, "application/octet-stream") for payload in (b"a" * 10, b"b" * 10)
    ]
    assert all(isinstance(blob, StoredBlob) for blob in stored)

    lease = await _claimed_run(limited)
    for sequence in range(2):
        await limited.append_acquisition_record(
            lease.id,
            sequence,
            _source(f"page-{sequence}"),
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )
    await limited.complete_acquisition_enumeration(
        lease.id,
        _watermark("uncommitted-after-refusal"),
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    for sequence in range(2):
        await limited.transition_acquisition_record(
            lease.id,
            f"page-{sequence}",
            AcquisitionRecordState.DISCOVERED,
            AcquisitionRecordState.ACQUIRING,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )

    outcomes = await asyncio.gather(
        *(
            limited.transition_acquisition_record(
                lease.id,
                f"page-{sequence}",
                AcquisitionRecordState.ACQUIRING,
                AcquisitionRecordState.ACQUIRED,
                lease_owner="worker",
                lease_generation=lease.lease_generation,
                now=_NOW,
                blob_ref=blob.hash,
                acquired_source=_acquired((b"a" * 10, b"b" * 10)[sequence], f"page-{sequence}"),
                fetched_version_token="v1",  # noqa: S106 - synthetic revision
            )
            for sequence, blob in enumerate(stored)
            if isinstance(blob, StoredBlob)
        ),
        return_exceptions=True,
    )

    assert sum(not isinstance(outcome, BaseException) for outcome in outcomes) == 1
    refused = [outcome for outcome in outcomes if isinstance(outcome, CapacityRefusedError)]
    assert len(refused) == 1
    assert refused[0].diagnostic.resource is CapacityResource.ACQUIRED_BLOB_BACKLOG_BYTES
    recovered = SqliteDocStore(engine, max_acquired_blob_backlog_bytes=10)
    run = await recovered.get_acquisition_run(lease.id)
    assert run is not None
    assert run.acquired_blob_bytes == 10
    assert run.watermark_committed_at is None
    records = await recovered.list_acquisition_records(lease.id)
    assert sum(record.blob_ref is not None for record in records) == 1
    assert await recovered.find_document("wiki", "published-before-refusal") == before

    winner = next(
        index for index, outcome in enumerate(outcomes) if not isinstance(outcome, BaseException)
    )
    loser = 1 - winner
    await recovered.transition_acquisition_record(
        lease.id,
        f"page-{winner}",
        AcquisitionRecordState.ACQUIRED,
        AcquisitionRecordState.INDEXING,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    await recovered.transition_acquisition_record(
        lease.id,
        f"page-{winner}",
        AcquisitionRecordState.INDEXING,
        AcquisitionRecordState.SETTLED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    loser_blob = stored[loser]
    assert isinstance(loser_blob, StoredBlob)
    await recovered.transition_acquisition_record(
        lease.id,
        f"page-{loser}",
        AcquisitionRecordState.ACQUIRING,
        AcquisitionRecordState.ACQUIRED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
        blob_ref=loser_blob.hash,
        acquired_source=_acquired((b"a" * 10, b"b" * 10)[loser], f"page-{loser}"),
        fetched_version_token="v1",  # noqa: S106 - synthetic revision
    )
    resumed = await recovered.get_acquisition_run(lease.id)
    assert resumed is not None
    assert resumed.acquired_blob_bytes == 10, "settled bytes no longer consume backlog capacity"


async def test_eight_reuse_workers_serialize_before_read_and_keep_exact_deduped_counters(
    engine: AsyncEngine,
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All workers reach writer admission together; none performs a deferred lock upgrade."""
    store = SqliteDocStore(engine, max_acquired_blob_backlog_bytes=100)
    peer = SqliteDocStore(engine, max_acquired_blob_backlog_bytes=100)
    await store.ensure_workspace()
    blob = await BlobStore(engine, data_dir, min_disk_headroom_bytes=1).put(b"same", "text/plain")
    assert isinstance(blob, StoredBlob)
    lease = await _claimed_run(store)
    for sequence in range(8):
        source_id = f"page-{sequence}"
        await store.append_acquisition_record(
            lease.id,
            sequence,
            _source(source_id),
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )
        await store.transition_acquisition_record(
            lease.id,
            source_id,
            AcquisitionRecordState.DISCOVERED,
            AcquisitionRecordState.ACQUIRING,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )

    original = store._begin_capacity_guard  # pyright: ignore[reportPrivateUsage]
    arrived = 0
    first_inside = asyncio.Event()
    release_first = asyncio.Event()

    async def simultaneous_admission(session: AsyncSession) -> None:
        nonlocal arrived
        arrived += 1
        if arrived == 1:
            first_inside.set()
            await release_first.wait()
        await original(session)

    monkeypatch.setattr(store, "_begin_capacity_guard", simultaneous_admission)
    monkeypatch.setattr(peer, "_begin_capacity_guard", simultaneous_admission)
    tasks = [
        asyncio.create_task(
            (store if sequence % 2 == 0 else peer).transition_acquisition_record(
                lease.id,
                f"page-{sequence}",
                AcquisitionRecordState.ACQUIRING,
                AcquisitionRecordState.ACQUIRED,
                lease_owner="worker",
                lease_generation=lease.lease_generation,
                now=_NOW,
                blob_ref=blob.hash,
                acquired_source=_acquired(b"same", f"page-{sequence}"),
                snapshot_outcome=SnapshotItemOutcome.REUSED,
            )
        )
        for sequence in range(8)
    ]
    await first_inside.wait()
    await asyncio.sleep(0)
    assert arrived == 1, "seven managed writers are queued before opening transactions"
    release_first.set()
    outcomes = await asyncio.gather(*tasks)

    assert len(outcomes) == 8
    run = await store.get_acquisition_run(lease.id)
    assert run is not None
    assert (run.acquired_count, run.reused_count, run.retry_count) == (8, 8, 0)
    assert run.acquired_blob_bytes == blob.stored_bytes
    async with store.sessions() as session:
        total = (
            await session.execute(
                text("SELECT acquired_blob_bytes FROM acquisition_backlog_capacity WHERE id = 1")
            )
        ).scalar_one()
        references = (
            await session.execute(
                text("SELECT reference_count FROM acquisition_blob_backlog WHERE blob_ref = :ref"),
                {"ref": blob.hash},
            )
        ).scalar_one()
    assert total == blob.stored_bytes
    assert references == 8


async def test_canceled_writer_waiter_is_removed_without_leaking_admission(
    store: SqliteDocStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lease = await _claimed_run(store)
    for sequence in range(3):
        await store.append_acquisition_record(
            lease.id,
            sequence,
            _source(f"page-{sequence}"),
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )
    original = store._begin_capacity_guard  # pyright: ignore[reportPrivateUsage]
    first_inside = asyncio.Event()
    release_first = asyncio.Event()
    arrived = 0

    async def gated_admission(session: AsyncSession) -> None:
        nonlocal arrived
        arrived += 1
        if arrived == 1:
            first_inside.set()
            await release_first.wait()
        await original(session)

    monkeypatch.setattr(store, "_begin_capacity_guard", gated_admission)

    async def transition(sequence: int) -> None:
        await store.transition_acquisition_record(
            lease.id,
            f"page-{sequence}",
            AcquisitionRecordState.DISCOVERED,
            AcquisitionRecordState.ACQUIRING,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )

    owner = asyncio.create_task(transition(0))
    await first_inside.wait()
    canceled_waiter = asyncio.create_task(transition(1))
    successor = asyncio.create_task(transition(2))
    await asyncio.sleep(0)
    canceled_waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await canceled_waiter
    release_first.set()
    await asyncio.gather(owner, successor)

    assert arrived == 2
    async with store.sessions.begin() as session:
        await session.execute(text("BEGIN IMMEDIATE"))


async def test_busy_writer_retry_closes_each_attempt_and_returns_a_safe_typed_exhaustion(
    store: SqliteDocStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lease = await _claimed_run(store)
    for sequence in range(2):
        await store.append_acquisition_record(
            lease.id,
            sequence,
            _source(f"page-{sequence}"),
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )
    original = store._begin_capacity_guard  # pyright: ignore[reportPrivateUsage]
    attempts = 0

    async def twice_busy(session: AsyncSession) -> None:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            error = sqlite3.OperationalError("private SQL and path must not survive")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        await original(session)

    monkeypatch.setattr(store, "_begin_capacity_guard", twice_busy)
    acquired = await store.transition_acquisition_record(
        lease.id,
        "page-0",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.ACQUIRING,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    assert acquired.state is AcquisitionRecordState.ACQUIRING
    assert attempts == 3

    async def always_busy(_session: AsyncSession) -> None:
        error = sqlite3.OperationalError("SELECT private FROM /machine/path")
        error.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise error

    monkeypatch.setattr(store, "_begin_capacity_guard", always_busy)
    with pytest.raises(StorageBusyError) as exhausted:
        await store.transition_acquisition_record(
            lease.id,
            "page-1",
            AcquisitionRecordState.DISCOVERED,
            AcquisitionRecordState.ACQUIRING,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )
    assert "SELECT" not in str(exhausted.value)
    monkeypatch.setattr(store, "_begin_capacity_guard", original)
    async with store.sessions.begin() as session:
        await session.execute(text("BEGIN IMMEDIATE"))


@pytest.mark.parametrize("release_path", ["direct", "terminal_metadata"])
async def test_busy_release_generation_is_immediately_reclaimable_after_writer_recovers(
    store: SqliteDocStore,
    monkeypatch: pytest.MonkeyPatch,
    release_path: str,
) -> None:
    lease = await _claimed_run(store)
    original = store._begin_capacity_guard  # pyright: ignore[reportPrivateUsage]

    async def always_busy(_session: AsyncSession) -> None:
        error = sqlite3.OperationalError("UPDATE private lease at /machine/path")
        error.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise error

    monkeypatch.setattr(store, "_begin_capacity_guard", always_busy)
    release = (
        store.release_acquisition_lease(
            run_id=lease.id,
            owner="worker",
            generation=lease.lease_generation,
            now=_NOW,
        )
        if release_path == "direct"
        else store.record_acquisition_run_metadata(
            run_id=lease.id,
            owner="worker",
            generation=lease.lease_generation,
            now=_NOW,
            updates={"outcome": "incomplete"},
            release=True,
        )
    )
    with pytest.raises(StorageBusyError):
        await release

    monkeypatch.setattr(store, "_begin_capacity_guard", original)
    successor_store = SqliteDocStore(store.engine)
    successor = await successor_store.claim_acquisition_run(
        lease.id,
        "successor",
        now=_NOW,
        expires_at=_NOW + timedelta(minutes=1),
    )

    assert successor is not None
    assert successor.lease_owner == "successor"
    assert successor.lease_generation == lease.lease_generation + 1
    writer_state = acquisition_storage._engine_writer_state(  # pyright: ignore[reportPrivateUsage]
        successor_store
    )
    assert all(key[1] != lease.id for key in writer_state.abandoned_leases)
    assert (
        await store.claim_acquisition_run(
            lease.id,
            "unfenced-third-owner",
            now=_NOW,
            expires_at=_NOW + timedelta(minutes=1),
        )
        is None
    )


async def test_shared_blob_is_charged_once_and_remains_pinned_until_every_record_settles(
    engine: AsyncEngine,
    data_dir: Path,
) -> None:
    limited = SqliteDocStore(engine, max_acquired_blob_backlog_bytes=10)
    await limited.ensure_workspace()
    blobs = BlobStore(engine, data_dir, min_disk_headroom_bytes=1)
    shared = await blobs.put(b"same bytes", "application/octet-stream")
    replacement = await blobs.put(b"new-bytes!", "application/octet-stream")
    assert isinstance(shared, StoredBlob)
    assert isinstance(replacement, StoredBlob)
    lease = await _claimed_run(limited)

    for sequence in range(3):
        source_id = f"page-{sequence}"
        await limited.append_acquisition_record(
            lease.id,
            sequence,
            _source(source_id),
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )
        await limited.transition_acquisition_record(
            lease.id,
            source_id,
            AcquisitionRecordState.DISCOVERED,
            AcquisitionRecordState.ACQUIRING,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )

    for source_id in ("page-0", "page-1"):
        await limited.transition_acquisition_record(
            lease.id,
            source_id,
            AcquisitionRecordState.ACQUIRING,
            AcquisitionRecordState.ACQUIRED,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
            blob_ref=shared.hash,
            acquired_source=_acquired(b"same bytes", source_id),
        )

    run = await limited.get_acquisition_run(lease.id)
    assert run is not None
    assert run.acquired_blob_bytes == shared.stored_bytes

    await limited.transition_acquisition_record(
        lease.id,
        "page-0",
        AcquisitionRecordState.ACQUIRED,
        AcquisitionRecordState.INDEXING,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    await limited.transition_acquisition_record(
        lease.id,
        "page-0",
        AcquisitionRecordState.INDEXING,
        AcquisitionRecordState.SETTLED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    still_pinned = await limited.get_acquisition_run(lease.id)
    assert still_pinned is not None
    assert still_pinned.acquired_blob_bytes == shared.stored_bytes
    with pytest.raises(CapacityRefusedError):
        await limited.transition_acquisition_record(
            lease.id,
            "page-2",
            AcquisitionRecordState.ACQUIRING,
            AcquisitionRecordState.ACQUIRED,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
            blob_ref=replacement.hash,
            acquired_source=_acquired(b"new-bytes!", "page-2"),
        )

    await limited.transition_acquisition_record(
        lease.id,
        "page-1",
        AcquisitionRecordState.ACQUIRED,
        AcquisitionRecordState.INDEXING,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    await limited.transition_acquisition_record(
        lease.id,
        "page-1",
        AcquisitionRecordState.INDEXING,
        AcquisitionRecordState.SETTLED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    released = await limited.get_acquisition_run(lease.id)
    assert released is not None
    assert released.acquired_blob_bytes == 0
    await limited.transition_acquisition_record(
        lease.id,
        "page-2",
        AcquisitionRecordState.ACQUIRING,
        AcquisitionRecordState.ACQUIRED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
        blob_ref=replacement.hash,
        acquired_source=_acquired(b"new-bytes!", "page-2"),
    )


async def test_reset_releases_unfinished_acquisition_blob_capacity(
    engine: AsyncEngine,
    data_dir: Path,
) -> None:
    limited = SqliteDocStore(engine, max_acquired_blob_backlog_bytes=10)
    await limited.ensure_workspace()
    blobs = BlobStore(engine, data_dir, min_disk_headroom_bytes=1)
    before = await blobs.put(b"old-bytes!", "application/octet-stream")
    after = await blobs.put(b"new-bytes!", "application/octet-stream")
    assert isinstance(before, StoredBlob)
    assert isinstance(after, StoredBlob)

    stale = await _claimed_run(limited, "stale-before-reset")
    await limited.append_acquisition_record(
        stale.id,
        0,
        _source("old"),
        lease_owner="worker",
        lease_generation=stale.lease_generation,
        now=_NOW,
    )
    await limited.transition_acquisition_record(
        stale.id,
        "old",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.ACQUIRING,
        lease_owner="worker",
        lease_generation=stale.lease_generation,
        now=_NOW,
    )
    await limited.transition_acquisition_record(
        stale.id,
        "old",
        AcquisitionRecordState.ACQUIRING,
        AcquisitionRecordState.ACQUIRED,
        lease_owner="worker",
        lease_generation=stale.lease_generation,
        now=_NOW,
        blob_ref=before.hash,
        acquired_source=_acquired(b"old-bytes!", "old"),
    )

    await limited.reset_derived()

    settled = await limited.get_acquisition_run(stale.id)
    assert settled is not None
    assert settled.state is AcquisitionRunState.SETTLED
    assert settled.acquired_blob_bytes == 0
    async with limited.sessions() as session:
        assert await session.scalar(text("SELECT count(*) FROM acquisition_blob_backlog")) == 0
        assert (
            await session.scalar(
                text("SELECT acquired_blob_bytes FROM acquisition_backlog_capacity WHERE id = 1")
            )
            == 0
        )

    successor = await _claimed_run(limited, "admitted-after-reset")
    await limited.append_acquisition_record(
        successor.id,
        0,
        _source("new"),
        lease_owner="worker",
        lease_generation=successor.lease_generation,
        now=_NOW,
    )
    await limited.transition_acquisition_record(
        successor.id,
        "new",
        AcquisitionRecordState.DISCOVERED,
        AcquisitionRecordState.ACQUIRING,
        lease_owner="worker",
        lease_generation=successor.lease_generation,
        now=_NOW,
    )
    admitted = await limited.transition_acquisition_record(
        successor.id,
        "new",
        AcquisitionRecordState.ACQUIRING,
        AcquisitionRecordState.ACQUIRED,
        lease_owner="worker",
        lease_generation=successor.lease_generation,
        now=_NOW,
        blob_ref=after.hash,
        acquired_source=_acquired(b"new-bytes!", "new"),
    )
    assert admitted.state is AcquisitionRecordState.ACQUIRED


async def test_lowered_backlog_limit_never_blocks_capacity_releasing_transitions(
    engine: AsyncEngine,
    data_dir: Path,
) -> None:
    initial = SqliteDocStore(engine, max_acquired_blob_backlog_bytes=100)
    await initial.ensure_workspace()
    blobs = BlobStore(engine, data_dir, min_disk_headroom_bytes=1)
    stored = [
        await blobs.put(bytes([value]) * 10, "application/octet-stream") for value in range(3)
    ]
    assert all(isinstance(blob, StoredBlob) for blob in stored)
    lease = await _claimed_run(initial)
    for sequence, blob in enumerate(stored):
        assert isinstance(blob, StoredBlob)
        source_id = f"page-{sequence}"
        await initial.append_acquisition_record(
            lease.id,
            sequence,
            _source(source_id),
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )
        await initial.transition_acquisition_record(
            lease.id,
            source_id,
            AcquisitionRecordState.DISCOVERED,
            AcquisitionRecordState.ACQUIRING,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )
        await initial.transition_acquisition_record(
            lease.id,
            source_id,
            AcquisitionRecordState.ACQUIRING,
            AcquisitionRecordState.ACQUIRED,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
            blob_ref=blob.hash,
            acquired_source=_acquired(bytes([sequence]) * 10, source_id),
            fetched_version_token="v1",  # noqa: S106 - synthetic revision
        )

    reduced = SqliteDocStore(engine, max_acquired_blob_backlog_bytes=10)
    await reduced.transition_acquisition_record(
        lease.id,
        "page-0",
        AcquisitionRecordState.ACQUIRED,
        AcquisitionRecordState.INDEXING,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    await reduced.transition_acquisition_record(
        lease.id,
        "page-0",
        AcquisitionRecordState.INDEXING,
        AcquisitionRecordState.SETTLED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )

    run = await reduced.get_acquisition_run(lease.id)
    assert run is not None
    assert run.acquired_blob_bytes == 20


async def test_retry_and_reacquire_keep_retained_bytes_in_backlog_accounting(
    engine: AsyncEngine,
    data_dir: Path,
) -> None:
    limited = SqliteDocStore(engine, max_acquired_blob_backlog_bytes=10)
    await limited.ensure_workspace()
    blobs = BlobStore(engine, data_dir, min_disk_headroom_bytes=1)
    first = await blobs.put(b"a" * 10, "application/octet-stream")
    second = await blobs.put(b"b" * 10, "application/octet-stream")
    assert isinstance(first, StoredBlob)
    assert isinstance(second, StoredBlob)
    lease = await _claimed_run(limited)
    for sequence in range(2):
        await limited.append_acquisition_record(
            lease.id,
            sequence,
            _source(f"page-{sequence}"),
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )
    await limited.complete_acquisition_enumeration(
        lease.id,
        None,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    for sequence in range(2):
        await limited.transition_acquisition_record(
            lease.id,
            f"page-{sequence}",
            AcquisitionRecordState.DISCOVERED,
            AcquisitionRecordState.ACQUIRING,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )
    await limited.transition_acquisition_record(
        lease.id,
        "page-0",
        AcquisitionRecordState.ACQUIRING,
        AcquisitionRecordState.ACQUIRED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
        blob_ref=first.hash,
        acquired_source=_acquired(b"a" * 10, "page-0"),
    )
    await limited.transition_acquisition_record(
        lease.id,
        "page-0",
        AcquisitionRecordState.ACQUIRED,
        AcquisitionRecordState.RETRY,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    await limited.transition_acquisition_record(
        lease.id,
        "page-0",
        AcquisitionRecordState.RETRY,
        AcquisitionRecordState.ACQUIRING,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )

    retrying = await limited.get_acquisition_run(lease.id)
    assert retrying is not None
    assert retrying.acquired_blob_bytes == 10
    with pytest.raises(CapacityRefusedError):
        await limited.transition_acquisition_record(
            lease.id,
            "page-1",
            AcquisitionRecordState.ACQUIRING,
            AcquisitionRecordState.ACQUIRED,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
            blob_ref=second.hash,
            acquired_source=_acquired(b"b" * 10, "page-1"),
        )


async def test_migration_preserves_publications_and_creates_no_backlog(data_dir: Path) -> None:
    """A document published before the journal existed survives the upgrade, unchanged.

    The row is seeded in **SQL** rather than through ``SqliteDocStore``, and the reason is the
    pinned revision: the ORM's mapping is the current one, so every column added to ``documents``
    after ``6e31b7d592ac`` appears in the ``SELECT`` it emits and in none of the rows it is
    reading. That fails on the column rather than on anything this test is about — and fails
    again for whoever adds the next one. ``tests/test_storage_migrations.py::_seed`` is the same
    idiom for the same reason.
    """
    engine = create_engine(data_dir)
    try:
        await upgrade(engine, revision="6e31b7d592ac")
        store = SqliteDocStore(engine)
        await store.ensure_workspace()
        published = make_document(source="wiki", source_id="already-indexed")
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO documents (id, publication_id, workspace_id, source, source_id, "
                    "uri, title, media_type, content_hash, status, metadata, created_at, "
                    "updated_at) VALUES (:id, 'legacy', :workspace, :source, :source_id, :uri, "
                    ":title, :media_type, :content_hash, 'indexed', '{}', :now, :now)"
                ),
                {
                    "id": published.id,
                    "workspace": store.workspace_id,
                    "source": published.source,
                    "source_id": published.source_id,
                    "uri": published.uri,
                    "title": published.title,
                    "media_type": published.media_type,
                    "content_hash": published.content_hash,
                    "now": datetime.now(UTC).isoformat(),
                },
            )

        await upgrade(engine)

        after = await store.find_document("wiki", "already-indexed")
        assert after is not None
        assert (after.id, after.source_id, after.content_hash, after.publication_id) == (
            published.id,
            published.source_id,
            published.content_hash,
            "legacy",
        )
        assert await store.latest_unsettled_acquisition_run("wiki") is None
    finally:
        await engine.dispose()


async def test_migration_does_not_forge_legacy_unchanged_coverage_into_a_complete_snapshot(
    data_dir: Path,
) -> None:
    engine = create_engine(data_dir)
    try:
        await upgrade(engine, revision="c41d7ea923b8")
        store = SqliteDocStore(engine)
        await store.ensure_workspace()
        timestamp = "2026-08-15T13:00:00+00:00"
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO connectors "
                    "(id, workspace_id, name, type, config, watermark, sync_interval_seconds, "
                    "status, metadata, created_at) VALUES "
                    "('default:wiki', 'default', 'wiki', 'wiki', '{}', NULL, 300, "
                    "'active', '{}', :timestamp)"
                ),
                {"timestamp": timestamp},
            )
            await connection.execute(
                text(
                    "INSERT INTO acquisition_runs "
                    "(id, workspace_id, connector_id, connector_name, state, base_watermark, "
                    "candidate_watermark, enumeration_completed_at, watermark_committed_at, "
                    "lease_generation, discovered_count, acquired_count, indexed_count, "
                    "unchanged_count, retry_count, metadata_bytes, acquired_blob_bytes, "
                    "created_at, updated_at) VALUES "
                    "('legacy-run', 'default', 'default:wiki', 'wiki', 'settled', NULL, NULL, "
                    ":timestamp, :timestamp, 0, 1, 0, 0, 1, 0, 1, 0, :timestamp, :timestamp)"
                ),
                {"timestamp": timestamp},
            )
            await connection.execute(
                text(
                    "INSERT INTO acquisition_records "
                    "(id, run_id, workspace_id, connector_id, sequence, source_id, "
                    "source_record, state, blob_ref, acquired_source, attempts, created_at, "
                    "updated_at) VALUES "
                    "('legacy-record', 'legacy-run', 'default', 'default:wiki', 0, "
                    "'private-source-do-not-print', '{}', 'unchanged', NULL, NULL, 0, "
                    ":timestamp, :timestamp)"
                ),
                {"timestamp": timestamp},
            )

        await upgrade(engine)

        migrated = await store.get_acquisition_run("legacy-run")
        assert migrated is not None
        assert migrated.acquisition_completed_at is None
        assert migrated.promoted_at is None
        assert migrated.completeness is None
        assert migrated.membership_hash == "legacy-unverified"
        assert migrated.omission_count == 1
        assert migrated.omission_reasons == {AcquisitionFailureCode.LEGACY_UNVERIFIED: 1}
        assert await store.latest_promoted_snapshot("wiki", "") is None
    finally:
        await engine.dispose()


async def test_migration_redacts_untyped_legacy_record_diagnostics_and_remains_resumable(
    data_dir: Path,
) -> None:
    engine = create_engine(data_dir)
    secret = "private-diagnostic-sentinel-do-not-print"  # noqa: S105 - redaction fixture
    try:
        await upgrade(engine, revision="c41d7ea923b8")
        store = SqliteDocStore(engine)
        await store.ensure_workspace()
        timestamp = "2026-08-15T13:00:00+00:00"
        diagnostics: list[str | None] = [
            json.dumps(secret),
            json.dumps([secret]),
            None,
            json.dumps(
                {
                    "stage": "acquisition",
                    "code": "not-a-real-code",
                    "retryable": True,
                    "private": secret,
                }
            ),
            json.dumps(
                {
                    "source_id": "public-source-shaped-diagnostic",
                    "uri": f"https://example.test/?private={secret}",
                    "media_type": "text/plain",
                }
            ),
            f"{{malformed-{secret}",
            json.dumps({"stage": "acquisition", "code": "authentication", "retryable": True}),
        ]
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO connectors "
                    "(id, workspace_id, name, type, config, watermark, sync_interval_seconds, "
                    "status, metadata, created_at) VALUES "
                    "('default:legacy-diagnostics', 'default', 'legacy-diagnostics', 'wiki', "
                    "'{}', NULL, 300, 'active', '{}', :timestamp)"
                ),
                {"timestamp": timestamp},
            )
            await connection.execute(
                text(
                    "INSERT INTO acquisition_runs "
                    "(id, workspace_id, connector_id, connector_name, state, base_watermark, "
                    "candidate_watermark, enumeration_completed_at, lease_generation, "
                    "discovered_count, acquired_count, indexed_count, unchanged_count, "
                    "retry_count, metadata_bytes, acquired_blob_bytes, created_at, updated_at) "
                    "VALUES ('legacy-diagnostics-run', 'default', "
                    "'default:legacy-diagnostics', 'legacy-diagnostics', 'acquiring', NULL, NULL, "
                    ":timestamp, 0, 7, 0, 0, 7, 0, 7, 0, :timestamp, :timestamp)"
                ),
                {"timestamp": timestamp},
            )
            for sequence, diagnostic in enumerate(diagnostics):
                await connection.execute(
                    text(
                        "INSERT INTO acquisition_records "
                        "(id, run_id, workspace_id, connector_id, sequence, source_id, "
                        "source_record, state, blob_ref, acquired_source, attempts, diagnostic, "
                        "created_at, updated_at) VALUES "
                        "(:id, 'legacy-diagnostics-run', 'default', "
                        "'default:legacy-diagnostics', :sequence, :source_id, :source_record, "
                        "'unchanged', NULL, NULL, 0, :diagnostic, :timestamp, :timestamp)"
                    ),
                    {
                        "id": f"legacy-diagnostic-{sequence}",
                        "sequence": sequence,
                        "source_id": f"public-source-{sequence}",
                        "source_record": json.dumps(
                            _source(f"public-source-{sequence}").model_dump(mode="json")
                        ),
                        "diagnostic": diagnostic,
                        "timestamp": timestamp,
                    },
                )

        await upgrade(engine)

        records = await store.list_acquisition_records("legacy-diagnostics-run")
        assert len(records) == 7
        snapshot_diagnostics = [record.snapshot_diagnostic for record in records]
        assert all(diagnostic is not None for diagnostic in snapshot_diagnostics)
        assert [
            diagnostic.code for diagnostic in snapshot_diagnostics if diagnostic is not None
        ] == [
            AcquisitionFailureCode.LEGACY_UNVERIFIED,
            AcquisitionFailureCode.LEGACY_UNVERIFIED,
            AcquisitionFailureCode.LEGACY_UNVERIFIED,
            AcquisitionFailureCode.LEGACY_UNVERIFIED,
            AcquisitionFailureCode.LEGACY_UNVERIFIED,
            AcquisitionFailureCode.LEGACY_UNVERIFIED,
            AcquisitionFailureCode.AUTHENTICATION,
        ]
        assert secret not in str(records)
        claimed = await store.claim_acquisition_run(
            "legacy-diagnostics-run",
            "worker",
            now=_NOW,
            expires_at=_NOW + timedelta(minutes=1),
        )
        assert claimed is not None
        with pytest.raises(AcquisitionCoverageError, match="7 required source records") as refused:
            await store.complete_snapshot_acquisition(
                claimed.id,
                lease_owner="worker",
                lease_generation=claimed.lease_generation,
                now=_NOW,
            )
        assert secret not in str(refused.value)
        persisted = await store.get_acquisition_run(claimed.id)
        assert persisted is not None
        assert persisted.acquisition_completed_at is None
        assert persisted.promoted_at is None
        assert persisted.omission_count == 7
        assert persisted.omission_reasons == {
            AcquisitionFailureCode.LEGACY_UNVERIFIED: 6,
            AcquisitionFailureCode.AUTHENTICATION: 1,
        }
        assert not await store.verify_snapshot_manifest(claimed.id)
        assert await store.latest_promoted_snapshot("legacy-diagnostics", "") is None

        await downgrade(engine, "c41d7ea923b8")
        assert await current(engine) == "c41d7ea923b8"
    finally:
        await engine.dispose()


async def test_snapshot_migration_downgrade_refuses_promoted_manifests_with_redacted_count(
    data_dir: Path,
) -> None:
    engine = create_engine(data_dir)
    try:
        await upgrade(engine)
        store = SqliteDocStore(engine)
        await store.ensure_workspace()
        secret_scope = "private-scope-token-do-not-print"  # noqa: S105 - redaction fixture
        created = await store.create_acquisition_run(
            "promoted-for-downgrade",
            "wiki",
            source_scope=secret_scope,
            scope_fingerprint="private-fingerprint-do-not-print",
        )
        run = await store.claim_acquisition_run(
            created.id,
            "worker",
            now=_NOW,
            expires_at=_NOW + timedelta(minutes=1),
        )
        assert run is not None
        await store.complete_acquisition_enumeration(
            run.id,
            None,
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.complete_snapshot_acquisition(
            run.id,
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.promote_snapshot_and_commit_watermark(
            run.id,
            expected_scope_fingerprint=run.scope_fingerprint,
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )

        with pytest.raises(RuntimeError, match=r"1 promoted manifest\(s\)") as refused:
            await downgrade(engine, "c41d7ea923b8")
        assert secret_scope not in str(refused.value)
        assert run.scope_fingerprint not in str(refused.value)
        assert await current(engine) == head_revision()
    finally:
        await engine.dispose()


async def test_incomplete_scope_inventory_can_neither_commit_nor_appear_complete(
    store: SqliteDocStore,
) -> None:
    created = await store.create_acquisition_run(
        "legacy-local-inventory",
        "wiki",
        scope_fingerprint="legacy-local",
        scope_inventory_complete=False,
        promotion_policy=SnapshotPromotionPolicy.ALLOW_OMISSIONS,
    )
    claimed = await store.claim_acquisition_run(
        created.id,
        "worker",
        now=_NOW,
        expires_at=_NOW + timedelta(minutes=1),
    )
    assert claimed is not None
    await store.complete_acquisition_enumeration(
        claimed.id,
        _watermark("must-not-commit"),
        lease_owner="worker",
        lease_generation=claimed.lease_generation,
        now=_NOW,
    )
    with pytest.raises(AcquisitionCoverageError, match="cannot commit a watermark"):
        await store.complete_snapshot_acquisition(
            claimed.id,
            lease_owner="worker",
            lease_generation=claimed.lease_generation,
            now=_NOW,
        )
    refused = await store.get_acquisition_run(claimed.id)
    assert refused is not None
    assert refused.acquisition_completed_at is None
    assert refused.promoted_at is None
    assert refused.watermark_committed_at is None


async def test_downgrade_refuses_to_discard_acquisition_backlog(data_dir: Path) -> None:
    engine = create_engine(data_dir)
    try:
        await upgrade(engine)
        store = SqliteDocStore(engine)
        await store.ensure_workspace()
        await _claimed_run(store, "private-enumerating-run", "enumerating-source")

        acquiring = await _claimed_run(
            store, "private-acquiring-run", "acquiring-source", "acquiring-worker"
        )
        await store.complete_acquisition_enumeration(
            acquiring.id,
            None,
            lease_owner="acquiring-worker",
            lease_generation=acquiring.lease_generation,
            now=_NOW,
        )

        indexing = await _claimed_run(
            store, "private-indexing-run", "indexing-source", "indexing-worker"
        )
        await store.complete_acquisition_enumeration(
            indexing.id,
            None,
            lease_owner="indexing-worker",
            lease_generation=indexing.lease_generation,
            now=_NOW,
        )
        await store.transition_acquisition_run(
            indexing.id,
            AcquisitionRunState.ACQUIRING,
            AcquisitionRunState.INDEXING,
            lease_owner="indexing-worker",
            lease_generation=indexing.lease_generation,
            now=_NOW,
        )

        retry = await _claimed_run(store, "private-retry-run", "retry-source", "retry-worker")
        await store.append_acquisition_record(
            retry.id,
            0,
            _source("private-source-id"),
            lease_owner="retry-worker",
            lease_generation=retry.lease_generation,
            now=_NOW,
        )
        await store.complete_acquisition_enumeration(
            retry.id,
            None,
            lease_owner="retry-worker",
            lease_generation=retry.lease_generation,
            now=_NOW,
        )
        await store.transition_acquisition_record(
            retry.id,
            "private-source-id",
            AcquisitionRecordState.DISCOVERED,
            AcquisitionRecordState.ACQUIRING,
            lease_owner="retry-worker",
            lease_generation=retry.lease_generation,
            now=_NOW,
        )
        await store.transition_acquisition_record(
            retry.id,
            "private-source-id",
            AcquisitionRecordState.ACQUIRING,
            AcquisitionRecordState.RETRY,
            lease_owner="retry-worker",
            lease_generation=retry.lease_generation,
            now=_NOW,
        )

        with pytest.raises(
            RuntimeError, match=r"4 unsettled run\(s\), 1 pending record\(s\)"
        ) as raised:
            await downgrade(engine, "6e31b7d592ac")
        assert "private-retry-run" not in str(raised.value)
        assert "private-source-id" not in str(raised.value)
    finally:
        await engine.dispose()


async def test_downgrade_discards_only_fully_settled_journal_history(data_dir: Path) -> None:
    engine = create_engine(data_dir)
    try:
        await upgrade(engine)
        store = SqliteDocStore(engine)
        await store.ensure_workspace()
        run = await _claimed_run(store)
        await store.append_acquisition_record(
            run.id,
            0,
            _source(),
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.complete_acquisition_enumeration(
            run.id,
            None,
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.transition_acquisition_record(
            run.id,
            "page-1",
            AcquisitionRecordState.DISCOVERED,
            AcquisitionRecordState.UNCHANGED,
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.transition_acquisition_run(
            run.id,
            AcquisitionRunState.ACQUIRING,
            AcquisitionRunState.SETTLED,
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )

        await downgrade(engine, "6e31b7d592ac")

        assert await current(engine) == "6e31b7d592ac"
    finally:
        await engine.dispose()


async def test_acquired_envelope_downgrade_refuses_with_aggregate_redacted_count(
    data_dir: Path,
) -> None:
    engine = create_engine(data_dir)
    try:
        await upgrade(engine)
        store = SqliteDocStore(engine)
        await store.ensure_workspace()
        secret_id = "private-source-token-do-not-print"  # noqa: S105 - redaction fixture
        secret_uri = "https://example.test/private?credential=do-not-print"  # noqa: S105 - fixture
        body = b"private body text must not appear"
        blob = await BlobStore(engine, data_dir).put(body, "text/plain")
        assert isinstance(blob, StoredBlob)
        run = await _claimed_run(store)
        await store.append_acquisition_record(
            run.id,
            0,
            _source(secret_id, uri=secret_uri),
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.complete_acquisition_enumeration(
            run.id,
            None,
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.transition_acquisition_record(
            run.id,
            secret_id,
            AcquisitionRecordState.DISCOVERED,
            AcquisitionRecordState.ACQUIRING,
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
        )
        await store.transition_acquisition_record(
            run.id,
            secret_id,
            AcquisitionRecordState.ACQUIRING,
            AcquisitionRecordState.ACQUIRED,
            lease_owner="worker",
            lease_generation=run.lease_generation,
            now=_NOW,
            blob_ref=blob.hash,
            acquired_source=_acquired(body, secret_id),
        )

        # Downstream migrations are clean here; isolate this migration's own refusal boundary.
        await downgrade(engine, "c41d7ea923b8")
        with pytest.raises(RuntimeError) as refused:
            await downgrade(engine, "f7c2a91d4e63")

        message = str(refused.value)
        assert "1 recoverable snapshot records" in message
        assert secret_id not in message
        assert secret_uri not in message
        assert body.decode() not in message
        # The envelope migration was isolated before exercising its own downgrade refusal.
        assert await current(engine) == "c41d7ea923b8"
    finally:
        await engine.dispose()


# --- Batched and set-based record transitions -------------------------------------------------
#
# ``transition_acquisition_records`` and ``settle_acquired_records`` exist to cut the number of
# writer transactions a large sweep costs. They are only correct if the end state is exactly what
# the one-transaction-per-edge API produces, so most of these tests run the same scenario twice,
# once each way, against two identical databases and compare everything an observer can see.

_DISC = AcquisitionRecordState.DISCOVERED
_ACQUIRING = AcquisitionRecordState.ACQUIRING
_ACQUIRED = AcquisitionRecordState.ACQUIRED
_INDEXING = AcquisitionRecordState.INDEXING
_SETTLED = AcquisitionRecordState.SETTLED
_RETRY = AcquisitionRecordState.RETRY
_UNCHANGED = AcquisitionRecordState.UNCHANGED

_RUN_COUNTERS = (
    "acquired_count",
    "indexed_count",
    "unchanged_count",
    "reused_count",
    "retry_count",
    "acquired_blob_bytes",
)

_RETRY_DIAGNOSTIC = AcquisitionDiagnostic(
    stage=AcquisitionStage.ACQUISITION,
    code=AcquisitionFailureCode.FETCH_FAILED,
    retryable=True,
)


@asynccontextmanager
async def _twin_database(
    tmp_path: Path, migrated_template: Path
) -> AsyncGenerator[tuple[AsyncEngine, SqliteDocStore, BlobStore]]:
    """A second, identical migrated database, so one scenario can be run both ways."""
    directory = tmp_path / "twin-data"
    prepare_data_dir(directory)
    shutil.copy2(migrated_template, database_path(directory))
    built = create_engine(directory)
    try:
        twin = SqliteDocStore(built)
        await twin.ensure_workspace()
        yield built, twin, BlobStore(built, directory)
    finally:
        await built.dispose()


async def _journaled_run(store: SqliteDocStore, count: int, run_id: str = "run") -> AcquisitionRun:
    """A claimed run whose ``count`` records are journaled and whose enumeration is complete."""
    lease = await _claimed_run(store, run_id)
    for sequence in range(count):
        await store.append_acquisition_record(
            run_id,
            sequence,
            _source(f"page-{sequence}"),
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )
    await store.complete_acquisition_enumeration(
        run_id,
        None,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    return lease


def _body(index: int) -> bytes:
    return f"retained body {index}".encode()


async def _put_bodies(blobs: BlobStore, count: int) -> list[str]:
    hashes: list[str] = []
    for index in range(count):
        stored = await blobs.put(_body(index), "text/html")
        assert isinstance(stored, StoredBlob)
        hashes.append(stored.hash)
    return hashes


def _edge(
    index: int,
    expected: AcquisitionRecordState,
    target: AcquisitionRecordState,
    *,
    blob_hash: str | None = None,
    body_index: int | None = None,
    diagnostic: AcquisitionDiagnostic | None = None,
    snapshot_outcome: SnapshotItemOutcome | None = None,
) -> RecordEdge:
    """One edge for ``page-{index}``; an ACQUIRED edge carries the evidence of one body."""
    source_id = f"page-{index}"
    if target is not _ACQUIRED:
        return RecordEdge(source_id, expected, target, diagnostic=diagnostic)
    return RecordEdge(
        source_id,
        expected,
        target,
        blob_ref=blob_hash,
        acquired_source=_acquired(_body(index if body_index is None else body_index), source_id),
        fetched_version_token="v1",  # noqa: S106 - source revision, not a credential
        diagnostic=diagnostic,
        snapshot_outcome=snapshot_outcome,
    )


async def _apply_one_by_one(
    store: SqliteDocStore, run_id: str, edges: list[RecordEdge], lease: AcquisitionRun
) -> None:
    """The reference semantics: every edge in its own transaction."""
    for edge in edges:
        await store.transition_acquisition_record(
            run_id,
            edge.source_id,
            edge.expected,
            edge.target,
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
            blob_ref=edge.blob_ref,
            acquired_source=edge.acquired_source,
            fetched_version_token=edge.fetched_version_token,
            diagnostic=edge.diagnostic,
            snapshot_outcome=edge.snapshot_outcome,
        )


class _RecordView(NamedTuple):
    """The fields of a journaled record a transition can change, minus its timestamps."""

    sequence: int
    source_id: str
    state: AcquisitionRecordState
    snapshot_outcome: SnapshotItemOutcome | None
    blob_ref: str | None
    acquired_source: AcquiredSource | None
    fetched_version_token: str | None
    attempts: int
    diagnostic: AcquisitionDiagnostic | None
    snapshot_diagnostic: AcquisitionDiagnostic | None


@dataclass(frozen=True)
class _Observed:
    """Everything a reader can see of one run: its records, counters and the global ledger."""

    records: list[_RecordView]
    counters: dict[str, int]
    capacity: int
    ledger: list[tuple[str, int, int]]

    @property
    def states(self) -> dict[str, AcquisitionRecordState]:
        return {record.source_id: record.state for record in self.records}


class _Fence(TypedDict):
    lease_owner: str
    lease_generation: int
    now: datetime


def _fence(lease: AcquisitionRun) -> _Fence:
    return {"lease_owner": "worker", "lease_generation": lease.lease_generation, "now": _NOW}


async def _observed(engine: AsyncEngine, store: SqliteDocStore, run_id: str = "run") -> _Observed:
    records = await store.list_acquisition_records(run_id, limit=1000)
    run = await store.get_acquisition_run(run_id)
    assert run is not None
    async with engine.connect() as connection:
        capacity = (
            await connection.execute(
                text("SELECT acquired_blob_bytes FROM acquisition_backlog_capacity WHERE id = 1")
            )
        ).scalar_one()
        ledger = [
            (str(row[0]), int(row[1]), int(row[2]))
            for row in (
                await connection.execute(
                    text(
                        "SELECT blob_ref, reference_count, stored_bytes "
                        "FROM acquisition_blob_backlog ORDER BY blob_ref"
                    )
                )
            ).all()
        ]
    return _Observed(
        records=[
            _RecordView(
                record.sequence,
                record.source.source_id,
                record.state,
                record.snapshot_outcome,
                record.blob_ref,
                record.acquired_source,
                record.fetched_version_token,
                record.attempts,
                record.diagnostic,
                record.snapshot_diagnostic,
            )
            for record in records
        ],
        counters={name: int(getattr(run, name)) for name in _RUN_COUNTERS},
        capacity=int(capacity),
        ledger=ledger,
    )


async def test_batched_edges_equal_the_same_edges_applied_one_at_a_time(
    engine: AsyncEngine,
    data_dir: Path,
    store: SqliteDocStore,
    tmp_path: Path,
    migrated_template: Path,
) -> None:
    """A batch is only a cheaper way to apply edges, never a different outcome.

    The scenario touches every aggregate a transition maintains: retained blobs (acquired bytes
    and the global backlog ledger), a reused outcome, an unchanged record, a retry that never
    held a blob and a retry that did.
    """
    count = 7

    def edges(hashes: list[str]) -> list[RecordEdge]:
        discovered = [_edge(index, _DISC, _ACQUIRING) for index in range(6)]
        return [
            *discovered,
            _edge(0, _ACQUIRING, _ACQUIRED, blob_hash=hashes[0]),
            _edge(1, _ACQUIRING, _ACQUIRED, blob_hash=hashes[1]),
            _edge(2, _ACQUIRING, _ACQUIRED, blob_hash=hashes[2]),
            _edge(
                3,
                _ACQUIRING,
                _ACQUIRED,
                blob_hash=hashes[3],
                snapshot_outcome=SnapshotItemOutcome.REUSED,
            ),
            _edge(4, _ACQUIRING, _RETRY, diagnostic=_RETRY_DIAGNOSTIC),
            _edge(5, _ACQUIRING, _ACQUIRED, blob_hash=hashes[5]),
            _edge(5, _ACQUIRED, _RETRY),
            RecordEdge("page-6", _DISC, _UNCHANGED),
        ]

    # One run, applied one edge per transaction.
    reference_lease = await _journaled_run(store, count)
    reference_hashes = await _put_bodies(BlobStore(engine, data_dir), count)
    await _apply_one_by_one(store, "run", edges(reference_hashes), reference_lease)
    reference = await _observed(engine, store)

    async with _twin_database(tmp_path, migrated_template) as (twin_engine, twin, twin_blobs):
        batch_lease = await _journaled_run(twin, count)
        batch_hashes = await _put_bodies(twin_blobs, count)
        assert batch_hashes == reference_hashes
        applied = await twin.transition_acquisition_records(
            "run",
            edges(batch_hashes),
            lease_owner="worker",
            lease_generation=batch_lease.lease_generation,
            now=_NOW,
        )
        batched = await _observed(twin_engine, twin)

    assert len(applied) == len(edges(batch_hashes))
    assert batched == reference
    # The comparison is only meaningful if the scenario actually moved every aggregate.
    counters = reference.counters
    assert counters["acquired_count"] == 4
    assert counters["reused_count"] == 1
    assert counters["unchanged_count"] == 1
    assert counters["retry_count"] == 2
    assert counters["acquired_blob_bytes"] > 0
    assert reference.ledger


async def _assert_exact_acquisition_backlog(engine: AsyncEngine) -> None:
    async with engine.connect() as connection:
        exact = (
            await connection.execute(
                text(
                    "SELECT r.blob_ref, count(*), b.stored_bytes "
                    "FROM acquisition_records r JOIN acquisition_runs a ON a.id = r.run_id "
                    "JOIN blobs b ON b.hash = r.blob_ref "
                    "WHERE a.state != 'settled' AND r.state IN "
                    "('discovered', 'acquiring', 'acquired', 'unchanged', 'indexing', 'retry') "
                    "GROUP BY r.blob_ref, b.stored_bytes ORDER BY r.blob_ref"
                )
            )
        ).all()
        ledger = (
            await connection.execute(
                text(
                    "SELECT blob_ref, reference_count, stored_bytes "
                    "FROM acquisition_blob_backlog ORDER BY blob_ref"
                )
            )
        ).all()
        assert ledger == exact
        assert await connection.scalar(
            text("SELECT acquired_blob_bytes FROM acquisition_backlog_capacity")
        ) == sum(row[2] for row in exact)


async def _cancel_cleanup_after_flush(
    store: SqliteDocStore,
    cutoff: datetime,
    before: _Observed,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = acquisition_storage._release_blob_backlog_pins  # pyright: ignore[reportPrivateUsage]
    flushed = asyncio.Event()

    async def interrupted(session: AsyncSession, *args: Any, **kwargs: Any) -> None:
        await release(session, *args, **kwargs)
        await session.flush()
        flushed.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as patch:
        patch.setattr(acquisition_storage, "_release_blob_backlog_pins", interrupted)
        cleanup = asyncio.create_task(store.cleanup_acquisition_history(cutoff))
        try:
            await asyncio.wait_for(flushed.wait(), 5)
            assert await _observed(store.engine, store) == before
        finally:
            cleanup.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cleanup


async def test_cleanup_batches_and_settlement_release_only_their_blob_pins(
    engine: AsyncEngine,
    data_dir: Path,
    store: SqliteDocStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(acquisition_storage, "MAX_CLEANUP_RECORDS", 2)
    lease = await _journaled_run(store, 3)
    shared, old_only = await _put_bodies(BlobStore(engine, data_dir), 2)
    await store.transition_acquisition_records(
        lease.id,
        [
            *[_edge(index, _DISC, _ACQUIRING) for index in range(3)],
            _edge(0, _ACQUIRING, _ACQUIRED, blob_hash=shared),
            _edge(1, _ACQUIRING, _ACQUIRED, blob_hash=old_only),
            _edge(2, _ACQUIRING, _ACQUIRED, blob_hash=shared, body_index=0),
        ],
        **_fence(lease),
    )
    await store.complete_snapshot_acquisition(lease.id, **_fence(lease))
    await store.promote_snapshot_and_commit_watermark(
        lease.id, expected_scope_fingerprint=lease.scope_fingerprint, **_fence(lease)
    )
    assert await store.verify_snapshot_manifest(lease.id)
    async with engine.begin() as connection:
        await connection.execute(
            text("UPDATE acquisition_runs SET superseded_at = updated_at WHERE id = :id"),
            {"id": lease.id},
        )

    neighbor = SqliteDocStore(engine, workspace_id="neighbor")
    await neighbor.ensure_workspace()
    neighbor_lease = await _journaled_run(neighbor, 1, "neighbor-run")
    await neighbor.transition_acquisition_records(
        neighbor_lease.id,
        [
            _edge(0, _DISC, _ACQUIRING),
            RecordEdge(
                "page-0",
                _ACQUIRING,
                _UNCHANGED,
                blob_ref=shared,
                acquired_source=_acquired(_body(0), "page-0"),
            ),
        ],
        **_fence(neighbor_lease),
    )
    await _assert_exact_acquisition_backlog(engine)
    before = await _observed(engine, store)
    cutoff = datetime(2100, 1, 1, tzinfo=UTC)

    await _cancel_cleanup_after_flush(store, cutoff, before, monkeypatch)
    assert await _observed(engine, store) == before
    assert await store.verify_snapshot_manifest(lease.id)
    await _assert_exact_acquisition_backlog(engine)

    assert await store.cleanup_acquisition_history(cutoff) == 0  # The first two records.
    partial = await _observed(engine, store)
    assert list(partial.states) == ["page-2"]
    assert partial.ledger == [(shared, 2, partial.capacity)]
    assert partial.counters["acquired_blob_bytes"] == partial.capacity
    pruned_run = await store.get_acquisition_run(lease.id)
    assert pruned_run is not None
    assert pruned_run.discovered_count == 1
    assert pruned_run.metadata_bytes == len(
        json.dumps(_source("page-2").model_dump(mode="json"), separators=(",", ":")).encode()
    )
    assert not await store.verify_snapshot_manifest(lease.id)
    await _assert_exact_acquisition_backlog(engine)

    assert await store.cleanup_acquisition_history(cutoff) == 1
    assert await store.get_acquisition_run(lease.id) is None
    remaining = await _observed(engine, neighbor, neighbor_lease.id)
    assert remaining.ledger == [(shared, 1, partial.capacity)]
    await _assert_exact_acquisition_backlog(engine)

    with pytest.raises(AcquisitionConflictError):
        await neighbor.transition_acquisition_run(
            neighbor_lease.id,
            AcquisitionRunState.ACQUIRING,
            AcquisitionRunState.SETTLED,
            lease_owner="worker",
            lease_generation=neighbor_lease.lease_generation + 1,
            now=_NOW,
        )
    assert await _observed(engine, neighbor, neighbor_lease.id) == remaining
    await neighbor.transition_acquisition_run(
        neighbor_lease.id,
        AcquisitionRunState.ACQUIRING,
        AcquisitionRunState.SETTLED,
        **_fence(neighbor_lease),
    )
    assert (await _observed(engine, neighbor, neighbor_lease.id)).ledger == []
    await _assert_exact_acquisition_backlog(engine)


async def test_a_batch_whose_last_edge_loses_its_compare_and_swap_applies_nothing(
    engine: AsyncEngine, store: SqliteDocStore
) -> None:
    """One writer transaction means one failing edge rolls back every edge before it."""
    lease = await _journaled_run(store, 3)
    before = await _observed(engine, store)

    with pytest.raises(AcquisitionConflictError):
        await store.transition_acquisition_records(
            "run",
            [
                _edge(0, _DISC, _ACQUIRING),
                _edge(1, _DISC, _ACQUIRING),
                # page-2 is DISCOVERED, so this expectation loses at the state CAS.
                _edge(2, _ACQUIRING, _RETRY, diagnostic=_RETRY_DIAGNOSTIC),
            ],
            lease_owner="worker",
            lease_generation=lease.lease_generation,
            now=_NOW,
        )

    after = await _observed(engine, store)
    assert after == before
    assert set(after.states.values()) == {_DISC}
    assert after.counters == dict.fromkeys(_RUN_COUNTERS, 0)


async def test_batch_validation_refuses_before_any_transaction_opens(
    engine: AsyncEngine, store: SqliteDocStore
) -> None:
    """A malformed edge anywhere in the batch spares the valid edges that precede it."""
    lease = await _journaled_run(store, 2)
    before = await _observed(engine, store)
    kwargs = _fence(lease)
    unwritten_hash = "a" * 64  # validation refuses before any blob is looked up

    with pytest.raises(InvalidAcquisitionTransitionError):
        await store.transition_acquisition_records(
            "run",
            [_edge(0, _DISC, _ACQUIRING), RecordEdge("page-1", _DISC, _SETTLED)],
            **kwargs,
        )
    with pytest.raises(InvalidAcquisitionTransitionError, match="blob reference"):
        await store.transition_acquisition_records(
            "run",
            [
                _edge(0, _DISC, _ACQUIRING),
                RecordEdge(
                    "page-1",
                    _ACQUIRING,
                    _ACQUIRED,
                    acquired_source=_acquired(_body(0), "page-1"),
                ),
            ],
            **kwargs,
        )
    with pytest.raises(InvalidAcquisitionTransitionError, match="source envelope"):
        await store.transition_acquisition_records(
            "run",
            [
                _edge(0, _DISC, _ACQUIRING),
                RecordEdge("page-1", _ACQUIRING, _ACQUIRED, blob_ref=unwritten_hash),
            ],
            **kwargs,
        )

    assert await _observed(engine, store) == before


async def test_batch_size_is_bounded_and_an_empty_batch_is_a_no_op(
    engine: AsyncEngine, store: SqliteDocStore
) -> None:
    """The bound is on edges, because it is what bounds the single writer slot."""
    lease = await _journaled_run(store, 1)
    kwargs = _fence(lease)
    before = await _observed(engine, store)

    assert await store.transition_acquisition_records("run", [], **kwargs) == ()
    with pytest.raises(ValueError, match=str(MAX_TRANSITION_BATCH)):
        await store.transition_acquisition_records(
            "run",
            [RecordEdge("page-0", _DISC, _ACQUIRING)] * (MAX_TRANSITION_BATCH + 1),
            **kwargs,
        )
    assert await _observed(engine, store) == before

    # Exactly the limit is accepted: one DISCOVERED -> ACQUIRING, then RETRY/ACQUIRING pairs.
    cycle = [_edge(0, _DISC, _ACQUIRING)]
    while len(cycle) < MAX_TRANSITION_BATCH - 1:
        cycle.append(_edge(0, _ACQUIRING, _RETRY))
        cycle.append(_edge(0, _RETRY, _ACQUIRING))
    cycle.append(_edge(0, _ACQUIRING, _RETRY))
    assert len(cycle) == MAX_TRANSITION_BATCH
    applied = await store.transition_acquisition_records("run", cycle, **kwargs)
    assert len(applied) == MAX_TRANSITION_BATCH
    assert applied[-1].state is _RETRY
    assert applied[-1].attempts == MAX_TRANSITION_BATCH // 2


@pytest.mark.parametrize(
    ("owner", "generation_offset", "now_offset"),
    [
        ("worker", 1, timedelta(0)),
        ("someone-else", 0, timedelta(0)),
        ("worker", 0, timedelta(minutes=2)),
    ],
    ids=["wrong-generation", "wrong-owner", "expired-lease"],
)
async def test_a_batch_under_a_stale_lease_changes_nothing(
    engine: AsyncEngine,
    store: SqliteDocStore,
    *,
    owner: str,
    generation_offset: int,
    now_offset: timedelta,
) -> None:
    """The lease fence covers the whole batch; a deposed worker cannot land a single edge."""
    lease = await _journaled_run(store, 2)
    before = await _observed(engine, store)

    with pytest.raises(AcquisitionConflictError):
        await store.transition_acquisition_records(
            "run",
            [_edge(0, _DISC, _ACQUIRING), _edge(1, _DISC, _ACQUIRING)],
            lease_owner=owner,
            lease_generation=lease.lease_generation + generation_offset,
            now=_NOW + now_offset,
        )

    assert await _observed(engine, store) == before


async def test_chained_edges_on_one_record_see_each_other_and_count_only_the_final_state(
    engine: AsyncEngine, store: SqliteDocStore
) -> None:
    """DISCOVERED to ACQUIRING to RETRY in one call leaves one retry, not two edges' worth."""
    lease = await _journaled_run(store, 1)

    applied = await store.transition_acquisition_records(
        "run",
        [
            _edge(0, _DISC, _ACQUIRING),
            _edge(0, _ACQUIRING, _RETRY, diagnostic=_RETRY_DIAGNOSTIC),
        ],
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )

    assert [record.state for record in applied] == [_ACQUIRING, _RETRY]
    assert applied[-1].diagnostic == _RETRY_DIAGNOSTIC
    assert applied[-1].snapshot_diagnostic == _RETRY_DIAGNOSTIC
    assert applied[-1].attempts == 1
    observed = await _observed(engine, store)
    counters = observed.counters
    assert counters["retry_count"] == 1
    assert counters["acquired_count"] == 0
    assert observed.ledger == []


async def _run_to_indexing(
    store: SqliteDocStore, lease: AcquisitionRun, edges: list[RecordEdge]
) -> None:
    """Apply ``edges`` and move the run to INDEXING, the state ``settle`` requires."""
    await store.transition_acquisition_records(
        "run",
        edges,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    await store.transition_acquisition_run(
        "run",
        AcquisitionRunState.ACQUIRING,
        AcquisitionRunState.INDEXING,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )


def _acquired_and_retry_edges(hashes: list[str]) -> list[RecordEdge]:
    """Four acquired records (two share bytes) and two retries, one of which holds a blob."""
    acquiring = [_edge(index, _DISC, _ACQUIRING) for index in range(6)]
    return [
        *acquiring,
        _edge(0, _ACQUIRING, _ACQUIRED, blob_hash=hashes[0]),
        _edge(1, _ACQUIRING, _ACQUIRED, blob_hash=hashes[0], body_index=0),
        _edge(2, _ACQUIRING, _ACQUIRED, blob_hash=hashes[2]),
        _edge(3, _ACQUIRING, _ACQUIRED, blob_hash=hashes[3]),
        _edge(4, _ACQUIRING, _ACQUIRED, blob_hash=hashes[4]),
        _edge(4, _ACQUIRED, _RETRY, diagnostic=_RETRY_DIAGNOSTIC),
        _edge(5, _ACQUIRING, _RETRY, diagnostic=_RETRY_DIAGNOSTIC),
    ]


async def test_settling_acquired_records_equals_settling_each_one_by_one(
    engine: AsyncEngine,
    data_dir: Path,
    store: SqliteDocStore,
    tmp_path: Path,
    migrated_template: Path,
) -> None:
    """The set-based settle must leave the counters and the backlog ledger where N edges would.

    Retries are the dangerous part: they are not settled, and the one that kept its blob must
    still be pinned in the ledger afterwards.
    """
    count = 6
    reference_lease = await _journaled_run(store, count)
    reference_hashes = await _put_bodies(BlobStore(engine, data_dir), count)
    await _run_to_indexing(store, reference_lease, _acquired_and_retry_edges(reference_hashes))
    for index in range(4):
        for expected, target in ((_ACQUIRED, _INDEXING), (_INDEXING, _SETTLED)):
            await store.transition_acquisition_record(
                "run",
                f"page-{index}",
                expected,
                target,
                lease_owner="worker",
                lease_generation=reference_lease.lease_generation,
                now=_NOW,
            )
    reference = await _observed(engine, store)

    async with _twin_database(tmp_path, migrated_template) as (twin_engine, twin, twin_blobs):
        lease = await _journaled_run(twin, count)
        hashes = await _put_bodies(twin_blobs, count)
        await _run_to_indexing(twin, lease, _acquired_and_retry_edges(hashes))
        before = await _observed(twin_engine, twin)
        settled = await twin.settle_acquired_records(
            "run", lease_owner="worker", lease_generation=lease.lease_generation, now=_NOW
        )
        after = await _observed(twin_engine, twin)

    assert settled == 4
    assert after == reference
    assert after.states == {
        "page-0": _SETTLED,
        "page-1": _SETTLED,
        "page-2": _SETTLED,
        "page-3": _SETTLED,
        "page-4": _RETRY,
        "page-5": _RETRY,
    }
    counters = after.counters
    assert (counters["indexed_count"], counters["acquired_count"], counters["retry_count"]) == (
        4,
        4,
        2,
    )
    # Before the settle four records pinned blobs and one retry did too; afterwards only the
    # retry that kept its blob does, and it is still charged.
    assert before.counters["acquired_blob_bytes"] > counters["acquired_blob_bytes"] > 0
    assert [(row[0], row[1]) for row in after.ledger] == [(hashes[4], 1)]


async def test_settling_leaves_retry_records_and_their_diagnostics_untouched(
    engine: AsyncEngine, data_dir: Path, store: SqliteDocStore
) -> None:
    """A retry is unfinished work; settling must not hide it or erase why it failed."""
    lease = await _journaled_run(store, 6)
    hashes = await _put_bodies(BlobStore(engine, data_dir), 6)
    await _run_to_indexing(store, lease, _acquired_and_retry_edges(hashes))
    retries_before = await store.list_acquisition_records("run", states=(_RETRY,))

    settled = await store.settle_acquired_records(
        "run", lease_owner="worker", lease_generation=lease.lease_generation, now=_NOW
    )

    retries_after = await store.list_acquisition_records("run", states=(_RETRY,))
    assert settled == 4
    assert len(retries_after) == 2
    assert [
        (r.source.source_id, r.state, r.diagnostic, r.blob_ref, r.acquired_source, r.attempts)
        for r in retries_after
    ] == [
        (r.source.source_id, r.state, r.diagnostic, r.blob_ref, r.acquired_source, r.attempts)
        for r in retries_before
    ]
    assert all(record.diagnostic == _RETRY_DIAGNOSTIC for record in retries_after)
    # Evidence is never touched either: a settled record keeps its blob and envelope.
    settled_records = await store.list_acquisition_records("run", states=(_SETTLED,))
    assert all(r.blob_ref is not None and r.acquired_source is not None for r in settled_records)


async def test_settling_is_idempotent(
    engine: AsyncEngine, data_dir: Path, store: SqliteDocStore
) -> None:
    """A second call after a crash and retry finds nothing left and changes nothing."""
    lease = await _journaled_run(store, 6)
    hashes = await _put_bodies(BlobStore(engine, data_dir), 6)
    await _run_to_indexing(store, lease, _acquired_and_retry_edges(hashes))
    kwargs = _fence(lease)

    assert await store.settle_acquired_records("run", **kwargs) == 4
    once = await _observed(engine, store)
    assert await store.settle_acquired_records("run", **kwargs) == 0
    assert await _observed(engine, store) == once


async def test_settling_refuses_a_run_that_is_not_indexing(
    engine: AsyncEngine, data_dir: Path, store: SqliteDocStore
) -> None:
    """Settling before the run has finished acquiring would publish unfinished work."""
    lease = await _journaled_run(store, 2)
    hashes = await _put_bodies(BlobStore(engine, data_dir), 2)
    await store.transition_acquisition_records(
        "run",
        [
            _edge(0, _DISC, _ACQUIRING),
            _edge(0, _ACQUIRING, _ACQUIRED, blob_hash=hashes[0]),
        ],
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )
    before = await _observed(engine, store)

    with pytest.raises(AcquisitionConflictError, match="not indexing"):
        await store.settle_acquired_records(
            "run", lease_owner="worker", lease_generation=lease.lease_generation, now=_NOW
        )

    assert await _observed(engine, store) == before


@pytest.mark.parametrize(
    ("owner", "generation_offset", "now_offset"),
    [
        ("worker", 1, timedelta(0)),
        ("someone-else", 0, timedelta(0)),
        ("worker", 0, timedelta(minutes=2)),
    ],
    ids=["wrong-generation", "wrong-owner", "expired-lease"],
)
async def test_settling_refuses_without_a_live_lease(
    engine: AsyncEngine,
    data_dir: Path,
    store: SqliteDocStore,
    *,
    owner: str,
    generation_offset: int,
    now_offset: timedelta,
) -> None:
    """The lease fence applies to the set-based statement exactly as to a single edge."""
    lease = await _journaled_run(store, 6)
    hashes = await _put_bodies(BlobStore(engine, data_dir), 6)
    await _run_to_indexing(store, lease, _acquired_and_retry_edges(hashes))
    before = await _observed(engine, store)

    with pytest.raises(AcquisitionConflictError, match="lease"):
        await store.settle_acquired_records(
            "run",
            lease_owner=owner,
            lease_generation=lease.lease_generation + generation_offset,
            now=_NOW + now_offset,
        )

    assert await _observed(engine, store) == before


async def test_settling_a_whole_run_releases_its_global_backlog_capacity(
    engine: AsyncEngine, data_dir: Path, store: SqliteDocStore
) -> None:
    """The singleton capacity total must fall with the ledger, or admission starves forever.

    Admission compares the singleton against the backlog limit, so bytes that a settled run no
    longer pins but the singleton still counts are leaked capacity: nothing repairs them.
    """
    lease = await _journaled_run(store, 3)
    hashes = await _put_bodies(BlobStore(engine, data_dir), 3)
    await _run_to_indexing(
        store,
        lease,
        [
            *(_edge(index, _DISC, _ACQUIRING) for index in range(3)),
            *(_edge(index, _ACQUIRING, _ACQUIRED, blob_hash=hashes[index]) for index in range(3)),
        ],
    )
    assert (await _observed(engine, store)).capacity > 0

    await store.settle_acquired_records(
        "run", lease_owner="worker", lease_generation=lease.lease_generation, now=_NOW
    )
    await store.transition_acquisition_run(
        "run",
        AcquisitionRunState.INDEXING,
        AcquisitionRunState.SETTLED,
        lease_owner="worker",
        lease_generation=lease.lease_generation,
        now=_NOW,
    )

    observed = await _observed(engine, store)
    assert observed.ledger == []
    assert observed.capacity == 0
