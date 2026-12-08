"""One-time, source-free ownership of retained originals from pre-snapshot corpora.

This is deliberately a client of the durable acquisition API.  A legacy corpus becomes an
ordinary immutable manifest, not a parallel list of blob references with weaker verification
rules.  The one distinction the journal preserves is decisive: these rows came from the local
published-document inventory, not a complete enumeration of the remote source scope.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections import OrderedDict
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING
from uuid import uuid4

from sqlalchemy import exists, func, select, union
from sqlalchemy.sql.elements import ColumnElement

from manicule.core.acquisition import (
    MAX_DISCOVERY_BATCH,
    AcquiredSource,
    AcquisitionDiagnostic,
    AcquisitionFailureCode,
    AcquisitionRecord,
    AcquisitionRecordState,
    AcquisitionRunState,
    AcquisitionSource,
    AcquisitionStage,
    SnapshotItemOutcome,
    SnapshotPromotionPolicy,
)
from manicule.core.content import Metadata
from manicule.core.errors import StorageBusyError
from manicule.core.ids import content_hash
from manicule.core.provenance import PROVENANCE_KEY
from manicule.core.sources import DocRef
from manicule.storage import models
from manicule.storage.acquisition import MAX_TRANSITION_BATCH, RecordEdge
from manicule.storage.types import utcnow

if TYPE_CHECKING:
    from collections.abc import Sequence
    from contextlib import AbstractAsyncContextManager

    from manicule.storage.blobs import BlobStore
    from manicule.storage.docstore import SqliteDocStore

LEGACY_SCOPE = "legacy-published-documents; remote scope unknown"
LEGACY_SCOPE_PREFIX = "legacy-unverified:"
DEFAULT_PAGE_SIZE = 100
MANIFEST_CANDIDATE_PAGE_SIZE = 100
MANIFEST_VERIFICATION_CACHE_SIZE = 100
MATCH_ID_CHUNK = 500
LEASE_DURATION = timedelta(minutes=5)


@dataclass(frozen=True, slots=True)
class LegacySnapshotMigration:
    """Privacy-safe aggregate result of one bounded-memory migration sweep."""

    connectors: int = 0
    retained: int = 0
    missing: int = 0
    corrupt: int = 0
    promoted: int = 0
    resumed: int = 0
    deferred: int = 0
    failed: int = 0
    failure_types: tuple[str, ...] = ()

    def plus(self, other: LegacySnapshotMigration) -> LegacySnapshotMigration:
        return LegacySnapshotMigration(
            **{
                field: getattr(self, field) + getattr(other, field)
                for field in self.__dataclass_fields__
            }
        )


def _identity(prefix: str, workspace: str, connector: str) -> str:
    payload = f"{len(workspace)}:{workspace}{connector}".encode()
    return f"{prefix}{hashlib.blake2b(payload, digest_size=20).hexdigest()}"


def legacy_scope_fingerprint(workspace: str, connector: str) -> str:
    """Return the stable partial-snapshot scope identity for a legacy connector."""
    return _identity(LEGACY_SCOPE_PREFIX, workspace, connector)


def legacy_snapshot_run_id(workspace: str, connector: str) -> str:
    """Return the stable migration run identity for a legacy connector."""
    return _identity("legacy-snapshot-v1-", workspace, connector)


def _diagnostic(code: AcquisitionFailureCode) -> AcquisitionDiagnostic:
    return AcquisitionDiagnostic(stage=AcquisitionStage.ACQUISITION, code=code, retryable=True)


async def _document_page(
    store: SqliteDocStore,
    connector: str,
    *,
    after_source_id: str | None,
    page_size: int,
) -> Sequence[models.Document]:
    async with store.sessions() as session:
        statement = select(models.Document).where(
            models.Document.workspace_id == store.workspace_id,
            models.Document.source == connector,
            models.Document.deleted_at.is_(None),
            models.Document.original_ref.is_not(None),
        )
        if after_source_id is not None:
            statement = statement.where(models.Document.source_id > after_source_id)
        return (
            (await session.execute(statement.order_by(models.Document.source_id).limit(page_size)))
            .scalars()
            .all()
        )


async def _candidate_run_page(
    store: SqliteDocStore,
    connector: str,
    *,
    after_run_id: str | None,
    page_size: int,
) -> list[str]:
    """One bounded keyset page of this connector's authoritative promoted manifests.

    Run-level predicates only. Whether a run actually names a given document is a question for
    :func:`_matching_pairs`, asked once for a whole page of documents rather than once per
    document.
    """
    async with store.sessions() as session:
        statement = select(models.AcquisitionRun.id).where(
            models.AcquisitionRun.workspace_id == store.workspace_id,
            models.AcquisitionRun.connector_name == connector,
            models.AcquisitionRun.promoted_at.is_not(None),
            models.AcquisitionRun.acquisition_completed_at.is_not(None),
            models.AcquisitionRun.membership_hash.is_not(None),
            models.AcquisitionRun.superseded_at.is_(None),
        )
        if after_run_id is not None:
            statement = statement.where(models.AcquisitionRun.id > after_run_id)
        return list(
            (await session.execute(statement.order_by(models.AcquisitionRun.id).limit(page_size)))
            .scalars()
            .all()
        )


def _evidence_matches() -> list[ColumnElement[bool]]:
    """What makes a manifest record exact, current evidence for a document, in SQL.

    Compares the record's recorded evidence, the columns and the JSON envelope, with the
    document's own columns. One definition, because the migration's coverage lookup and the
    "does this connector owe anything" question must agree about what covered means, and a
    drift between them is a ``doctor`` that reports a finished migration as unfinished.
    """
    return [
        models.AcquisitionRecord.source_id == models.Document.source_id,
        models.AcquisitionRecord.workspace_id == models.Document.workspace_id,
        models.AcquisitionRecord.blob_ref == models.Document.original_ref,
        models.AcquisitionRecord.fetched_version_token.is_not_distinct_from(
            models.Document.version_token
        ),
        models.AcquisitionRecord.snapshot_outcome.in_(
            (
                SnapshotItemOutcome.RETAINED,
                SnapshotItemOutcome.REUSED,
            )
        ),
        models.AcquisitionRecord.source_record["ref"]["source_id"].as_string()
        == models.Document.source_id,
        models.AcquisitionRecord.source_record["version_token"]
        .as_string()
        .is_not_distinct_from(models.Document.version_token),
        models.AcquisitionRecord.acquired_source["source_id"].as_string()
        == models.Document.source_id,
        models.AcquisitionRecord.acquired_source["uri"].as_string() == models.Document.uri,
        models.AcquisitionRecord.acquired_source["media_type"].as_string()
        == models.Document.media_type,
        models.AcquisitionRecord.acquired_source["content_hash"].as_string()
        == models.Document.original_ref,
    ]


def _promoted_manifest_covers() -> ColumnElement[bool]:
    """Whether some authoritative promoted manifest holds exact evidence for the document.

    Correlated on the enclosing ``Document``. It does not verify a manifest's digest, which
    only the migration pays for, so it can say "covered" of a manifest the migration would then
    reject; the migration's own pass is what is authoritative, and a rejected manifest simply
    makes its connector pending again.
    """
    return exists(
        select(models.AcquisitionRecord.id)
        .join(models.AcquisitionRun, models.AcquisitionRun.id == models.AcquisitionRecord.run_id)
        .where(
            models.AcquisitionRun.workspace_id == models.Document.workspace_id,
            models.AcquisitionRun.connector_name == models.Document.source,
            models.AcquisitionRun.promoted_at.is_not(None),
            models.AcquisitionRun.acquisition_completed_at.is_not(None),
            models.AcquisitionRun.membership_hash.is_not(None),
            models.AcquisitionRun.superseded_at.is_(None),
            *_evidence_matches(),
        )
    )


async def _matching_pairs(
    store: SqliteDocStore,
    rows: Sequence[models.Document],
    run_ids: Sequence[str],
) -> list[tuple[str, str]]:
    """Which ``(source_id, run_id)`` pairs hold exact, current evidence for a page of documents.

    One statement for the whole page and one page of runs: the predicates are the ones that used
    to be evaluated per document, and they still compare the manifest's recorded evidence with
    the document's own columns. The result is bounded by ``len(rows) * len(run_ids)``, never by
    how much history the connector has.
    """
    pairs: list[tuple[str, str]] = []
    async with store.sessions() as session:
        for start in range(0, len(rows), MATCH_ID_CHUNK):
            statement = (
                select(models.Document.source_id, models.AcquisitionRecord.run_id)
                .join(
                    models.AcquisitionRecord,
                    models.AcquisitionRecord.source_id == models.Document.source_id,
                )
                .where(
                    models.Document.id.in_(
                        [row.id for row in rows[start : start + MATCH_ID_CHUNK]]
                    ),
                    models.AcquisitionRecord.run_id.in_(run_ids),
                    *_evidence_matches(),
                )
                .order_by(models.AcquisitionRecord.run_id, models.Document.source_id)
            )
            pairs.extend((pair[0], pair[1]) for pair in (await session.execute(statement)).all())
    pairs.sort(key=lambda pair: (pair[1], pair[0]))
    return pairs


async def _covered_source_ids(
    store: SqliteDocStore,
    connector: str,
    rows: Sequence[models.Document],
    verification_cache: OrderedDict[str, bool],
) -> set[str]:
    """Which documents of one page already have exact evidence in a still-canonical manifest.

    Runs are walked in bounded keyset pages and a manifest is verified only when it names a
    document that nothing earlier covered, so the work is set-based per page of documents and
    memory is bounded by the page, not by the connector's history.
    """
    unresolved = {row.source_id: row for row in rows}
    covered: set[str] = set()
    after_run_id: str | None = None
    while unresolved:
        run_ids = await _candidate_run_page(
            store,
            connector,
            after_run_id=after_run_id,
            page_size=MANIFEST_CANDIDATE_PAGE_SIZE,
        )
        if not run_ids:
            break
        pairs = await _matching_pairs(store, list(unresolved.values()), run_ids)
        for source_id, run_id in pairs:
            if source_id in covered:
                continue
            if run_id in verification_cache:
                verified = verification_cache[run_id]
                verification_cache.move_to_end(run_id)
            else:
                verified = await store.verify_snapshot_manifest(run_id)
                _remember_manifest_verification(verification_cache, run_id, verified)
            if verified:
                covered.add(source_id)
                unresolved.pop(source_id, None)
        after_run_id = run_ids[-1]
    return covered


async def _uncovered(
    store: SqliteDocStore,
    connector: str,
    rows: Sequence[models.Document],
    verification_cache: OrderedDict[str, bool],
) -> list[models.Document]:
    covered = await _covered_source_ids(store, connector, rows, verification_cache)
    return [row for row in rows if row.source_id not in covered]


def _remember_manifest_verification(
    verification_cache: OrderedDict[str, bool], run_id: str, verified: bool
) -> None:
    """Retain recent digest results without making migration memory scale with history."""
    verification_cache[run_id] = verified
    verification_cache.move_to_end(run_id)
    while len(verification_cache) > MANIFEST_VERIFICATION_CACHE_SIZE:
        verification_cache.popitem(last=False)


async def _connector_has_uncovered_document(
    store: SqliteDocStore,
    connector: str,
    verification_cache: OrderedDict[str, bool],
    *,
    page_size: int,
) -> bool:
    after: str | None = None
    while True:
        rows = await _document_page(store, connector, after_source_id=after, page_size=page_size)
        if not rows:
            return False
        if await _uncovered(store, connector, rows, verification_cache):
            return True
        after = rows[-1].source_id


async def _document(
    store: SqliteDocStore, connector: str, source_id: str
) -> models.Document | None:
    async with store.sessions() as session:
        return (
            await session.execute(
                select(models.Document).where(
                    models.Document.workspace_id == store.workspace_id,
                    models.Document.source == connector,
                    models.Document.source_id == source_id,
                    models.Document.deleted_at.is_(None),
                )
            )
        ).scalar_one_or_none()


async def _checkpoint(store: SqliteDocStore, run_id: str) -> tuple[int, str | None]:
    """Read only the durable keyset checkpoint, never the manifest into memory."""
    async with store.sessions() as session:
        row = (
            await session.execute(
                select(models.AcquisitionRecord.sequence, models.AcquisitionRecord.source_id)
                .where(models.AcquisitionRecord.run_id == run_id)
                .order_by(models.AcquisitionRecord.sequence.desc())
                .limit(1)
            )
        ).one_or_none()
        return (0, None) if row is None else (row.sequence + 1, row.source_id)


def _metadata(row: models.Document) -> Metadata:
    raw = row.doc_metadata
    return dict(raw) if isinstance(raw, Mapping) else {}


async def _validate(
    blobs: BlobStore, row: models.Document
) -> tuple[AcquiredSource | None, AcquisitionFailureCode | None]:
    ref = row.original_ref
    if ref is None:  # guarded by the page query; retained for race-safe honesty
        return None, AcquisitionFailureCode.MISSING_BODY
    try:
        data = await blobs.get(ref)
    except FileNotFoundError:
        return None, AcquisitionFailureCode.MISSING_BODY
    except (OSError, EOFError):
        return None, AcquisitionFailureCode.CORRUPT_BODY
    if data is None:
        return None, AcquisitionFailureCode.MISSING_BODY
    if content_hash(data) != ref or row.content_hash != ref:
        return None, AcquisitionFailureCode.CORRUPT_BODY
    return (
        AcquiredSource(
            source_id=row.source_id,
            uri=row.uri,
            media_type=row.media_type,
            # The legacy document schema did not retain whether connector content was text or
            # bytes, nor its encoding.  Bytes are the lossless and therefore honest envelope.
            encoding="utf-8",
            metadata=_metadata(row),
            text_content=False,
            content_hash=ref,
            byte_length=len(data),
        ),
        None,
    )


def _source(row: models.Document, acquired: AcquiredSource | None) -> AcquisitionSource:
    metadata = _metadata(row)
    raw_provenance = metadata.get(PROVENANCE_KEY)
    provenance = dict(raw_provenance) if isinstance(raw_provenance, Mapping) else {}
    return AcquisitionSource(
        ref=DocRef(source_id=row.source_id, uri=row.uri),
        version_token=row.version_token,
        title=row.title,
        media_type=row.media_type,
        size_bytes=None if acquired is None else acquired.byte_length,
        metadata=metadata,
        provenance=provenance,
    )


BLOB_READ_CONCURRENCY = 8
"""Blob validations in flight at once. Reads and hashing run in worker threads, outside any
write transaction, so this overlaps disk latency without lengthening the writer slot."""

RECORDS_PER_TRANSACTION = MAX_TRANSITION_BATCH // 2
"""Records whose edges commit together. Each record moves at most two edges at a time, and the
bound is how long one call may hold SQLite's single writer slot."""


async def _validate_all(
    blobs: BlobStore, rows: Sequence[models.Document | None]
) -> list[tuple[AcquiredSource | None, AcquisitionFailureCode | None]]:
    """Validate a page of retained originals concurrently, preserving order."""
    gate = asyncio.Semaphore(BLOB_READ_CONCURRENCY)

    async def one(
        row: models.Document | None,
    ) -> tuple[AcquiredSource | None, AcquisitionFailureCode | None]:
        if row is None:
            return None, AcquisitionFailureCode.MISSING_BODY
        async with gate:
            return await _validate(blobs, row)

    # Not a bare ``gather``: when one validation raises, its siblings are canceled and awaited
    # instead of left reading blobs, and holding the semaphore, behind a failure nobody awaits.
    # Not a ``TaskGroup`` either: that would wrap the failure in an ``ExceptionGroup`` and the
    # caller (and the scheduler's record of it) would lose the type of what actually went wrong.
    tasks = [asyncio.ensure_future(one(row)) for row in rows]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def _process_records(
    store: SqliteDocStore,
    blobs: BlobStore,
    run_id: str,
    records: Sequence[AcquisitionRecord],
    rows: Mapping[str, models.Document | None],
    *,
    owner: str,
    generation: int,
) -> LegacySnapshotMigration:
    """Carry journaled records to ACQUIRED (or RETRY) with one transaction per bounded group.

    ``rows`` maps each record's source id to its document, or to ``None`` when the publication
    vanished after the record was journaled: such a record finishes as a missing body, which is
    the same outcome a vanished file has. Blob reads happen before the write transaction opens.
    """
    result = LegacySnapshotMigration()
    for start in range(0, len(records), RECORDS_PER_TRANSACTION):
        group = records[start : start + RECORDS_PER_TRANSACTION]
        validated = await _validate_all(blobs, [rows[record.source.source_id] for record in group])
        edges: list[RecordEdge] = []
        missing = corrupt = retained = 0
        for record, (acquired, failure) in zip(group, validated, strict=True):
            source_id = record.source.source_id
            row = rows[source_id]
            state = record.state
            if state is AcquisitionRecordState.DISCOVERED:
                edges.append(
                    RecordEdge(
                        source_id=source_id,
                        expected=AcquisitionRecordState.DISCOVERED,
                        target=AcquisitionRecordState.ACQUIRING,
                    )
                )
                state = AcquisitionRecordState.ACQUIRING
            if failure is not None:
                if state is AcquisitionRecordState.ACQUIRING:
                    edges.append(
                        RecordEdge(
                            source_id=source_id,
                            expected=AcquisitionRecordState.ACQUIRING,
                            target=AcquisitionRecordState.RETRY,
                            diagnostic=_diagnostic(failure),
                        )
                    )
                    missing += int(failure is AcquisitionFailureCode.MISSING_BODY)
                    corrupt += int(failure is AcquisitionFailureCode.CORRUPT_BODY)
            elif state is AcquisitionRecordState.ACQUIRING and acquired is not None:
                assert row is not None  # noqa: S101 - a validated source implies its document
                edges.append(
                    RecordEdge(
                        source_id=source_id,
                        expected=AcquisitionRecordState.ACQUIRING,
                        target=AcquisitionRecordState.ACQUIRED,
                        blob_ref=row.original_ref,
                        acquired_source=acquired,
                        fetched_version_token=row.version_token,
                    )
                )
                retained += 1
        if edges:
            await store.transition_acquisition_records(
                run_id, edges, lease_owner=owner, lease_generation=generation, now=utcnow()
            )
        result = result.plus(
            LegacySnapshotMigration(missing=missing, corrupt=corrupt, retained=retained)
        )
    return result


async def _migrate_connector(  # noqa: PLR0912, PLR0915 - resumable lifecycle dispatch
    store: SqliteDocStore, blobs: BlobStore, connector: str, *, page_size: int
) -> LegacySnapshotMigration:
    workspace = store.workspace_id
    run_id = legacy_snapshot_run_id(workspace, connector)
    scope_fingerprint = legacy_scope_fingerprint(workspace, connector)
    prior = await store.get_acquisition_run(run_id)
    verification_cache: OrderedDict[str, bool] = OrderedDict()
    if prior is None and not await _connector_has_uncovered_document(
        store, connector, verification_cache, page_size=page_size
    ):
        return LegacySnapshotMigration()
    run = await store.create_acquisition_run(
        run_id,
        connector,
        source_scope=LEGACY_SCOPE,
        scope_fingerprint=scope_fingerprint,
        scope_inventory_complete=False,
        promotion_policy=SnapshotPromotionPolicy.ALLOW_OMISSIONS,
        _allow_connector_tombstone=True,
    )
    if run.superseded_at is not None:
        # A retired run can still occupy the deterministic ID until cleanup drains its rows.
        return LegacySnapshotMigration(connectors=1, deferred=1)
    if run.state is AcquisitionRunState.SETTLED:
        return LegacySnapshotMigration(connectors=1, resumed=int(prior is not None))
    owner = f"legacy-snapshot-migration-{uuid4().hex}"
    now = utcnow()
    claimed = await store.claim_acquisition_run(
        run_id, owner, now=now, expires_at=now + LEASE_DURATION
    )
    if claimed is None:
        return LegacySnapshotMigration(connectors=1, deferred=1)
    generation = claimed.lease_generation
    result = LegacySnapshotMigration(connectors=1, resumed=int(prior is not None))
    work = asyncio.current_task()
    if work is None:  # pragma: no cover - every awaited coroutine has an owning task
        msg = "legacy snapshot migration requires an owning task"
        raise RuntimeError(msg)
    lease_lost = asyncio.Event()

    interval = LEASE_DURATION.total_seconds() / 3
    # A busy writer costs a fraction of an opportunity rather than a whole one. Retrying after
    # a full `interval` was the bug: three renewals fit in a lease, so one busy round left two —
    # and on a loaded runner two late wake-ups then expired a lease nobody had taken. Waiting
    # out a lock that is typically held for milliseconds is also simply the wrong response to it.
    busy_retry = interval / 10

    async def heartbeat() -> None:
        delay = interval
        while True:
            await asyncio.sleep(delay)
            delay = interval
            heartbeat_at = utcnow()
            try:
                renewed = await store.renew_acquisition_lease(
                    run_id,
                    owner,
                    generation,
                    now=heartbeat_at,
                    expires_at=heartbeat_at + LEASE_DURATION,
                )
            except StorageBusyError:
                # A different connection can briefly own SQLite's writer lock. That is not
                # evidence of takeover, so the renewal is retried promptly rather than deferred
                # to the next opportunity; the next fenced journal operation remains
                # authoritative either way.
                delay = busy_retry
                continue
            except Exception:
                lease_lost.set()
                work.cancel()
                raise
            if renewed:
                continue
            current = await store.get_acquisition_run(run_id)
            if current is not None and current.state is AcquisitionRunState.SETTLED:
                return
            lease_lost.set()
            work.cancel()
            return

    heartbeat_task = asyncio.create_task(heartbeat(), name=f"{run_id}-lease-heartbeat")
    try:
        if claimed.state is AcquisitionRunState.ENUMERATING:
            # First finish any record whose journal append committed before cancellation.
            while True:
                pending = await store.list_acquisition_records(
                    run_id,
                    states=(
                        AcquisitionRecordState.DISCOVERED,
                        AcquisitionRecordState.ACQUIRING,
                    ),
                    limit=page_size,
                )
                if not pending:
                    break
                published = {
                    record.source.source_id: await _document(
                        store, connector, record.source.source_id
                    )
                    for record in pending
                }
                result = result.plus(
                    await _process_records(
                        store,
                        blobs,
                        run_id,
                        pending,
                        published,
                        owner=owner,
                        generation=generation,
                    )
                )

            sequence, after = await _checkpoint(store, run_id)
            while True:
                rows = await _document_page(
                    store,
                    connector,
                    after_source_id=after,
                    page_size=page_size,
                )
                if not rows:
                    break
                after = rows[-1].source_id
                fresh = await _uncovered(store, connector, rows, verification_cache)
                for chunk in range(0, len(fresh), MAX_DISCOVERY_BATCH):
                    group = fresh[chunk : chunk + MAX_DISCOVERY_BATCH]
                    journaled = await store.append_acquisition_records(
                        run_id,
                        sequence,
                        [_source(row, None) for row in group],
                        lease_owner=owner,
                        lease_generation=generation,
                        now=utcnow(),
                    )
                    result = result.plus(
                        await _process_records(
                            store,
                            blobs,
                            run_id,
                            journaled,
                            {row.source_id: row for row in group},
                            owner=owner,
                            generation=generation,
                        )
                    )
                    sequence += len(group)
                renewed = await store.renew_acquisition_lease(
                    run_id,
                    owner,
                    generation,
                    now=utcnow(),
                    expires_at=utcnow() + LEASE_DURATION,
                )
                if not renewed:
                    lease_lost.set()
                    msg = f"legacy snapshot migration lost lease for run {run_id!r}"
                    raise RuntimeError(msg)
            claimed = await store.complete_acquisition_enumeration(
                run_id,
                None,
                lease_owner=owner,
                lease_generation=generation,
                now=utcnow(),
            )

        if claimed.state is AcquisitionRunState.ACQUIRING:
            if claimed.acquisition_completed_at is None:
                claimed = await store.complete_snapshot_acquisition(
                    run_id,
                    lease_owner=owner,
                    lease_generation=generation,
                    now=utcnow(),
                )
            if claimed.promoted_at is None:
                claimed = await store.promote_snapshot_and_commit_watermark(
                    run_id,
                    expected_scope_fingerprint=scope_fingerprint,
                    lease_owner=owner,
                    lease_generation=generation,
                    now=utcnow(),
                )
                result = result.plus(LegacySnapshotMigration(promoted=1))
            claimed = await store.transition_acquisition_run(
                run_id,
                AcquisitionRunState.ACQUIRING,
                AcquisitionRunState.INDEXING,
                lease_owner=owner,
                lease_generation=generation,
                now=utcnow(),
                diagnostic=_diagnostic(AcquisitionFailureCode.LEGACY_UNVERIFIED),
            )

        if claimed.state is AcquisitionRunState.INDEXING:
            await store.settle_acquired_records(
                run_id, lease_owner=owner, lease_generation=generation, now=utcnow()
            )
            await store.transition_acquisition_run(
                run_id,
                AcquisitionRunState.INDEXING,
                AcquisitionRunState.SETTLED,
                lease_owner=owner,
                lease_generation=generation,
                now=utcnow(),
                diagnostic=_diagnostic(AcquisitionFailureCode.LEGACY_UNVERIFIED),
            )
        return result  # noqa: TRY300 - cancellation distinguishes a lost lease below
    except asyncio.CancelledError:
        if lease_lost.is_set():
            msg = f"legacy snapshot migration lost lease for run {run_id!r}"
            raise RuntimeError(msg) from None
        raise
    finally:
        heartbeat_task.cancel()
        with suppress(asyncio.CancelledError):
            await heartbeat_task
        await store.record_acquisition_run_metadata(
            run_id,
            owner,
            generation,
            now=utcnow(),
            updates={},
            release=True,
        )


async def _pending_connector_page(
    store: SqliteDocStore, *, after: str | None, limit: int, trust_manifests: bool
) -> Sequence[str]:
    """One keyset page of connectors that still owe this workspace a legacy migration run.

    A connector is pending when it has a published document that owns a retained original and no
    migration run at all, or when its migration run exists and has not settled. Settled runs
    drop out, which is what makes the question cheap to ask again.

    ``trust_manifests`` additionally drops a document some promoted manifest appears to cover,
    without verifying that manifest's digest. The migration does not ask it, because verifying
    is exactly what it is for. ``doctor`` does, because a connector whose documents are all
    covered owes nothing, never gets a run, and would otherwise be reported pending for ever.
    """
    async with store.sessions() as session:
        legacy = _legacy_manifest_exists(settled=None)
        candidates = union(
            select(models.Document.source.label("source")).where(
                models.Document.workspace_id == store.workspace_id,
                models.Document.deleted_at.is_(None),
                models.Document.original_ref.is_not(None),
                ~legacy,
                *([~_promoted_manifest_covers()] if trust_manifests else []),
            ),
            select(models.AcquisitionRun.connector_name.label("source")).where(
                models.AcquisitionRun.workspace_id == store.workspace_id,
                models.AcquisitionRun.source_scope == LEGACY_SCOPE,
                models.AcquisitionRun.scope_inventory_complete.is_(False),
                models.AcquisitionRun.state != AcquisitionRunState.SETTLED,
            ),
        ).subquery()
        statement = select(candidates.c.source).order_by(candidates.c.source).limit(limit)
        if after is not None:
            statement = statement.where(candidates.c.source > after)
        return (await session.execute(statement)).scalars().all()


async def migrate_legacy_snapshots(
    store: SqliteDocStore,
    blobs: BlobStore,
    *,
    page_size: int = DEFAULT_PAGE_SIZE,
    lease: Callable[[str], AbstractAsyncContextManager[None]] | None = None,
    isolate_failures: bool = False,
) -> LegacySnapshotMigration:
    """Migrate this workspace in bounded keyset pages without opening any connector.

    ``lease`` names the connector being migrated and returns a context manager that is held for
    that connector's whole sweep. A served process passes its derived-source lease so a sync of
    the same connector waits rather than races the migration, while syncs of other connectors,
    and every read, carry on.

    ``isolate_failures`` makes a connector whose sweep raises cost only itself: the failure is
    counted in the result (``failed``, and the exception classes in ``failure_types``, never a
    message) and the pass goes on to the connectors after it. A caller that retries the whole
    pass in the same order would otherwise never get past a connector that always fails, and
    every healthy connector behind it would stay unmigrated. Cancellation is never isolated.
    """
    if page_size <= 0:
        msg = "legacy snapshot migration page_size must be positive"
        raise ValueError(msg)
    result = LegacySnapshotMigration()
    after: str | None = None
    while True:
        sources = await _pending_connector_page(
            store, after=after, limit=page_size, trust_manifests=False
        )
        if not sources:
            return result
        for connector in sources:
            try:
                if lease is None:
                    result = result.plus(
                        await _migrate_connector(store, blobs, connector, page_size=page_size)
                    )
                else:
                    async with lease(connector):
                        result = result.plus(
                            await _migrate_connector(store, blobs, connector, page_size=page_size)
                        )
            except Exception as exc:
                if not isolate_failures:
                    raise
                result = result.plus(
                    LegacySnapshotMigration(failed=1, failure_types=(type(exc).__name__,))
                )
            after = connector


@dataclass(frozen=True, slots=True)
class LegacySnapshotStatus:
    """Aggregate-only, privacy-safe standing of the migration, readable by any process.

    Derived entirely from durable rows, so ``doctor`` run from a separate reader process sees
    what the serving writer is doing. Counts only: never a connector name, source id or path.

    ``pending_connectors`` is capped at one page, so it is "at least this many" when it reaches
    :data:`DEFAULT_PAGE_SIZE`; ``journaled`` is how many documents the unsettled runs have
    recorded so far, which is the progress a person can watch move.
    """

    pending_connectors: int = 0
    running: bool = False
    journaled: int = 0

    @property
    def complete(self) -> bool:
        return self.pending_connectors == 0


async def legacy_snapshot_status(store: SqliteDocStore) -> LegacySnapshotStatus:
    """Report whether the migration is finished, running, or waiting for a writer."""
    pending = await _pending_connector_page(
        store, after=None, limit=DEFAULT_PAGE_SIZE, trust_manifests=True
    )
    if not pending:
        return LegacySnapshotStatus()
    async with store.sessions() as session:
        unsettled = (
            select(models.AcquisitionRun.id)
            .where(
                models.AcquisitionRun.workspace_id == store.workspace_id,
                models.AcquisitionRun.source_scope == LEGACY_SCOPE,
                models.AcquisitionRun.scope_inventory_complete.is_(False),
                models.AcquisitionRun.state != AcquisitionRunState.SETTLED,
            )
            .subquery()
        )
        journaled = (
            await session.execute(
                select(func.count())
                .select_from(models.AcquisitionRecord)
                .where(models.AcquisitionRecord.run_id.in_(select(unsettled.c.id)))
            )
        ).scalar_one()
        running = (
            await session.execute(
                select(
                    exists().where(
                        models.AcquisitionRun.workspace_id == store.workspace_id,
                        models.AcquisitionRun.source_scope == LEGACY_SCOPE,
                        models.AcquisitionRun.state != AcquisitionRunState.SETTLED,
                        models.AcquisitionRun.lease_expires_at > utcnow(),
                    )
                )
            )
        ).scalar_one()
    return LegacySnapshotStatus(
        pending_connectors=len(pending), running=bool(running), journaled=int(journaled)
    )


def _legacy_manifest_exists(*, settled: bool | None) -> ColumnElement[bool]:
    """Whether this correlated connector already owns the deterministic migration run."""
    statement = select(models.AcquisitionRun.id).where(
        models.AcquisitionRun.workspace_id == models.Document.workspace_id,
        models.AcquisitionRun.connector_name == models.Document.source,
        models.AcquisitionRun.source_scope == LEGACY_SCOPE,
        models.AcquisitionRun.scope_inventory_complete.is_(False),
        models.AcquisitionRun.superseded_at.is_(None),
    )
    if settled is not None:
        state_predicate = models.AcquisitionRun.state == AcquisitionRunState.SETTLED
        statement = statement.where(state_predicate if settled else ~state_predicate)
    return exists(statement)


__all__ = [
    "LegacySnapshotMigration",
    "LegacySnapshotStatus",
    "legacy_snapshot_status",
    "migrate_legacy_snapshots",
]
