"""SQLite implementation of the durable acquisition journal."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import shutil
import threading
import weakref
from collections import Counter
from dataclasses import dataclass, field
from datetime import timedelta
from functools import wraps
from itertools import batched
from typing import TYPE_CHECKING, Any, cast

from pydantic import TypeAdapter
from sqlalchemy import (
    and_,
    bindparam,
    case,
    delete,
    exists,
    func,
    literal,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import aliased

from manicule.core.acquisition import (
    MAX_DISCOVERY_BATCH,
    UNSET,
    AcquiredSource,
    AcquisitionDiagnostic,
    AcquisitionFailureCode,
    AcquisitionFence,
    AcquisitionInventoryState,
    AcquisitionRecord,
    AcquisitionRecordState,
    AcquisitionRun,
    AcquisitionRunState,
    AcquisitionSource,
    AcquisitionStage,
    ManifestVerdicts,
    SnapshotCompleteness,
    SnapshotItemOutcome,
    SnapshotMembership,
    SnapshotPromotionPolicy,
    UnsetValue,
)
from manicule.core.content import JsonValue
from manicule.core.errors import (
    AcquisitionLeaseLostError,
    ManiculeError,
    StorageBusyError,
    UnknownEntityError,
)
from manicule.core.ids import acquisition_marker_id
from manicule.core.sources import EnumerationProgress, Watermark
from manicule.ingest.capacity import (
    CapacityDiagnostic,
    CapacityRefusedError,
    CapacityResource,
    require_disk_headroom,
)
from manicule.ingest.capacity import (
    translate_storage_capacity_errors as _translate_storage_capacity_errors,
)
from manicule.storage import models
from manicule.storage.engine import SQLITE_BUSY_RETRY_DELAYS, sqlite_busy, writer_slot
from manicule.storage.scoped import WorkspaceScoped
from manicule.storage.types import next_observation, utcnow

if TYPE_CHECKING:
    from collections.abc import (
        AsyncIterator,
        Callable,
        Coroutine,
        Mapping,
        Sequence,
    )
    from datetime import datetime

    from sqlalchemy import CursorResult, Table
    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.sql.elements import ColumnElement

_WATERMARK = TypeAdapter(Watermark)
_SOURCE = TypeAdapter(AcquisitionSource)
_ACQUIRED_SOURCE = TypeAdapter(AcquiredSource)
_DIAGNOSTIC = TypeAdapter(AcquisitionDiagnostic)
_OMISSION_REASONS = TypeAdapter(dict[AcquisitionFailureCode, int])


def _empty_abandoned_leases() -> set[tuple[str, str, str, int]]:
    return set()


@dataclass
class _EngineWriterState:
    """The abandoned-lease set per engine.

    The admission queue used to live here too. It is now
    :func:`~manicule.storage.engine.writer_admission`, shared with every other writer to the
    same database — a queue only one module joins leaves the others racing it.
    """

    abandoned_leases: set[tuple[str, str, str, int]] = field(
        default_factory=_empty_abandoned_leases
    )


_ENGINE_WRITER_STATES: weakref.WeakKeyDictionary[Any, _EngineWriterState] = (
    weakref.WeakKeyDictionary()
)
_ENGINE_WRITER_STATES_LOCK = threading.Lock()


def _engine_writer_state(store: WorkspaceScoped) -> _EngineWriterState:
    """Return process-local coordination shared by all workspace handles for an engine."""
    engine = store.engine
    with _ENGINE_WRITER_STATES_LOCK:
        state = _ENGINE_WRITER_STATES.get(engine)
        if state is None:
            state = _EngineWriterState()
            _ENGINE_WRITER_STATES[engine] = state
        return state


def _lease_key(
    store: WorkspaceScoped,
    run_id: str,
    owner: str,
    generation: int,
) -> tuple[str, str, str, int]:
    return (store.workspace_id, run_id, owner, generation)


def _operation_releases_lease(operation_name: str, kwargs: Mapping[str, Any]) -> bool:
    return operation_name == "release_acquisition_lease" or (
        operation_name == "record_acquisition_run_metadata" and kwargs.get("release") is True
    )


def _release_key_from_call(
    store: WorkspaceScoped, args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> tuple[str, str, str, int]:
    def argument(position: int, name: str) -> Any:  # noqa: ANN401
        try:
            return args[position]
        except IndexError:
            return kwargs[name]

    run_id = argument(1, "run_id")
    owner = argument(2, "owner")
    generation = argument(3, "generation")
    return _lease_key(store, cast("str", run_id), cast("str", owner), cast("int", generation))


def _clear_replaced_lease_tokens(
    state: _EngineWriterState,
    store: WorkspaceScoped,
    run_id: str,
    generation: int,
) -> None:
    state.abandoned_leases.difference_update(
        {
            key
            for key in state.abandoned_leases
            if key[0] == store.workspace_id and key[1] == run_id and key[3] < generation
        }
    )


def translate_storage_capacity_errors[F: Callable[..., Coroutine[Any, Any, Any]]](
    operation: F,
) -> F:
    """Retry a whole idempotent journal transaction, then emit a private-safe busy outcome.

    Every decorated method either commits one fenced transaction or rolls it back. Retrying at
    this boundary therefore never resumes a half-transaction, and it also guarantees that the
    SQLAlchemy session which observed BUSY has closed before another attempt begins.
    """
    capacity_safe = _translate_storage_capacity_errors(operation)

    @wraps(operation)
    async def bounded(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        store = args[0]
        state = _engine_writer_state(store)
        releases_lease = _operation_releases_lease(operation.__name__, kwargs)
        release_key = _release_key_from_call(store, args, kwargs) if releases_lease else None
        # asyncio.Lock queues managed writers before they open a transaction. Cancellation of a
        # waiter removes it from the queue; cancellation of an owner exits this context only
        # after the operation's session context has rolled back and closed.
        async with writer_slot(store.engine, operation.__name__.removeprefix("_")):
            exhausted = False
            for delay in SQLITE_BUSY_RETRY_DELAYS:
                if delay:
                    await asyncio.sleep(delay)
                try:
                    result = await capacity_safe(*args, **kwargs)
                except Exception as error:
                    if not sqlite_busy(error):
                        raise
                    exhausted = True
                else:
                    if releases_lease:
                        if release_key is None:  # pragma: no cover - derived with releases_lease
                            raise AssertionError("release operation has no generation key")
                        state.abandoned_leases.discard(release_key)
                    if (
                        operation.__name__
                        in {
                            "claim_acquisition_run",
                            "claim_or_create_acquisition_run",
                        }
                        and result is not None
                    ):
                        _clear_replaced_lease_tokens(
                            state, store, result.id, result.lease_generation
                        )
                    return result
            if exhausted:
                if releases_lease:
                    # SQLite could not persist the cleanup. Remember only this exact fenced
                    # generation so a later local invocation may replace it once the external
                    # writer is gone; a different owner/generation can never use this token.
                    if release_key is None:  # pragma: no cover - derived with releases_lease
                        raise AssertionError("release operation has no generation key")
                    state.abandoned_leases.add(release_key)
                # Outside the handler: no SQL, path, bound value, or exception chain survives
                # into the durable report or served control envelope.
                raise StorageBusyError from None
            raise AssertionError("SQLite retry policy has no attempts")  # pragma: no cover

    return cast("F", bounded)


_RUN_TRANSITIONS: dict[AcquisitionRunState, set[AcquisitionRunState]] = {
    AcquisitionRunState.ENUMERATING: set(),
    AcquisitionRunState.ACQUIRING: {
        AcquisitionRunState.INDEXING,
        AcquisitionRunState.SETTLED,
    },
    AcquisitionRunState.INDEXING: {AcquisitionRunState.SETTLED},
    AcquisitionRunState.SETTLED: set(),
}

_RECORD_TRANSITIONS: dict[AcquisitionRecordState, set[AcquisitionRecordState]] = {
    AcquisitionRecordState.DISCOVERED: {
        AcquisitionRecordState.ACQUIRING,
        AcquisitionRecordState.UNCHANGED,
        AcquisitionRecordState.RETRY,
    },
    AcquisitionRecordState.ACQUIRING: {
        AcquisitionRecordState.ACQUIRED,
        AcquisitionRecordState.UNCHANGED,
        AcquisitionRecordState.RETRY,
        AcquisitionRecordState.SETTLED,
    },
    AcquisitionRecordState.ACQUIRED: {
        AcquisitionRecordState.INDEXING,
        AcquisitionRecordState.RETRY,
    },
    AcquisitionRecordState.UNCHANGED: set(),
    AcquisitionRecordState.INDEXING: {
        AcquisitionRecordState.SETTLED,
        AcquisitionRecordState.RETRY,
    },
    AcquisitionRecordState.RETRY: {
        AcquisitionRecordState.ACQUIRING,
        AcquisitionRecordState.INDEXING,
        AcquisitionRecordState.SETTLED,
        AcquisitionRecordState.OMITTED,
    },
    AcquisitionRecordState.SETTLED: set(),
    AcquisitionRecordState.OMITTED: set(),
}

MAX_TRANSITION_BATCH = 500
"""Most record edges one :meth:`~AcquisitionJournalMixin.transition_acquisition_records` takes.

Edges, not records: a record moving DISCOVERED to ACQUIRED is two. The bound is on how long one
call may hold SQLite's single writer slot.
"""

MAX_CLEANUP_RECORDS = 500
"""Most acquisition records pruned in one housekeeping transaction."""


@dataclass(frozen=True, slots=True)
class RecordEdge:
    """One requested record transition, with the evidence the edge may carry.

    The fields are the keyword arguments of
    :meth:`~AcquisitionJournalMixin.transition_acquisition_record`, with the same meaning.
    """

    source_id: str
    expected: AcquisitionRecordState
    target: AcquisitionRecordState
    blob_ref: str | None = None
    acquired_source: AcquiredSource | None = None
    fetched_version_token: str | UnsetValue | None = UNSET
    diagnostic: AcquisitionDiagnostic | None = None
    snapshot_outcome: SnapshotItemOutcome | None = None


def _validate_record_edge(edge: RecordEdge) -> None:
    """Refuse an edge that is malformed on its face, before any transaction opens."""
    expected, target = edge.expected, edge.target
    if target not in _RECORD_TRANSITIONS[expected]:
        msg = f"invalid acquisition record transition: {expected} -> {target}"
        raise InvalidAcquisitionTransitionError(msg)
    if edge.snapshot_outcome is not None and (
        target is not AcquisitionRecordState.ACQUIRED
        or edge.snapshot_outcome is not SnapshotItemOutcome.REUSED
    ):
        msg = "an explicit snapshot outcome is valid only for acquired reused evidence"
        raise InvalidAcquisitionTransitionError(msg)
    if target is AcquisitionRecordState.ACQUIRED and edge.blob_ref is None:
        msg = "an acquired record requires a retained blob reference"
        raise InvalidAcquisitionTransitionError(msg)
    if target is AcquisitionRecordState.ACQUIRED and edge.acquired_source is None:
        msg = "an acquired record requires its complete retained source envelope"
        raise InvalidAcquisitionTransitionError(msg)
    if edge.acquired_source is not None:
        if edge.acquired_source.source_id != edge.source_id:
            msg = "the acquired source identity does not match the journal record"
            raise InvalidAcquisitionTransitionError(msg)
        if edge.blob_ref is not None and edge.acquired_source.content_hash != edge.blob_ref:
            msg = "the acquired source hash does not match its retained blob"
            raise InvalidAcquisitionTransitionError(msg)


_BLOB_BACKLOG_STATES = (
    AcquisitionRecordState.DISCOVERED,
    AcquisitionRecordState.ACQUIRING,
    AcquisitionRecordState.ACQUIRED,
    AcquisitionRecordState.UNCHANGED,
    AcquisitionRecordState.INDEXING,
    AcquisitionRecordState.RETRY,
)
_ACTIVE_RECORD_STATES = (
    AcquisitionRecordState.DISCOVERED,
    AcquisitionRecordState.ACQUIRING,
    AcquisitionRecordState.ACQUIRED,
    AcquisitionRecordState.INDEXING,
    AcquisitionRecordState.RETRY,
)


class AcquisitionConflictError(ManiculeError):
    """A compare-and-swap or idempotency guard did not match."""


class InvalidAcquisitionTransitionError(ManiculeError):
    """A caller requested a lifecycle edge the state machine does not contain."""


class AcquisitionCoverageError(ManiculeError):
    """A candidate watermark cannot yet represent durable source coverage."""


class AcquisitionWatermarkConflictError(AcquisitionConflictError):
    """The connector watermark moved after this run began."""


def _record_id(run_id: str, source_id: str) -> str:
    payload = f"{len(run_id)}:{run_id}{source_id}".encode()
    return hashlib.blake2b(payload, digest_size=20).hexdigest()


def _journal_metadata_bytes(source: JsonValue) -> int:
    return len(json.dumps(source, sort_keys=True, separators=(",", ":")).encode())


def _counter_membership(
    state: AcquisitionRecordState,
    snapshot_outcome: SnapshotItemOutcome | None,
    blob_ref: str | None,
) -> tuple[int, int, int, int, int]:
    """The five run aggregates affected by one record, in stable column order."""
    return (
        int(
            state
            in {
                AcquisitionRecordState.ACQUIRED,
                AcquisitionRecordState.INDEXING,
                AcquisitionRecordState.SETTLED,
            }
        ),
        int(state is AcquisitionRecordState.SETTLED and blob_ref is not None),
        int(state is AcquisitionRecordState.UNCHANGED),
        int(snapshot_outcome is SnapshotItemOutcome.REUSED),
        int(state is AcquisitionRecordState.RETRY),
    )


def _apply_counter_edge(
    run: models.AcquisitionRun,
    before: tuple[int, int, int, int, int],
    *,
    target: AcquisitionRecordState,
    blob_ref: str | None,
    snapshot_outcome: SnapshotItemOutcome | None,
) -> None:
    """Apply an O(1) exact state-edge delta instead of recounting the whole manifest."""
    after = _counter_membership(target, snapshot_outcome, blob_ref)
    for attribute, old, new in zip(
        ("acquired_count", "indexed_count", "unchanged_count", "reused_count", "retry_count"),
        before,
        after,
        strict=True,
    ):
        setattr(run, attribute, int(getattr(run, attribute)) + new - old)


async def _record_blob_is_unique_to_run(
    session: AsyncSession,
    record: models.AcquisitionRecord,
    blob_ref: str,
) -> bool:
    other = (
        select(models.AcquisitionRecord.id)
        .where(
            models.AcquisitionRecord.run_id == record.run_id,
            models.AcquisitionRecord.id != record.id,
            models.AcquisitionRecord.blob_ref == blob_ref,
            models.AcquisitionRecord.state.in_(_BLOB_BACKLOG_STATES),
        )
        .limit(1)
    )
    return (await session.execute(other)).scalar_one_or_none() is None


async def _apply_blob_backlog_edge(  # noqa: PLR0912 - one atomic old/new pin edge
    session: AsyncSession,
    run: models.AcquisitionRun,
    record: models.AcquisitionRecord,
    *,
    target: AcquisitionRecordState,
    blob_ref: str | None,
    limit: int,
) -> None:
    """Move one exact content hash through the O(1) global capacity ledger.

    The caller already owns ``BEGIN IMMEDIATE``.  Thus the singleton total, refcount, record
    update, and per-run aggregate commit atomically; cancellation rolls all four back together.
    """
    old_ref = record.blob_ref if record.state in _BLOB_BACKLOG_STATES else None
    new_ref = blob_ref if target in _BLOB_BACKLOG_STATES else None
    if old_ref == new_ref:
        return
    capacity = await session.get(models.AcquisitionBacklogCapacity, 1)
    if capacity is None:  # pragma: no cover - migrated databases always carry the singleton
        raise AcquisitionConflictError("acquisition backlog capacity ledger is unavailable")
    if old_ref is not None:
        old_pin = await session.get(models.AcquisitionBlobBacklog, old_ref)
        if old_pin is None:
            raise AcquisitionConflictError("acquisition backlog ledger is inconsistent")
        if await _record_blob_is_unique_to_run(session, record, old_ref):
            run.acquired_blob_bytes -= old_pin.stored_bytes
        if old_pin.reference_count == 1:
            capacity.acquired_blob_bytes -= old_pin.stored_bytes
            await session.delete(old_pin)
        else:
            old_pin.reference_count -= 1
    if new_ref is None:
        return
    new_pin = await session.get(models.AcquisitionBlobBacklog, new_ref)
    if new_pin is None:
        blob = await session.get(models.Blob, new_ref)
        if blob is None:
            raise UnknownEntityError("acquisition blob does not exist")
        requested = int(blob.stored_bytes)
        used = int(capacity.acquired_blob_bytes)
        if used + requested > limit:
            raise CapacityRefusedError(
                CapacityDiagnostic(
                    resource=CapacityResource.ACQUIRED_BLOB_BACKLOG_BYTES,
                    limit=limit,
                    used=used,
                    requested=max(1, requested),
                )
            )
        new_pin = models.AcquisitionBlobBacklog(
            blob_ref=new_ref, reference_count=1, stored_bytes=requested
        )
        session.add(new_pin)
        capacity.acquired_blob_bytes += requested
    else:
        new_pin.reference_count += 1
    if await _record_blob_is_unique_to_run(session, record, new_ref):
        run.acquired_blob_bytes += new_pin.stored_bytes


async def _rebuild_blob_backlog(
    session: AsyncSession, *, refs: tuple[str, ...] | None = None
) -> None:
    """Recompute refcounts for repair, optionally restricted to known affected blobs."""
    record = models.AcquisitionRecord
    run = models.AcquisitionRun
    blob = models.Blob
    pin = models.AcquisitionBlobBacklog
    capacity = models.AcquisitionBacklogCapacity
    source = (
        select(record.blob_ref, func.count(), blob.stored_bytes)
        .join(run, run.id == record.run_id)
        .join(blob, blob.hash == record.blob_ref)
        .where(
            run.state != AcquisitionRunState.SETTLED,
            record.blob_ref.is_not(None),
            record.state.in_(_BLOB_BACKLOG_STATES),
        )
        .group_by(record.blob_ref, blob.stored_bytes)
    )
    remove = delete(pin)
    total = select(func.coalesce(func.sum(pin.stored_bytes), 0))
    previous_bytes = 0
    if refs is not None:
        source = source.where(record.blob_ref.in_(refs))
        remove = remove.where(pin.blob_ref.in_(refs))
        total = total.where(pin.blob_ref.in_(refs))
        previous_bytes = (await session.execute(total)).scalar_one()
    await session.execute(remove)
    await session.execute(
        sqlite_insert(pin).from_select(("blob_ref", "reference_count", "stored_bytes"), source)
    )
    new_bytes = (await session.execute(total)).scalar_one()
    total_bytes = (
        new_bytes if refs is None else capacity.acquired_blob_bytes + new_bytes - previous_bytes
    )
    await session.execute(
        update(capacity).where(capacity.id == 1).values(acquired_blob_bytes=total_bytes)
    )


async def rebuild_acquisition_blob_backlog(session: AsyncSession) -> None:
    """Repair the global acquired-blob capacity ledger in a writer transaction."""
    await _rebuild_blob_backlog(session)


async def _release_blob_backlog_pins(
    session: AsyncSession,
    references: Mapping[str, int],
    *,
    run: models.AcquisitionRun | None = None,
) -> None:
    """Remove a batch of references under the same writer lock as its journal mutation.

    When a run remains live, its byte total drops only for blobs it no longer pins. Look for
    those remaining references after the journal mutation, with an indexed existence check.
    """
    if not references:
        return
    capacity = await session.get(models.AcquisitionBacklogCapacity, 1)
    if capacity is None:  # pragma: no cover - migrated databases always carry the singleton
        raise AcquisitionConflictError("acquisition backlog capacity ledger is unavailable")
    record = models.AcquisitionRecord
    pin = models.AcquisitionBlobBacklog
    for refs in batched(references, MAX_TRANSITION_BATCH):
        still_pinned_in_run = (
            literal(False)
            if run is None
            else exists().where(
                record.run_id == run.id,
                record.blob_ref == pin.blob_ref,
                record.state.in_(_BLOB_BACKLOG_STATES),
            )
        )
        query = select(
            pin.blob_ref, pin.reference_count, pin.stored_bytes, still_pinned_in_run
        ).where(pin.blob_ref.in_(refs))
        rows = (await session.execute(query)).all()
        if len(rows) != len(refs):
            raise AcquisitionConflictError("acquisition backlog ledger is inconsistent")
        unpinned: list[str] = []
        decremented: list[dict[str, str | int]] = []
        for blob_ref, reference_count, stored_bytes, still_pinned in rows:
            remaining = reference_count - references[blob_ref]
            if remaining < 0:
                raise AcquisitionConflictError("acquisition backlog ledger is inconsistent")
            if run is not None and not still_pinned:
                run.acquired_blob_bytes -= stored_bytes
            if remaining:
                decremented.append({"target_ref": blob_ref, "pins_remaining": remaining})
            else:
                unpinned.append(blob_ref)
                capacity.acquired_blob_bytes -= stored_bytes
        if unpinned:
            await session.execute(
                delete(pin)
                .where(pin.blob_ref.in_(unpinned))
                .execution_options(synchronize_session=False)
            )
        if decremented:
            await session.execute(
                update(cast("Table", pin.__table__))
                .where(pin.blob_ref == bindparam("target_ref"))
                .values(reference_count=bindparam("pins_remaining")),
                decremented,
            )


async def _blob_backlog_references(
    session: AsyncSession, *conditions: ColumnElement[bool]
) -> dict[str, int]:
    record = models.AcquisitionRecord
    rows = await session.execute(
        select(record.blob_ref, func.count())
        .where(record.blob_ref.is_not(None), *conditions)
        .group_by(record.state, record.blob_ref)
    )
    references: Counter[str] = Counter()
    for blob_ref, count in rows:
        references[blob_ref] += count
    return dict(references)


async def release_workspace_acquisition_backlog(session: AsyncSession, workspace_id: str) -> None:
    """Drop pins before a reset settles all unfinished runs in this workspace."""
    run = models.AcquisitionRun
    await _release_blob_backlog_pins(
        session,
        await _blob_backlog_references(
            session,
            models.AcquisitionRecord.run_id.in_(
                select(run.id).where(
                    run.workspace_id == workspace_id, run.state != AcquisitionRunState.SETTLED
                )
            ),
            models.AcquisitionRecord.state.in_(_BLOB_BACKLOG_STATES),
        ),
    )


def _run(row: models.AcquisitionRun) -> AcquisitionRun:
    return AcquisitionRun(
        id=row.id,
        workspace_id=row.workspace_id,
        connector_id=row.connector_id,
        connector=row.connector_name,
        source_scope=row.source_scope,
        scope_fingerprint=row.scope_fingerprint,
        full_inventory_authority=row.full_inventory_authority,
        scope_inventory_complete=row.scope_inventory_complete,
        enumeration_membership=row.enumeration_membership,
        promotion_policy=row.promotion_policy,
        state=row.state,
        base_watermark=(
            None if row.base_watermark is None else _WATERMARK.validate_python(row.base_watermark)
        ),
        base_watermark_scope_fingerprint=row.base_watermark_scope_fingerprint,
        candidate_watermark=(
            None
            if row.candidate_watermark is None
            else _WATERMARK.validate_python(row.candidate_watermark)
        ),
        enumeration_completed_at=row.enumeration_completed_at,
        acquisition_completed_at=row.acquisition_completed_at,
        promoted_at=row.promoted_at,
        watermark_committed_at=row.watermark_committed_at,
        superseded_at=row.superseded_at,
        superseded_by=row.superseded_by,
        supersedes_run_id=row.supersedes_run_id,
        inventory_state=AcquisitionInventoryState(row.inventory_state),
        reconciled_deleted_count=row.reconciled_deleted_count,
        membership_hash=row.membership_hash,
        completeness=row.completeness,
        omission_count=row.omission_count,
        omission_reasons=_OMISSION_REASONS.validate_python(row.omission_reasons),
        lease_owner=row.lease_owner,
        lease_generation=row.lease_generation,
        lease_expires_at=row.lease_expires_at,
        discovered_count=row.discovered_count,
        acquired_count=row.acquired_count,
        indexed_count=row.indexed_count,
        unchanged_count=row.unchanged_count,
        reused_count=row.reused_count,
        retry_count=row.retry_count,
        metadata_bytes=row.metadata_bytes,
        acquired_blob_bytes=row.acquired_blob_bytes,
        enumeration_offset=row.enumeration_offset,
        enumeration_page_size=row.enumeration_page_size,
        enumeration_timeout_retries=row.enumeration_timeout_retries,
        enumeration_page_size_reduced=row.enumeration_page_size_reduced,
        enumeration_reached_empty_page=row.enumeration_reached_empty_page,
        diagnostic=_safe_diagnostic(row.diagnostic),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


async def _run_with_current_omissions(
    session: AsyncSession, row: models.AcquisitionRun
) -> AcquisitionRun:
    """Project retryable missing evidence into an unfinished run's aggregate view.

    Strict snapshots deliberately remain unfrozen while a missing body can be retried, so their
    stored final omission fields are still zero. Status and the immediate acquisition result
    nevertheless need the current bounded aggregate; derive it in SQL without loading member
    identities or mutating the retryable manifest. Migrated unverified records intentionally
    remain ``UNCHANGED`` so they can be reacquired, but their missing evidence remains an
    omission; modern unchanged records always carry validated reusable evidence.
    """
    result = _run(row)
    if row.acquisition_completed_at is not None:
        return result
    missing = or_(
        models.AcquisitionRecord.blob_ref.is_(None),
        models.AcquisitionRecord.acquired_source.is_(None),
    )
    reportable = models.AcquisitionRecord.state.in_(
        (AcquisitionRecordState.RETRY, AcquisitionRecordState.UNCHANGED)
    )
    reason_rows = (
        await session.execute(
            select(models.AcquisitionRecord.snapshot_diagnostic, func.count())
            .where(models.AcquisitionRecord.run_id == row.id, reportable, missing)
            .group_by(models.AcquisitionRecord.snapshot_diagnostic)
        )
    ).all()
    reasons: dict[AcquisitionFailureCode, int] = {}
    omissions = 0
    for raw, count in reason_rows:
        diagnostic = _safe_snapshot_diagnostic(raw)
        code = diagnostic.code if diagnostic is not None else AcquisitionFailureCode.UNKNOWN
        reasons[code] = reasons.get(code, 0) + count
        omissions += count
    return result.model_copy(update={"omission_count": omissions, "omission_reasons": reasons})


def _record(row: models.AcquisitionRecord) -> AcquisitionRecord:
    return AcquisitionRecord(
        run_id=row.run_id,
        sequence=row.sequence,
        source=_SOURCE.validate_python(row.source_record),
        state=row.state,
        snapshot_outcome=(
            None if row.snapshot_outcome is None else SnapshotItemOutcome(row.snapshot_outcome)
        ),
        blob_ref=row.blob_ref,
        acquired_source=(
            None
            if row.acquired_source is None
            else _ACQUIRED_SOURCE.validate_python(row.acquired_source)
        ),
        fetched_version_token=row.fetched_version_token,
        attempts=row.attempts,
        snapshot_diagnostic=_safe_snapshot_diagnostic(row.snapshot_diagnostic),
        diagnostic=_safe_diagnostic(row.diagnostic),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _source_evidence_is_reusable(current: AcquisitionSource, reusable: AcquisitionRecord) -> bool:
    """Require one authoritative revision and the exact discovery/envelope identity."""
    envelope = reusable.acquired_source
    proven_version = (
        reusable.fetched_version_token
        if reusable.fetched_version_token is not None
        else reusable.source.version_token
    )
    return (
        current.version_token is not None
        and reusable.source == current
        and envelope is not None
        and proven_version == current.version_token
        and reusable.blob_ref == envelope.content_hash
        and envelope.source_id == current.source_id
        and envelope.uri == current.ref.uri
        and (current.media_type is None or envelope.media_type == current.media_type)
        and (current.size_bytes is None or envelope.byte_length == current.size_bytes)
    )


def _safe_snapshot_diagnostic(raw: object) -> AcquisitionDiagnostic | None:
    """Read frozen evidence without ever rendering corrupt legacy or substituted input."""
    if raw is None:
        return None
    diagnostic = _safe_diagnostic(raw)
    if diagnostic is not None and diagnostic.stage is AcquisitionStage.ACQUISITION:
        return diagnostic
    return AcquisitionDiagnostic(
        stage=AcquisitionStage.ACQUISITION,
        code=AcquisitionFailureCode.LEGACY_UNVERIFIED,
    )


def _safe_diagnostic(raw: object) -> AcquisitionDiagnostic | None:
    """Normalize corrupt persisted diagnostics to one bounded, non-sensitive envelope."""
    if raw is None:
        return None
    try:
        return _DIAGNOSTIC.validate_python(raw)
    except ValueError:
        return AcquisitionDiagnostic(
            stage=AcquisitionStage.ACQUISITION,
            code=AcquisitionFailureCode.LEGACY_UNVERIFIED,
        )


def _canonical_snapshot_diagnostic(raw: object, *, missing_evidence: bool) -> JsonValue | None:
    """Canonical frozen omission evidence, never a copy of untrusted persisted JSON."""
    if not missing_evidence:
        return None
    diagnostic = _safe_snapshot_diagnostic(raw) or AcquisitionDiagnostic(
        stage=AcquisitionStage.ACQUISITION,
        code=AcquisitionFailureCode.LEGACY_UNVERIFIED,
    )
    return cast("JsonValue", diagnostic.model_dump(mode="json"))


def _same_canonical_json(raw: object, canonical: object) -> bool:
    """Compare JSON shapes without Python's ``1 == True`` coercion."""
    try:
        return json.dumps(raw, sort_keys=True, separators=(",", ":")) == json.dumps(
            canonical, sort_keys=True, separators=(",", ":")
        )
    except (TypeError, ValueError):
        return False


def _manifest_member(row: models.AcquisitionRecord) -> dict[str, object]:
    """Canonical immutable source evidence; derivation state is deliberately excluded."""
    missing_evidence = row.blob_ref is None or row.acquired_source is None
    canonical_diagnostic = _canonical_snapshot_diagnostic(
        row.snapshot_diagnostic, missing_evidence=missing_evidence
    )
    if not _same_canonical_json(row.snapshot_diagnostic, canonical_diagnostic):
        msg = "snapshot diagnostic evidence is not in canonical typed form"
        raise AcquisitionConflictError(msg)
    return {
        "sequence": row.sequence,
        "source_id": row.source_id,
        "source": row.source_record,
        "fetched_version_token": row.fetched_version_token,
        "blob_ref": row.blob_ref,
        "acquired_source": row.acquired_source,
        "snapshot_outcome": (None if row.snapshot_outcome is None else str(row.snapshot_outcome)),
        "snapshot_diagnostic": canonical_diagnostic,
    }


async def _manifest_digest(session: AsyncSession, run_id: str) -> str:
    """Hash an ordered manifest through one cursor while retaining one ORM row at a time."""
    digest = hashlib.blake2b(digest_size=32)
    rows = await session.stream_scalars(
        select(models.AcquisitionRecord)
        .where(models.AcquisitionRecord.run_id == run_id)
        .order_by(models.AcquisitionRecord.sequence)
        .execution_options(yield_per=1)
    )
    async for record in rows:
        digest.update(
            json.dumps(_manifest_member(record), sort_keys=True, separators=(",", ":")).encode()
        )
        digest.update(b"\n")
    return digest.hexdigest()


async def _canonicalize_snapshot_diagnostics(session: AsyncSession, run_id: str) -> None:
    """Overwrite every frozen diagnostic from its retained-evidence rule, in bounded pages."""
    after = -1
    while True:
        rows = (
            (
                await session.execute(
                    select(models.AcquisitionRecord)
                    .where(
                        models.AcquisitionRecord.run_id == run_id,
                        models.AcquisitionRecord.sequence > after,
                    )
                    .order_by(models.AcquisitionRecord.sequence)
                    .limit(100)
                )
            )
            .scalars()
            .all()
        )
        if not rows:
            await session.flush()
            return
        for record in rows:
            missing_evidence = record.blob_ref is None or record.acquired_source is None
            record.snapshot_diagnostic = cast(
                "Any",
                _canonical_snapshot_diagnostic(
                    record.snapshot_diagnostic, missing_evidence=missing_evidence
                ),
            )
        after = rows[-1].sequence


async def _manifest_matches(session: AsyncSession, run_id: str, expected: str) -> bool:
    """Verify without leaking malformed evidence through a read-only lookup."""
    try:
        actual = await _manifest_digest(session, run_id)
    except AcquisitionConflictError:
        return False
    return hmac.compare_digest(expected, actual)


async def _source_record(
    session: AsyncSession, workspace_id: str, run_id: str, source_id: str
) -> models.AcquisitionRecord | None:
    return (
        await session.execute(
            select(models.AcquisitionRecord).where(
                models.AcquisitionRecord.run_id == run_id,
                models.AcquisitionRecord.workspace_id == workspace_id,
                models.AcquisitionRecord.source_id == source_id,
            )
        )
    ).scalar_one_or_none()


def _matching_record(
    row: models.AcquisitionRecord | None, source_json: dict[str, Any]
) -> AcquisitionRecord | None:
    if row is None:
        return None
    if cast("Any", row.source_record) != source_json:
        raise AcquisitionConflictError("source identity was rediscovered with different data")
    return _record(row)


def _enumeration_membership(
    connector_row: models.Connector, scope_fingerprint: str
) -> SnapshotMembership:
    """What this run's enumeration will cover, decided by the cursor it inherits.

    The same condition :meth:`manicule.ingest.pipeline.Pipeline._start_acquisition` applies
    before handing a watermark to ``Connector.discover``: a cursor committed for a different
    scope is not a cursor into this one, and ``None`` means "no previous sync: yield
    everything". Recording it here rather than leaving it to be rederived from
    ``base_watermark`` keeps the answer stable once a run has discarded an inherited cursor.
    """
    if (
        connector_row.watermark is None
        or connector_row.watermark_scope_fingerprint != scope_fingerprint
    ):
        return SnapshotMembership.FULL_INVENTORY
    return SnapshotMembership.INCREMENTAL


def _matching_run_identity(
    row: models.AcquisitionRun,
    *,
    workspace_id: str,
    connector: str,
    source_scope: str,
    scope_fingerprint: str,
    full_inventory_authority: str,
    scope_inventory_complete: bool,
    promotion_policy: SnapshotPromotionPolicy,
) -> bool:
    """Whether a durable run is exactly the immutable snapshot identity requested."""
    try:
        stored_policy = SnapshotPromotionPolicy(row.promotion_policy)
    except ValueError:
        return False
    return (
        row.workspace_id == workspace_id
        and row.connector_name == connector
        and row.source_scope == source_scope
        and row.scope_fingerprint == scope_fingerprint
        and row.full_inventory_authority == full_inventory_authority
        and row.scope_inventory_complete is scope_inventory_complete
        and stored_policy is promotion_policy
    )


async def snapshot_manifest_matches(session: AsyncSession, run_id: str, expected: str) -> bool:
    """Verify one canonical manifest inside a caller-owned transaction."""
    return await _manifest_matches(session, run_id, expected)


async def settle_published_snapshot(  # noqa: PLR0915 - one atomic publication handoff
    session: AsyncSession,
    *,
    workspace_id: str,
    run_id: str,
    expected_membership_hash: str,
    expected_item_count: int,
    derived_generation_identity: str,
    now: datetime,
    repair_legacy_handoff: bool = False,
) -> None:
    """Retire exactly the acquisition work proven by a published generation.

    The caller owns the transaction that makes the derived generation live. Keeping this
    operation on that same session makes publication and acquisition settlement one commit.
    Snapshot evidence and blob references are immutable inputs here: settlement changes only
    derivation work state and its aggregate counters, so retained source ownership remains
    available for later connector-free rebuilds.

    This is deliberately idempotent. A published replay may use it to repair a legacy
    publication whose acquisition run was left in ``INDEXING`` after the response was lost or
    the process restarted.
    """
    if expected_item_count < 0:
        raise ValueError("expected_item_count must not be negative")
    if not expected_membership_hash or not derived_generation_identity:
        raise ValueError("published settlement identities must not be empty")
    run = (
        await session.execute(
            select(models.AcquisitionRun).where(
                models.AcquisitionRun.id == run_id,
                models.AcquisitionRun.workspace_id == workspace_id,
            )
        )
    ).scalar_one_or_none()
    if (
        run is None
        or run.promoted_at is None
        or run.acquisition_completed_at is None
        or run.membership_hash != expected_membership_hash
        or run.state
        not in {
            AcquisitionRunState.ACQUIRING,
            AcquisitionRunState.INDEXING,
            AcquisitionRunState.SETTLED,
        }
        or not await snapshot_manifest_matches(session, run_id, expected_membership_hash)
    ):
        raise AcquisitionConflictError("published generation no longer proves its source snapshot")

    record_count = (
        await session.execute(
            select(func.count())
            .select_from(models.AcquisitionRecord)
            .where(
                models.AcquisitionRecord.run_id == run_id,
                models.AcquisitionRecord.workspace_id == workspace_id,
                models.AcquisitionRecord.connector_id == run.connector_id,
            )
        )
    ).scalar_one()
    evidence_count = (
        await session.execute(
            select(func.count())
            .select_from(models.AcquisitionRecord)
            .where(
                models.AcquisitionRecord.run_id == run_id,
                models.AcquisitionRecord.workspace_id == workspace_id,
                models.AcquisitionRecord.connector_id == run.connector_id,
                models.AcquisitionRecord.blob_ref.is_not(None),
                models.AcquisitionRecord.acquired_source.is_not(None),
            )
        )
    ).scalar_one()
    if record_count != run.discovered_count or evidence_count != expected_item_count:
        raise AcquisitionConflictError("published generation inventory does not match its snapshot")

    references: dict[str, int] = {}
    if run.state != AcquisitionRunState.SETTLED:
        references = await _blob_backlog_references(
            session,
            models.AcquisitionRecord.run_id == run_id,
            models.AcquisitionRecord.state.in_(_BLOB_BACKLOG_STATES),
        )
        if not repair_legacy_handoff:
            await _release_blob_backlog_pins(session, references)

    # RETRY is eligible only when the publication boundary has already validated retained
    # evidence and a replacement for every manifest member. Missing-byte retries can never
    # reach this function through a valid generation.
    await session.execute(
        update(models.AcquisitionRecord)
        .where(
            models.AcquisitionRecord.run_id == run_id,
            models.AcquisitionRecord.workspace_id == workspace_id,
            models.AcquisitionRecord.connector_id == run.connector_id,
            models.AcquisitionRecord.blob_ref.is_not(None),
            models.AcquisitionRecord.acquired_source.is_not(None),
            models.AcquisitionRecord.state.in_(
                (
                    AcquisitionRecordState.ACQUIRED,
                    AcquisitionRecordState.INDEXING,
                    AcquisitionRecordState.RETRY,
                )
            ),
        )
        .values(state=AcquisitionRecordState.SETTLED, diagnostic=None, updated_at=now)
    )
    active = (
        await session.execute(
            select(func.count())
            .select_from(models.AcquisitionRecord)
            .where(
                models.AcquisitionRecord.run_id == run_id,
                models.AcquisitionRecord.workspace_id == workspace_id,
                models.AcquisitionRecord.blob_ref.is_not(None),
                models.AcquisitionRecord.acquired_source.is_not(None),
                models.AcquisitionRecord.state.in_(
                    (
                        AcquisitionRecordState.DISCOVERED,
                        AcquisitionRecordState.ACQUIRING,
                        AcquisitionRecordState.ACQUIRED,
                        AcquisitionRecordState.INDEXING,
                        AcquisitionRecordState.RETRY,
                    )
                ),
            )
        )
    ).scalar_one()
    if active:
        raise AcquisitionConflictError(
            "published generation did not settle every represented acquisition record"
        )

    count_rows = (
        await session.execute(
            select(models.AcquisitionRecord.state, func.count())
            .where(models.AcquisitionRecord.run_id == run_id)
            .group_by(models.AcquisitionRecord.state)
        )
    ).all()
    counts: dict[AcquisitionRecordState, int] = {}
    for state, count in count_rows:
        counts[state] = count
    run.acquired_count = sum(
        counts.get(state, 0)
        for state in (
            AcquisitionRecordState.ACQUIRED,
            AcquisitionRecordState.INDEXING,
            AcquisitionRecordState.SETTLED,
        )
    )
    run.indexed_count = (
        await session.execute(
            select(func.count())
            .select_from(models.AcquisitionRecord)
            .where(
                models.AcquisitionRecord.run_id == run_id,
                models.AcquisitionRecord.state == AcquisitionRecordState.SETTLED,
                models.AcquisitionRecord.blob_ref.is_not(None),
            )
        )
    ).scalar_one()
    run.unchanged_count = counts.get(AcquisitionRecordState.UNCHANGED, 0)
    run.reused_count = (
        await session.execute(
            select(func.count())
            .select_from(models.AcquisitionRecord)
            .where(
                models.AcquisitionRecord.run_id == run_id,
                models.AcquisitionRecord.snapshot_outcome == SnapshotItemOutcome.REUSED,
            )
        )
    ).scalar_one()
    run.retry_count = counts.get(AcquisitionRecordState.RETRY, 0)
    run.acquired_blob_bytes = 0
    partial_pending = (
        run.completeness is not None
        and SnapshotCompleteness(run.completeness) is SnapshotCompleteness.PARTIAL
        and run.omission_count > 0
    )
    run.state = AcquisitionRunState.SETTLED
    run.diagnostic = None
    run.updated_at = now
    if repair_legacy_handoff and references:
        # A legacy handoff can have recorded settlement in the ledger without settling the run.
        # Recompute just the hashes it could have affected, after it no longer pins them.
        await session.flush()
        for refs in batched(references, MAX_TRANSITION_BATCH):
            await _rebuild_blob_backlog(session, refs=refs)
    latest_promoted = (
        await session.execute(
            select(models.AcquisitionRun.id)
            .where(
                models.AcquisitionRun.workspace_id == workspace_id,
                models.AcquisitionRun.connector_name == run.connector_name,
                models.AcquisitionRun.scope_fingerprint == run.scope_fingerprint,
                models.AcquisitionRun.promoted_at.is_not(None),
            )
            .order_by(models.AcquisitionRun.promoted_at.desc(), models.AcquisitionRun.id.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if latest_promoted != run.id:
        return
    connector = await session.get(models.Connector, run.connector_id)
    if (
        connector is None
        or connector.workspace_id != workspace_id
        or connector.name != run.connector_name
    ):
        raise AcquisitionConflictError("published generation connector identity changed")
    raw_metadata = connector.run_metadata
    metadata = dict(cast("dict[str, Any]", raw_metadata)) if isinstance(raw_metadata, dict) else {}
    raw_last_run = metadata.get("last_run")
    last_run = dict(cast("dict[str, Any]", raw_last_run)) if isinstance(raw_last_run, dict) else {}
    raw_lifecycle = last_run.get("lifecycle")
    lifecycle = (
        dict(cast("dict[str, Any]", raw_lifecycle)) if isinstance(raw_lifecycle, dict) else {}
    )
    completeness = (
        SnapshotCompleteness(run.completeness).value if run.completeness is not None else ""
    )
    promotion_policy = SnapshotPromotionPolicy(run.promotion_policy).value
    pending_items = run.omission_count if partial_pending else 0
    lifecycle.update(
        {
            "phase": "acquiring" if partial_pending else "complete",
            "outcome": "incomplete" if partial_pending else "complete",
            "enumerated_items": run.discovered_count,
            "acquired_items": run.acquired_count,
            "reused_items": run.reused_count,
            "omitted_items": run.omission_count,
            "failed_items": run.retry_count,
            "pending_items": pending_items,
            "snapshot_completeness": completeness,
            "reproducibility_policy": promotion_policy,
            "snapshot_identity": run.id,
            "snapshot_promoted": True,
            "source_generation_identity": expected_membership_hash,
            "derived_generation_identity": derived_generation_identity,
            "candidate_watermark_present": run.candidate_watermark is not None,
            "committed_watermark_present": run.watermark_committed_at is not None,
            "backlog_items": pending_items,
            "backlog_bytes": 0,
            "oldest_backlog_age_seconds": None,
            "can_continue_offline": not partial_pending,
            "estimated_remaining_items": pending_items,
            "estimated_remaining_seconds": 0,
            "refusal": None,
        }
    )
    last_run.update(
        {
            "outcome": "incomplete" if partial_pending else "complete",
            "retry_required": partial_pending,
            "derivation_deferred": False,
            "snapshot_completeness": completeness,
            "snapshot_omissions": run.omission_count,
            "lifecycle": lifecycle,
        }
    )
    metadata["last_run"] = last_run
    connector.run_metadata = cast("Any", metadata)


class AcquisitionJournalMixin(WorkspaceScoped):
    """Workspace-scoped durable run and record operations."""

    @translate_storage_capacity_errors
    async def create_acquisition_run(
        self,
        run_id: str,
        connector: str,
        *,
        source_scope: str = "",
        scope_fingerprint: str = "",
        full_inventory_authority: str = "",
        scope_inventory_complete: bool = True,
        enumerates_full_inventory: bool = False,
        promotion_policy: SnapshotPromotionPolicy = SnapshotPromotionPolicy.REQUIRE_COMPLETE,
        _allow_connector_tombstone: bool = False,
    ) -> AcquisitionRun:
        """Create an immutable run identity, idempotently for the same connector."""
        if not run_id or not connector:
            msg = "run_id and connector must not be empty"
            raise ValueError(msg)
        async with self._sessions() as session:
            existing = await self._run_row(session, run_id)
        if existing is not None:
            if not _matching_run_identity(
                existing,
                workspace_id=self._workspace_id,
                connector=connector,
                source_scope=source_scope,
                scope_fingerprint=scope_fingerprint,
                full_inventory_authority=full_inventory_authority,
                scope_inventory_complete=scope_inventory_complete,
                promotion_policy=promotion_policy,
            ):
                raise AcquisitionConflictError(
                    "acquisition run conflicts with requested run identity"
                )
            return _run(existing)
        async with self._sessions.begin() as session:
            await self._begin_capacity_guard(session)
            existing = await session.get(models.AcquisitionRun, run_id)
            if existing is not None:
                if not _matching_run_identity(
                    existing,
                    workspace_id=self._workspace_id,
                    connector=connector,
                    source_scope=source_scope,
                    scope_fingerprint=scope_fingerprint,
                    full_inventory_authority=full_inventory_authority,
                    scope_inventory_complete=scope_inventory_complete,
                    promotion_policy=promotion_policy,
                ):
                    raise AcquisitionConflictError(
                        "acquisition run conflicts with requested run identity"
                    )
                return _run(existing)
            self._require_disk_headroom(requested_bytes=1)
            connector_row = await self._ensure_connector(
                session, connector, allow_tombstone=_allow_connector_tombstone
            )
            statement = (
                sqlite_insert(models.AcquisitionRun)
                .values(
                    id=run_id,
                    workspace_id=self._workspace_id,
                    connector_id=connector_row.id,
                    connector_name=connector,
                    source_scope=source_scope,
                    scope_fingerprint=scope_fingerprint,
                    full_inventory_authority=full_inventory_authority,
                    scope_inventory_complete=scope_inventory_complete,
                    enumeration_membership=(
                        SnapshotMembership.FULL_INVENTORY
                        if enumerates_full_inventory
                        else _enumeration_membership(connector_row, scope_fingerprint)
                    ),
                    promotion_policy=promotion_policy,
                    state=AcquisitionRunState.ENUMERATING,
                    base_watermark=connector_row.watermark,
                    base_watermark_scope_fingerprint=connector_row.watermark_scope_fingerprint,
                    created_at=utcnow(),
                    updated_at=utcnow(),
                )
                .on_conflict_do_nothing(index_elements=[models.AcquisitionRun.id])
            )
            await session.execute(statement)
            row = await session.get(models.AcquisitionRun, run_id)
            if (
                row is None
                or row.connector_id != connector_row.id
                or not _matching_run_identity(
                    row,
                    workspace_id=self._workspace_id,
                    connector=connector,
                    source_scope=source_scope,
                    scope_fingerprint=scope_fingerprint,
                    full_inventory_authority=full_inventory_authority,
                    scope_inventory_complete=scope_inventory_complete,
                    promotion_policy=promotion_policy,
                )
            ):
                msg = f"acquisition run {run_id!r} conflicts with the requested run identity"
                raise AcquisitionConflictError(msg)
            return _run(row)

    async def get_acquisition_watermark(
        self, connector: str, scope_fingerprint: str
    ) -> Watermark | None:
        """Return a cursor only when it was committed for this exact source scope."""
        async with self._sessions() as session:
            row = (
                await session.execute(
                    select(models.Connector).where(
                        models.Connector.workspace_id == self._workspace_id,
                        models.Connector.name == connector,
                        models.Connector.deleted_at.is_(None),
                    )
                )
            ).scalar_one_or_none()
            if (
                row is None
                or row.watermark is None
                or row.watermark_scope_fingerprint != scope_fingerprint
            ):
                return None
            return _WATERMARK.validate_python(row.watermark)

    async def latest_promoted_snapshot(
        self, connector: str, scope_fingerprint: str | None
    ) -> AcquisitionRun | None:
        """Return the newest authoritative manifest for a persisted connector scope.

        ``None`` selects the newest locally persisted scope for status inspection. Mutation and
        reuse callers always supply the exact fingerprint; the scope-free form exists only so a
        status read never has to construct or authenticate a live connector.
        """
        async with self._sessions() as session:
            predicates = [
                models.AcquisitionRun.workspace_id == self._workspace_id,
                models.AcquisitionRun.connector_name == connector,
                models.AcquisitionRun.superseded_at.is_(None),
                models.AcquisitionRun.promoted_at.is_not(None),
            ]
            if scope_fingerprint is not None:
                predicates.append(models.AcquisitionRun.scope_fingerprint == scope_fingerprint)
            row = (
                await session.execute(
                    select(models.AcquisitionRun)
                    .where(*predicates)
                    .order_by(
                        models.AcquisitionRun.promoted_at.desc(),
                        models.AcquisitionRun.id.desc(),
                    )
                    .limit(1)
                )
            ).scalar_one_or_none()
            if (
                row is None
                or not row.membership_hash
                or not await _manifest_matches(session, row.id, row.membership_hash)
            ):
                return None
            return _run(row)

    async def latest_promoted_snapshot_for_source_scope(
        self, connector: str, source_scope: str
    ) -> AcquisitionRun | None:
        """Newest verified manifest for one stable logical scope, regardless of cursor authority."""
        async with self._sessions() as session:
            page_size = 16
            cursor: tuple[datetime, str] | None = None
            while True:
                statement = select(models.AcquisitionRun).where(
                    models.AcquisitionRun.workspace_id == self._workspace_id,
                    models.AcquisitionRun.connector_name == connector,
                    models.AcquisitionRun.source_scope == source_scope,
                    models.AcquisitionRun.promoted_at.is_not(None),
                )
                if cursor is not None:
                    promoted_at, run_id = cursor
                    statement = statement.where(
                        or_(
                            models.AcquisitionRun.promoted_at < promoted_at,
                            and_(
                                models.AcquisitionRun.promoted_at == promoted_at,
                                models.AcquisitionRun.id < run_id,
                            ),
                        )
                    )
                rows = (
                    (
                        await session.execute(
                            statement.order_by(
                                models.AcquisitionRun.promoted_at.desc(),
                                models.AcquisitionRun.id.desc(),
                            ).limit(page_size)
                        )
                    )
                    .scalars()
                    .all()
                )
                for row in rows:
                    if row.membership_hash and await _manifest_matches(
                        session, row.id, row.membership_hash
                    ):
                        return _run(row)
                if len(rows) < page_size:
                    return None
                last = rows[-1]
                if last.promoted_at is None:  # pragma: no cover - query excludes it
                    return None
                cursor = (last.promoted_at, last.id)

    async def reusable_snapshot_record(
        self,
        connector: str,
        scope_fingerprint: str,
        source_id: str,
        version_token: str | None,
    ) -> AcquisitionRecord | None:
        """Find validated retained bytes for an unchanged revision in the same exact scope."""
        if version_token is None:
            return None
        async with self._sessions() as session:
            run = (
                await session.execute(
                    select(models.AcquisitionRun)
                    .where(
                        models.AcquisitionRun.workspace_id == self._workspace_id,
                        models.AcquisitionRun.connector_name == connector,
                        models.AcquisitionRun.scope_fingerprint == scope_fingerprint,
                        models.AcquisitionRun.promoted_at.is_not(None),
                    )
                    .order_by(
                        models.AcquisitionRun.promoted_at.desc(),
                        models.AcquisitionRun.id.desc(),
                    )
                    .limit(1)
                )
            ).scalar_one_or_none()
            if (
                run is None
                or not run.membership_hash
                or not await _manifest_matches(session, run.id, run.membership_hash)
            ):
                return None

            row = (
                await session.execute(
                    select(models.AcquisitionRecord)
                    .where(
                        models.AcquisitionRecord.run_id == run.id,
                        models.AcquisitionRecord.source_id == source_id,
                        models.AcquisitionRecord.blob_ref.is_not(None),
                        models.AcquisitionRecord.acquired_source.is_not(None),
                        or_(
                            models.AcquisitionRecord.fetched_version_token == version_token,
                            models.AcquisitionRecord.source_record["version_token"].as_string()
                            == version_token,
                        ),
                    )
                    .limit(1)
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            return _record(row)

    async def reusable_record_from_verified_snapshot(
        self,
        run_id: str,
        source: AcquisitionSource,
    ) -> AcquisitionRecord | None:
        """Look up retained evidence after this operation verified ``run_id`` once."""
        if source.version_token is None:
            return None
        async with self._sessions() as session:
            run = await self._run_row(session, run_id)
            if (
                run is None
                or run.workspace_id != self._workspace_id
                or run.promoted_at is None
                or not run.membership_hash
            ):
                return None
            row = (
                await session.execute(
                    select(models.AcquisitionRecord)
                    .where(
                        models.AcquisitionRecord.run_id == run.id,
                        models.AcquisitionRecord.source_id == source.source_id,
                        models.AcquisitionRecord.blob_ref.is_not(None),
                        models.AcquisitionRecord.acquired_source.is_not(None),
                        or_(
                            models.AcquisitionRecord.fetched_version_token == source.version_token,
                            models.AcquisitionRecord.source_record["version_token"].as_string()
                            == source.version_token,
                        ),
                    )
                    .limit(1)
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            reusable = _record(row)
            return reusable if _source_evidence_is_reusable(source, reusable) else None

    async def reusable_record_from_promoted_history(
        self,
        connector: str,
        scope_fingerprint: str,
        source: AcquisitionSource,
        verified_manifests: ManifestVerdicts | None = None,
    ) -> AcquisitionRecord | None:
        """Return exact retained evidence from the newest earlier promoted run that holds it.

        An incremental run's manifest names only what that run discovered, so after one the
        newest promoted manifest no longer holds the bytes of every document the connector
        indexed, and a complete walk that follows (a source that expired its change history)
        would fetch again everything that manifest leaves out. The evidence is still there, in
        the run that fetched it. This finds that run with one indexed query, newest first, in the
        same exact scope, and holds its record to the same identity and version checks as the
        newest manifest's.

        ``verified_manifests`` is the caller's memory of which runs' manifests it has already
        checked. A manifest is hashed in full, so checking it for every document that falls back
        to it made a complete walk quadratic in the mailbox; one sync passes the same memory for
        every document and each run is checked once, however many workers ask at the same time.
        """
        if source.version_token is None:
            return None
        async with self._sessions() as session:
            row = (
                await session.execute(
                    select(models.AcquisitionRecord, models.AcquisitionRun)
                    .join(
                        models.AcquisitionRun,
                        models.AcquisitionRun.id == models.AcquisitionRecord.run_id,
                    )
                    .where(
                        models.AcquisitionRun.workspace_id == self._workspace_id,
                        models.AcquisitionRun.connector_name == connector,
                        models.AcquisitionRun.scope_fingerprint == scope_fingerprint,
                        models.AcquisitionRun.superseded_at.is_(None),
                        models.AcquisitionRun.promoted_at.is_not(None),
                        models.AcquisitionRecord.source_id == source.source_id,
                    )
                    .order_by(
                        models.AcquisitionRun.promoted_at.desc(),
                        models.AcquisitionRun.id.desc(),
                    )
                    .limit(1)
                )
            ).first()
            # The newest run that names this document decides, whatever it recorded: a newer
            # manifest holding another revision, or no retained bytes, is the authoritative
            # answer, and falling back behind it would reuse a revision the source has left.
            if row is None:
                return None
            record, run = row
            if record.blob_ref is None or record.acquired_source is None or not run.membership_hash:
                return None
            membership_hash = run.membership_hash
            run_id = run.id

            async def check() -> bool:
                return await _manifest_matches(session, run_id, membership_hash)

            matches = (
                await check()
                if verified_manifests is None
                else await verified_manifests.verdict(run_id, check)
            )
            if not matches:
                return None
            reusable = _record(record)
            return reusable if _source_evidence_is_reusable(source, reusable) else None

    async def reusable_record_from_superseded_run(
        self,
        run_id: str,
        source: AcquisitionSource,
    ) -> AcquisitionRecord | None:
        """Return exact retained evidence owned by this replacement's fenced predecessor."""
        if source.version_token is None:
            return None
        async with self._sessions() as session:
            replacement = await self._run_row(session, run_id)
            if (
                replacement is None
                or replacement.workspace_id != self._workspace_id
                or replacement.supersedes_run_id is None
                or replacement.inventory_state
                not in {
                    AcquisitionInventoryState.RECONCILED,
                    AcquisitionInventoryState.REENUMERATING,
                    AcquisitionInventoryState.REENUMERATION_REQUIRED,
                }
            ):
                return None
            predecessor = await self._run_row(session, replacement.supersedes_run_id)
            if (
                predecessor is None
                or predecessor.workspace_id != replacement.workspace_id
                or predecessor.connector_id != replacement.connector_id
                or predecessor.source_scope != replacement.source_scope
                or predecessor.superseded_by != replacement.id
                or predecessor.superseded_at is None
            ):
                return None
            row = (
                await session.execute(
                    select(models.AcquisitionRecord)
                    .where(
                        models.AcquisitionRecord.run_id == predecessor.id,
                        models.AcquisitionRecord.workspace_id == self._workspace_id,
                        models.AcquisitionRecord.source_id == source.source_id,
                        models.AcquisitionRecord.blob_ref.is_not(None),
                        models.AcquisitionRecord.acquired_source.is_not(None),
                    )
                    .limit(1)
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            reusable = _record(row)
            return reusable if _source_evidence_is_reusable(source, reusable) else None

    async def verify_snapshot_manifest(self, run_id: str) -> bool:
        """Verify the canonical evidence digest without loading an unbounded manifest."""
        async with self._sessions() as session:
            run = await self._required_run_row(session, run_id)
            if run.acquisition_completed_at is None or not run.membership_hash:
                return False
            return await _manifest_matches(session, run_id, run.membership_hash)

    async def get_acquisition_run(self, run_id: str) -> AcquisitionRun | None:
        async with self._sessions() as session:
            row = await self._run_row(session, run_id)
            return None if row is None else await _run_with_current_omissions(session, row)

    async def latest_unsettled_acquisition_run(
        self, connector: str, *, scope_fingerprint: str | None = None
    ) -> AcquisitionRun | None:
        async with self._sessions() as session:
            statement = select(models.AcquisitionRun).where(
                models.AcquisitionRun.workspace_id == self._workspace_id,
                models.AcquisitionRun.connector_name == connector,
                models.AcquisitionRun.state != AcquisitionRunState.SETTLED,
                models.AcquisitionRun.superseded_at.is_(None),
            )
            if scope_fingerprint is not None:
                statement = statement.where(
                    models.AcquisitionRun.scope_fingerprint == scope_fingerprint
                )
            row = (
                await session.execute(
                    statement.order_by(
                        models.AcquisitionRun.created_at.desc(), models.AcquisitionRun.id.desc()
                    ).limit(1)
                )
            ).scalar_one_or_none()
            return None if row is None else await _run_with_current_omissions(session, row)

    @staticmethod
    async def _retire_unpromoted_inventory(
        session: AsyncSession, row: models.AcquisitionRun
    ) -> None:
        """Release journal and blob reservations in the same transaction that fences the run."""
        references = await _blob_backlog_references(
            session,
            models.AcquisitionRecord.run_id == row.id,
            models.AcquisitionRecord.state.in_(_BLOB_BACKLOG_STATES),
        )
        await _release_blob_backlog_pins(session, references)
        row.state = AcquisitionRunState.SETTLED

    def _has_live_owner(self, row: models.AcquisitionRun, now: datetime) -> bool:
        if row.lease_owner is None or (
            row.lease_expires_at is not None and row.lease_expires_at <= now
        ):
            return False
        key = _lease_key(self, row.id, row.lease_owner, row.lease_generation)
        return key not in _engine_writer_state(self).abandoned_leases

    @translate_storage_capacity_errors
    async def claim_or_create_acquisition_run(
        self,
        connector: str,
        run_id: str,
        owner: str,
        *,
        source_scope: str = "",
        scope_fingerprint: str = "",
        full_inventory_authority: str = "",
        enumerates_full_inventory: bool = False,
        restart_unpromoted_inventory: bool = False,
        promotion_policy: SnapshotPromotionPolicy = SnapshotPromotionPolicy.REQUIRE_COMPLETE,
        now: datetime,
        expires_at: datetime,
    ) -> AcquisitionRun | None:
        """Select recovery work and acquire it in the same SQLite write transaction.

        The idempotent connector write is the serialization point. Without it two processes can
        both observe no unfinished run and create two enumerations from the same watermark.
        Keeping selection, creation and claim behind one write lock makes a repeated sync either
        the owner of the newest durable run or a clean loser.
        """
        if not connector or not run_id or not owner:
            msg = "connector, run_id and owner must not be empty"
            raise ValueError(msg)
        if expires_at <= now:
            msg = "lease expiry must be after now"
            raise ValueError(msg)
        async with self._sessions.begin() as session:
            await self._begin_capacity_guard(session)
            self._require_disk_headroom(requested_bytes=1)
            connector_id = f"{self._workspace_id}:{connector}"
            # The insert is also the serialization point when this is the connector's first
            # ever sync. A read followed by `_ensure_connector` would let both callers observe
            # absence before either held SQLite's write lock.
            await session.execute(
                sqlite_insert(models.Connector)
                .values(
                    id=connector_id,
                    workspace_id=self._workspace_id,
                    name=connector,
                    type=connector,
                    config={},
                )
                .on_conflict_do_nothing(index_elements=[models.Connector.id])
            )
            connector_row = (
                await session.execute(
                    select(models.Connector).where(
                        models.Connector.id == connector_id,
                        models.Connector.workspace_id == self._workspace_id,
                        models.Connector.name == connector,
                        models.Connector.deleted_at.is_(None),
                    )
                )
            ).scalar_one_or_none()
            if connector_row is None:
                msg = f"connector {connector!r} is unavailable"
                raise AcquisitionConflictError(msg)
            candidates = (
                (
                    await session.execute(
                        select(models.AcquisitionRun)
                        .where(
                            models.AcquisitionRun.workspace_id == self._workspace_id,
                            models.AcquisitionRun.connector_id == connector_row.id,
                            models.AcquisitionRun.state != AcquisitionRunState.SETTLED,
                            models.AcquisitionRun.superseded_at.is_(None),
                        )
                        .order_by(
                            models.AcquisitionRun.created_at.desc(), models.AcquisitionRun.id.desc()
                        )
                    )
                )
                .scalars()
                .all()
            )
            safe: list[models.AcquisitionRun] = []
            for candidate in candidates:
                same_scope = candidate.scope_fingerprint == scope_fingerprint
                base_is_current = (
                    same_scope
                    and candidate.base_watermark == connector_row.watermark
                    and candidate.base_watermark_scope_fingerprint
                    == connector_row.watermark_scope_fingerprint
                )
                committed_is_current = (
                    same_scope
                    and candidate.scope_fingerprint == connector_row.watermark_scope_fingerprint
                    and candidate.watermark_committed_at is not None
                    and candidate.candidate_watermark == connector_row.watermark
                )
                if (
                    candidate.inventory_state
                    is not AcquisitionInventoryState.REENUMERATION_REQUIRED
                    and (base_is_current or committed_is_current)
                ):
                    safe.append(candidate)
            # Ordering above makes the first safe run authoritative. Every other overlap is
            # fenced in this same writer transaction, including an older live owner with the
            # same base watermark. Leaving it active would preserve the duplicate-run race this
            # API exists to reconcile on upgraded databases.
            row = safe[0] if safe else None
            leased = row is not None and self._has_live_owner(row, now)
            # Only an unpromoted, unleased inventory may be replaced on restart.
            # Promoted snapshots are self-contained and must still resume offline.
            if (
                restart_unpromoted_inventory
                and row is not None
                and row.promoted_at is None
                and not leased
            ):
                await self._retire_unpromoted_inventory(session, row)
                row = None
            superseded = [candidate for candidate in candidates if candidate is not row]
            predecessor = next(
                (
                    candidate
                    for candidate in superseded
                    if candidate.source_scope == source_scope
                    and (
                        candidate.scope_fingerprint != scope_fingerprint
                        or candidate.inventory_state
                        is AcquisitionInventoryState.REENUMERATION_REQUIRED
                    )
                ),
                None,
            )
            for candidate in superseded:
                candidate.superseded_at = utcnow()
                candidate.lease_owner = None
                candidate.lease_expires_at = None
                candidate.lease_generation += 1
                candidate.updated_at = utcnow()
            if row is None:
                row = models.AcquisitionRun(
                    id=run_id,
                    workspace_id=self._workspace_id,
                    connector_id=connector_row.id,
                    connector_name=connector,
                    source_scope=source_scope,
                    scope_fingerprint=scope_fingerprint,
                    full_inventory_authority=full_inventory_authority,
                    enumeration_membership=(
                        # A replacement enumeration is handed no watermark, so it walks the
                        # scope from nothing however current the inherited cursor looks; and a
                        # connector that discards the cursor does the same on every run.
                        SnapshotMembership.FULL_INVENTORY
                        if predecessor is not None or enumerates_full_inventory
                        else _enumeration_membership(connector_row, scope_fingerprint)
                    ),
                    promotion_policy=promotion_policy,
                    state=AcquisitionRunState.ENUMERATING,
                    base_watermark=connector_row.watermark,
                    base_watermark_scope_fingerprint=connector_row.watermark_scope_fingerprint,
                    supersedes_run_id=None if predecessor is None else predecessor.id,
                    inventory_state=(
                        AcquisitionInventoryState.CURRENT
                        if predecessor is None
                        else AcquisitionInventoryState.REENUMERATING
                    ),
                    lease_owner=owner,
                    lease_generation=1,
                    lease_expires_at=expires_at,
                    created_at=utcnow(),
                    updated_at=utcnow(),
                )
                session.add(row)
                for obsolete in superseded:
                    obsolete.superseded_by = row.id
                await session.flush()
                return _run(row)
            for obsolete in superseded:
                obsolete.superseded_by = row.id
            if leased:
                return None
            row.lease_owner = owner
            row.lease_generation += 1
            row.lease_expires_at = expires_at
            row.updated_at = utcnow()
            # A source call interrupted before it committed has no durable outcome, so replay it
            # as retry work. INDEXING is already a precise recovery state and stays untouched:
            # container indexing uses it to force re-expansion of partially published members.
            interrupted = AcquisitionDiagnostic(
                stage=AcquisitionStage.ACQUISITION,
                code=AcquisitionFailureCode.INTERRUPTED,
            ).model_dump(mode="json")
            await session.execute(
                update(models.AcquisitionRecord)
                .where(
                    models.AcquisitionRecord.run_id == row.id,
                    models.AcquisitionRecord.workspace_id == self._workspace_id,
                    models.AcquisitionRecord.state == AcquisitionRecordState.ACQUIRING,
                )
                .values(
                    state=AcquisitionRecordState.RETRY,
                    diagnostic=interrupted,
                    updated_at=utcnow(),
                )
            )
            await self._refresh_counters(session, row)
            await session.flush()
            return _run(row)

    @translate_storage_capacity_errors
    async def append_acquisition_record(
        self,
        run_id: str,
        sequence: int,
        source: AcquisitionSource,
        *,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
    ) -> AcquisitionRecord:
        """Commit one source record before acknowledging it to discovery."""
        if sequence < 0:
            msg = "sequence must not be negative"
            raise ValueError(msg)
        source_json = source.model_dump(mode="json")
        encoded_bytes = _journal_metadata_bytes(source_json)
        async with self._sessions() as session:
            run = await self._required_run_row(session, run_id)
            self._require_live_lease(run, lease_owner, lease_generation, now)
            existing = await _source_record(session, self._workspace_id, run_id, source.source_id)
        matched = _matching_record(existing, source_json)
        if matched is not None:
            return matched
        async with self._sessions.begin() as session:
            await self._begin_capacity_guard(session)
            run = await self._required_run_row(session, run_id)
            self._require_live_lease(run, lease_owner, lease_generation, now)
            existing = await _source_record(session, self._workspace_id, run_id, source.source_id)
            matched = _matching_record(existing, source_json)
            if matched is not None:
                return matched
            self._require_disk_headroom(requested_bytes=encoded_bytes)
            unsettled_records = (
                select(func.coalesce(func.sum(models.AcquisitionRun.discovered_count), 0))
                .where(models.AcquisitionRun.state != AcquisitionRunState.SETTLED)
                .scalar_subquery()
            )
            unsettled_metadata = (
                select(func.coalesce(func.sum(models.AcquisitionRun.metadata_bytes), 0))
                .where(models.AcquisitionRun.state != AcquisitionRunState.SETTLED)
                .scalar_subquery()
            )
            reserved = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.AcquisitionRun)
                    .where(
                        models.AcquisitionRun.id == run_id,
                        models.AcquisitionRun.workspace_id == self._workspace_id,
                        models.AcquisitionRun.state == AcquisitionRunState.ENUMERATING,
                        models.AcquisitionRun.enumeration_completed_at.is_(None),
                        models.AcquisitionRun.lease_owner == lease_owner,
                        models.AcquisitionRun.lease_generation == lease_generation,
                        models.AcquisitionRun.lease_expires_at > now,
                        unsettled_records + 1 <= self._max_journal_records,
                        unsettled_metadata + encoded_bytes <= self._max_journal_metadata_bytes,
                    )
                    .values(
                        discovered_count=models.AcquisitionRun.discovered_count + 1,
                        metadata_bytes=models.AcquisitionRun.metadata_bytes + encoded_bytes,
                        updated_at=utcnow(),
                    )
                ),
            )
            if reserved.rowcount != 1:
                run = await self._required_run_row(session, run_id)
                self._require_live_lease(run, lease_owner, lease_generation, now)
                existing = await _source_record(
                    session, self._workspace_id, run_id, source.source_id
                )
                matched = _matching_record(existing, source_json)
                if matched is not None:
                    return matched
                if (
                    run.state is not AcquisitionRunState.ENUMERATING
                    or run.enumeration_completed_at is not None
                ):
                    msg = "acquisition run is no longer accepting discovery records"
                    raise AcquisitionConflictError(msg)
                record_total = int((await session.execute(select(unsettled_records))).scalar_one())
                metadata_total = int(
                    (await session.execute(select(unsettled_metadata))).scalar_one()
                )
                if record_total + 1 > self._max_journal_records:
                    raise CapacityRefusedError(
                        CapacityDiagnostic(
                            resource=CapacityResource.JOURNAL_RECORDS,
                            limit=self._max_journal_records,
                            used=record_total,
                            requested=1,
                        )
                    )
                if metadata_total + encoded_bytes > self._max_journal_metadata_bytes:
                    raise CapacityRefusedError(
                        CapacityDiagnostic(
                            resource=CapacityResource.JOURNAL_METADATA_BYTES,
                            limit=self._max_journal_metadata_bytes,
                            used=metadata_total,
                            requested=encoded_bytes,
                        )
                    )
                msg = "acquisition journal reservation changed concurrently"
                raise AcquisitionConflictError(msg)
            run = await self._required_run_row(session, run_id)
            inserted = cast(
                "CursorResult[Any]",
                await session.execute(
                    sqlite_insert(models.AcquisitionRecord)
                    .values(
                        id=_record_id(run_id, source.source_id),
                        run_id=run.id,
                        workspace_id=run.workspace_id,
                        connector_id=run.connector_id,
                        sequence=sequence,
                        source_id=source.source_id,
                        marker_name=acquisition_marker_id(run_id, source.source_id),
                        source_record=source_json,
                        state=AcquisitionRecordState.DISCOVERED,
                        created_at=utcnow(),
                        updated_at=utcnow(),
                    )
                    .on_conflict_do_nothing(index_elements=["run_id", "source_id"])
                ),
            )
            row = (
                await session.execute(
                    select(models.AcquisitionRecord).where(
                        models.AcquisitionRecord.run_id == run_id,
                        models.AcquisitionRecord.source_id == source.source_id,
                    )
                )
            ).scalar_one()
            if cast("Any", row.source_record) != source_json:
                msg = "source identity was rediscovered with different data"
                raise AcquisitionConflictError(msg)
            if not inserted.rowcount:
                run.discovered_count -= 1
                run.metadata_bytes -= encoded_bytes
                run.updated_at = utcnow()
            return _record(row)

    @translate_storage_capacity_errors
    async def mark_acquisition_force_fetch(
        self,
        run_id: str,
        source_id: str,
        *,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
    ) -> AcquisitionRecord:
        """Persist the narrow scheduling override without changing source evidence.

        Enumeration has finished discovering the current source snapshot before this is called,
        so an already admitted record may retain its fresher URI, title and revision token. The
        boolean only prevents the later token-equality shortcut from skipping macro expansion.
        """
        async with self._sessions.begin() as session:
            run = await self._required_run_row(session, run_id)
            self._require_live_lease(run, lease_owner, lease_generation, now)
            row = await _source_record(session, self._workspace_id, run_id, source_id)
            if row is None:
                msg = "acquisition source record was not found"
                raise AcquisitionConflictError(msg)
            if row.state is not AcquisitionRecordState.DISCOVERED:
                msg = "acquisition source record is no longer awaiting fetch"
                raise AcquisitionConflictError(msg)
            source = _SOURCE.validate_python(row.source_record)
            if not source.force_fetch:
                row.source_record = cast(
                    "Any", source.model_copy(update={"force_fetch": True}).model_dump(mode="json")
                )
                row.updated_at = utcnow()
            return _record(row)

    @translate_storage_capacity_errors
    async def append_acquisition_records(  # noqa: PLR0912, PLR0915 - one atomic admission fence
        self,
        run_id: str,
        sequence: int,
        sources: Sequence[AcquisitionSource],
        *,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
    ) -> Sequence[AcquisitionRecord]:
        """Atomically commit one bounded source-native response.

        Existing identities are validated and reused inside the same writer transaction.  New
        identities receive contiguous sequence numbers and reserve their aggregate global record
        and metadata capacity in one guarded update.  The transaction therefore acknowledges all
        of a source page or none of it, while a replay of an already committed prefix is a read.
        """
        if sequence < 0:
            msg = "sequence must not be negative"
            raise ValueError(msg)
        if len(sources) > MAX_DISCOVERY_BATCH:
            msg = f"acquisition discovery batches are limited to {MAX_DISCOVERY_BATCH} records"
            raise ValueError(msg)
        if not sources:
            return ()
        prepared = [
            (
                source,
                source.model_dump(mode="json"),
            )
            for source in sources
        ]
        source_ids = list(dict.fromkeys(source.source_id for source, _ in prepared))
        async with self._sessions() as session:
            run = await self._required_run_row(session, run_id)
            self._require_live_lease(run, lease_owner, lease_generation, now)
            replay_rows = (
                await session.execute(
                    select(models.AcquisitionRecord).where(
                        models.AcquisitionRecord.run_id == run_id,
                        models.AcquisitionRecord.workspace_id == self._workspace_id,
                        models.AcquisitionRecord.source_id.in_(source_ids),
                    )
                )
            ).scalars()
            replay = {row.source_id: row for row in replay_rows}
        if len(replay) == len(source_ids):
            return tuple(
                cast(
                    "AcquisitionRecord",
                    _matching_record(replay.get(source.source_id), source_json),
                )
                for source, source_json in prepared
            )
        async with self._sessions.begin() as session:
            await self._begin_capacity_guard(session)
            run = await self._required_run_row(session, run_id)
            self._require_live_lease(run, lease_owner, lease_generation, now)
            existing_rows = (
                await session.execute(
                    select(models.AcquisitionRecord).where(
                        models.AcquisitionRecord.run_id == run_id,
                        models.AcquisitionRecord.workspace_id == self._workspace_id,
                        models.AcquisitionRecord.source_id.in_(source_ids),
                    )
                )
            ).scalars()
            existing = {row.source_id: row for row in existing_rows}
            source_json_by_id: dict[str, dict[str, Any]] = {}
            novel: list[tuple[AcquisitionSource, dict[str, Any]]] = []
            for source, source_json in prepared:
                prior_json = source_json_by_id.setdefault(source.source_id, source_json)
                if prior_json != source_json:
                    raise AcquisitionConflictError(
                        "source identity was rediscovered with different data"
                    )
                matched = _matching_record(existing.get(source.source_id), source_json)
                if matched is None and all(item[0].source_id != source.source_id for item in novel):
                    novel.append((source, source_json))

            encoded_bytes = sum(_journal_metadata_bytes(source_json) for _, source_json in novel)
            record_count = len(novel)
            if record_count:
                self._require_disk_headroom(requested_bytes=encoded_bytes)
            unsettled_records = (
                select(func.coalesce(func.sum(models.AcquisitionRun.discovered_count), 0))
                .where(models.AcquisitionRun.state != AcquisitionRunState.SETTLED)
                .scalar_subquery()
            )
            unsettled_metadata = (
                select(func.coalesce(func.sum(models.AcquisitionRun.metadata_bytes), 0))
                .where(models.AcquisitionRun.state != AcquisitionRunState.SETTLED)
                .scalar_subquery()
            )
            reserved_count = 1
            if record_count:
                reserved = cast(
                    "CursorResult[Any]",
                    await session.execute(
                        update(models.AcquisitionRun)
                        .where(
                            models.AcquisitionRun.id == run_id,
                            models.AcquisitionRun.workspace_id == self._workspace_id,
                            models.AcquisitionRun.state == AcquisitionRunState.ENUMERATING,
                            models.AcquisitionRun.enumeration_completed_at.is_(None),
                            models.AcquisitionRun.lease_owner == lease_owner,
                            models.AcquisitionRun.lease_generation == lease_generation,
                            models.AcquisitionRun.lease_expires_at > now,
                            unsettled_records + record_count <= self._max_journal_records,
                            unsettled_metadata + encoded_bytes <= self._max_journal_metadata_bytes,
                        )
                        .values(
                            discovered_count=models.AcquisitionRun.discovered_count + record_count,
                            metadata_bytes=models.AcquisitionRun.metadata_bytes + encoded_bytes,
                            updated_at=utcnow(),
                        )
                    ),
                )
                reserved_count = reserved.rowcount
            if reserved_count != 1:
                run = await self._required_run_row(session, run_id)
                self._require_live_lease(run, lease_owner, lease_generation, now)
                if (
                    run.state is not AcquisitionRunState.ENUMERATING
                    or run.enumeration_completed_at is not None
                ):
                    msg = "acquisition run is no longer accepting discovery records"
                    raise AcquisitionConflictError(msg)
                record_total = int((await session.execute(select(unsettled_records))).scalar_one())
                metadata_total = int(
                    (await session.execute(select(unsettled_metadata))).scalar_one()
                )
                if record_total + record_count > self._max_journal_records:
                    raise CapacityRefusedError(
                        CapacityDiagnostic(
                            resource=CapacityResource.JOURNAL_RECORDS,
                            limit=self._max_journal_records,
                            used=record_total,
                            requested=record_count,
                        )
                    )
                if metadata_total + encoded_bytes > self._max_journal_metadata_bytes:
                    raise CapacityRefusedError(
                        CapacityDiagnostic(
                            resource=CapacityResource.JOURNAL_METADATA_BYTES,
                            limit=self._max_journal_metadata_bytes,
                            used=metadata_total,
                            requested=encoded_bytes,
                        )
                    )
                msg = "acquisition journal reservation changed concurrently"
                raise AcquisitionConflictError(msg)
            if novel:
                timestamp = utcnow()
                await session.execute(
                    sqlite_insert(models.AcquisitionRecord).values(
                        [
                            {
                                "id": _record_id(run_id, source.source_id),
                                "run_id": run.id,
                                "workspace_id": run.workspace_id,
                                "connector_id": run.connector_id,
                                "sequence": sequence + offset,
                                "source_id": source.source_id,
                                "marker_name": acquisition_marker_id(run_id, source.source_id),
                                "source_record": source_json,
                                "state": AcquisitionRecordState.DISCOVERED,
                                "created_at": timestamp,
                                "updated_at": timestamp,
                            }
                            for offset, (source, source_json) in enumerate(novel)
                        ]
                    )
                )
                rows = (
                    await session.execute(
                        select(models.AcquisitionRecord).where(
                            models.AcquisitionRecord.run_id == run_id,
                            models.AcquisitionRecord.workspace_id == self._workspace_id,
                            models.AcquisitionRecord.source_id.in_(source_ids),
                        )
                    )
                ).scalars()
                existing = {row.source_id: row for row in rows}
            return tuple(
                cast(
                    "AcquisitionRecord",
                    _matching_record(existing.get(source.source_id), source_json),
                )
                for source, source_json in prepared
            )

    @translate_storage_capacity_errors
    async def complete_acquisition_enumeration(
        self,
        run_id: str,
        candidate_watermark: Watermark | None,
        *,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
    ) -> AcquisitionRun:
        """Persist the true-end marker and candidate watermark in one transaction."""
        completed_at = utcnow()
        candidate = (
            None if candidate_watermark is None else candidate_watermark.model_dump(mode="json")
        )
        async with self._sessions.begin() as session:
            result = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.AcquisitionRun)
                    .where(
                        models.AcquisitionRun.id == run_id,
                        models.AcquisitionRun.workspace_id == self._workspace_id,
                        models.AcquisitionRun.state == AcquisitionRunState.ENUMERATING,
                        models.AcquisitionRun.enumeration_completed_at.is_(None),
                        models.AcquisitionRun.lease_owner == lease_owner,
                        models.AcquisitionRun.lease_generation == lease_generation,
                        models.AcquisitionRun.lease_expires_at > now,
                    )
                    .values(
                        state=AcquisitionRunState.ACQUIRING,
                        candidate_watermark=candidate,
                        enumeration_completed_at=completed_at,
                        updated_at=completed_at,
                    )
                ),
            )
            if result.rowcount != 1:
                row = await self._required_run_row(session, run_id)
                self._require_live_lease(row, lease_owner, lease_generation, now)
                if row.candidate_watermark != candidate or row.enumeration_completed_at is None:
                    msg = f"acquisition run {run_id!r} cannot complete enumeration from {row.state}"
                    raise AcquisitionConflictError(msg)
            row = await self._required_run_row(session, run_id)
            if (
                row.inventory_state is AcquisitionInventoryState.REENUMERATING
                and row.supersedes_run_id is not None
            ):
                prior_record = aliased(models.AcquisitionRecord)
                current_record = aliased(models.AcquisitionRecord)
                row.reconciled_deleted_count = (
                    await session.execute(
                        select(func.count())
                        .select_from(prior_record)
                        .where(
                            prior_record.run_id == row.supersedes_run_id,
                            ~exists().where(
                                and_(
                                    current_record.run_id == row.id,
                                    current_record.source_id == prior_record.source_id,
                                )
                            ),
                        )
                    )
                ).scalar_one()
                row.inventory_state = AcquisitionInventoryState.RECONCILED
            return _run(row)

    @translate_storage_capacity_errors
    async def claim_acquisition_run(
        self, run_id: str, owner: str, *, now: datetime, expires_at: datetime
    ) -> AcquisitionRun | None:
        """Claim or take over an expired lease, incrementing its fencing generation."""
        if expires_at <= now:
            msg = "lease expiry must be after now"
            raise ValueError(msg)
        writer_state = _engine_writer_state(self)
        abandoned = [
            (prior_owner, generation)
            for workspace_id, abandoned_run_id, prior_owner, generation in (
                writer_state.abandoned_leases
            )
            if workspace_id == self._workspace_id and abandoned_run_id == run_id
        ]
        claimable = [
            models.AcquisitionRun.lease_owner.is_(None),
            models.AcquisitionRun.lease_expires_at <= now,
        ]
        claimable.extend(
            and_(
                models.AcquisitionRun.lease_owner == prior_owner,
                models.AcquisitionRun.lease_generation == generation,
            )
            for prior_owner, generation in abandoned
        )
        async with self._sessions.begin() as session:
            result = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.AcquisitionRun)
                    .where(
                        models.AcquisitionRun.id == run_id,
                        models.AcquisitionRun.workspace_id == self._workspace_id,
                        models.AcquisitionRun.state != AcquisitionRunState.SETTLED,
                        models.AcquisitionRun.superseded_at.is_(None),
                        or_(*claimable),
                    )
                    .values(
                        lease_owner=owner,
                        lease_generation=models.AcquisitionRun.lease_generation + 1,
                        lease_expires_at=expires_at,
                        updated_at=utcnow(),
                    )
                ),
            )
            if result.rowcount != 1:
                return None
            claimed = _run(await self._required_run_row(session, run_id))
        writer_state.abandoned_leases.difference_update(
            {
                key
                for key in writer_state.abandoned_leases
                if key[0] == self._workspace_id and key[1] == run_id
            }
        )
        return claimed

    @translate_storage_capacity_errors
    async def renew_acquisition_lease(
        self,
        run_id: str,
        owner: str,
        generation: int,
        *,
        now: datetime,
        expires_at: datetime,
    ) -> bool:
        """Renew only the live lease named by its owner and fencing generation.

        Expiry is monotonic. A heartbeat may begin before a long publication takes SQLite's
        writer lock and resume only after that publication commits; its requested expiry is
        stale by then and must not shorten the newer in-transaction renewal.
        """
        if expires_at <= now:
            msg = "lease expiry must be after now"
            raise ValueError(msg)
        async with self._sessions.begin() as session:
            result = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.AcquisitionRun)
                    .where(
                        models.AcquisitionRun.id == run_id,
                        models.AcquisitionRun.workspace_id == self._workspace_id,
                        models.AcquisitionRun.lease_owner == owner,
                        models.AcquisitionRun.lease_generation == generation,
                        models.AcquisitionRun.lease_expires_at > now,
                        models.AcquisitionRun.state != AcquisitionRunState.SETTLED,
                        models.AcquisitionRun.superseded_at.is_(None),
                    )
                    .values(
                        lease_expires_at=case(
                            (
                                models.AcquisitionRun.lease_expires_at < expires_at,
                                expires_at,
                            ),
                            else_=models.AcquisitionRun.lease_expires_at,
                        ),
                        updated_at=utcnow(),
                    )
                ),
            )
            return result.rowcount == 1

    @translate_storage_capacity_errors
    async def release_acquisition_lease(
        self,
        run_id: str,
        owner: str,
        generation: int,
        *,
        now: datetime,
    ) -> bool:
        """Release an unfinished run only while its exact live generation is still owned."""
        async with self._sessions.begin() as session:
            await self._begin_capacity_guard(session)
            result = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.AcquisitionRun)
                    .where(
                        models.AcquisitionRun.id == run_id,
                        models.AcquisitionRun.workspace_id == self._workspace_id,
                        models.AcquisitionRun.lease_owner == owner,
                        models.AcquisitionRun.lease_generation == generation,
                        models.AcquisitionRun.lease_expires_at > now,
                        models.AcquisitionRun.state != AcquisitionRunState.SETTLED,
                        models.AcquisitionRun.superseded_at.is_(None),
                    )
                    .values(lease_owner=None, lease_expires_at=None, updated_at=utcnow())
                ),
            )
            return result.rowcount == 1

    @translate_storage_capacity_errors
    async def record_acquisition_enumeration_progress(
        self,
        run_id: str,
        owner: str,
        generation: int,
        *,
        now: datetime,
        progress: EnumerationProgress,
        diagnostic: AcquisitionDiagnostic | UnsetValue | None = UNSET,
    ) -> bool:
        """Persist aggregate adaptive-enumeration facts under the run's generation fence.

        ``diagnostic`` carries three intents, told apart the same way record updates tell
        them apart everywhere else in this journal: :data:`UNSET` leaves whatever is stored
        (the ordinary between-pages update), ``None`` clears it (a fresh enumeration starting
        over must not inherit the last failure's category), and a value records the typed
        terminal category — adaptive timeout exhaustion, most importantly — while the lease
        is still held, so a status read after release sees why the run stopped.
        """
        values: dict[str, object] = {
            "enumeration_offset": progress.offset,
            "enumeration_page_size": progress.requested_page_size,
            "enumeration_timeout_retries": progress.timeout_retries,
            "enumeration_page_size_reduced": progress.page_size_reduced,
            "enumeration_reached_empty_page": progress.reached_empty_page,
            "updated_at": utcnow(),
        }
        if not isinstance(diagnostic, UnsetValue):
            values["diagnostic"] = (
                None if diagnostic is None else diagnostic.model_dump(mode="json")
            )
        async with self._sessions.begin() as session:
            await self._begin_capacity_guard(session)
            matched = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.AcquisitionRun)
                    .where(
                        models.AcquisitionRun.id == run_id,
                        models.AcquisitionRun.workspace_id == self._workspace_id,
                        models.AcquisitionRun.lease_owner == owner,
                        models.AcquisitionRun.lease_generation == generation,
                        models.AcquisitionRun.lease_expires_at > now,
                        models.AcquisitionRun.superseded_at.is_(None),
                    )
                    .values(**values)
                ),
            )
            return matched.rowcount == 1

    @translate_storage_capacity_errors
    async def record_acquisition_run_metadata(
        self,
        run_id: str,
        owner: str,
        generation: int,
        *,
        now: datetime,
        updates: Mapping[str, Any],
        release: bool,
    ) -> bool:
        """Order connector diagnostics and optional release behind the run generation."""
        values: dict[str, object] = {
            "lease_generation": models.AcquisitionRun.lease_generation,
            "updated_at": utcnow(),
        }
        if release:
            values.update(lease_owner=None, lease_expires_at=None)
        async with self._sessions.begin() as session:
            await self._begin_capacity_guard(session)
            matched = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.AcquisitionRun)
                    .where(
                        models.AcquisitionRun.id == run_id,
                        models.AcquisitionRun.workspace_id == self._workspace_id,
                        models.AcquisitionRun.lease_owner == owner,
                        models.AcquisitionRun.lease_generation == generation,
                        models.AcquisitionRun.lease_expires_at > now,
                        models.AcquisitionRun.superseded_at.is_(None),
                    )
                    .values(**values)
                ),
            )
            if matched.rowcount != 1:
                return False
            run = await self._required_run_row(session, run_id)
            connector = await session.get(models.Connector, run.connector_id)
            if connector is None:  # pragma: no cover - acquisition FK guarantees it
                msg = f"connector for acquisition run {run_id!r} vanished"
                raise RuntimeError(msg)
            merged: dict[str, Any] = dict(cast("Any", connector.run_metadata) or {})
            for key, value in updates.items():
                if value is None:
                    merged.pop(key, None)
                else:
                    merged[key] = value
            connector.run_metadata = cast("Any", merged)
            return True

    @translate_storage_capacity_errors
    async def transition_acquisition_run(
        self,
        run_id: str,
        expected: AcquisitionRunState,
        target: AcquisitionRunState,
        *,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
        diagnostic: AcquisitionDiagnostic | None = None,
    ) -> AcquisitionRun:
        """Apply one explicit forward lifecycle edge under a generation fence."""
        if target not in _RUN_TRANSITIONS[expected]:
            msg = f"invalid acquisition run transition: {expected} -> {target}"
            raise InvalidAcquisitionTransitionError(msg)
        async with self._sessions.begin() as session:
            await self._begin_capacity_guard(session)
            if target is AcquisitionRunState.SETTLED:
                active = (
                    await session.execute(
                        select(func.count())
                        .select_from(models.AcquisitionRecord)
                        .where(
                            models.AcquisitionRecord.run_id == run_id,
                            models.AcquisitionRecord.state.in_(_ACTIVE_RECORD_STATES),
                        )
                    )
                ).scalar_one()
                if active:
                    msg = f"acquisition run {run_id!r} still has {active} active records"
                    raise AcquisitionConflictError(msg)
            values: dict[str, object] = {
                "state": target,
                "diagnostic": (None if diagnostic is None else diagnostic.model_dump(mode="json")),
                "updated_at": utcnow(),
            }
            result = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.AcquisitionRun)
                    .where(
                        models.AcquisitionRun.id == run_id,
                        models.AcquisitionRun.workspace_id == self._workspace_id,
                        models.AcquisitionRun.state == expected,
                        models.AcquisitionRun.superseded_at.is_(None),
                        models.AcquisitionRun.lease_owner == lease_owner,
                        models.AcquisitionRun.lease_generation == lease_generation,
                        models.AcquisitionRun.lease_expires_at > now,
                    )
                    .values(**values)
                ),
            )
            if result.rowcount != 1:
                msg = f"acquisition run {run_id!r} state or lease changed"
                raise AcquisitionConflictError(msg)
            run = await self._required_run_row(session, run_id)
            if target is AcquisitionRunState.SETTLED:
                # With no active records, only retained UNCHANGED records still pin blobs.
                await _release_blob_backlog_pins(
                    session,
                    await _blob_backlog_references(
                        session,
                        models.AcquisitionRecord.run_id == run_id,
                        models.AcquisitionRecord.state == AcquisitionRecordState.UNCHANGED,
                    ),
                )
                run.acquired_blob_bytes = 0
            return _run(run)

    async def list_acquisition_records(
        self,
        run_id: str,
        *,
        states: Sequence[AcquisitionRecordState] | None = None,
        after_sequence: int | None = None,
        limit: int = 100,
    ) -> Sequence[AcquisitionRecord]:
        """Read a bounded sequence page without accumulating a run in memory."""
        if after_sequence is not None and after_sequence < 0:
            msg = "after_sequence must not be negative"
            raise ValueError(msg)
        async with self._sessions() as session:
            await self._required_run_row(session, run_id)
            statement = select(models.AcquisitionRecord).where(
                models.AcquisitionRecord.run_id == run_id,
                models.AcquisitionRecord.workspace_id == self._workspace_id,
            )
            if states:
                statement = statement.where(models.AcquisitionRecord.state.in_(states))
            if after_sequence is not None:
                statement = statement.where(models.AcquisitionRecord.sequence > after_sequence)
            rows = (
                await session.execute(
                    statement.order_by(models.AcquisitionRecord.sequence).limit(limit)
                )
            ).scalars()
            return [_record(row) for row in rows]

    async def iter_acquisition_records(
        self,
        run_id: str,
        *,
        states: Sequence[AcquisitionRecordState] | None = None,
    ) -> AsyncIterator[AcquisitionRecord]:
        """Stream one ordered manifest with one SQL statement and one-record ORM batches."""
        async with self._sessions() as session:
            await self._required_run_row(session, run_id)
            statement = select(models.AcquisitionRecord).where(
                models.AcquisitionRecord.run_id == run_id,
                models.AcquisitionRecord.workspace_id == self._workspace_id,
            )
            if states:
                statement = statement.where(models.AcquisitionRecord.state.in_(states))
            rows = await session.stream_scalars(
                statement.order_by(models.AcquisitionRecord.sequence).execution_options(yield_per=1)
            )
            async for row in rows:
                yield _record(row)

    @translate_storage_capacity_errors
    async def transition_acquisition_record(
        self,
        run_id: str,
        source_id: str,
        expected: AcquisitionRecordState,
        target: AcquisitionRecordState,
        *,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
        blob_ref: str | None = None,
        acquired_source: AcquiredSource | None = None,
        fetched_version_token: str | UnsetValue | None = UNSET,
        diagnostic: AcquisitionDiagnostic | None = None,
        snapshot_outcome: SnapshotItemOutcome | None = None,
    ) -> AcquisitionRecord:
        """Move one record under both a state CAS and the owning run's lease fence."""
        edge = RecordEdge(
            source_id=source_id,
            expected=expected,
            target=target,
            blob_ref=blob_ref,
            acquired_source=acquired_source,
            fetched_version_token=fetched_version_token,
            diagnostic=diagnostic,
            snapshot_outcome=snapshot_outcome,
        )
        _validate_record_edge(edge)
        async with self._sessions.begin() as session:
            # Acquire the SQLite writer before any read. A deferred read followed by UPDATE is
            # an un-waitable lock upgrade when eight reuse workers reach it together.
            await self._begin_capacity_guard(session)
            return await self._transition_record_in_session(
                session,
                run_id,
                edge,
                lease_owner=lease_owner,
                lease_generation=lease_generation,
                now=now,
            )

    @translate_storage_capacity_errors
    async def transition_acquisition_records(
        self,
        run_id: str,
        edges: Sequence[RecordEdge],
        *,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
    ) -> Sequence[AcquisitionRecord]:
        """Apply a bounded, ordered sequence of record edges in ONE writer transaction.

        Exactly :meth:`transition_acquisition_record` applied to each edge in order, with the
        same validation, state CAS, lease fence, blob-backlog ledger and counter maintenance,
        and the same all-or-nothing outcome for the whole call: one failing edge rolls back every
        edge before it. What it removes is the per-edge transaction, which is what bounds a
        sweep over a large journal. The same record may appear in consecutive edges (for
        example DISCOVERED to ACQUIRING to ACQUIRED), and each edge sees the one before it.

        Callers size the batch by how long they are willing to hold SQLite's single writer
        slot, not by memory: other writers wait on it.
        """
        if len(edges) > MAX_TRANSITION_BATCH:
            msg = f"acquisition transition batches are limited to {MAX_TRANSITION_BATCH} edges"
            raise ValueError(msg)
        if not edges:
            return ()
        for edge in edges:
            _validate_record_edge(edge)
        async with self._sessions.begin() as session:
            await self._begin_capacity_guard(session)
            return tuple(
                [
                    await self._transition_record_in_session(
                        session,
                        run_id,
                        edge,
                        lease_owner=lease_owner,
                        lease_generation=lease_generation,
                        now=now,
                    )
                    for edge in edges
                ]
            )

    async def _transition_record_in_session(  # noqa: PLR0912, PLR0915 - one atomic state edge
        self,
        session: AsyncSession,
        run_id: str,
        edge: RecordEdge,
        *,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
    ) -> AcquisitionRecord:
        """One validated edge inside a writer transaction the caller already holds."""
        source_id = edge.source_id
        expected = edge.expected
        target = edge.target
        blob_ref = edge.blob_ref
        acquired_source = edge.acquired_source
        fetched_version_token = edge.fetched_version_token
        diagnostic = edge.diagnostic
        snapshot_outcome = edge.snapshot_outcome
        run = await self._required_run_row(session, run_id)
        self._require_live_lease(run, lease_owner, lease_generation, now)
        if run.state is AcquisitionRunState.SETTLED:
            msg = f"acquisition run {run_id!r} is settled"
            raise AcquisitionConflictError(msg)
        if run.acquisition_completed_at is not None and (
            blob_ref is not None
            or acquired_source is not None
            or fetched_version_token is not UNSET
        ):
            msg = "snapshot evidence is frozen after acquisition completion"
            raise AcquisitionConflictError(msg)
        record = (
            await session.execute(
                select(models.AcquisitionRecord)
                .where(
                    models.AcquisitionRecord.run_id == run_id,
                    models.AcquisitionRecord.workspace_id == self._workspace_id,
                    models.AcquisitionRecord.source_id == source_id,
                    models.AcquisitionRecord.state == expected,
                )
                .execution_options(populate_existing=True)
            )
        ).scalar_one_or_none()
        if record is None:
            raise AcquisitionConflictError("acquisition record state changed")
        before_membership = _counter_membership(
            AcquisitionRecordState(record.state),
            (
                None
                if record.snapshot_outcome is None
                else SnapshotItemOutcome(record.snapshot_outcome)
            ),
            record.blob_ref,
        )
        if (
            target is AcquisitionRecordState.INDEXING
            and blob_ref is None
            and record.blob_ref is None
        ):
            msg = "an indexing record requires a retained blob reference"
            raise InvalidAcquisitionTransitionError(msg)
        values: dict[str, object] = {
            "state": target,
            "diagnostic": None if diagnostic is None else diagnostic.model_dump(mode="json"),
            "updated_at": utcnow(),
        }
        if run.acquisition_completed_at is None:
            if target is AcquisitionRecordState.RETRY and expected in {
                AcquisitionRecordState.DISCOVERED,
                AcquisitionRecordState.ACQUIRING,
            }:
                values["snapshot_diagnostic"] = (
                    None if diagnostic is None else diagnostic.model_dump(mode="json")
                )
            elif target in {
                AcquisitionRecordState.ACQUIRED,
                AcquisitionRecordState.UNCHANGED,
            }:
                values["snapshot_diagnostic"] = None
        if fetched_version_token is not UNSET:
            values["fetched_version_token"] = fetched_version_token
        if target is AcquisitionRecordState.ACQUIRING:
            values["attempts"] = models.AcquisitionRecord.attempts + 1
        if blob_ref is not None:
            values["blob_ref"] = blob_ref
        if acquired_source is not None:
            values["acquired_source"] = acquired_source.model_dump(mode="json")
        next_outcome = (
            None
            if record.snapshot_outcome is None
            else SnapshotItemOutcome(record.snapshot_outcome)
        )
        if target is AcquisitionRecordState.ACQUIRED:
            next_outcome = (
                SnapshotItemOutcome.RETAINED if snapshot_outcome is None else snapshot_outcome
            )
            values["snapshot_outcome"] = next_outcome
        elif target is AcquisitionRecordState.UNCHANGED:
            next_outcome = (
                SnapshotItemOutcome.REUSED
                if blob_ref is not None and acquired_source is not None
                else SnapshotItemOutcome.OMITTED
            )
            values["snapshot_outcome"] = next_outcome
        next_blob_ref = record.blob_ref if blob_ref is None else blob_ref
        await _apply_blob_backlog_edge(
            session,
            run,
            record,
            target=target,
            blob_ref=next_blob_ref,
            limit=self._max_acquired_blob_backlog_bytes,
        )
        live_run = select(models.AcquisitionRun.id).where(
            models.AcquisitionRun.id == run_id,
            models.AcquisitionRun.workspace_id == self._workspace_id,
            models.AcquisitionRun.state != AcquisitionRunState.SETTLED,
            models.AcquisitionRun.lease_owner == lease_owner,
            models.AcquisitionRun.lease_generation == lease_generation,
            models.AcquisitionRun.lease_expires_at > now,
        )
        conditions: list[ColumnElement[bool]] = [
            models.AcquisitionRecord.run_id == run_id,
            models.AcquisitionRecord.workspace_id == self._workspace_id,
            models.AcquisitionRecord.source_id == source_id,
            models.AcquisitionRecord.state == expected,
            live_run.exists(),
        ]
        result = cast(
            "CursorResult[Any]",
            await session.execute(
                update(models.AcquisitionRecord).where(*conditions).values(**values)
            ),
        )
        if result.rowcount != 1:
            run = await self._required_run_row(session, run_id)
            self._require_live_lease(run, lease_owner, lease_generation, now)
            if run.state is AcquisitionRunState.SETTLED:
                msg = "acquisition run is settled"
                raise AcquisitionConflictError(msg)
            row = (
                await session.execute(
                    select(models.AcquisitionRecord).where(
                        models.AcquisitionRecord.run_id == run_id,
                        models.AcquisitionRecord.workspace_id == self._workspace_id,
                        models.AcquisitionRecord.source_id == source_id,
                    )
                )
            ).scalar_one_or_none()
            if row is None:
                raise UnknownEntityError("acquisition record does not exist")
            if row.state != expected:
                raise AcquisitionConflictError("acquisition record state changed")
            msg = "acquisition record state or capacity changed"
            raise AcquisitionConflictError(msg)
        _apply_counter_edge(
            run,
            before_membership,
            target=target,
            blob_ref=next_blob_ref,
            snapshot_outcome=next_outcome,
        )
        if (
            target is AcquisitionRecordState.RETRY
            and diagnostic is not None
            and diagnostic.stage is AcquisitionStage.ACQUISITION
            and diagnostic.code is AcquisitionFailureCode.SOURCE_DELETED
            and run.enumeration_completed_at is not None
        ):
            run.inventory_state = AcquisitionInventoryState.REENUMERATION_REQUIRED
            run.updated_at = utcnow()
        row = (
            await session.execute(
                select(models.AcquisitionRecord)
                .where(
                    models.AcquisitionRecord.run_id == run_id,
                    models.AcquisitionRecord.source_id == source_id,
                )
                .execution_options(populate_existing=True)
            )
        ).scalar_one()
        return _record(row)

    @translate_storage_capacity_errors
    async def settle_acquired_records(
        self,
        run_id: str,
        *,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
    ) -> int:
        """Settle every acquired record of an ``INDEXING`` run in one set-based transaction.

        The end state is what moving each ``ACQUIRED`` (or ``INDEXING``) record through
        ``INDEXING`` to ``SETTLED`` one transaction at a time produces. The run aggregates
        and blob-backlog ledger change only for the records that settle. Records in
        any other state (``RETRY`` above all) are left exactly as they are, and evidence is
        never touched, so retained ownership stays available to a connector-free rebuild.

        Returns:
            How many records were settled.
        """
        async with self._sessions.begin() as session:
            await self._begin_capacity_guard(session)
            run = await self._required_run_row(session, run_id)
            self._require_live_lease(run, lease_owner, lease_generation, now)
            if run.state is not AcquisitionRunState.INDEXING:
                msg = f"acquisition run {run_id!r} is not indexing"
                raise AcquisitionConflictError(msg)
            record = models.AcquisitionRecord
            settling = (
                record.run_id == run_id,
                record.state.in_(
                    (AcquisitionRecordState.ACQUIRED, AcquisitionRecordState.INDEXING)
                ),
            )
            references = await _blob_backlog_references(session, *settling)
            result = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(record)
                    .where(*settling)
                    .values(state=AcquisitionRecordState.SETTLED, diagnostic=None, updated_at=now)
                    .execution_options(synchronize_session=False)
                ),
            )
            await _release_blob_backlog_pins(session, references, run=run)
            run.indexed_count += result.rowcount
            run.updated_at = utcnow()
            return int(result.rowcount)

    @translate_storage_capacity_errors
    async def settle_unchanged_acquisition_record(
        self,
        run_id: str,
        source_id: str,
        document_id: str,
        *,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
        blob_ref: str | None = None,
        acquired_source: AcquiredSource | None = None,
        fetched_version_token: str | None = None,
    ) -> AcquisitionRecord:
        """Commit unchanged coverage and presence under one generation-fenced writer lock."""
        fence = AcquisitionFence(
            run_id=run_id,
            owner=lease_owner,
            generation=lease_generation,
            now=now,
        )
        async with self._sessions.begin() as session:
            await self._fence_acquisition_mutation(session, fence)
            run = await self._required_run_row(session, run_id)
            record = (
                await session.execute(
                    select(models.AcquisitionRecord).where(
                        models.AcquisitionRecord.run_id == run_id,
                        models.AcquisitionRecord.workspace_id == self._workspace_id,
                        models.AcquisitionRecord.source_id == source_id,
                        models.AcquisitionRecord.state == AcquisitionRecordState.ACQUIRING,
                    )
                )
            ).scalar_one_or_none()
            if record is None:
                msg = f"acquisition record {source_id!r} state changed"
                raise AcquisitionConflictError(msg)
            before_membership = _counter_membership(
                AcquisitionRecordState(record.state),
                (
                    None
                    if record.snapshot_outcome is None
                    else SnapshotItemOutcome(record.snapshot_outcome)
                ),
                record.blob_ref,
            )
            values: dict[str, object] = {
                "state": AcquisitionRecordState.UNCHANGED,
                "fetched_version_token": fetched_version_token,
                "diagnostic": None,
                "updated_at": utcnow(),
            }
            if blob_ref is not None:
                values["blob_ref"] = blob_ref
            if acquired_source is not None:
                values["acquired_source"] = acquired_source.model_dump(mode="json")
            next_outcome = (
                SnapshotItemOutcome.REUSED
                if blob_ref is not None and acquired_source is not None
                else SnapshotItemOutcome.OMITTED
            )
            values["snapshot_outcome"] = next_outcome
            next_blob_ref = record.blob_ref if blob_ref is None else blob_ref
            await _apply_blob_backlog_edge(
                session,
                run,
                record,
                target=AcquisitionRecordState.UNCHANGED,
                blob_ref=next_blob_ref,
                limit=self._max_acquired_blob_backlog_bytes,
            )
            transitioned = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.AcquisitionRecord)
                    .where(
                        models.AcquisitionRecord.run_id == run_id,
                        models.AcquisitionRecord.workspace_id == self._workspace_id,
                        models.AcquisitionRecord.source_id == source_id,
                        models.AcquisitionRecord.state == AcquisitionRecordState.ACQUIRING,
                    )
                    .values(**values)
                ),
            )
            if transitioned.rowcount != 1:
                msg = f"acquisition record {source_id!r} state changed"
                raise AcquisitionConflictError(msg)
            document = (
                await session.execute(
                    select(models.Document).where(
                        models.Document.id == document_id,
                        models.Document.workspace_id == self._workspace_id,
                        models.Document.deleted_at.is_(None),
                    )
                )
            ).scalar_one_or_none()
            if document is None:
                msg = f"unchanged document {document_id!r} is no longer live"
                raise AcquisitionConflictError(msg)
            document.last_seen_at = next_observation(document.last_seen_at, utcnow())
            _apply_counter_edge(
                run,
                before_membership,
                target=AcquisitionRecordState.UNCHANGED,
                blob_ref=next_blob_ref,
                snapshot_outcome=next_outcome,
            )
            row = (
                await session.execute(
                    select(models.AcquisitionRecord).where(
                        models.AcquisitionRecord.run_id == run_id,
                        models.AcquisitionRecord.source_id == source_id,
                    )
                )
            ).scalar_one()
            return _record(row)

    @translate_storage_capacity_errors
    async def complete_snapshot_acquisition(
        self,
        run_id: str,
        *,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
    ) -> AcquisitionRun:
        """Freeze membership and the aggregate acquisition outcome under the run lease.

        This marker is deliberately separate from enumeration and promotion. A strict snapshot
        with one missing body remains resumable and unmarked; an omission-tolerant snapshot may
        freeze that same bounded, typed omission set before an atomic promotion decision.
        """
        async with self._sessions.begin() as session:
            await self._begin_capacity_guard(session)
            run = await self._required_run_row(session, run_id)
            self._require_live_lease(run, lease_owner, lease_generation, now)
            if run.acquisition_completed_at is not None:
                return _run(run)
            self._require_disk_headroom(requested_bytes=1)
            if run.enumeration_completed_at is None:
                msg = "enumeration is incomplete"
                raise AcquisitionCoverageError(msg)
            if run.candidate_watermark is not None and not run.scope_inventory_complete:
                msg = "a snapshot without complete source-scope inventory cannot commit a watermark"
                raise AcquisitionCoverageError(msg)
            active = (
                await session.execute(
                    select(func.count())
                    .select_from(models.AcquisitionRecord)
                    .where(
                        models.AcquisitionRecord.run_id == run_id,
                        models.AcquisitionRecord.state.in_(
                            (
                                AcquisitionRecordState.DISCOVERED,
                                AcquisitionRecordState.ACQUIRING,
                            )
                        ),
                    )
                )
            ).scalar_one()
            if active:
                msg = f"{active} acquisition records are still in progress"
                raise AcquisitionCoverageError(msg)
            await _canonicalize_snapshot_diagnostics(session, run_id)
            omissions = (
                await session.execute(
                    select(func.count())
                    .select_from(models.AcquisitionRecord)
                    .where(
                        models.AcquisitionRecord.run_id == run_id,
                        or_(
                            models.AcquisitionRecord.blob_ref.is_(None),
                            models.AcquisitionRecord.acquired_source.is_(None),
                        ),
                    )
                )
            ).scalar_one()
            reason_rows = (
                await session.execute(
                    select(models.AcquisitionRecord.snapshot_diagnostic, func.count())
                    .where(
                        models.AcquisitionRecord.run_id == run_id,
                        or_(
                            models.AcquisitionRecord.blob_ref.is_(None),
                            models.AcquisitionRecord.acquired_source.is_(None),
                        ),
                    )
                    .group_by(models.AcquisitionRecord.snapshot_diagnostic)
                )
            ).all()
            reasons: dict[str, int] = {}
            for diagnostic, count in reason_rows:
                code = "unknown" if not diagnostic else str(diagnostic.get("code", "unknown"))
                reasons[code] = reasons.get(code, 0) + count

            run.omission_count = omissions
            run.omission_reasons = cast("Any", reasons)
            policy = SnapshotPromotionPolicy(run.promotion_policy)
            coverage_error = bool(omissions) and (
                policy is SnapshotPromotionPolicy.REQUIRE_COMPLETE
            )
            if not coverage_error:
                if policy is SnapshotPromotionPolicy.ALLOW_OMISSIONS:
                    missing_evidence = or_(
                        models.AcquisitionRecord.blob_ref.is_(None),
                        models.AcquisitionRecord.acquired_source.is_(None),
                    )
                    await _release_blob_backlog_pins(
                        session,
                        await _blob_backlog_references(
                            session,
                            models.AcquisitionRecord.run_id == run_id,
                            models.AcquisitionRecord.state == AcquisitionRecordState.RETRY,
                            missing_evidence,
                        ),
                    )
                    await session.execute(
                        update(models.AcquisitionRecord)
                        .where(models.AcquisitionRecord.run_id == run_id, missing_evidence)
                        .values(
                            snapshot_outcome=SnapshotItemOutcome.OMITTED,
                            state=case(
                                (
                                    models.AcquisitionRecord.state == AcquisitionRecordState.RETRY,
                                    AcquisitionRecordState.OMITTED,
                                ),
                                else_=models.AcquisitionRecord.state,
                            ),
                            updated_at=now,
                        )
                    )
                    await self._refresh_counters(session, run)
                run.acquisition_completed_at = now
                run.membership_hash = await _manifest_digest(session, run_id)
            run.updated_at = now
            result = _run(run)
        if coverage_error:
            msg = f"{omissions} required source records lack validated retained bytes"
            raise AcquisitionCoverageError(msg)
        return result

    @translate_storage_capacity_errors
    async def promote_snapshot_and_commit_watermark(
        self,
        run_id: str,
        *,
        expected_scope_fingerprint: str,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
    ) -> AcquisitionRun:
        """Atomically make the frozen manifest authoritative and publish its watermark."""
        async with self._sessions.begin() as session:
            await self._begin_capacity_guard(session)
            run = await self._required_run_row(session, run_id)
            self._require_live_lease(run, lease_owner, lease_generation, now)
            if run.scope_fingerprint != expected_scope_fingerprint:
                msg = "snapshot scope fingerprint does not match the promotion request"
                raise AcquisitionConflictError(msg)
            if run.acquisition_completed_at is None:
                msg = "snapshot acquisition is incomplete"
                raise AcquisitionCoverageError(msg)
            if run.candidate_watermark is not None and not run.scope_inventory_complete:
                msg = "a snapshot without complete source-scope inventory cannot commit a watermark"
                raise AcquisitionCoverageError(msg)
            if (
                SnapshotPromotionPolicy(run.promotion_policy)
                is SnapshotPromotionPolicy.REQUIRE_COMPLETE
                and run.omission_count
            ):
                msg = f"{run.omission_count} required source records were omitted"
                raise AcquisitionCoverageError(msg)

            if not run.membership_hash or not hmac.compare_digest(
                run.membership_hash, await _manifest_digest(session, run_id)
            ):
                msg = "snapshot manifest evidence no longer matches its acquisition digest"
                raise AcquisitionConflictError(msg)
            if run.promoted_at is not None:
                return _run(run)
            self._require_disk_headroom(requested_bytes=1)

            promoted_at = now

            committed_at: datetime | None = None
            if run.candidate_watermark is not None:
                base_matches = (
                    models.Connector.watermark.is_(None)
                    if run.base_watermark is None
                    else models.Connector.watermark == run.base_watermark
                )
                result = cast(
                    "CursorResult[Any]",
                    await session.execute(
                        update(models.Connector)
                        .where(
                            models.Connector.id == run.connector_id,
                            models.Connector.workspace_id == self._workspace_id,
                            models.Connector.watermark_scope_fingerprint
                            == run.base_watermark_scope_fingerprint,
                            base_matches,
                        )
                        .values(
                            watermark=run.candidate_watermark,
                            watermark_scope_fingerprint=run.scope_fingerprint,
                            last_synced_at=promoted_at,
                        )
                    ),
                )
                if result.rowcount != 1:
                    msg = "connector watermark changed after this snapshot enumeration began"
                    raise AcquisitionWatermarkConflictError(msg)
                committed_at = promoted_at

            run.promoted_at = promoted_at
            run.watermark_committed_at = committed_at
            run.completeness = (
                SnapshotCompleteness.PARTIAL
                if run.omission_count or not run.scope_inventory_complete
                else SnapshotCompleteness.COMPLETE
            )
            run.updated_at = promoted_at
            return _run(run)

    @translate_storage_capacity_errors
    async def commit_acquisition_watermark(
        self,
        run_id: str,
        *,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
    ) -> bool:
        """Preserve the pre-promotion API for callers not constructing manifests."""
        return await self._legacy_commit_acquisition_watermark(
            run_id,
            lease_owner=lease_owner,
            lease_generation=lease_generation,
            now=now,
        )

    async def _legacy_commit_acquisition_watermark(
        self,
        run_id: str,
        *,
        lease_owner: str,
        lease_generation: int,
        now: datetime,
    ) -> bool:
        """Former implementation retained temporarily for migration archaeology."""
        async with self._sessions.begin() as session:
            run = await self._required_run_row(session, run_id)
            self._require_live_lease(run, lease_owner, lease_generation, now)
            if run.watermark_committed_at is not None:
                return True
            if run.candidate_watermark is not None and not run.scope_inventory_complete:
                msg = "a run without complete source-scope inventory cannot commit a watermark"
                raise AcquisitionCoverageError(msg)
            if run.enumeration_completed_at is None:
                msg = "enumeration is incomplete"
                raise AcquisitionCoverageError(msg)
            if run.candidate_watermark is None:
                return False
            uncovered = (
                await session.execute(
                    select(func.count())
                    .select_from(models.AcquisitionRecord)
                    .where(
                        models.AcquisitionRecord.run_id == run_id,
                        ~or_(
                            models.AcquisitionRecord.state == AcquisitionRecordState.UNCHANGED,
                            models.AcquisitionRecord.blob_ref.is_not(None),
                        ),
                    )
                )
            ).scalar_one()
            if uncovered:
                msg = f"{uncovered} acquisition records do not have durable source coverage"
                raise AcquisitionCoverageError(msg)
            legacy_omissions = (
                await session.execute(
                    select(func.count())
                    .select_from(models.AcquisitionRecord)
                    .where(
                        models.AcquisitionRecord.run_id == run_id,
                        or_(
                            models.AcquisitionRecord.blob_ref.is_(None),
                            models.AcquisitionRecord.acquired_source.is_(None),
                        ),
                    )
                )
            ).scalar_one()
            await _canonicalize_snapshot_diagnostics(session, run_id)
            await session.execute(
                update(models.AcquisitionRecord)
                .where(models.AcquisitionRecord.run_id == run_id)
                .values(
                    snapshot_outcome=case(
                        (
                            models.AcquisitionRecord.blob_ref.is_not(None)
                            & models.AcquisitionRecord.acquired_source.is_not(None)
                            & (models.AcquisitionRecord.state == AcquisitionRecordState.UNCHANGED),
                            SnapshotItemOutcome.REUSED,
                        ),
                        (
                            models.AcquisitionRecord.blob_ref.is_not(None)
                            & models.AcquisitionRecord.acquired_source.is_not(None),
                            SnapshotItemOutcome.RETAINED,
                        ),
                        else_=SnapshotItemOutcome.OMITTED,
                    )
                )
            )
            membership_hash = await _manifest_digest(session, run_id)
            base_matches = (
                models.Connector.watermark.is_(None)
                if run.base_watermark is None
                else models.Connector.watermark == run.base_watermark
            )
            committed_at = utcnow()
            result = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.Connector)
                    .where(
                        models.Connector.id == run.connector_id,
                        models.Connector.workspace_id == self._workspace_id,
                        models.Connector.watermark_scope_fingerprint
                        == run.base_watermark_scope_fingerprint,
                        base_matches,
                    )
                    .values(
                        watermark=run.candidate_watermark,
                        watermark_scope_fingerprint=run.scope_fingerprint or None,
                        last_synced_at=committed_at,
                    )
                ),
            )
            if result.rowcount != 1:
                msg = "connector watermark changed after this acquisition run began"
                raise AcquisitionWatermarkConflictError(msg)
            marker = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.AcquisitionRun)
                    .where(
                        models.AcquisitionRun.id == run_id,
                        models.AcquisitionRun.workspace_id == self._workspace_id,
                        models.AcquisitionRun.watermark_committed_at.is_(None),
                    )
                    .values(
                        acquisition_completed_at=committed_at,
                        promoted_at=committed_at,
                        watermark_committed_at=committed_at,
                        membership_hash=membership_hash,
                        completeness=(
                            SnapshotCompleteness.PARTIAL
                            if legacy_omissions
                            else SnapshotCompleteness.COMPLETE
                        ),
                        omission_count=legacy_omissions,
                        omission_reasons=(
                            {"legacy_unverified": legacy_omissions} if legacy_omissions else {}
                        ),
                        updated_at=committed_at,
                    )
                ),
            )
            if marker.rowcount != 1:  # pragma: no cover - connector update holds the write lock
                msg = "acquisition watermark commit raced another writer"
                raise AcquisitionConflictError(msg)
            return True

    def _cleanup_history_eligibility(self, cutoff: datetime) -> tuple[ColumnElement[bool], ...]:
        run = models.AcquisitionRun
        record = models.AcquisitionRecord
        replacement = aliased(run)
        return (
            run.workspace_id == self._workspace_id,
            run.updated_at < cutoff,
            ~exists().where(models.AcquisitionMarker.run_id == run.id),
            ~exists().where(
                replacement.supersedes_run_id == run.id,
                replacement.state != AcquisitionRunState.SETTLED,
                replacement.acquisition_completed_at.is_(None),
            ),
            ~exists().where(models.DerivedGeneration.snapshot_run_id == run.id),
            ~exists().where(models.DerivedGenerationSnapshot.run_id == run.id),
            or_(
                run.superseded_at.is_not(None),
                and_(
                    run.state == AcquisitionRunState.SETTLED,
                    ~exists().where(
                        record.run_id == run.id,
                        record.state.in_(_ACTIVE_RECORD_STATES),
                    ),
                ),
            ),
        )

    async def cleanup_acquisition_history(self, cutoff: datetime, *, limit: int = 100) -> int:
        runs, _ = await self.prune_acquisition_history_page(cutoff, limit=limit)
        return runs

    async def prune_acquisition_history_page(
        self, cutoff: datetime, *, limit: int = 100
    ) -> tuple[int, int]:
        """Delete up to ``limit`` old runs and at most MAX_CLEANUP_RECORDS journal rows.

        If a run needs several batches, the first retires its manifest so it cannot be
        reused or bound into a rebuild after any of its evidence has been removed. The
        remaining records keep their blob references until a later cleanup pass. Return
        the number of runs and records removed, including progress on partially pruned runs.
        """
        if limit < 1:
            msg = "cleanup limit must be positive"
            raise ValueError(msg)
        run = models.AcquisitionRun
        # Finding old, unprotected runs can skip a lot of history. Do it before taking the
        # writer slot, then recheck the small candidate set under BEGIN IMMEDIATE.
        async with self._sessions() as session:
            candidates = (
                await session.scalars(
                    select(run.id)
                    .where(*self._cleanup_history_eligibility(cutoff))
                    .order_by(run.updated_at, run.id)
                    .limit(min(limit, MAX_CLEANUP_RECORDS))
                )
            ).all()
        if not candidates:
            return 0, 0
        return await self._cleanup_acquisition_history(cutoff, candidates)

    @translate_storage_capacity_errors
    async def _cleanup_acquisition_history(
        self, cutoff: datetime, candidates: Sequence[str]
    ) -> tuple[int, int]:
        run_model = models.AcquisitionRun
        record = models.AcquisitionRecord
        async with self._sessions.begin() as session:
            await self._begin_capacity_guard(session)
            runs = (
                await session.scalars(
                    select(run_model)
                    .where(run_model.id.in_(candidates), *self._cleanup_history_eligibility(cutoff))
                    .order_by(run_model.updated_at, run_model.id)
                )
            ).all()
            remaining = MAX_CLEANUP_RECORDS
            removed = 0
            references: Counter[str] = Counter()
            for run in runs:
                records = await session.execute(
                    delete(record)
                    .where(
                        record.id.in_(
                            select(record.id)
                            .where(record.run_id == run.id)
                            .order_by(record.sequence)
                            .limit(remaining)
                        )
                    )
                    .returning(record.blob_ref, record.state, record.source_record)
                    .execution_options(synchronize_session=False)
                )
                rows = records.all()
                pins = Counter(
                    blob_ref
                    for blob_ref, state, _source in rows
                    if blob_ref is not None and state in _BLOB_BACKLOG_STATES
                )
                had_live_pins = run.state != AcquisitionRunState.SETTLED
                remaining -= len(rows)
                if remaining == 0 and await session.scalar(
                    select(exists().where(record.run_id == run.id))
                ):
                    await self._retire_pruned_run(
                        session,
                        run,
                        pins if had_live_pins else {},
                        removed_records=len(rows),
                        removed_metadata=sum(
                            _journal_metadata_bytes(source) for _, _, source in rows
                        ),
                    )
                    break
                if had_live_pins:
                    references.update(pins)
                await session.delete(run)
                removed += 1
                if remaining == 0:
                    break
            await _release_blob_backlog_pins(session, references)
        return removed, MAX_CLEANUP_RECORDS - remaining

    @staticmethod
    async def _retire_pruned_run(
        session: AsyncSession,
        run: models.AcquisitionRun,
        pins: Mapping[str, int],
        *,
        removed_records: int,
        removed_metadata: int,
    ) -> None:
        updated_at = run.updated_at
        await _release_blob_backlog_pins(session, pins, run=run)
        await session.execute(
            update(models.AcquisitionRun)
            .where(models.AcquisitionRun.id == run.id)
            .values(
                promoted_at=None,
                watermark_committed_at=None,
                membership_hash=None,
                superseded_at=run.superseded_at or utcnow(),
                lease_owner=None,
                lease_expires_at=None,
                # These totals also drive admission for every unfinished run.
                discovered_count=max(0, run.discovered_count - removed_records),
                metadata_bytes=max(0, run.metadata_bytes - removed_metadata),
                # Keep this run eligible for the next cleanup pass.
                updated_at=updated_at,
            )
        )

    async def _fence_acquisition_mutation(
        self, session: AsyncSession, fence: AcquisitionFence
    ) -> None:
        """Take SQLite's writer lock while validating the exact durable generation.

        Fenced document helpers call this as their transaction's first statement. Therefore a
        takeover either commits before this check (and the mutation is refused) or waits until
        the guarded mutation commits; there is no check-then-await window between the two.
        """
        result = cast(
            "CursorResult[Any]",
            await session.execute(
                update(models.AcquisitionRun)
                .where(
                    models.AcquisitionRun.id == fence.run_id,
                    models.AcquisitionRun.workspace_id == self._workspace_id,
                    models.AcquisitionRun.lease_owner == fence.owner,
                    models.AcquisitionRun.lease_generation == fence.generation,
                    models.AcquisitionRun.lease_expires_at > fence.now,
                    models.AcquisitionRun.state != AcquisitionRunState.SETTLED,
                    models.AcquisitionRun.superseded_at.is_(None),
                )
                .values(lease_generation=models.AcquisitionRun.lease_generation)
            ),
        )
        if result.rowcount != 1:
            msg = f"acquisition run {fence.run_id!r} lease changed or expired"
            raise AcquisitionLeaseLostError(msg)

    async def _refresh_acquisition_fence(
        self, session: AsyncSession, fence: AcquisitionFence
    ) -> None:
        """Extend a still-owned fence immediately before a long transaction commits.

        The transaction already took SQLite's writer lock in
        :meth:`_fence_acquisition_mutation`, so no successor can take over while the expensive
        relational replacement runs. The original expiry may nevertheless pass. Refreshing
        here preserves the same owner and generation through settlement; omitting the expiry
        predicate is intentional only at this lock-held boundary.
        """
        if fence.lease_ttl_seconds is None:
            return
        now = utcnow()
        expires_at = now + timedelta(seconds=fence.lease_ttl_seconds)
        result = cast(
            "CursorResult[Any]",
            await session.execute(
                update(models.AcquisitionRun)
                .where(
                    models.AcquisitionRun.id == fence.run_id,
                    models.AcquisitionRun.workspace_id == self._workspace_id,
                    models.AcquisitionRun.lease_owner == fence.owner,
                    models.AcquisitionRun.lease_generation == fence.generation,
                    models.AcquisitionRun.state != AcquisitionRunState.SETTLED,
                    models.AcquisitionRun.superseded_at.is_(None),
                )
                .values(
                    lease_expires_at=case(
                        (
                            models.AcquisitionRun.lease_expires_at < expires_at,
                            expires_at,
                        ),
                        else_=models.AcquisitionRun.lease_expires_at,
                    ),
                    updated_at=now,
                )
            ),
        )
        if result.rowcount != 1:
            msg = f"acquisition run {fence.run_id!r} lease changed before publication committed"
            raise AcquisitionLeaseLostError(msg)

    async def _ensure_connector(
        self, session: AsyncSession, connector: str, *, allow_tombstone: bool = False
    ) -> models.Connector:
        row = (
            await session.execute(
                select(models.Connector).where(
                    models.Connector.workspace_id == self._workspace_id,
                    models.Connector.name == connector,
                    models.Connector.deleted_at.is_(None),
                )
            )
        ).scalar_one_or_none()
        if row is None and allow_tombstone:
            # Pre-journal documents deliberately outlive connector deletion.  The one-time
            # ownership migration may attach its immutable, non-watermark-bearing run to that
            # tombstone, but must never reactivate it or manufacture a colliding connector id.
            tombstone = await session.get(models.Connector, f"{self._workspace_id}:{connector}")
            if (
                tombstone is not None
                and tombstone.workspace_id == self._workspace_id
                and tombstone.name == connector
            ):
                row = tombstone
        if row is None:
            row = models.Connector(
                id=f"{self._workspace_id}:{connector}",
                workspace_id=self._workspace_id,
                name=connector,
                type=connector,
                config={},
            )
            session.add(row)
            await session.flush()
        return row

    @staticmethod
    async def _begin_capacity_guard(session: AsyncSession) -> None:
        """Serialize idempotency and capacity decisions across every SQLite writer."""
        await session.execute(text("BEGIN IMMEDIATE"))

    def _require_disk_headroom(self, *, requested_bytes: int) -> None:
        """Preserve the configured floor only for a mutation that will grow storage."""
        if self._storage_root is None:
            return
        require_disk_headroom(
            free=shutil.disk_usage(self._storage_root).free,
            requested=max(1, requested_bytes),
            minimum=self._min_disk_headroom_bytes,
        )

    async def _run_row(self, session: AsyncSession, run_id: str) -> models.AcquisitionRun | None:
        return (
            await session.execute(
                select(models.AcquisitionRun).where(
                    models.AcquisitionRun.id == run_id,
                    models.AcquisitionRun.workspace_id == self._workspace_id,
                )
            )
        ).scalar_one_or_none()

    async def _required_run_row(self, session: AsyncSession, run_id: str) -> models.AcquisitionRun:
        row = await self._run_row(session, run_id)
        if row is None:
            msg = f"acquisition run {run_id!r} does not exist"
            raise UnknownEntityError(msg)
        return row

    async def _refresh_counters(self, session: AsyncSession, run: models.AcquisitionRun) -> None:
        rows = (
            await session.execute(
                select(models.AcquisitionRecord.state, func.count())
                .where(models.AcquisitionRecord.run_id == run.id)
                .group_by(models.AcquisitionRecord.state)
            )
        ).all()
        counts: dict[AcquisitionRecordState, int] = {}
        for state, count in rows:
            counts[state] = count
        run.acquired_count = sum(
            counts.get(state, 0)
            for state in (
                AcquisitionRecordState.ACQUIRED,
                AcquisitionRecordState.INDEXING,
                AcquisitionRecordState.SETTLED,
            )
        )
        run.indexed_count = (
            await session.execute(
                select(func.count())
                .select_from(models.AcquisitionRecord)
                .where(
                    models.AcquisitionRecord.run_id == run.id,
                    models.AcquisitionRecord.state == AcquisitionRecordState.SETTLED,
                    models.AcquisitionRecord.blob_ref.is_not(None),
                )
            )
        ).scalar_one()
        run.unchanged_count = counts.get(AcquisitionRecordState.UNCHANGED, 0)
        run.reused_count = (
            await session.execute(
                select(func.count())
                .select_from(models.AcquisitionRecord)
                .where(
                    models.AcquisitionRecord.run_id == run.id,
                    models.AcquisitionRecord.snapshot_outcome == SnapshotItemOutcome.REUSED,
                )
            )
        ).scalar_one()
        run.retry_count = counts.get(AcquisitionRecordState.RETRY, 0)
        live_blob_hashes = (
            select(models.AcquisitionRecord.blob_ref.label("hash"))
            .where(models.AcquisitionRecord.run_id == run.id)
            .where(models.AcquisitionRecord.state.in_(_BLOB_BACKLOG_STATES))
            .where(models.AcquisitionRecord.blob_ref.is_not(None))
            .distinct()
            .subquery()
        )
        run.acquired_blob_bytes = (
            await session.execute(
                select(func.coalesce(func.sum(models.Blob.stored_bytes), 0))
                .select_from(live_blob_hashes)
                .join(models.Blob, models.Blob.hash == live_blob_hashes.c.hash)
            )
        ).scalar_one()
        run.updated_at = utcnow()

    @staticmethod
    def _require_live_lease(
        run: models.AcquisitionRun,
        owner: str,
        generation: int,
        now: datetime,
    ) -> None:
        if (
            run.superseded_at is not None
            or run.lease_owner != owner
            or run.lease_generation != generation
            or run.lease_expires_at is None
            or run.lease_expires_at <= now
        ):
            msg = f"acquisition run {run.id!r} lease changed or expired"
            raise AcquisitionConflictError(msg)


__all__ = [
    "MAX_TRANSITION_BATCH",
    "AcquisitionConflictError",
    "AcquisitionCoverageError",
    "AcquisitionJournalMixin",
    "AcquisitionWatermarkConflictError",
    "InvalidAcquisitionTransitionError",
    "RecordEdge",
    "settle_published_snapshot",
    "snapshot_manifest_matches",
]
