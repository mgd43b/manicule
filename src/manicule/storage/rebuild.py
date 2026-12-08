"""SQLite shadow-generation journal and atomic relational publisher."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

from pydantic import TypeAdapter
from sqlalchemy import delete, exists, false, func, literal, or_, select, text, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import aliased

from manicule.core.acquisition import (
    AcquiredSource,
    AcquisitionRun,
    AcquisitionSource,
    SnapshotCompleteness,
    SnapshotItemOutcome,
    SnapshotMembership,
    SnapshotPromotionPolicy,
)
from manicule.core.errors import ManiculeError, VectorStoreStateError
from manicule.core.fingerprints import ChunkFingerprint
from manicule.core.ids import document_id, glossary_entry_id
from manicule.core.rebuild import (
    DerivedReplacement,
    MissingSnapshotInput,
    RebuildCheckpoint,
    RebuildEstimate,
    RebuildLeaseConflictError,
    RebuildPublicationConflictError,
    RebuildPublicationValidationError,
    RebuildRefusalCode,
    RebuildState,
    RebuildStorageBackendError,
    RebuildStorageDiagnostic,
    RebuildStorageOperationError,
    RebuildStorageStage,
    RebuildTarget,
    RebuildTerminalGenerationError,
    SnapshotRebuildInput,
    vector_publication_id,
)
from manicule.ingest.reembed import SnapshotChunk, SnapshotChunkDigester
from manicule.storage import models
from manicule.storage.acquisition import (
    AcquisitionConflictError,
    AcquisitionJournalMixin,
    settle_published_snapshot,
    snapshot_manifest_matches,
)
from manicule.storage.fts import (
    CURRENT_TRIGGERS,
    DROP_TRIGGERS,
    FTS_TABLE,
    INTEGRITY_CHECK_FTS,
    REBUILD_FTS,
    create_fts,
)
from manicule.storage.rows import apply_document, chunk_values, to_chunk
from manicule.storage.scoped import WorkspaceScoped
from manicule.storage.types import utcnow

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        AsyncIterator,
        Callable,
        Iterable,
        Iterator,
        Sequence,
    )
    from contextlib import AbstractAsyncContextManager
    from datetime import datetime

    from sqlalchemy import CursorResult
    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
    from sqlalchemy.orm import InstrumentedAttribute
    from sqlalchemy.sql.elements import ColumnElement

    from manicule.core.content import Chunk, Document

_REPLACEMENT = TypeAdapter(DerivedReplacement)
_EVIDENCE_PAGE = 100
"""Documents per bounded relational validation/replay page.

Was ``1``: every takeover replay and every validation pass read and round-tripped one document
at a time, turning a corpus of any size into that many serial SQLite queries. Matched against
``_INVENTORY_PAGE`` rather than chosen independently, since both bound the same class of
relational page and an operator reasoning about one should not have to learn a second number.
"""
_INVENTORY_PAGE = 100
_VECTOR_VALIDATION_PAGE = 512
"""Maximum chunk identities submitted to one Lance validation query.

This mirrors the vector store's fixed ``IDENTITY_QUERY_PAGE`` bound without coupling this
storage protocol to its concrete implementation.  A relational evidence page can span many
documents, but its vector proof must remain a bounded ``IN`` query.
"""


_INVENTORY_CHAIN_LIMIT = 256
"""Promoted runs one connector may contribute to a single replacement generation.

A chain exists only to reach back from an incremental manifest to the full inventory that
accounts for the documents it did not re-enumerate, and every link is a promoted run whose
records and retained bytes are still held. A corpus that has accumulated more deltas than this
without a single full enumeration has a re-enumeration problem, not a rebuild problem, and
walking further would turn planning into an unbounded read of acquisition history.
"""


@dataclass(frozen=True, slots=True)
class _SourceInventory:
    """One connector's ordered contributing runs, newest first.

    The walk behind the newest run stops at the first full inventory, and stops early at a link
    that does not connect. Either way the result is just a set of runs: how much of the
    connector it accounts for is then measured against the live corpus rather than asserted,
    so a chain that came up short is caught by the same check as one that was never walked.
    """

    connector: str
    runs: tuple[models.AcquisitionRun, ...]

    @property
    def authoritative(self) -> bool:
        """Whether the newest run is itself a full enumeration, and so deletion authority.

        A delta cannot express a removal — a source that disappears simply stops being
        enumerated — so a chain led by one proves what still exists and nothing whatever about
        what stopped existing. This is the only thing that makes a live document the runs do
        not name explicable rather than alarming.
        """
        if not self.runs:
            return False
        newest = self.runs[0]
        # The same pair of conditions publication applies before it retires anything, so a plan
        # cannot proceed on the expectation that publication will retire a document it will in
        # fact leave in place and stale. A run promoted with omissions is `PARTIAL`, and a
        # snapshot that could not fetch a body is not evidence the source no longer has it.
        return (
            newest.enumeration_membership is SnapshotMembership.FULL_INVENTORY
            and newest.completeness is not None
            and SnapshotCompleteness(newest.completeness) is SnapshotCompleteness.COMPLETE
        )


@dataclass(frozen=True, slots=True)
class _SnapshotBinding:
    """One promoted run bound into a generation, and what it owes that generation."""

    run: AcquisitionRun

    retained: int
    """Retained members of this run's own manifest, which is what settlement proves."""

    contributed: int
    """Retained members this run is the newest bound run to name, which is what it builds."""


class BlobInventory(Protocol):
    """Cheap local existence check used by planning; no bytes cross this boundary."""

    async def contains(self, digest: str) -> bool: ...

    def evidence_fence(self) -> AbstractAsyncContextManager[EvidencePinInventory]: ...

    async def evidence_identity(
        self,
        digest: str,
        *,
        size_bytes: int,
        stored_bytes: int,
        compression: str,
        verify_content: bool,
    ) -> str | None: ...


class EvidencePinInventory(Protocol):
    """Filesystem inode pins retained for the duration of atomic publication."""

    async def pin(
        self,
        digest: str,
        *,
        size_bytes: int,
        stored_bytes: int,
        compression: str,
    ) -> str | None: ...

    async def verify(
        self,
        digest: str,
        *,
        size_bytes: int,
        stored_bytes: int,
        compression: str,
    ) -> str | None: ...

    async def validate(
        self,
        digest: str,
        *,
        size_bytes: int,
        stored_bytes: int,
        compression: str,
    ) -> str | None: ...

    def publication_fence(self) -> AbstractAsyncContextManager[None]: ...


class _DigestHasher(Protocol):
    def update(self, value: bytes, /) -> None: ...


@dataclass(frozen=True, slots=True)
class _EvidenceDescriptor:
    sequence: int
    source_id: str
    blob_ref: str
    acquired_content_hash: str
    algo: str
    size_bytes: int
    stored_bytes: int
    compression: str


@dataclass(frozen=True, slots=True)
class _EvidenceRepresentation:
    blob_ref: str
    algo: str
    size_bytes: int
    stored_bytes: int
    compression: str


@dataclass(frozen=True, slots=True)
class _EvidenceFence:
    inventory_digest: str
    verification_digest: str
    lease_generation: int
    pins: EvidencePinInventory


class GenerationVectorInventory(Protocol):
    """Validation-only view of vectors staged under an unpublished publication id."""

    async def publication_is_complete(
        self,
        publication_id: str,
        chunks: Sequence[Chunk],
        *,
        embedding_fingerprint: str,
    ) -> bool: ...

    async def publication_row_count(self, publication_id: str) -> int: ...

    async def prepare_publication_validation(self, publication_id: str) -> None: ...

    async def publication_page_is_complete(
        self,
        publication_id: str,
        chunks: Sequence[Chunk],
        *,
        embedding_fingerprint: str,
    ) -> bool: ...

    async def copy_publication(
        self, source_publication_id: str, target_publication_id: str, chunks: Sequence[Chunk]
    ) -> None: ...


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _generation_id(
    workspace_id: str,
    snapshot_run_id: str,
    target_digest: str,
    publication_identity_digest: str = "",
) -> str:
    digest = hashlib.blake2b(digest_size=20)
    for value in (
        workspace_id,
        snapshot_run_id,
        target_digest,
        publication_identity_digest,
    ):
        encoded = value.encode()
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _payload(replacement: DerivedReplacement) -> dict[str, Any]:
    dumped = replacement.model_dump(mode="json")
    # Document.publication_id is excluded from ordinary API serialization because it is an
    # internal hydration pointer. A shadow generation is the one persistence boundary where
    # omitting it would silently turn a replacement back into the legacy publication.
    document = cast("dict[str, Any]", dumped["document"])
    document["publication_id"] = replacement.document.publication_id
    return dumped


def _vector_pages(chunks: Iterable[Chunk], *, max_bytes: int) -> Iterator[tuple[Chunk, ...]]:
    """Build bounded vector work pages by encoded bytes, never merely row count."""
    budget = max(1, min(max_bytes // 4, 1024 * 1024))
    page: list[Chunk] = []
    held = 0
    for chunk in chunks:
        cost = len(chunk.model_dump_json().encode())
        if cost > budget:
            raise RebuildPublicationValidationError(RebuildRefusalCode.MEMORY_BOUND)
        if page and (len(page) >= _VECTOR_VALIDATION_PAGE or held + cost > budget):
            yield tuple(page)
            page = []
            held = 0
        page.append(chunk)
        held += cost
    if page:
        yield tuple(page)


def _staging_publication(row: models.DerivedGeneration) -> str | None:
    """Return the durable physical target selected for this claimed generation."""
    lease_publication = (
        vector_publication_id(row.id, row.lease_owner, row.lease_generation)
        if row.lease_owner is not None and row.lease_generation > 0
        else None
    )
    replay_bound = row.replay_target_publication_id is not None and row.vector_publication_id in {
        row.replay_source_publication_id,
        row.replay_target_publication_id,
    }
    return row.replay_target_publication_id if replay_bound else lease_publication


def _binding_predecessors(
    snapshots: Sequence[models.DerivedGenerationSnapshot],
) -> dict[str, tuple[str, ...]]:
    """Run ids bound ahead of each binding for the same connector, newest first.

    Bindings are stored in ordinal order and a connector's newest run is bound first, so a
    single pass is enough. This is the persisted form of the ordering planning used, which is
    what keeps "which run owns this document" the same answer at build and publication time.
    """
    bound: dict[str, list[str]] = {}
    newer: dict[str, tuple[str, ...]] = {}
    for snapshot in snapshots:
        seen = bound.setdefault(snapshot.connector_name, [])
        newer[snapshot.run_id] = tuple(seen)
        seen.append(snapshot.run_id)
    return newer


def _checkpoint(
    row: models.DerivedGeneration, *, predecessor_vector_publication_id: str | None = None
) -> RebuildCheckpoint:
    # Replay progress is bound to an explicit immutable source/target pair, not merely to the
    # lease that last advanced it.  That physical binding is what lets a new process resume a
    # long insert-only replay after claiming a fresh lease generation.
    replay_current = (
        row.replay_source_publication_id is not None
        and row.replay_target_publication_id is not None
        and row.replay_checkpoint_sequence is not None
        and row.vector_publication_id
        in {row.replay_source_publication_id, row.replay_target_publication_id}
    )
    validation_current = row.validation_lease_generation == row.lease_generation
    staging_publication = _staging_publication(row)
    return RebuildCheckpoint(
        generation_id=row.id,
        state=row.state,
        expected_items=row.expected_item_count,
        next_sequence=row.next_sequence,
        documents_built=row.documents_built,
        chunks_built=row.chunks_built,
        vectors_reused=row.vectors_reused,
        vectors_embedded=row.vectors_embedded,
        lease_owner=row.lease_owner,
        lease_generation=row.lease_generation,
        lease_expires_at=row.lease_expires_at,
        last_progress_at=row.last_progress_at,
        replayed_items=(
            row.replay_checkpoint_sequence + 1
            if replay_current and row.replay_checkpoint_sequence is not None
            else 0
        ),
        replayed_vectors=row.replayed_vector_count if replay_current else 0,
        takeover_replay=(
            row.state is RebuildState.BUILDING
            and row.vector_publication_id is not None
            and row.vector_publication_id != staging_publication
        ),
        validated_items=(
            row.validation_checkpoint_sequence + 1
            if validation_current and row.validation_checkpoint_sequence is not None
            else 0
        ),
        validated_vectors=row.validated_vector_count if validation_current else 0,
        fence_generation=row.fence_generation,
        diagnostic_code=(
            RebuildRefusalCode(row.diagnostic_code) if row.diagnostic_code is not None else None
        ),
        diagnostic_count=row.diagnostic_count,
        storage_diagnostic=(
            RebuildStorageDiagnostic.model_validate(row.storage_diagnostic)
            if row.storage_diagnostic is not None
            else None
        ),
        predecessor_vector_publication_id=predecessor_vector_publication_id,
        staging_vector_publication_id=staging_publication,
    )


class SqliteRebuildStore(WorkspaceScoped):
    """Workspace-scoped durable rebuild store.

    All shadow rows are invisible to existing readers. Publication applies every relational
    replacement and moves ``index_state`` plus the generation state in the same SQLite write
    transaction; WAL readers that started earlier continue reading the old snapshot.
    """

    def __init__(
        self,
        engine: AsyncEngine,
        *,
        workspace_id: str,
        blobs: BlobInventory,
        vectors: GenerationVectorInventory | None = None,
        sessions: async_sessionmaker[AsyncSession] | None = None,
        replay_page: int | None = None,
        validation_page: int | None = None,
    ) -> None:
        if replay_page is None:
            replay_page = _EVIDENCE_PAGE
        if validation_page is None:
            validation_page = _EVIDENCE_PAGE
        if replay_page < 1:
            raise ValueError("replay_page must be positive")
        if validation_page < 1:
            raise ValueError("validation_page must be positive")
        super().__init__(engine, workspace_id=workspace_id, sessions=sessions)
        self._blobs = blobs
        self._vectors = vectors
        self._replay_page = replay_page
        self._validation_page = validation_page
        self._acquisition = AcquisitionJournalMixin(
            engine, workspace_id=workspace_id, sessions=sessions
        )

    def _required_vectors(self) -> GenerationVectorInventory:
        if self._vectors is None:
            raise RuntimeError("this metadata-only rebuild store has no vector capability")
        return self._vectors

    async def _publication_row_count(self, publication_id: str) -> int:
        try:
            return await self._required_vectors().publication_row_count(publication_id)
        except VectorStoreStateError as exc:
            raise RebuildStorageBackendError from exc
        except (ManiculeError, ValueError) as exc:
            raise RebuildPublicationValidationError from exc

    async def _publication_page_is_complete(
        self,
        publication_id: str,
        chunks: Sequence[Chunk],
        *,
        embedding_fingerprint: str,
    ) -> bool:
        try:
            return await self._required_vectors().publication_page_is_complete(
                publication_id,
                chunks,
                embedding_fingerprint=embedding_fingerprint,
            )
        except VectorStoreStateError as exc:
            raise RebuildStorageBackendError from exc
        except (ManiculeError, ValueError) as exc:
            raise RebuildPublicationValidationError from exc

    async def plan_rebuild(  # noqa: PLR0911, PLR0912, PLR0915 - ordered validation boundary
        self,
        snapshot_run_id: str,
        target: RebuildTarget,
        *,
        missing_limit: int,
        persist: bool = True,
    ) -> RebuildEstimate:
        anchor = await self._acquisition.get_acquisition_run(snapshot_run_id)
        if anchor is None or anchor.promoted_at is None or not anchor.membership_hash:
            return self._refused_estimate(
                snapshot_run_id, target, RebuildRefusalCode.SNAPSHOT_NOT_PROMOTED
            )
        async with self._sessions() as session:
            latest_rows = await self._latest_promoted_runs(session)
            inventories = await self._source_inventories(session)
        if snapshot_run_id not in {row.id for row in latest_rows}:
            return self._refused_estimate(
                snapshot_run_id, target, RebuildRefusalCode.SNAPSHOT_CHANGED
            )
        runs: dict[str, AcquisitionRun] = {}
        for inventory in inventories:
            for row in inventory.runs:
                candidate = await self._acquisition.get_acquisition_run(row.id)
                if (
                    candidate is None
                    or candidate.promoted_at is None
                    or not candidate.membership_hash
                    or not await self._acquisition.verify_snapshot_manifest(row.id)
                ):
                    return self._refused_estimate(
                        snapshot_run_id, target, RebuildRefusalCode.SNAPSHOT_CHANGED
                    )
                runs[row.id] = candidate
        missing: list[MissingSnapshotInput] = []
        missing_count = 0
        documents = 0
        known_bytes = 0
        largest_input = 0
        snapshot_bindings: list[_SnapshotBinding] = []
        global_sequence = 0
        live_documents = 0
        covered_documents = 0
        uncovered_documents = 0
        for inventory in inventories:
            for ordinal, row in enumerate(inventory.runs):
                run = runs[row.id]
                run_base = global_sequence
                manifest_items = 0
                retained_items = 0
                # One pass to prove the manifest is intact and dense, a second to price only
                # what this run owes the generation. Separate because they answer about
                # different sets: integrity is about the run's own immutable manifest, and a
                # run behind the newest one owes only the documents no later run re-enumerated.
                async for record in self._acquisition.iter_acquisition_records(run.id):
                    if record.sequence != manifest_items:
                        return self._refused_estimate(
                            snapshot_run_id, target, RebuildRefusalCode.SNAPSHOT_CHANGED
                        )
                    manifest_items += 1
                    if record.blob_ref is not None and record.acquired_source is not None:
                        retained_items += 1
                global_sequence = run_base + manifest_items
                if manifest_items != run.discovered_count:
                    return self._refused_estimate(
                        snapshot_run_id, target, RebuildRefusalCode.SNAPSHOT_CHANGED
                    )
                contributed = 0
                async with self._sessions() as session:
                    owed = self._contributed_records(
                        session,
                        connector=inventory.connector,
                        run_id=run.id,
                        newer_run_ids=tuple(newer.id for newer in inventory.runs[:ordinal]),
                    )
                    async for sequence, blob_ref, acquired, outcome in owed:
                        if (
                            blob_ref is None
                            or acquired is None
                            or not await self._blobs.contains(blob_ref)
                        ):
                            if (
                                run.promotion_policy is SnapshotPromotionPolicy.ALLOW_OMISSIONS
                                and outcome is SnapshotItemOutcome.OMITTED
                                and blob_ref is None
                                and acquired is None
                            ):
                                continue
                            missing_count += 1
                            if len(missing) < missing_limit:
                                missing.append(MissingSnapshotInput(sequence=run_base + sequence))
                            continue
                        contributed += 1
                        documents += 1
                        known_bytes += acquired.byte_length
                        largest_input = max(largest_input, acquired.byte_length)
                snapshot_bindings.append(
                    _SnapshotBinding(run=run, retained=retained_items, contributed=contributed)
                )
            async with self._sessions() as session:
                live, covered, pending = await self._membership_coverage(session, inventory)
            live_documents += live
            covered_documents += covered
            uncovered_documents += live - covered
            # A live document that is neither rebuildable nor a sanctioned pending omission has
            # only one innocent explanation: the connector's newest run enumerated its whole
            # membership and did not find it, so it is gone at the source and publication will
            # retire it. Without that, the replacement can neither rebuild the document nor
            # justify removing it, and publishing anyway would either strand it at the old
            # derived identity or delete it on no evidence.
            if live != covered + pending and not inventory.authoritative:
                return self._refused_estimate(
                    snapshot_run_id,
                    target,
                    RebuildRefusalCode.INCOMPLETE_SOURCE_INVENTORY,
                    live_documents=live_documents,
                    covered_documents=covered_documents,
                    uncovered_documents=uncovered_documents,
                )

        combined_membership = hashlib.sha256(
            _canonical(
                [
                    [binding.run.id, binding.run.membership_hash, binding.retained]
                    for binding in snapshot_bindings
                ]
            )
        ).hexdigest()
        run_ids = tuple(binding.run.id for binding in snapshot_bindings)
        canonical_run_id = run_ids[0]

        target_json = target.model_dump(mode="json")
        target_digest = hashlib.sha256(_canonical(target_json)).hexdigest()
        try:
            target_max_tokens = ChunkFingerprint.model_validate_json(
                target.chunk_fingerprint
            ).max_tokens
        except ValueError:
            # Third-party and legacy chunkers may use opaque canonical identities. Keep their
            # estimate conservative and retain the historical default without claiming that
            # the opaque value encodes a structural policy.
            target_max_tokens = 512
        current_chunk_fingerprint: str | None = None
        over_budget_chunks = 0
        max_stored_chunk_tokens = 0

        def estimate(generation_id: str) -> RebuildEstimate:
            # Conservative estimates are deterministic functions of retained byte counts. They
            # do not sample bodies, so a dry run cannot leak content or exceed its own bound.
            estimated_chunks = (known_bytes + target_max_tokens - 1) // target_max_tokens
            peak = largest_input * 6 + (4096 if documents else 0)
            temporary = known_bytes * 6 + estimated_chunks * 4096
            return RebuildEstimate(
                generation_id=generation_id,
                snapshot_run_id=snapshot_run_id,
                documents=documents,
                expected_items=documents,
                known_source_bytes=known_bytes,
                estimated_chunks=estimated_chunks,
                estimated_seconds=documents * 0.02 + known_bytes / 10_000_000,
                estimated_peak_memory_bytes=peak,
                estimated_temporary_bytes=temporary,
                missing_count=missing_count,
                missing=tuple(missing),
                missing_truncated=missing_count > len(missing),
                refusal=(RebuildRefusalCode.MISSING_LOCAL_INPUT if missing_count else None),
                current_chunk_fingerprint=current_chunk_fingerprint,
                target_chunk_fingerprint=target.chunk_fingerprint,
                over_budget_chunks=over_budget_chunks,
                max_stored_chunk_tokens=max_stored_chunk_tokens,
                estimated_embedding_chunks=estimated_chunks,
                network_required=False,
                live_documents=live_documents,
                covered_documents=covered_documents,
                uncovered_documents=uncovered_documents,
            )

        if not persist:
            async with self._sessions() as session:
                if not await self._snapshot_set_is_current(session, run_ids):
                    return self._refused_estimate(
                        snapshot_run_id, target, RebuildRefusalCode.WORKSPACE_SCOPE_CHANGED
                    )
                index_state = await session.get(models.IndexState, self._workspace_id)
                current_chunk_fingerprint = (
                    None if index_state is None else index_state.chunk_fingerprint
                )
                over_budget_chunks, max_stored_chunk_tokens = await self._chunk_budget_diagnostic(
                    session, current_chunk_fingerprint
                )
                expected_vector_table = None if index_state is None else index_state.vector_table
                expected_vector_inventory_digest = (
                    None if index_state is None else index_state.vector_inventory_digest
                )
                publication_identity_digest = hashlib.sha256(
                    _canonical(
                        {
                            "vector_table": expected_vector_table,
                            "vector_inventory_digest": expected_vector_inventory_digest,
                        }
                    )
                ).hexdigest()
                generation_id = _generation_id(
                    self._workspace_id,
                    f"{canonical_run_id}:{combined_membership}",
                    target_digest,
                    publication_identity_digest,
                )
                published = await self._published_replay(
                    session,
                    snapshot_run_id=canonical_run_id,
                    snapshot_membership_hash=combined_membership,
                    target_digest=target_digest,
                    vector_table=expected_vector_table,
                    vector_inventory_digest=expected_vector_inventory_digest,
                )
                if published is not None:
                    generation_id = published.id
            return estimate(generation_id)

        now = utcnow()
        async with self._sessions.begin() as session:
            # Take SQLite's writer slot before observing any global publication identity. This
            # makes the scope gate, binding read, published replay and insert one serializable
            # decision with respect to #187's pointer swap transaction.
            locked = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.Workspace)
                    .where(models.Workspace.id == self._workspace_id)
                    .values(name=models.Workspace.name)
                ),
            )
            if locked.rowcount != 1:
                raise RuntimeError("rebuild workspace disappeared during planning")
            if not await self._snapshot_set_is_current(session, run_ids):
                return self._refused_estimate(
                    snapshot_run_id, target, RebuildRefusalCode.WORKSPACE_SCOPE_CHANGED
                )
            index_state = await session.get(models.IndexState, self._workspace_id)
            current_chunk_fingerprint = (
                None if index_state is None else index_state.chunk_fingerprint
            )
            over_budget_chunks, max_stored_chunk_tokens = await self._chunk_budget_diagnostic(
                session, current_chunk_fingerprint
            )
            expected_vector_table = None if index_state is None else index_state.vector_table
            expected_vector_inventory_digest = (
                None if index_state is None else index_state.vector_inventory_digest
            )
            publication_identity_digest = hashlib.sha256(
                _canonical(
                    {
                        "vector_table": expected_vector_table,
                        "vector_inventory_digest": expected_vector_inventory_digest,
                    }
                )
            ).hexdigest()
            generation_id = _generation_id(
                self._workspace_id,
                f"{canonical_run_id}:{combined_membership}",
                target_digest,
                publication_identity_digest,
            )
            # A successful publication changes the live inventory digest by design. Recognize
            # that exact resulting corpus before constructing a new identity, so repeating the
            # same dry-run or run is idempotent instead of conflicting with its own result.
            published = await self._published_replay(
                session,
                snapshot_run_id=canonical_run_id,
                snapshot_membership_hash=combined_membership,
                target_digest=target_digest,
                vector_table=expected_vector_table,
                vector_inventory_digest=expected_vector_inventory_digest,
            )
            if published is not None:
                generation_id = published.id
            else:
                await session.execute(
                    sqlite_insert(models.DerivedGeneration)
                    .values(
                        id=generation_id,
                        workspace_id=self._workspace_id,
                        snapshot_run_id=canonical_run_id,
                        target_digest=target_digest,
                        publication_identity_digest=publication_identity_digest,
                        target=target_json,
                        snapshot_membership_hash=combined_membership,
                        expected_item_count=documents,
                        state=RebuildState.PLANNED,
                        next_sequence=0,
                        documents_built=0,
                        chunks_built=0,
                        vectors_reused=0,
                        vectors_embedded=0,
                        vector_publication_id=None,
                        expected_vector_table=expected_vector_table,
                        expected_vector_inventory_digest=expected_vector_inventory_digest,
                        lease_generation=0,
                        diagnostic_count=0,
                        created_at=now,
                        updated_at=now,
                    )
                    .on_conflict_do_nothing(
                        index_elements=[
                            models.DerivedGeneration.workspace_id,
                            models.DerivedGeneration.snapshot_run_id,
                            models.DerivedGeneration.snapshot_membership_hash,
                            models.DerivedGeneration.target_digest,
                            models.DerivedGeneration.publication_identity_digest,
                        ]
                    )
                )
                for ordinal, binding in enumerate(snapshot_bindings):
                    bound_run = binding.run
                    await session.execute(
                        sqlite_insert(models.DerivedGenerationSnapshot)
                        .values(
                            generation_id=generation_id,
                            ordinal=ordinal,
                            run_id=bound_run.id,
                            connector_name=bound_run.connector,
                            scope_fingerprint=bound_run.scope_fingerprint,
                            membership_hash=bound_run.membership_hash,
                            expected_item_count=binding.retained,
                            contributed_item_count=binding.contributed,
                        )
                        .on_conflict_do_nothing(
                            index_elements=[
                                models.DerivedGenerationSnapshot.generation_id,
                                models.DerivedGenerationSnapshot.ordinal,
                            ]
                        )
                    )
            generation = await self._required_generation(session, generation_id)
            persisted_bindings = await self._generation_snapshot_rows(session, generation_id)
            expected_bindings = [
                (
                    ordinal,
                    binding.run.id,
                    binding.run.connector,
                    binding.run.scope_fingerprint,
                    binding.run.membership_hash,
                    binding.retained,
                    binding.contributed,
                )
                for ordinal, binding in enumerate(snapshot_bindings)
            ]
            if (
                generation.snapshot_membership_hash != combined_membership
                or generation.expected_item_count != documents
                or [
                    (
                        binding.ordinal,
                        binding.run_id,
                        binding.connector_name,
                        binding.scope_fingerprint,
                        binding.membership_hash,
                        binding.expected_item_count,
                        binding.contributed_item_count,
                    )
                    for binding in persisted_bindings
                ]
                != expected_bindings
                or (
                    generation.state is not RebuildState.PUBLISHED
                    and (
                        generation.expected_vector_table != expected_vector_table
                        or generation.expected_vector_inventory_digest
                        != expected_vector_inventory_digest
                        or generation.publication_identity_digest != publication_identity_digest
                    )
                )
            ):
                raise RuntimeError("an existing rebuild plan names different snapshot evidence")

        return estimate(generation_id)

    async def _chunk_budget_diagnostic(
        self, session: AsyncSession, canonical: str | None
    ) -> tuple[int, int]:
        """Aggregate-safe live stored-count audit; no chunk or source identity is selected."""
        budget: int | None = None
        if canonical is not None:
            try:
                budget = ChunkFingerprint.model_validate_json(canonical).max_tokens
            except ValueError:
                budget = None
        over = func.count().filter(models.Chunk.token_count > budget) if budget else literal(0)
        statement = (
            select(over, func.coalesce(func.max(models.Chunk.token_count), 0))
            .select_from(models.Chunk)
            .join(models.Document, models.Document.id == models.Chunk.document_id)
            .where(
                models.Document.workspace_id == self._workspace_id,
                models.Document.deleted_at.is_(None),
            )
        )
        found, maximum = (await session.execute(statement)).one()
        return int(found), int(maximum)

    async def _published_replay(
        self,
        session: AsyncSession,
        *,
        snapshot_run_id: str,
        snapshot_membership_hash: str,
        target_digest: str,
        vector_table: str | None,
        vector_inventory_digest: str | None,
    ) -> models.DerivedGeneration | None:
        return (
            await session.execute(
                select(models.DerivedGeneration)
                .where(
                    models.DerivedGeneration.workspace_id == self._workspace_id,
                    models.DerivedGeneration.snapshot_run_id == snapshot_run_id,
                    models.DerivedGeneration.snapshot_membership_hash == snapshot_membership_hash,
                    models.DerivedGeneration.target_digest == target_digest,
                    models.DerivedGeneration.state == RebuildState.PUBLISHED,
                    models.DerivedGeneration.expected_vector_table == vector_table,
                    models.DerivedGeneration.published_vector_inventory_digest
                    == vector_inventory_digest,
                )
                .order_by(models.DerivedGeneration.published_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()

    def _refused_estimate(
        self,
        snapshot_run_id: str,
        target: RebuildTarget,
        code: RebuildRefusalCode,
        *,
        live_documents: int = 0,
        covered_documents: int = 0,
        uncovered_documents: int = 0,
    ) -> RebuildEstimate:
        target_digest = hashlib.sha256(_canonical(target.model_dump(mode="json"))).hexdigest()
        return RebuildEstimate(
            generation_id=_generation_id(self._workspace_id, snapshot_run_id, target_digest),
            snapshot_run_id=snapshot_run_id,
            documents=0,
            expected_items=0,
            known_source_bytes=0,
            estimated_chunks=0,
            estimated_seconds=0,
            estimated_peak_memory_bytes=0,
            estimated_temporary_bytes=0,
            missing_count=0,
            refusal=code,
            target_chunk_fingerprint=target.chunk_fingerprint,
            network_required=False,
            live_documents=live_documents,
            covered_documents=covered_documents,
            uncovered_documents=uncovered_documents,
        )

    async def checkpoint(self, generation_id: str) -> RebuildCheckpoint:
        async with self._sessions() as session:
            return _checkpoint(await self._required_generation(session, generation_id))

    async def claim_generation(
        self,
        generation_id: str,
        owner: str,
        *,
        now: datetime,
        expires_at: datetime,
    ) -> RebuildCheckpoint:
        if not owner or expires_at <= now:
            raise ValueError("a generation lease needs an owner and a future expiry")
        async with self._sessions() as session:
            observed = await self._required_generation(session, generation_id)
            published = observed.state is RebuildState.PUBLISHED
        if published:
            return await self._repair_published_generation(generation_id, now=now)
        async with self._sessions.begin() as session:
            # Take SQLite's writer slot before reading max(fence_generation). The unique index
            # is the second guard; this ordering avoids turning ordinary concurrent claims into
            # a retryable uniqueness failure.
            await session.execute(
                update(models.DerivedGeneration)
                .where(
                    models.DerivedGeneration.id == generation_id,
                    models.DerivedGeneration.workspace_id == self._workspace_id,
                )
                .values(updated_at=models.DerivedGeneration.updated_at)
            )
            generation = await self._required_generation(session, generation_id)
            if generation.state is RebuildState.PUBLISHED:
                # A publisher won after the read-only probe. Release SQLite's writer slot
                # before the evidence preflight, then re-enter through the fenced replay path.
                await session.rollback()
                return await self._repair_published_generation(generation_id, now=now)
            if generation.state in {RebuildState.FAILED, RebuildState.CANCELED}:
                raise RebuildTerminalGenerationError("generation is terminal")
            if generation.lease_expires_at is not None and generation.lease_expires_at > now:
                if generation.lease_owner != owner:
                    raise RebuildLeaseConflictError("generation has another live owner")
                return _checkpoint(generation)
            # Once a replay target has been certified as the generation's current physical
            # publication, later leases keep using it. Rebuild rows are immutable inserts keyed
            # by publication plus chunk id, so a stale worker can neither overwrite the target
            # nor make it live; the relational lease and final exact inventory remain the
            # publication fences. Replaying that same corpus into another lease-local namespace
            # would only discard a durable checkpoint.
            replay_target_is_current = (
                generation.replay_target_publication_id is not None
                and generation.vector_publication_id == generation.replay_target_publication_id
            )
            predecessor = None if replay_target_is_current else generation.vector_publication_id
            if generation.fence_generation is None:
                highest = cast(
                    "int",
                    (
                        await session.execute(
                            select(
                                func.coalesce(
                                    func.max(models.DerivedGeneration.fence_generation), 0
                                )
                            ).where(models.DerivedGeneration.workspace_id == self._workspace_id)
                        )
                    ).scalar_one(),
                )
                generation.fence_generation = highest + 1
            generation.lease_owner = owner
            generation.lease_generation += 1
            generation.lease_expires_at = expires_at
            generation.state = RebuildState.BUILDING
            if replay_target_is_current:
                generation.replay_lease_generation = generation.lease_generation
                # Validation evidence describes sealed relational items and the exact same
                # physical target. Rebind it just as a completed verified replay would.
                if generation.validation_checkpoint_sequence is not None:
                    generation.validation_lease_generation = generation.lease_generation
            generation.updated_at = now
            await session.flush()
            return _checkpoint(generation, predecessor_vector_publication_id=predecessor)

    async def _repair_published_generation(
        self, generation_id: str, *, now: datetime
    ) -> RebuildCheckpoint:
        async with (
            self._publication_evidence_fence(generation_id) as evidence_fence,
            self._sessions.begin() as session,
        ):
            generation = await self._required_generation(session, generation_id)
            if generation.state is not RebuildState.PUBLISHED:
                raise RebuildPublicationConflictError(RebuildRefusalCode.PUBLICATION_CONFLICT)
            await self._require_evidence_fence(session, generation, evidence_fence)
            await self._settle_published_generation(
                session, generation, now=now, repair_legacy_handoff=True
            )
            await session.flush()
            await self._require_final_evidence_fence(session, generation, evidence_fence)
            return _checkpoint(generation)

    async def renew_generation(
        self,
        generation_id: str,
        owner: str,
        lease_generation: int,
        *,
        now: datetime,
        expires_at: datetime,
    ) -> RebuildCheckpoint:
        if expires_at <= now:
            raise ValueError("renewal expiry must be in the future")
        async with self._sessions.begin() as session:
            generation = await self._required_generation(session, generation_id)
            self._require_lease(generation, owner, lease_generation, now)
            current_expiry = cast("datetime", generation.lease_expires_at)
            # A renewal may wait behind a long publication writer and arrive after a newer
            # renewal. Never let that delayed request shorten the live lease or move its audit
            # timestamp backwards.
            generation.lease_expires_at = max(current_expiry, expires_at)
            generation.updated_at = max(generation.updated_at, now)
            return _checkpoint(generation)

    async def assert_generation_lease(
        self,
        generation_id: str,
        owner: str,
        lease_generation: int,
        *,
        now: datetime,
    ) -> None:
        """Fence an external mutation immediately at its await boundary."""
        async with self._sessions() as session:
            generation = await self._required_generation(session, generation_id)
            self._require_lease(generation, owner, lease_generation, now)
            if generation.state not in {RebuildState.BUILDING, RebuildState.VALIDATING}:
                raise RebuildLeaseConflictError("generation is not accepting fenced work")
            snapshots = await self._generation_snapshot_rows(session, generation.id)
            if not snapshots or not await self._snapshot_set_is_current(
                session, tuple(row.run_id for row in snapshots)
            ):
                raise RebuildPublicationConflictError(RebuildRefusalCode.WORKSPACE_SCOPE_CHANGED)
            await self._require_live_vector_binding(session, generation)

    async def assert_generation_lease_current(
        self,
        generation_id: str,
        owner: str,
        lease_generation: int,
        *,
        now: datetime,
    ) -> None:
        """Fence one external page without repeating immutable scope evidence.

        The complete scope and live-binding proof is performed at each durable replay-page
        boundary.  Around every individual Lance mutation, only ownership of the same fenced
        generation can change; keeping that check narrow avoids replay spending most of its
        time re-reading unrelated snapshot evidence.
        """
        async with self._sessions() as session:
            generation = await self._required_generation(session, generation_id)
            self._require_lease(generation, owner, lease_generation, now)
            if generation.state not in {RebuildState.BUILDING, RebuildState.VALIDATING}:
                raise RebuildLeaseConflictError("generation is not accepting fenced work")

    async def copy_checkpointed_vectors(  # noqa: PLR0912, PLR0915 - explicit replay validation stages
        self,
        generation_id: str,
        source_publication_id: str,
        *,
        owner: str,
        lease_generation: int,
        now: datetime,
        cancel: asyncio.Event | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        """Replay durable item vectors into a restart-resumable physical namespace.

        ``clock``, not bare ``utcnow()``, supplies each checkpoint commit's live timestamp:
        callers that inject a deterministic clock everywhere else (tests, and the offline
        runner's own ``self._clock``) need that same clock here too, or a checkpoint commit's
        fresh-time fence would compare a caller's simulated time against the real wall clock and
        refuse a lease the caller believes is still held.
        """
        live_clock = clock or utcnow
        async with self._sessions() as session:
            generation = await self._required_generation(session, generation_id)
            self._require_lease(generation, owner, lease_generation, now)
            source_is_certified = generation.vector_publication_id == source_publication_id
            # The cursor is trustworthy across a lease change only when it names the exact
            # immutable source and insert-only target it was verified against. A legacy
            # checkpoint has no such binding and correctly starts in this lease's fresh target.
            resumable = (
                generation.replay_source_publication_id == source_publication_id
                and generation.replay_target_publication_id is not None
                and generation.replay_checkpoint_sequence is not None
            )
            if resumable:
                target_publication = generation.replay_target_publication_id
                if target_publication is None:  # pragma: no cover - included in `resumable`
                    raise RebuildPublicationValidationError
            else:
                target_publication = vector_publication_id(generation_id, owner, lease_generation)
            after = (
                generation.replay_checkpoint_sequence
                if resumable and generation.replay_checkpoint_sequence is not None
                else -1
            )
            expected_vectors = generation.replayed_vector_count if resumable else 0
            replay_has_rows = after + 1 < generation.next_sequence
            replay_needs_index = (
                replay_has_rows and generation.chunks_built > _VECTOR_VALIDATION_PAGE
            )
            maximum_vectors = generation.chunks_built
        if resumable:
            try:
                durable_rows = await self._publication_row_count(target_publication)
            except VectorStoreStateError as exc:
                raise RebuildStorageBackendError from exc
            except (ManiculeError, ValueError) as exc:
                raise RebuildPublicationValidationError from exc
            # More than the generation could ever contain is not an in-flight suffix. Fewer
            # than the checkpoint proves means its physical prefix was lost, so replay from the
            # beginning into the same target and repair it rather than skipping missing rows.
            if durable_rows > maximum_vectors:
                raise RebuildPublicationValidationError
            if durable_rows < expected_vectors:
                after = -1
                expected_vectors = 0
                replay_has_rows = generation.next_sequence > 0
                replay_needs_index = (
                    replay_has_rows and generation.chunks_built > _VECTOR_VALIDATION_PAGE
                )
        if replay_needs_index:
            try:
                await self._required_vectors().prepare_publication_validation(source_publication_id)
            except VectorStoreStateError as exc:
                raise RebuildStorageBackendError from exc
            except (ManiculeError, ValueError) as exc:
                raise RebuildPublicationValidationError from exc
        expected_next_sequence: int | None = None
        while True:
            if cancel is not None and cancel.is_set():
                raise asyncio.CancelledError
            async with self._sessions() as session:
                generation = await self._required_generation(session, generation_id)
                self._require_lease(generation, owner, lease_generation, now)
                if expected_next_sequence is None:
                    expected_next_sequence = generation.next_sequence
                elif generation.next_sequence != expected_next_sequence:
                    raise RebuildLeaseConflictError("checkpoint advanced during vector replay")
                target = RebuildTarget.model_validate(generation.target)
                rows = list(
                    (
                        await session.execute(
                            select(models.DerivedGenerationItem)
                            .where(
                                models.DerivedGenerationItem.generation_id == generation_id,
                                models.DerivedGenerationItem.sequence > after,
                                models.DerivedGenerationItem.sequence < generation.next_sequence,
                            )
                            .order_by(models.DerivedGenerationItem.sequence)
                            .limit(self._replay_page)
                        )
                    ).scalars()
                )
            if not rows:
                break
            await self.assert_generation_lease(
                generation_id, owner, lease_generation, now=live_clock()
            )
            page_vector_count = 0

            def replay_chunks(
                staged_rows: tuple[models.DerivedGenerationItem, ...] = tuple(rows),
            ) -> Iterator[Chunk]:
                """Validate relational rows lazily while filling cross-document pages."""
                nonlocal page_vector_count
                for row in staged_rows:
                    try:
                        replacement = _REPLACEMENT.validate_python(row.payload)
                    except (RuntimeError, ValueError) as exc:
                        raise RebuildPublicationValidationError from exc
                    self._validate_staged_replacement(row, replacement)
                    chunks = replacement.flattened_chunks()
                    page_vector_count += len(chunks)
                    yield from chunks

            # The relational checkpoint page is a durability boundary, not a Lance batch
            # boundary. Fill byte/row-bounded vector pages across its documents so a corpus of
            # many modest documents does hundreds of vector round trips rather than tens of
            # thousands. The iterator keeps peak memory bounded to one vector page.
            for page in _vector_pages(replay_chunks(), max_bytes=target.max_memory_bytes):
                checked_at = live_clock()
                await self.assert_generation_lease_current(
                    generation_id,
                    owner,
                    lease_generation,
                    now=checked_at,
                )
                try:
                    await self._required_vectors().copy_publication(
                        source_publication_id,
                        target_publication,
                        page,
                    )
                    page_complete = await self._publication_page_is_complete(
                        target_publication,
                        page,
                        embedding_fingerprint=target.embedding_fingerprint,
                    )
                except VectorStoreStateError as exc:
                    raise RebuildStorageBackendError from exc
                except (ManiculeError, ValueError) as exc:
                    raise RebuildPublicationValidationError from exc
                if not page_complete:
                    raise RebuildPublicationValidationError
                if cancel is not None and cancel.is_set():
                    raise asyncio.CancelledError
                await self.assert_generation_lease_current(
                    generation_id,
                    owner,
                    lease_generation,
                    now=live_clock(),
                )
            expected_vectors += page_vector_count
            after = rows[-1].sequence
            await self._commit_replay_checkpoint(
                generation_id,
                owner,
                lease_generation,
                source_publication_id=source_publication_id,
                target_publication_id=target_publication,
                checkpoint_sequence=after,
                replayed_vectors=expected_vectors,
                now=live_clock(),
            )
        if await self._publication_row_count(target_publication) != expected_vectors:
            raise RebuildPublicationValidationError
        async with self._sessions.begin() as session:
            generation = await self._required_generation(session, generation_id)
            self._require_lease(generation, owner, lease_generation, live_clock())
            if generation.next_sequence != expected_next_sequence:
                raise RebuildLeaseConflictError("checkpoint advanced during vector replay")
            generation.vector_publication_id = target_publication
            if (
                source_is_certified
                and generation.validation_lease_generation is not None
                and generation.validation_checkpoint_sequence is not None
                and generation.validation_checkpoint_sequence < generation.next_sequence
                and generation.validated_vector_count <= expected_vectors
            ):
                # The checkpoint's evidence describes immutable staged items. Replay has now
                # copied those items from the generation's certified predecessor, proved every
                # target page readable, and proved the target's exact final row count. That is
                # the missing physical-namespace proof, so the logical validation prefix can be
                # rebound without querying it from Lance a second time.
                generation.validation_lease_generation = lease_generation
            generation.updated_at = live_clock()

    async def _commit_replay_checkpoint(
        self,
        generation_id: str,
        owner: str,
        lease_generation: int,
        *,
        source_publication_id: str,
        target_publication_id: str,
        checkpoint_sequence: int,
        replayed_vectors: int,
        now: datetime,
    ) -> None:
        """Persist one durable, fenced replay page boundary.

        Bounded to one writer transaction per document page (not per vector, per
        :data:`_EVIDENCE_PAGE`), and refused if this worker no longer holds the lease it copied
        under — a superseded worker must not leave a checkpoint the new owner would trust.
        """
        async with self._sessions.begin() as session:
            generation = await self._required_generation(session, generation_id)
            self._require_lease(generation, owner, lease_generation, now)
            generation.replay_lease_generation = lease_generation
            generation.replay_source_publication_id = source_publication_id
            generation.replay_target_publication_id = target_publication_id
            generation.replay_checkpoint_sequence = checkpoint_sequence
            generation.replayed_vector_count = replayed_vectors
            generation.last_progress_at = now
            generation.updated_at = now

    async def snapshot_inputs(
        self, generation_id: str, *, after_sequence: int, limit: int
    ) -> Sequence[SnapshotRebuildInput]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        async with self._sessions() as session:
            await self._required_generation(session, generation_id)
            snapshots = await self._generation_snapshot_rows(session, generation_id)
            if not snapshots or not await self._snapshot_set_is_current(
                session, tuple(row.run_id for row in snapshots)
            ):
                raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
            skip = after_sequence + 1
            predecessors = _binding_predecessors(snapshots)
            result: list[SnapshotRebuildInput] = []
            for snapshot in snapshots:
                if skip >= snapshot.contributed_item_count:
                    skip -= snapshot.contributed_item_count
                    continue
                newer_run_ids = predecessors[snapshot.run_id]
                ranked = (
                    select(
                        models.AcquisitionRecord.id.label("record_id"),
                        func.row_number()
                        .over(order_by=models.AcquisitionRecord.sequence)
                        .label("retained_ordinal"),
                    )
                    .where(
                        models.AcquisitionRecord.run_id == snapshot.run_id,
                        models.AcquisitionRecord.workspace_id == self._workspace_id,
                        models.AcquisitionRecord.blob_ref.is_not(None),
                        models.AcquisitionRecord.acquired_source.is_not(None),
                        self._contributes(
                            connector=snapshot.connector_name,
                            newer_run_ids=newer_run_ids,
                            require_live=bool(newer_run_ids),
                        ),
                    )
                    .subquery()
                )
                records = list(
                    (
                        await session.execute(
                            select(models.AcquisitionRecord)
                            .join(ranked, ranked.c.record_id == models.AcquisitionRecord.id)
                            .where(
                                ranked.c.retained_ordinal > skip,
                            )
                            .order_by(ranked.c.retained_ordinal)
                            .limit(limit - len(result))
                        )
                    ).scalars()
                )
                skip = 0
                for record in records:
                    if record.blob_ref is None or record.acquired_source is None:
                        raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
                    acquired = AcquiredSource.model_validate(record.acquired_source)
                    source = AcquisitionSource.model_validate(record.source_record)
                    result.append(
                        SnapshotRebuildInput(
                            sequence=after_sequence + 1 + len(result),
                            connector=snapshot.connector_name,
                            blob_ref=record.blob_ref,
                            source=acquired,
                            title=source.title,
                            version_token=(record.fetched_version_token or source.version_token),
                        )
                    )
                if len(result) == limit:
                    break
            return result

    async def check_capacity(
        self, generation_id: str, replacements: Sequence[DerivedReplacement]
    ) -> None:
        async with self._sessions() as session:
            generation = await self._required_generation(session, generation_id)
            target = RebuildTarget.model_validate(generation.target)
            held = (
                await session.execute(
                    select(
                        func.coalesce(func.sum(models.DerivedGenerationItem.temporary_bytes), 0)
                    ).where(models.DerivedGenerationItem.generation_id == generation_id)
                )
            ).scalar_one()
            additional = sum(
                self._temporary_cost(item, target, len(_canonical(_payload(item))))
                for item in replacements
            )
            if held + additional > target.max_temporary_bytes:
                raise RuntimeError(RebuildRefusalCode.TEMP_DISK_BOUND.value)

    async def stage_replacements(
        self,
        generation_id: str,
        replacements: Sequence[tuple[int, DerivedReplacement]],
        *,
        expected_next_sequence: int,
        owner: str,
        lease_generation: int,
        now: datetime,
    ) -> RebuildCheckpoint:
        if not replacements:
            raise RebuildPublicationValidationError
        if [sequence for sequence, _ in replacements] != list(
            range(expected_next_sequence, expected_next_sequence + len(replacements))
        ):
            raise RebuildPublicationValidationError
        async with self._sessions.begin() as session:
            generation = await self._required_generation(session, generation_id)
            self._require_lease(generation, owner, lease_generation, now)
            if generation.state is not RebuildState.BUILDING:
                raise RebuildPublicationConflictError(RebuildRefusalCode.PUBLICATION_CONFLICT)
            if generation.next_sequence != expected_next_sequence:
                raise RebuildPublicationConflictError(RebuildRefusalCode.PUBLICATION_CONFLICT)
            current_vector_publication = _staging_publication(generation)
            if current_vector_publication is None:  # pragma: no cover - live lease proves this
                raise RebuildLeaseConflictError("generation has no vector staging publication")
            if generation.next_sequence > 0 and (
                generation.vector_publication_id != current_vector_publication
            ):
                raise RebuildLeaseConflictError("checkpoint vectors were not replayed")
            target = RebuildTarget.model_validate(generation.target)
            # One read for the whole batch, and digests only. A replayed checkpoint is checked
            # against what was staged, and loading each staged row whole to do it read every
            # replacement's payload — the largest column in the table — one round trip at a time.
            staged = {
                int(sequence): str(digest)
                for sequence, digest in (
                    await session.execute(
                        select(
                            models.DerivedGenerationItem.sequence,
                            models.DerivedGenerationItem.payload_digest,
                        ).where(
                            models.DerivedGenerationItem.generation_id == generation_id,
                            models.DerivedGenerationItem.sequence.between(
                                replacements[0][0], replacements[-1][0]
                            ),
                        )
                    )
                ).all()
            }
            for sequence, replacement in replacements:
                try:
                    replacement.validate_identity()
                except ValueError as exc:
                    raise RebuildPublicationValidationError from exc
                if replacement.document.publication_id != generation_id:
                    raise RebuildPublicationValidationError
                payload = _payload(replacement)
                encoded = _canonical(payload)
                temporary_bytes = self._temporary_cost(replacement, target, len(encoded))
                digest = hashlib.sha256(encoded).hexdigest()
                existing = staged.get(sequence)
                if existing is not None:
                    if existing != digest:
                        raise RebuildPublicationValidationError
                    continue
                session.add(
                    models.DerivedGenerationItem(
                        generation_id=generation_id,
                        sequence=sequence,
                        payload_digest=digest,
                        document_id=replacement.document.id,
                        payload=payload,
                        temporary_bytes=temporary_bytes,
                        created_at=utcnow(),
                    )
                )
            await session.flush()
            total_bytes = (
                await session.execute(
                    select(
                        func.coalesce(func.sum(models.DerivedGenerationItem.temporary_bytes), 0)
                    ).where(models.DerivedGenerationItem.generation_id == generation_id)
                )
            ).scalar_one()
            if total_bytes > target.max_temporary_bytes:
                raise RuntimeError(RebuildRefusalCode.TEMP_DISK_BOUND.value)
            generation.next_sequence += len(replacements)
            generation.documents_built += len(replacements)
            generation.chunks_built += sum(len(item.flattened_chunks()) for _, item in replacements)
            generation.vectors_reused += sum(
                nested.vector_reused for _, item in replacements for nested in item.flattened()
            )
            generation.vectors_embedded += sum(
                nested.vector_embedded for _, item in replacements for nested in item.flattened()
            )
            generation.vector_publication_id = current_vector_publication
            generation.last_progress_at = now
            generation.updated_at = now
            await session.flush()
            return _checkpoint(generation)

    async def begin_validation(
        self,
        generation_id: str,
        *,
        owner: str,
        lease_generation: int,
        now: datetime,
    ) -> RebuildCheckpoint:
        async with self._sessions.begin() as session:
            generation = await self._required_generation(session, generation_id)
            self._require_lease(generation, owner, lease_generation, now)
            if generation.state is RebuildState.PUBLISHED:
                return _checkpoint(generation)
            if generation.state not in {RebuildState.BUILDING, RebuildState.VALIDATING}:
                raise RebuildPublicationConflictError(RebuildRefusalCode.PUBLICATION_CONFLICT)
            generation.state = RebuildState.VALIDATING
            generation.updated_at = now
            return _checkpoint(generation)

    async def validate_generation(  # noqa: PLR0912, PLR0915 - durable page boundaries
        self,
        generation_id: str,
        *,
        owner: str,
        lease_generation: int,
        now: datetime,
        cancel: asyncio.Event | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        """Verify every staged replacement's vectors in durable, resumable, fenced pages.

        Staged items are sealed the moment ``begin_validation`` leaves ``BUILDING``
        (:meth:`stage_replacements` refuses further writes once the state has moved on), so a
        checkpoint recorded here under the lease generation that is still current is trustworthy
        evidence rather than a bare counter — the same argument :meth:`copy_checkpointed_vectors`
        makes for replay. A generation already ``PUBLISHED`` may still be asked to revalidate
        (an operator confirmation, or a repair path); that read-only pass fences against nothing
        because publication itself already settled the lease, and it neither trusts nor writes a
        checkpoint since there is no in-progress attempt to resume.

        ``clock`` supplies each checkpoint commit's live timestamp — see
        :meth:`copy_checkpointed_vectors` for why that has to be the caller's own clock rather
        than a bare ``utcnow()``.
        """
        live_clock = clock or utcnow
        try:
            async with self._sessions() as session:
                generation = await self._required_generation(session, generation_id)
                if generation.state not in {RebuildState.VALIDATING, RebuildState.PUBLISHED}:
                    raise RebuildPublicationValidationError
                validating = generation.state is RebuildState.VALIDATING
                if validating:
                    self._require_lease(generation, owner, lease_generation, now)
                physical_publication = (
                    _staging_publication(generation)
                    if validating
                    else generation.vector_publication_id
                )
                if physical_publication is None:
                    raise RebuildPublicationValidationError
                await self._verify_complete_header(session, generation)
                target = RebuildTarget.model_validate(generation.target)
                expected_item_count = generation.expected_item_count
                resumable = (
                    validating and generation.validation_lease_generation == lease_generation
                )
                after = (
                    generation.validation_checkpoint_sequence
                    if resumable and generation.validation_checkpoint_sequence is not None
                    else -1
                )
                expected_vectors = generation.validated_vector_count if resumable else 0
        except (SQLAlchemyError, OSError, RebuildStorageBackendError) as exc:
            raise RebuildStorageOperationError(
                RebuildStorageStage.VALIDATION_EVIDENCE_READ
            ) from exc
        if (
            validating
            and after + 1 < expected_item_count
            and generation.chunks_built > _VECTOR_VALIDATION_PAGE
        ):
            try:
                await self._required_vectors().prepare_publication_validation(physical_publication)
            except (SQLAlchemyError, OSError, RebuildStorageBackendError) as exc:
                raise RebuildStorageOperationError(
                    RebuildStorageStage.VALIDATION_VECTOR_READ
                ) from exc
        while after + 1 < expected_item_count:
            if cancel is not None and cancel.is_set():
                raise asyncio.CancelledError
            try:
                async with self._sessions() as session:
                    generation = await self._required_generation(session, generation_id)
                    if validating:
                        self._require_lease(generation, owner, lease_generation, now)
                    pairs = await self._evidence_page(session, generation, after=after)
            except (SQLAlchemyError, OSError, RebuildStorageBackendError) as exc:
                raise RebuildStorageOperationError(
                    RebuildStorageStage.VALIDATION_EVIDENCE_READ
                ) from exc
            page_chunks: list[Chunk] = []
            for row, snapshot, replacement in pairs:
                self._validate_replacement(row, snapshot, replacement)
                chunks = replacement.flattened_chunks()
                expected_vectors += len(chunks)
                page_chunks.extend(chunks)
            for page in _vector_pages(page_chunks, max_bytes=target.max_memory_bytes):
                if cancel is not None and cancel.is_set():
                    raise asyncio.CancelledError
                try:
                    page_complete = await self._publication_page_is_complete(
                        physical_publication,
                        page,
                        embedding_fingerprint=target.embedding_fingerprint,
                    )
                except (SQLAlchemyError, OSError, RebuildStorageBackendError) as exc:
                    raise RebuildStorageOperationError(
                        RebuildStorageStage.VALIDATION_VECTOR_READ
                    ) from exc
                if not page_complete:
                    raise RebuildPublicationValidationError
            after = pairs[-1][0].sequence
            if validating:
                try:
                    await self._commit_validation_checkpoint(
                        generation_id,
                        owner,
                        lease_generation,
                        checkpoint_sequence=after,
                        validated_vectors=expected_vectors,
                        now=live_clock(),
                    )
                except (SQLAlchemyError, OSError, RebuildStorageBackendError) as exc:
                    raise RebuildStorageOperationError(
                        RebuildStorageStage.VALIDATION_CHECKPOINT
                    ) from exc
        try:
            final_vector_count = await self._publication_row_count(physical_publication)
        except (SQLAlchemyError, OSError, RebuildStorageBackendError) as exc:
            raise RebuildStorageOperationError(RebuildStorageStage.VALIDATION_FINAL_COUNT) from exc
        if final_vector_count != expected_vectors:
            raise RebuildPublicationValidationError
        try:
            await self._record_evidence_verification(generation_id)
        except (SQLAlchemyError, OSError, RebuildStorageBackendError) as exc:
            raise RebuildStorageOperationError(RebuildStorageStage.VALIDATION_FINAL_COUNT) from exc

    async def _commit_validation_checkpoint(
        self,
        generation_id: str,
        owner: str,
        lease_generation: int,
        *,
        checkpoint_sequence: int,
        validated_vectors: int,
        now: datetime,
    ) -> None:
        """Persist one durable, fenced validation page boundary.

        Bounded to one writer transaction per relational evidence page (not per vector, per
        :data:`_EVIDENCE_PAGE`), and refused if this worker no longer holds the lease it
        validated under — a superseded worker must not leave a checkpoint the new owner would
        trust.
        """
        async with self._sessions.begin() as session:
            generation = await self._required_generation(session, generation_id)
            self._require_lease(generation, owner, lease_generation, now)
            generation.validation_lease_generation = lease_generation
            generation.validation_checkpoint_sequence = checkpoint_sequence
            generation.validated_vector_count = validated_vectors
            generation.last_progress_at = now
            generation.updated_at = now

    async def publish_generation(
        self,
        generation_id: str,
        *,
        owner: str,
        lease_generation: int,
        now: datetime,
    ) -> RebuildCheckpoint:
        await self._assert_prepublication_scope(generation_id)
        async with self._publication_evidence_fence(generation_id) as evidence_fence:
            return await self._publish_generation_atomic(
                generation_id,
                owner=owner,
                lease_generation=lease_generation,
                now=now,
                evidence_fence=evidence_fence,
            )

    async def _assert_prepublication_scope(self, generation_id: str) -> None:
        """Preserve typed scope/snapshot refusal precedence before evidence-fence checks."""
        async with self._sessions() as session:
            generation = await self._required_generation(session, generation_id)
            if generation.state is RebuildState.PUBLISHED:
                return
            snapshots = await self._generation_snapshot_rows(session, generation.id)
            if not snapshots or not await self._snapshot_set_is_current(
                session, tuple(row.run_id for row in snapshots)
            ):
                raise RebuildPublicationConflictError(RebuildRefusalCode.WORKSPACE_SCOPE_CHANGED)

    async def _publish_generation_atomic(  # noqa: PLR0912, PLR0915
        self,
        generation_id: str,
        *,
        owner: str,
        lease_generation: int,
        now: datetime,
        evidence_fence: _EvidenceFence,
    ) -> RebuildCheckpoint:
        async with self._sessions.begin() as session:
            existing = await self._required_generation(session, generation_id)
            await self._require_evidence_fence(session, existing, evidence_fence)
            if existing.state is RebuildState.PUBLISHED:
                await self._settle_published_generation(
                    session, existing, now=now, repair_legacy_handoff=True
                )
                await session.flush()
                await self._require_final_evidence_fence(session, existing, evidence_fence)
                return _checkpoint(existing)
            claimed = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.DerivedGeneration)
                    .where(
                        models.DerivedGeneration.id == generation_id,
                        models.DerivedGeneration.workspace_id == self._workspace_id,
                        models.DerivedGeneration.state == RebuildState.VALIDATING,
                        models.DerivedGeneration.lease_owner == owner,
                        models.DerivedGeneration.lease_generation == lease_generation,
                        models.DerivedGeneration.lease_expires_at > now,
                    )
                    .values(updated_at=models.DerivedGeneration.updated_at)
                ),
            )
            if claimed.rowcount != 1:
                raise RebuildLeaseConflictError("generation lease changed or expired")
            generation = await self._required_generation(session, generation_id)
            self._require_lease(generation, owner, lease_generation, now)
            if generation.state is not RebuildState.VALIDATING:
                raise RebuildPublicationValidationError
            snapshots = await self._generation_snapshot_rows(session, generation.id)
            if not snapshots or not await self._snapshot_set_is_current(
                session, tuple(row.run_id for row in snapshots)
            ):
                raise RebuildPublicationConflictError(RebuildRefusalCode.WORKSPACE_SCOPE_CHANGED)
            snapshot_runs = {
                run.id: run
                for run in (
                    await session.execute(
                        select(models.AcquisitionRun).where(
                            models.AcquisitionRun.id.in_(
                                tuple(snapshot.run_id for snapshot in snapshots)
                            )
                        )
                    )
                ).scalars()
            }
            if len(snapshot_runs) != len(snapshots):
                raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
            await self._require_live_vector_binding(session, generation)

            highest_fence = (
                await session.execute(
                    select(func.max(models.DerivedGeneration.fence_generation)).where(
                        models.DerivedGeneration.workspace_id == self._workspace_id,
                        models.DerivedGeneration.state.in_(
                            (
                                RebuildState.BUILDING,
                                RebuildState.VALIDATING,
                                RebuildState.PUBLISHED,
                            )
                        ),
                    )
                )
            ).scalar_one_or_none()
            if highest_fence != generation.fence_generation:
                raise RebuildPublicationConflictError(RebuildRefusalCode.PUBLICATION_CONFLICT)

            await self._verify_complete_header(session, generation)
            target = RebuildTarget.model_validate(generation.target)
            physical_publication = _staging_publication(generation)
            if physical_publication is None:
                raise RebuildPublicationValidationError
            # Ask SQLite to parse the tokenizer mini-language before deleting a single live row.
            probe = "__manicule_rebuild_fts_probe"
            probe_sql = create_fts(target.fts_tokenizer).replace(FTS_TABLE, probe)
            await session.execute(text(f"DROP TABLE IF EXISTS {probe}"))
            await session.execute(text(probe_sql))
            await session.execute(text(f"DROP TABLE {probe}"))

            expected_vectors = 0
            after = -1
            while after + 1 < generation.expected_item_count:
                pairs = await self._evidence_page(session, generation, after=after)
                replacements: list[tuple[DerivedReplacement, models.AcquisitionRecord]] = []
                page_chunks: list[Chunk] = []
                for row, snapshot, replacement in pairs:
                    self._validate_replacement(row, snapshot, replacement)
                    chunks = replacement.flattened_chunks()
                    expected_vectors += len(chunks)
                    replacements.append((replacement, snapshot))
                    page_chunks.extend(chunks)
                for page in _vector_pages(page_chunks, max_bytes=target.max_memory_bytes):
                    if not await self._publication_page_is_complete(
                        physical_publication,
                        page,
                        embedding_fingerprint=target.embedding_fingerprint,
                    ):
                        raise RebuildPublicationValidationError
                for replacement, snapshot in replacements:
                    await self._publish_item(
                        session=session,
                        replacement=replacement,
                        generation_id=generation_id,
                        vector_publication=physical_publication,
                        connector_name=replacement.document.source,
                        target=target,
                        snapshot=snapshot,
                    )
                await self._publish_page(
                    session,
                    replacements=replacements,
                    vector_publication=physical_publication,
                    target=target,
                )
                after = pairs[-1][0].sequence
            if await self._publication_row_count(physical_publication) != expected_vectors:
                raise RebuildPublicationValidationError

            connectors = {snapshot.connector_name for snapshot in snapshots}
            # Two independent conditions, and both are required before a publication may
            # retire a document it did not replace. Byte completeness says the bodies of the
            # members the run enumerated are all held locally. Full inventory says the run
            # enumerated the connector's whole membership in the first place — a delta names
            # what changed, and a source that is removed simply stops being named, so nothing
            # about a delta distinguishes "gone" from "unchanged". Treating the first as if it
            # implied the second is what let a one-document incremental replacement
            # soft-delete every other document its connector held.
            authoritative_connectors = {
                connector
                for connector in connectors
                if all(
                    snapshot.connector_name != connector
                    or (
                        snapshot_runs[snapshot.run_id].completeness is not None
                        and SnapshotCompleteness(snapshot_runs[snapshot.run_id].completeness)
                        is SnapshotCompleteness.COMPLETE
                        and snapshot_runs[snapshot.run_id].enumeration_membership
                        is SnapshotMembership.FULL_INVENTORY
                    )
                    for snapshot in snapshots
                )
            }
            for connector in authoritative_connectors:
                await session.execute(
                    update(models.Document)
                    .where(
                        models.Document.workspace_id == self._workspace_id,
                        models.Document.source == connector,
                        models.Document.deleted_at.is_(None),
                        models.Document.publication_id != physical_publication,
                    )
                    .values(deleted_at=utcnow())
                )

            state = await session.get(models.IndexState, self._workspace_id)
            tokenizer_rows = (
                (await session.execute(select(models.IndexState.fts_tokenizer).distinct()))
                .scalars()
                .all()
            )
            installed_tokenizers = {
                models.FTS_TOKENIZER if value is None else str(value) for value in tokenizer_rows
            }
            if len(installed_tokenizers) > 1:
                raise RebuildPublicationConflictError(RebuildRefusalCode.PUBLICATION_CONFLICT)
            current_tokenizer = (
                next(iter(installed_tokenizers)) if installed_tokenizers else models.FTS_TOKENIZER
            )
            if state is None:
                state = models.IndexState(
                    workspace_id=self._workspace_id, vector_namespace="workspace"
                )
                session.add(state)
            if current_tokenizer != target.fts_tokenizer:
                foreign_identity = int(
                    await session.scalar(
                        select(func.count(models.IndexState.workspace_id)).where(
                            models.IndexState.workspace_id != self._workspace_id
                        )
                    )
                    or 0
                )
                if foreign_identity:
                    # FTS5 is intentionally installation-global.  A workspace-private vector
                    # identity does not authorize rebuilding that shared table underneath a
                    # different workspace's published lexical index.
                    raise RebuildPublicationConflictError(
                        RebuildRefusalCode.WORKSPACE_SCOPE_CHANGED
                    )
                for statement in DROP_TRIGGERS:
                    await session.execute(text(statement))
                await session.execute(text(f"DROP TABLE IF EXISTS {FTS_TABLE}"))
                await session.execute(text(create_fts(target.fts_tokenizer)))
                # `CURRENT_TRIGGERS`, not `CREATE_TRIGGERS`: the latter is frozen at the
                # revision that imports it, and recreating from it downgrades `chunks_ad` to
                # the body that writes a tombstone with no workspace or vector table in it.
                for statement in CURRENT_TRIGGERS:
                    await session.execute(text(statement))
                await session.execute(text(REBUILD_FTS))
            await session.execute(text(INTEGRITY_CHECK_FTS))
            state.chunk_fingerprint = target.chunk_fingerprint
            state.embed_fingerprint = target.embedding_config or target.embedding_fingerprint
            state.fts_tokenizer = target.fts_tokenizer
            state.vector_inventory_digest = await self._live_chunk_inventory_digest(session)
            generation.published_vector_inventory_digest = state.vector_inventory_digest
            generation.state = RebuildState.PUBLISHED
            generation.published_at = now
            generation.last_progress_at = now
            generation.updated_at = now
            await self._settle_published_generation(session, generation, now=now)
            await session.flush()
            await self._require_final_evidence_fence(session, generation, evidence_fence)
            return _checkpoint(generation)

    async def _require_evidence_fence(
        self,
        session: AsyncSession,
        generation: models.DerivedGeneration,
        evidence_fence: _EvidenceFence,
    ) -> None:
        if (
            generation.evidence_inventory_digest != evidence_fence.inventory_digest
            or generation.evidence_verification_digest != evidence_fence.verification_digest
            or generation.evidence_verification_lease_generation != evidence_fence.lease_generation
            or generation.lease_generation != evidence_fence.lease_generation
        ):
            raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
        if (
            await self._evidence_inventory_digest(session, generation)
            != evidence_fence.inventory_digest
        ):
            raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)

    async def _require_final_evidence_fence(
        self,
        session: AsyncSession,
        generation: models.DerivedGeneration,
        evidence_fence: _EvidenceFence,
    ) -> None:
        """Perform the last fd+name inode probe after flush and immediately before commit."""
        observed = await self._evidence_verification_digest(
            session,
            generation,
            evidence_fence.inventory_digest,
            verify_content=False,
            pins=evidence_fence.pins,
            final_probe=True,
        )
        if observed != evidence_fence.verification_digest:
            raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)

    async def _settle_published_generation(
        self,
        session: AsyncSession,
        generation: models.DerivedGeneration,
        *,
        now: datetime,
        repair_legacy_handoff: bool = False,
    ) -> None:
        """Join the live-generation flip to its exact source-work settlement."""
        await self._verify_complete_header(session, generation)
        snapshots = await self._generation_snapshot_rows(session, generation.id)
        for snapshot in snapshots:
            try:
                await settle_published_snapshot(
                    session,
                    workspace_id=self._workspace_id,
                    run_id=snapshot.run_id,
                    expected_membership_hash=snapshot.membership_hash,
                    expected_item_count=snapshot.expected_item_count,
                    derived_generation_identity=generation.id,
                    now=now,
                    repair_legacy_handoff=repair_legacy_handoff,
                )
            except AcquisitionConflictError as exc:
                raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED) from exc

    async def _require_live_vector_binding(
        self, session: AsyncSession, generation: models.DerivedGeneration
    ) -> None:
        state = await session.get(models.IndexState, self._workspace_id)
        observed_table = None if state is None else state.vector_table
        observed_inventory = None if state is None else state.vector_inventory_digest
        if (
            observed_table != generation.expected_vector_table
            or observed_inventory != generation.expected_vector_inventory_digest
        ):
            raise RebuildPublicationConflictError(RebuildRefusalCode.PUBLICATION_CONFLICT)

    async def _latest_promoted_runs(self, session: AsyncSession) -> list[models.AcquisitionRun]:
        ranked = (
            select(
                models.AcquisitionRun.id.label("run_id"),
                func.row_number()
                .over(
                    partition_by=models.AcquisitionRun.connector_name,
                    order_by=(
                        models.AcquisitionRun.promoted_at.desc(),
                        models.AcquisitionRun.created_at.desc(),
                        models.AcquisitionRun.id.desc(),
                    ),
                )
                .label("scope_rank"),
            )
            .join(
                models.Connector,
                (models.Connector.id == models.AcquisitionRun.connector_id)
                & (models.Connector.workspace_id == models.AcquisitionRun.workspace_id),
            )
            .where(
                models.AcquisitionRun.workspace_id == self._workspace_id,
                models.AcquisitionRun.promoted_at.is_not(None),
                models.AcquisitionRun.superseded_at.is_(None),
                models.Connector.deleted_at.is_(None),
            )
            .subquery()
        )
        return list(
            (
                await session.execute(
                    select(models.AcquisitionRun)
                    .join(ranked, ranked.c.run_id == models.AcquisitionRun.id)
                    .where(ranked.c.scope_rank == 1)
                    .order_by(models.AcquisitionRun.connector_name)
                )
            ).scalars()
        )

    async def _source_inventories(self, session: AsyncSession) -> list[_SourceInventory]:
        """Every connector's contributing runs, newest first, ordered by connector name.

        The newest promoted run per connector is where a replacement starts, but it is only
        where it *ends* when that run enumerated the whole scope. An incremental manifest
        names what changed, so the runs before it are what account for everything else.
        """
        return [
            await self._inventory_chain(session, latest)
            for latest in await self._latest_promoted_runs(session)
        ]

    async def _inventory_chain(
        self, session: AsyncSession, latest: models.AcquisitionRun
    ) -> _SourceInventory:
        """Walk back from one connector's newest promoted run to the full inventory behind it.

        Re-walked on every scope check rather than cached, including the one each durable
        replay page performs. That is deliberate. The links themselves are immutable — a
        promoted run's cursors and scope never change again — but *which* runs are promoted and
        unsuperseded does, and that is precisely what the check exists to notice. A chain
        remembered for the length of an operation would answer with the membership the
        workspace had when the operation started, which is the class of stale proof this whole
        module is built to refuse.

        The cost is bounded and, for the common shape, absent: a connector whose newest run is
        a full inventory never enters the loop and issues no query at all. It is one query per
        link beyond the first, and `_INVENTORY_CHAIN_LIMIT` caps that.
        """
        chain = [latest]
        while (
            chain[-1].enumeration_membership is not SnapshotMembership.FULL_INVENTORY
            and len(chain) < _INVENTORY_CHAIN_LIMIT
        ):
            older = await self._preceding_promoted_run(session, chain[-1])
            if older is None:
                break
            chain.append(older)
        return _SourceInventory(latest.connector_name, tuple(chain))

    async def _preceding_promoted_run(
        self, session: AsyncSession, run: models.AcquisitionRun
    ) -> models.AcquisitionRun | None:
        """The promoted run this one resumed from, or ``None`` if the cursor does not link.

        Continuity is the run's own inherited cursor, not adjacency in time: the predecessor
        is the promoted run whose ``candidate_watermark`` is exactly the watermark this run
        started from, in the same scope. Anything else — a cursor committed for a different
        scope, a predecessor whose inventory was invalidated by a source deletion, a gap left
        by history cleanup — is a chain that does not connect, and an unproven chain refuses.
        """
        if run.base_watermark is None or run.base_watermark_scope_fingerprint != (
            run.scope_fingerprint
        ):
            return None
        candidates = (
            await session.execute(
                select(models.AcquisitionRun)
                .where(
                    models.AcquisitionRun.workspace_id == self._workspace_id,
                    models.AcquisitionRun.connector_id == run.connector_id,
                    models.AcquisitionRun.scope_fingerprint == run.scope_fingerprint,
                    models.AcquisitionRun.id != run.id,
                    models.AcquisitionRun.promoted_at.is_not(None),
                    models.AcquisitionRun.superseded_at.is_(None),
                    models.AcquisitionRun.membership_hash.is_not(None),
                    models.AcquisitionRun.candidate_watermark == run.base_watermark,
                    models.AcquisitionRun.inventory_state
                    != models.AcquisitionInventoryState.REENUMERATION_REQUIRED,
                )
                .order_by(
                    models.AcquisitionRun.promoted_at.desc(),
                    models.AcquisitionRun.created_at.desc(),
                    models.AcquisitionRun.id.desc(),
                )
                .limit(2)
            )
        ).scalars()
        linked = list(candidates)
        # Two runs claiming the same committed cursor is an ambiguous history, and picking the
        # newer of them would be a guess about which one the corpus was actually built from.
        return linked[0] if len(linked) == 1 else None

    def _contributes(
        self,
        *,
        connector: str,
        newer_run_ids: Sequence[str],
        require_live: bool,
        source_id: InstrumentedAttribute[str] | None = None,
    ) -> ColumnElement[bool]:
        """Predicate selecting the records one bound run owes a generation.

        Two conditions, and the second is what keeps a rebuild from resurrecting anything. A
        document named by more than one bound run is built once, from the newest run that
        named it, because that run holds its current bytes. And a run older than the newest is
        drawn on only for documents that are still live: its manifest is being read to cover
        what a later delta had no reason to mention, not to reinstate what has since been
        removed from the corpus.

        ``source_id`` names the column to own, defaulting to the record table's own. Coverage
        passes an alias's column so that it asks this exact question rather than a weaker one
        of its own; the two disagreeing is how a document came to be reported covered by a run
        that no longer owned it.
        """
        owned = models.AcquisitionRecord.source_id if source_id is None else source_id
        superseding = aliased(models.AcquisitionRecord)
        live = aliased(models.Document)
        predicate = ~exists(
            select(literal(1)).where(
                superseding.run_id.in_(tuple(newer_run_ids)),
                superseding.workspace_id == self._workspace_id,
                superseding.source_id == owned,
            )
        )
        if not require_live:
            return predicate
        return predicate & exists(
            select(literal(1)).where(
                live.workspace_id == self._workspace_id,
                live.source == connector,
                live.source_id == owned,
                live.deleted_at.is_(None),
            )
        )

    async def _contributed_records(
        self,
        session: AsyncSession,
        *,
        connector: str,
        run_id: str,
        newer_run_ids: Sequence[str],
    ) -> AsyncIterator[tuple[int, str | None, AcquiredSource | None, SnapshotItemOutcome | None]]:
        """Stream the members one bound run owes this generation, in manifest order.

        Streamed rather than collected: a manifest is as large as the corpus. Members with no
        retained evidence are yielded too — whether an evidence-less member is a legitimate
        omission or a missing local input is a promotion-policy question the caller settles,
        and skipping them here would quietly turn the second answer into the first.
        """
        rows = await session.stream(
            select(
                models.AcquisitionRecord.sequence,
                models.AcquisitionRecord.blob_ref,
                models.AcquisitionRecord.acquired_source,
                models.AcquisitionRecord.snapshot_outcome,
            )
            .where(
                models.AcquisitionRecord.run_id == run_id,
                models.AcquisitionRecord.workspace_id == self._workspace_id,
                self._contributes(
                    connector=connector,
                    newer_run_ids=newer_run_ids,
                    require_live=bool(newer_run_ids),
                ),
            )
            .order_by(models.AcquisitionRecord.sequence)
            .execution_options(yield_per=_INVENTORY_PAGE)
        )
        async for sequence, blob_ref, acquired, outcome in rows:
            yield (
                int(sequence),
                None if blob_ref is None else str(blob_ref),
                None if acquired is None else AcquiredSource.model_validate(acquired),
                None if outcome is None else SnapshotItemOutcome(outcome),
            )

    async def _contribution_filter(
        self, session: AsyncSession, generation_id: str
    ) -> ColumnElement[bool]:
        """Planning's ownership rule, as a predicate over a binding-joined record query.

        Every read that walks a generation's evidence has to agree about which bound run owns
        each document, or the counts stop matching each other: the header verifies one number,
        the evidence fence hashes a different set, and the disagreement surfaces as a snapshot
        conflict nobody can act on. One predicate, applied everywhere, is what keeps them the
        same answer.
        """
        bindings = await self._generation_snapshot_rows(session, generation_id)
        predecessors = _binding_predecessors(bindings)
        clauses = [
            (models.AcquisitionRecord.run_id == binding.run_id)
            & self._contributes(
                connector=binding.connector_name,
                newer_run_ids=predecessors[binding.run_id],
                require_live=bool(predecessors[binding.run_id]),
            )
            for binding in bindings
        ]
        return or_(*clauses) if clauses else cast("ColumnElement[bool]", literal(False))

    async def _membership_coverage(
        self, session: AsyncSession, inventory: _SourceInventory
    ) -> tuple[int, int, int]:
        """Live documents this connector holds, how many are rebuildable, how many are pending.

        Aggregates only. "Which documents would be lost" is a list of source ids by another
        name, and this number reaches every automation surface.
        """
        retained = aliased(models.AcquisitionRecord)
        live = (
            models.Document.workspace_id == self._workspace_id,
            models.Document.source == inventory.connector,
            models.Document.deleted_at.is_(None),
        )

        def owned_by(
            ordinal: int,
            run: models.AcquisitionRun,
            *extra: ColumnElement[bool],
        ) -> ColumnElement[bool]:
            # Ownership, not mere presence: the record that *owns* this document is the one a
            # replacement would be built from. Asking the weaker "does any record in the chain
            # retain it" let a superseded run answer for a newer owner that had nothing.
            return exists(
                select(literal(1)).where(
                    retained.run_id == run.id,
                    retained.workspace_id == self._workspace_id,
                    retained.source_id == models.Document.source_id,
                    *extra,
                    self._contributes(
                        connector=inventory.connector,
                        newer_run_ids=tuple(newer.id for newer in inventory.runs[:ordinal]),
                        # Already iterating live documents; the liveness arm would be a second
                        # lookup for a fact this row is itself the proof of.
                        require_live=False,
                        source_id=retained.source_id,
                    ),
                )
            )

        # `false()` seeds both: a connector whose runs include no `ALLOW_OMISSIONS` policy
        # produces no pending clauses at all, and an empty `or_()` is deprecated rather than
        # false — which this project's `filterwarnings = ["error"]` turns into a failure.
        covered_by = or_(
            false(),
            *(
                owned_by(
                    ordinal,
                    run,
                    retained.blob_ref.is_not(None),
                    retained.acquired_source.is_not(None),
                )
                for ordinal, run in enumerate(inventory.runs)
            ),
        )
        # An omission the operator's promotion policy allows is not a gap in the evidence, it
        # is work deferred on purpose: the record stays pending and the next ordinary sync
        # retries its body. Counting it as coverage would be a lie, and refusing on it would
        # overrule a contract `ALLOW_OMISSIONS` exists to offer.
        pending_by = or_(
            false(),
            *(
                owned_by(
                    ordinal,
                    run,
                    retained.snapshot_outcome == SnapshotItemOutcome.OMITTED,
                    retained.blob_ref.is_(None),
                    retained.acquired_source.is_(None),
                )
                for ordinal, run in enumerate(inventory.runs)
                if SnapshotPromotionPolicy(run.promotion_policy)
                is SnapshotPromotionPolicy.ALLOW_OMISSIONS
            ),
        )
        counts = (
            await session.execute(
                select(
                    func.count(models.Document.id),
                    func.count(models.Document.id).filter(covered_by),
                    func.count(models.Document.id).filter(pending_by & ~covered_by),
                ).where(*live)
            )
        ).one()
        return int(counts[0]), int(counts[1]), int(counts[2])

    async def _generation_snapshot_rows(
        self, session: AsyncSession, generation_id: str
    ) -> list[models.DerivedGenerationSnapshot]:
        return list(
            (
                await session.execute(
                    select(models.DerivedGenerationSnapshot)
                    .where(models.DerivedGenerationSnapshot.generation_id == generation_id)
                    .order_by(models.DerivedGenerationSnapshot.ordinal)
                )
            ).scalars()
        )

    async def _snapshot_set_is_current(self, session: AsyncSession, run_ids: Sequence[str]) -> bool:
        """Whether the bound runs are still exactly the workspace's current source evidence.

        Compares the whole contributing set, not just the newest run per connector, so that
        planning and publication are held to the same membership proof. A new promotion
        between the two changes the newest run, which changes every chain behind it.
        """
        inventories = await self._source_inventories(session)
        contributing = tuple(run.id for inventory in inventories for run in inventory.runs)
        if contributing != tuple(run_ids):
            return False
        connectors = {inventory.connector for inventory in inventories}
        foreign_live = await session.scalar(
            select(func.count(models.Document.id)).where(
                models.Document.workspace_id == self._workspace_id,
                models.Document.deleted_at.is_(None),
                models.Document.source.not_in(connectors),
            )
        )
        return not foreign_live

    async def _live_chunk_inventory_digest(self, session: AsyncSession) -> str:
        """Recompute #187's exact active-corpus vector inventory after relational mutation."""
        digest = SnapshotChunkDigester()
        rows = await session.stream(
            select(models.Chunk, models.Document.publication_id)
            .join(models.Document, models.Document.id == models.Chunk.document_id)
            .where(
                models.Document.workspace_id == self._workspace_id,
                models.Document.deleted_at.is_(None),
            )
            .order_by(
                models.Chunk.document_id,
                models.Chunk.position,
                models.Chunk.id,
            )
            .execution_options(yield_per=_INVENTORY_PAGE)
        )
        async for row, publication_id in rows:
            digest.add(
                SnapshotChunk(
                    chunk=to_chunk(row),
                    vector_id=row.vector_id,
                    publication_id=publication_id,
                    sequence=row.seq,
                    created_at=row.created_at,
                )
            )
        return digest.hexdigest()

    async def _publish_item(
        self,
        *,
        session: AsyncSession,
        replacement: DerivedReplacement,
        generation_id: str,
        vector_publication: str,
        connector_name: str,
        target: RebuildTarget,
        snapshot: models.AcquisitionRecord,
    ) -> str:
        """Preserve the per-item publication hook while page-level mutation stays batched."""
        del session, generation_id, vector_publication, target
        document = replacement.document
        expected_id = document_id(self._workspace_id, connector_name, document.source_id)
        if document.id != expected_id or document.source != connector_name:
            raise RebuildPublicationValidationError
        self._require_snapshot_match(replacement, snapshot)
        return document.id

    async def _publish_page(
        self,
        session: AsyncSession,
        *,
        replacements: Sequence[tuple[DerivedReplacement, models.AcquisitionRecord]],
        vector_publication: str,
        target: RebuildTarget,
    ) -> None:
        """Apply one validated evidence page with bounded ORM state and set-based deletes."""
        members: list[DerivedReplacement] = []

        def append_members(replacement: DerivedReplacement, connector_name: str) -> None:
            document = replacement.document
            expected_id = document_id(self._workspace_id, connector_name, document.source_id)
            if document.id != expected_id or document.source != connector_name:
                raise RebuildPublicationValidationError
            for child in replacement.members:
                append_members(child, connector_name)
            members.append(replacement)

        for replacement, _snapshot in replacements:
            append_members(replacement, replacement.document.source)
        document_ids = [replacement.document.id for replacement in members]
        if len(document_ids) != len(set(document_ids)):
            raise RebuildPublicationValidationError
        existing = {
            row.id: row
            for row in (
                await session.execute(
                    select(models.Document).where(models.Document.id.in_(document_ids))
                )
            ).scalars()
        }
        for replacement in members:
            document = replacement.document
            stored = existing.get(document.id)
            if stored is None:
                stored = models.Document(id=document.id, workspace_id=self._workspace_id)
                session.add(stored)
            elif (
                stored.workspace_id != self._workspace_id
                or stored.publication_id == vector_publication
            ):
                raise RebuildPublicationValidationError
            apply_document(stored, document)
            stored.publication_id = vector_publication
            stored.parse_fp = replacement.parse_fingerprint
            stored.chunk_fp = target.chunk_fingerprint
            stored.embed_fp = target.embedding_fingerprint
            stored.glossary_fp = target.glossary_fingerprint
            # **Cleared, not carried.** The delete below removes this document's chunks, and
            # `chunk_relations` cascades from them — so every edge it had is gone by the end of
            # this transaction. A rebuild derives documents, chunks and glossary entries and has
            # no middleware chain to run, so it cannot put them back either. Leaving the previous
            # value would leave the document claiming an extractor's output it no longer has,
            # which is the one state `relation_fp` exists to make impossible: `NULL` is "nothing
            # has derived edges for this document", which is now the truth, and it is what puts
            # it back in the next relation repair.
            stored.relation_fp = None
        await session.flush()
        await session.execute(
            delete(models.GlossaryEntry).where(models.GlossaryEntry.document_id.in_(document_ids))
        )
        await session.execute(
            delete(models.Chunk).where(models.Chunk.document_id.in_(document_ids))
        )
        await session.flush()
        chunk_rows = [
            chunk_values(chunk, replacement.document.id, vector_publication)
            for replacement in members
            for chunk in replacement.chunks
        ]
        if chunk_rows:
            await session.execute(sqlite_insert(models.Chunk), chunk_rows)
        entry_rows: list[dict[str, Any]] = []
        alias_rows: list[dict[str, str]] = []
        for replacement in members:
            for entry in replacement.glossary:
                entry_id = glossary_entry_id(entry.chunk_id, entry.acronym, entry.expansion)
                entry_rows.append(
                    {
                        "id": entry_id,
                        "document_id": replacement.document.id,
                        "chunk_id": entry.chunk_id,
                        "acronym": entry.acronym,
                        "display": entry.display,
                        "expansion": entry.expansion,
                        "location": entry.location,
                        "form": entry.form.value,
                        "confidence": entry.confidence,
                    }
                )
                alias_rows.extend(
                    {"entry_id": entry_id, "key": alias} for alias in dict.fromkeys(entry.aliases)
                )
        if entry_rows:
            await session.execute(sqlite_insert(models.GlossaryEntry), entry_rows)
        if alias_rows:
            await session.execute(sqlite_insert(models.GlossaryAlias), alias_rows)

    @staticmethod
    def _digest_part(hasher: _DigestHasher, value: object) -> None:
        encoded = _canonical(value)
        hasher.update(len(encoded).to_bytes(8, "big"))
        hasher.update(encoded)

    async def _evidence_descriptors(
        self,
        session: AsyncSession,
        generation: models.DerivedGeneration,
    ) -> AsyncIterator[_EvidenceDescriptor]:
        """Stream the ordered evidence inventory without populating the ORM identity map."""
        rows = await session.stream(
            select(
                models.AcquisitionRecord.source_id,
                models.AcquisitionRecord.blob_ref,
                models.AcquisitionRecord.acquired_source,
                models.Blob.algo,
                models.Blob.size_bytes,
                models.Blob.stored_bytes,
                models.Blob.compression,
            )
            .join(models.Blob, models.Blob.hash == models.AcquisitionRecord.blob_ref)
            .join(
                models.DerivedGenerationSnapshot,
                models.DerivedGenerationSnapshot.run_id == models.AcquisitionRecord.run_id,
            )
            .where(
                models.DerivedGenerationSnapshot.generation_id == generation.id,
                models.AcquisitionRecord.workspace_id == self._workspace_id,
                models.AcquisitionRecord.blob_ref.is_not(None),
                models.AcquisitionRecord.acquired_source.is_not(None),
                await self._contribution_filter(session, generation.id),
            )
            .order_by(
                models.DerivedGenerationSnapshot.ordinal,
                models.AcquisitionRecord.sequence,
            )
            .execution_options(yield_per=_INVENTORY_PAGE)
        )
        sequence = 0
        async for (
            source_id,
            blob_ref,
            acquired_source,
            algo,
            size,
            stored,
            compression,
        ) in rows:
            try:
                acquired = AcquiredSource.model_validate(acquired_source)
            except ValueError as exc:
                raise RebuildPublicationValidationError from exc
            if (
                not isinstance(blob_ref, str)
                or blob_ref != acquired.content_hash
                or algo != "blake2b"
                or compression not in {"none", "gzip"}
            ):
                raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
            yield _EvidenceDescriptor(
                sequence=sequence,
                source_id=source_id,
                blob_ref=blob_ref,
                acquired_content_hash=acquired.content_hash,
                algo=algo,
                size_bytes=size,
                stored_bytes=stored,
                compression=compression,
            )
            sequence += 1

    async def _evidence_representations(
        self,
        session: AsyncSession,
        generation: models.DerivedGeneration,
    ) -> AsyncIterator[_EvidenceRepresentation]:
        """Stream one descriptor per unique representation in deterministic order."""
        rows = await session.stream(
            select(
                models.AcquisitionRecord.blob_ref,
                models.Blob.algo,
                models.Blob.size_bytes,
                models.Blob.stored_bytes,
                models.Blob.compression,
            )
            .join(models.Blob, models.Blob.hash == models.AcquisitionRecord.blob_ref)
            .join(
                models.DerivedGenerationSnapshot,
                models.DerivedGenerationSnapshot.run_id == models.AcquisitionRecord.run_id,
            )
            .where(
                models.DerivedGenerationSnapshot.generation_id == generation.id,
                models.AcquisitionRecord.workspace_id == self._workspace_id,
                models.AcquisitionRecord.blob_ref.is_not(None),
                models.AcquisitionRecord.acquired_source.is_not(None),
                await self._contribution_filter(session, generation.id),
            )
            .distinct()
            .order_by(models.AcquisitionRecord.blob_ref)
            .execution_options(yield_per=_INVENTORY_PAGE)
        )
        async for blob_ref, algo, size, stored, compression in rows:
            if (
                not isinstance(blob_ref, str)
                or algo != "blake2b"
                or compression not in {"none", "gzip"}
            ):
                raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
            yield _EvidenceRepresentation(
                blob_ref=blob_ref,
                algo=algo,
                size_bytes=size,
                stored_bytes=stored,
                compression=compression,
            )

    async def _evidence_inventory_digest(
        self,
        session: AsyncSession,
        generation: models.DerivedGeneration,
    ) -> str:
        """Incrementally bind exact ordered membership with constant resident state."""
        hasher = hashlib.sha256()
        snapshots = await self._generation_snapshot_rows(session, generation.id)
        self._digest_part(
            hasher,
            {
                "version": 2,
                "workspace_id": self._workspace_id,
                "generation_id": generation.id,
                "snapshot_run_ids": [row.run_id for row in snapshots],
                "snapshot_membership_hash": generation.snapshot_membership_hash,
                "expected_item_count": generation.expected_item_count,
            },
        )
        count = 0
        async for item in self._evidence_descriptors(session, generation):
            self._digest_part(
                hasher,
                {
                    "sequence": item.sequence,
                    "source_id": item.source_id,
                    "blob_ref": item.blob_ref,
                    "acquired_content_hash": item.acquired_content_hash,
                    "algo": item.algo,
                    "size_bytes": item.size_bytes,
                    "stored_bytes": item.stored_bytes,
                    "compression": item.compression,
                },
            )
            count += 1
        self._digest_part(hasher, {"evidence_count": count})
        if count != generation.expected_item_count:
            raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
        return hasher.hexdigest()

    async def _evidence_verification_digest(
        self,
        session: AsyncSession,
        generation: models.DerivedGeneration,
        inventory_digest: str,
        *,
        verify_content: bool,
        pins: EvidencePinInventory | None = None,
        final_probe: bool = False,
    ) -> str:
        """Incrementally bind one identity per unique representation."""
        hasher = hashlib.sha256()
        self._digest_part(
            hasher,
            {"version": 2, "inventory_digest": inventory_digest},
        )
        count = 0
        async for item in self._evidence_representations(session, generation):
            if final_probe:
                if pins is None:
                    raise AssertionError("a final evidence probe requires inode pins")
                identity = await pins.validate(
                    item.blob_ref,
                    size_bytes=item.size_bytes,
                    stored_bytes=item.stored_bytes,
                    compression=item.compression,
                )
            elif pins is not None and verify_content:
                identity = await pins.verify(
                    item.blob_ref,
                    size_bytes=item.size_bytes,
                    stored_bytes=item.stored_bytes,
                    compression=item.compression,
                )
            elif pins is not None:
                identity = await pins.pin(
                    item.blob_ref,
                    size_bytes=item.size_bytes,
                    stored_bytes=item.stored_bytes,
                    compression=item.compression,
                )
            else:
                identity = await self._blobs.evidence_identity(
                    item.blob_ref,
                    size_bytes=item.size_bytes,
                    stored_bytes=item.stored_bytes,
                    compression=item.compression,
                    verify_content=verify_content,
                )
            if identity is None:
                raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
            self._digest_part(hasher, {"blob_ref": item.blob_ref, "identity": identity})
            count += 1
        self._digest_part(hasher, {"representation_count": count})
        return hasher.hexdigest()

    async def _record_evidence_verification(self, generation_id: str) -> None:
        """Hash retained bytes without a SQLite writer, then persist one exact fence."""
        async with self._blobs.evidence_fence() as pins:
            async with self._sessions() as session:
                generation = await self._required_generation(session, generation_id)
                if generation.state not in {RebuildState.VALIDATING, RebuildState.PUBLISHED}:
                    raise RebuildPublicationValidationError
                lease_generation = generation.lease_generation
                inventory_digest = await self._evidence_inventory_digest(session, generation)
                verification_digest = await self._evidence_verification_digest(
                    session,
                    generation,
                    inventory_digest,
                    verify_content=True,
                    pins=pins,
                )
            async with self._sessions.begin() as session:
                current = await self._required_generation(session, generation_id)
                if (
                    current.state not in {RebuildState.VALIDATING, RebuildState.PUBLISHED}
                    or current.lease_generation != lease_generation
                ):
                    raise RebuildLeaseConflictError("generation lease changed during verification")
                await self._verify_complete_header(session, current)
                current_inventory = await self._evidence_inventory_digest(session, current)
                if current_inventory != inventory_digest:
                    raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
                current.evidence_inventory_digest = inventory_digest
                current.evidence_verification_digest = verification_digest
                current.evidence_verification_lease_generation = lease_generation
                current.evidence_verified_at = utcnow()
                current.updated_at = utcnow()

    @contextlib.asynccontextmanager
    async def _publication_evidence_fence(
        self, generation_id: str
    ) -> AsyncGenerator[_EvidenceFence]:
        async with self._sessions() as session:
            generation = await self._required_generation(session, generation_id)
            observed_inventory = await self._evidence_inventory_digest(session, generation)
            if (
                generation.evidence_inventory_digest is None
                or generation.evidence_verification_digest is None
                or generation.evidence_inventory_digest != observed_inventory
            ):
                needs_legacy_verification = True
            else:
                needs_legacy_verification = False
        if needs_legacy_verification:
            await self._record_evidence_verification(generation_id)
        async with self._sessions() as session:
            generation = await self._required_generation(session, generation_id)
            inventory_digest = await self._evidence_inventory_digest(session, generation)
            persisted_inventory = generation.evidence_inventory_digest
            persisted_verification = generation.evidence_verification_digest
            persisted_lease = generation.evidence_verification_lease_generation
            lease_generation = generation.lease_generation
        if (
            persisted_inventory is None
            or persisted_verification is None
            or persisted_lease != lease_generation
            or persisted_inventory != inventory_digest
        ):
            raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
        async with self._blobs.evidence_fence() as pins:
            async with self._sessions() as session:
                generation = await self._required_generation(session, generation_id)
                inventory_digest = await self._evidence_inventory_digest(session, generation)
                if inventory_digest != persisted_inventory:
                    raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
                observed = await self._evidence_verification_digest(
                    session,
                    generation,
                    inventory_digest,
                    verify_content=False,
                    pins=pins,
                )
            if observed != persisted_verification:
                raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
            # Full hashing and pin promotion above hold only one digest shard at a time. Once
            # the represented shard set is known, take that fixed (at most 256-lock) set only
            # across cheap canonical-inode probes and the atomic DB publication. Cooperating
            # BlobStore writers/GC can never invalidate an early probe before commit, while
            # unrelated shards remain live during the expensive corpus scan.
            async with pins.publication_fence():
                async with self._sessions() as session:
                    generation = await self._required_generation(session, generation_id)
                    locked_observed = await self._evidence_verification_digest(
                        session,
                        generation,
                        inventory_digest,
                        verify_content=False,
                        pins=pins,
                        final_probe=True,
                    )
                if locked_observed != persisted_verification:
                    raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
                yield _EvidenceFence(
                    inventory_digest=inventory_digest,
                    verification_digest=locked_observed,
                    lease_generation=lease_generation,
                    pins=pins,
                )

    async def _verify_complete_header(
        self,
        session: AsyncSession,
        generation: models.DerivedGeneration,
    ) -> None:
        snapshots = await self._generation_snapshot_rows(session, generation.id)
        if not snapshots:
            raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
        combined = hashlib.sha256(
            _canonical(
                [[row.run_id, row.membership_hash, row.expected_item_count] for row in snapshots]
            )
        ).hexdigest()
        legacy_single = (
            len(snapshots) == 1
            and snapshots[0].membership_hash == generation.snapshot_membership_hash
        )
        if combined != generation.snapshot_membership_hash and not legacy_single:
            raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
        snapshot_count = 0
        evidence_count = 0
        predecessors = _binding_predecessors(snapshots)
        for snapshot in snapshots:
            run = await session.get(models.AcquisitionRun, snapshot.run_id)
            if (
                run is None
                or run.workspace_id != self._workspace_id
                or run.promoted_at is None
                or run.membership_hash != snapshot.membership_hash
                or run.connector_name != snapshot.connector_name
                or run.scope_fingerprint != snapshot.scope_fingerprint
                or not await snapshot_manifest_matches(session, run.id, snapshot.membership_hash)
            ):
                raise RebuildPublicationConflictError(RebuildRefusalCode.SNAPSHOT_CHANGED)
            counts = (
                await session.execute(
                    select(
                        func.count(models.AcquisitionRecord.sequence),
                        func.count(models.AcquisitionRecord.sequence).filter(
                            models.AcquisitionRecord.blob_ref.is_not(None),
                            models.AcquisitionRecord.acquired_source.is_not(None),
                        ),
                        func.count(models.AcquisitionRecord.sequence).filter(
                            models.AcquisitionRecord.snapshot_outcome
                            == SnapshotItemOutcome.OMITTED,
                            models.AcquisitionRecord.blob_ref.is_(None),
                            models.AcquisitionRecord.acquired_source.is_(None),
                        ),
                    ).where(
                        models.AcquisitionRecord.run_id == snapshot.run_id,
                        models.AcquisitionRecord.workspace_id == self._workspace_id,
                    )
                )
            ).one()
            total, retained, omitted = (int(value) for value in counts)
            newer_run_ids = predecessors[snapshot.run_id]
            contributed = int(
                await session.scalar(
                    select(func.count(models.AcquisitionRecord.sequence)).where(
                        models.AcquisitionRecord.run_id == snapshot.run_id,
                        models.AcquisitionRecord.workspace_id == self._workspace_id,
                        models.AcquisitionRecord.blob_ref.is_not(None),
                        models.AcquisitionRecord.acquired_source.is_not(None),
                        self._contributes(
                            connector=snapshot.connector_name,
                            newer_run_ids=newer_run_ids,
                            require_live=bool(newer_run_ids),
                        ),
                    )
                )
                or 0
            )
            completeness = (
                None if run.completeness is None else SnapshotCompleteness(run.completeness)
            )
            partial_is_honest = (
                completeness is SnapshotCompleteness.PARTIAL
                and SnapshotPromotionPolicy(run.promotion_policy)
                is SnapshotPromotionPolicy.ALLOW_OMISSIONS
                and omitted == run.omission_count
                and total == retained + omitted
            )
            complete_is_honest = (
                completeness is SnapshotCompleteness.COMPLETE
                and run.omission_count == 0
                and omitted == 0
                and total == retained
            )
            if (
                total != run.discovered_count
                or retained != snapshot.expected_item_count
                or contributed != snapshot.contributed_item_count
                or contributed > retained
                or not (partial_is_honest or complete_is_honest)
            ):
                raise RebuildPublicationValidationError
            snapshot_count += total
            evidence_count += contributed
        if (
            generation.next_sequence != generation.expected_item_count
            or generation.documents_built != generation.expected_item_count
        ):
            raise RebuildPublicationValidationError
        item_count = (
            await session.execute(
                select(func.count(models.DerivedGenerationItem.sequence)).where(
                    models.DerivedGenerationItem.generation_id == generation.id
                )
            )
        ).scalar_one()
        distinct_item_sources = (
            await session.execute(
                select(
                    func.count(
                        func.distinct(
                            func.json_extract(
                                models.DerivedGenerationItem.payload, "$.document.source"
                            )
                            + "\0"
                            + func.json_extract(
                                models.DerivedGenerationItem.payload, "$.document.source_id"
                            )
                        )
                    )
                ).where(models.DerivedGenerationItem.generation_id == generation.id)
            )
        ).scalar_one()
        if (
            item_count != generation.expected_item_count
            or distinct_item_sources != item_count
            or evidence_count != item_count
            or snapshot_count < evidence_count
        ):
            raise RebuildPublicationValidationError

    async def _evidence_page(
        self,
        session: AsyncSession,
        generation: models.DerivedGeneration,
        *,
        after: int,
    ) -> list[tuple[models.DerivedGenerationItem, models.AcquisitionRecord, DerivedReplacement]]:
        items = list(
            (
                await session.execute(
                    select(models.DerivedGenerationItem)
                    .where(
                        models.DerivedGenerationItem.generation_id == generation.id,
                        models.DerivedGenerationItem.sequence > after,
                    )
                    .order_by(models.DerivedGenerationItem.sequence)
                    .limit(self._validation_page)
                )
            ).scalars()
        )
        replacements: list[DerivedReplacement] = []
        documents: list[Document] = []
        for item in items:
            try:
                replacement = _REPLACEMENT.validate_python(item.payload)
            except ValueError as exc:
                raise RebuildPublicationValidationError from exc
            replacements.append(replacement)
            documents.append(replacement.document)
        # One bounded join per page rather than one round trip per document: the page is
        # already capped at `self._validation_page`, so the `IN` predicates below stay bounded by
        # same constant regardless of how large the generation is.
        by_key: dict[tuple[str, str], models.AcquisitionRecord] = {}
        if documents:
            contributing = await self._contribution_filter(session, generation.id)
            rows = await session.execute(
                select(models.AcquisitionRecord, models.DerivedGenerationSnapshot.connector_name)
                .join(
                    models.DerivedGenerationSnapshot,
                    models.DerivedGenerationSnapshot.run_id == models.AcquisitionRecord.run_id,
                )
                .where(
                    models.DerivedGenerationSnapshot.generation_id == generation.id,
                    models.AcquisitionRecord.workspace_id == self._workspace_id,
                    models.AcquisitionRecord.source_id.in_(
                        {document.source_id for document in documents}
                    ),
                    models.AcquisitionRecord.blob_ref.is_not(None),
                    models.AcquisitionRecord.acquired_source.is_not(None),
                    # Resolving a staged document back to its evidence has to apply the same
                    # ownership rule the plan did, or a document named by two bound runs would
                    # read here as two candidate records and be refused as corruption.
                    contributing,
                )
            )
            for record, connector_name in rows:
                key = (connector_name, record.source_id)
                if key in by_key:
                    raise RebuildPublicationValidationError
                by_key[key] = record
        snapshots: list[models.AcquisitionRecord] = []
        for document in documents:
            snapshot = by_key.get((document.source, document.source_id))
            if snapshot is None:
                raise RebuildPublicationValidationError
            snapshots.append(snapshot)
        expected = list(range(after + 1, after + 1 + len(items)))
        if (
            not items
            or [item.sequence for item in items] != expected
            or len(snapshots) != len(items)
        ):
            raise RebuildPublicationValidationError
        return list(zip(items, snapshots, replacements, strict=True))

    def _validate_replacement(
        self,
        row: models.DerivedGenerationItem,
        snapshot: models.AcquisitionRecord,
        replacement: DerivedReplacement,
    ) -> None:
        self._validate_staged_replacement(row, replacement)
        try:
            self._require_snapshot_match(replacement, snapshot)
        except RebuildPublicationValidationError:
            raise
        except (RuntimeError, ValueError) as exc:
            raise RebuildPublicationValidationError from exc

    @staticmethod
    def _validate_staged_replacement(
        row: models.DerivedGenerationItem, replacement: DerivedReplacement
    ) -> None:
        """Verify immutable staged evidence before replay or validation trusts its chunks."""
        digest = hashlib.sha256(_canonical(row.payload)).hexdigest()
        if digest != row.payload_digest:
            raise RebuildPublicationValidationError
        try:
            replacement.validate_identity()
        except RebuildPublicationValidationError:
            raise
        except (RuntimeError, ValueError) as exc:
            raise RebuildPublicationValidationError from exc

    @staticmethod
    def _require_snapshot_match(
        replacement: DerivedReplacement, snapshot: models.AcquisitionRecord
    ) -> None:
        document = replacement.document
        acquired = (
            None
            if snapshot.acquired_source is None
            else AcquiredSource.model_validate(snapshot.acquired_source)
        )
        source = AcquisitionSource.model_validate(snapshot.source_record)
        expected_version = snapshot.fetched_version_token or source.version_token
        if (
            acquired is None
            or snapshot.blob_ref is None
            or document.source_id != snapshot.source_id
            or document.source_id != acquired.source_id
            or document.original_ref != snapshot.blob_ref
            or document.content_hash != acquired.content_hash
            or document.uri != acquired.uri
            or document.media_type != acquired.media_type
            or document.version_token != expected_version
        ):
            raise RebuildPublicationValidationError

    @staticmethod
    def _temporary_cost(
        replacement: DerivedReplacement, target: RebuildTarget, payload_bytes: int
    ) -> int:
        try:
            identity = json.loads(target.embedding_fingerprint)
            dimension = identity["dimension"]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("target embedding fingerprint has no dimension") from exc
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("target embedding fingerprint has an invalid dimension")
        chunks = replacement.flattened_chunks()
        vector_bytes = len(chunks) * dimension * 4
        text_bytes = sum(
            len(chunk.text.encode()) + len(chunk.embed_text.encode()) for chunk in chunks
        )
        # SQLite payload + WAL, Lance vector + version, and FTS token/index amplification.
        return payload_bytes * 2 + vector_bytes * 3 + text_bytes * 2

    @staticmethod
    def _require_lease(
        generation: models.DerivedGeneration,
        owner: str,
        lease_generation: int,
        now: datetime,
    ) -> None:
        if (
            generation.lease_owner != owner
            or generation.lease_generation != lease_generation
            or generation.lease_expires_at is None
            or generation.lease_expires_at <= now
        ):
            raise RebuildLeaseConflictError("generation lease changed or expired")

    async def cancel_generation(
        self,
        generation_id: str,
        *,
        owner: str,
        lease_generation: int,
        now: datetime,
    ) -> RebuildCheckpoint:
        async with self._sessions.begin() as session:
            generation = await self._required_generation(session, generation_id)
            if generation.state is RebuildState.PUBLISHED:
                return _checkpoint(generation)
            self._require_lease(generation, owner, lease_generation, now)
            generation.state = RebuildState.CANCELED
            generation.lease_owner = None
            generation.lease_expires_at = None
            generation.updated_at = now
            return _checkpoint(generation)

    async def fail_generation(
        self,
        generation_id: str,
        code: RebuildRefusalCode,
        *,
        owner: str,
        lease_generation: int,
        now: datetime,
    ) -> RebuildCheckpoint:
        async with self._sessions.begin() as session:
            generation = await self._required_generation(session, generation_id)
            self._require_lease(generation, owner, lease_generation, now)
            generation.state = RebuildState.FAILED
            generation.diagnostic_code = code.value
            generation.diagnostic_count = 1
            generation.lease_owner = None
            generation.lease_expires_at = None
            generation.updated_at = now
            return _checkpoint(generation)

    async def release_generation(
        self,
        generation_id: str,
        code: RebuildRefusalCode,
        *,
        owner: str,
        lease_generation: int,
        now: datetime,
    ) -> RebuildCheckpoint:
        """Record why this attempt stopped and drop the lease, leaving the state as it was.

        Every other settlement here is forward-only into a terminal state. This one deliberately
        is not: the generation stays `building` or `validating`, which is what makes the next
        `claim_generation` a takeover rather than a refusal, and what keeps the committed prefix
        worth something after a failure that had nothing to do with it.

        `diagnostic_count` accumulates instead of being set to one. A storage failure that
        happens once is contention; the same one on the fourth attempt is a machine that needs
        an operator, and the count is how that becomes visible without a log.
        """
        async with self._sessions.begin() as session:
            generation = await self._required_generation(session, generation_id)
            self._require_lease(generation, owner, lease_generation, now)
            generation.diagnostic_code = code.value
            generation.diagnostic_count += 1
            generation.lease_owner = None
            generation.lease_expires_at = None
            generation.updated_at = now
            return _checkpoint(generation)

    async def record_storage_diagnostic(
        self,
        generation_id: str,
        diagnostic: RebuildStorageDiagnostic,
        *,
        owner: str,
        lease_generation: int,
        now: datetime,
    ) -> None:
        """Store one safe failure record while preserving the owned generation and progress."""
        async with self._sessions.begin() as session:
            generation = await self._required_generation(session, generation_id)
            self._require_lease(generation, owner, lease_generation, now)
            generation.diagnostic_code = RebuildRefusalCode.STORAGE_FAILED.value
            generation.storage_diagnostic = diagnostic.model_dump(mode="json")
            # This is observability, not content progress.  `last_progress_at` must remain the
            # last committed replay/validation/staging boundary, even while a retry is active.
            generation.updated_at = now

    async def _required_generation(
        self, session: AsyncSession, generation_id: str
    ) -> models.DerivedGeneration:
        row = await session.get(models.DerivedGeneration, generation_id)
        if row is None or row.workspace_id != self._workspace_id:
            raise KeyError(generation_id)
        return row


__all__ = [
    "BlobInventory",
    "GenerationVectorInventory",
    "RebuildLeaseConflictError",
    "RebuildTerminalGenerationError",
    "SqliteRebuildStore",
]
