"""The relational half of storage: :class:`SqliteDocStore`.

SQLite is authoritative. The lexical index and the vector store are derived from it, which is
what gives the two-store consistency problem a single answer — rebuild the derived side —
rather than a reconciliation nobody can adjudicate.

**One class, six protocols.** ``DocStore`` is documents, chunks, lexical search and sync
state; the organization surfaces — collections, tags, versions, the trash, chunk relations —
arrive as protocols of their own and are implemented by the mixins in the sibling modules.
They share :class:`~manicule.storage.scoped.WorkspaceScoped`, so there is one constructor, one
session factory and one workspace however many contracts this class satisfies. Splitting the
protocols and joining the implementation is deliberate in both directions: a caller declares
the narrow surface it needs, and a tenancy check exists once.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

from pydantic import TypeAdapter
from sqlalchemy import (
    String,
    and_,
    bindparam,
    delete,
    func,
    insert,
    literal,
    or_,
    select,
    tuple_,
    type_coerce,
    update,
)
from sqlalchemy import text as sql
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from manicule.core.content import Commit, Document, DocumentRevision, DocumentStatus
from manicule.core.embedding import EmbedFingerprint, IndexFingerprints
from manicule.core.errors import DerivedResetFenceLostError
from manicule.core.fingerprints import ChunkFingerprint
from manicule.core.ids import vector_id
from manicule.core.mail_ids import MAIL_MESSAGE_ID_KEY, message_id_of
from manicule.core.provenance import PROVENANCE_KEY
from manicule.core.retrieval import Candidate, Filter
from manicule.core.sources import SourceId, Watermark
from manicule.storage import models
from manicule.storage.acquisition import AcquisitionJournalMixin
from manicule.storage.engine import admitted_writer
from manicule.storage.fts import (
    MAX_ROWID_CHUNKS,
    MAX_ROWID_DOCUMENTS,
    SCOPE_PROBE_LIMIT,
    SCOPE_PROBE_SQL,
    SCOPED_ROWIDS_SQL,
    SEARCH_SQL,
    SEARCH_SQL_DOCUMENT_FIRST,
    SEARCH_SQL_RANKED,
    SEARCH_SQL_SCOPED,
    LexicalPlan,
    choose_lexical_plan,
    escape_match_query,
    match_terms,
    needs_scope_probe,
    needs_workspace_share,
)
from manicule.storage.glossary import GlossaryMixin
from manicule.storage.history import TrashMixin, VersionsMixin
from manicule.storage.organization import CollectionsMixin, TagsMixin
from manicule.storage.readers import ReadersMixin, access_for, readable_sql
from manicule.storage.reconciliation import ReconciliationJournalMixin
from manicule.storage.relations import RelationsMixin
from manicule.storage.rows import apply_document, chunk_values, to_chunk, to_document
from manicule.storage.scoped import (
    DEFAULT_WORKSPACE,
    CrossWorkspaceCollisionError,
    WorkspaceScoped,
    after_lookup,
)
from manicule.storage.source_lifecycle import SourceLifecycleMixin
from manicule.storage.types import UtcDateTime, next_observation, utcnow

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Collection, Generator, Mapping, Sequence
    from datetime import datetime

    from sqlalchemy import CursorResult
    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.sql.elements import ColumnElement, TextClause

    from manicule.core.acquisition import AcquisitionFence
    from manicule.core.content import Chunk
    from manicule.core.glossary import GlossaryEntry

_WATERMARK: TypeAdapter[Watermark] = TypeAdapter(Watermark)

_VECTOR_TOMBSTONE_BATCH: Final = 100
"""Rows per cleanup-evidence insert, safely below SQLite's legacy 999-variable limit.

Each row binds five values. Keeping the writes in the caller's existing transaction preserves
atomic publication while bounding both the SQL statement and the temporary parameter list.
"""


def _cross_workspace(document_id: str, holder: str, asked: str) -> str:
    """Why an id that resolves to a row is still not this workspace's to touch.

    One wording for the two writes that refuse it, so a caller cannot learn the message from the
    guarded write and fail to recognize it from the unguarded one.
    """
    return (
        f"document id {document_id!r} belongs to workspace {holder!r}, not {asked!r}. Ids from "
        f"manicule.core.ids.document_id include the workspace, so this id was built some other "
        f"way."
    )


def _glossary_is_not(fingerprint: str) -> ColumnElement[bool]:
    """Documents whose glossary lineage is not ``fingerprint``, ``NULL`` included.

    One function because :meth:`~SqliteDocStore.select_documents` finds these documents and
    :meth:`~SqliteDocStore.count_documents` counts them, and a diagnostic that reported a number
    the repair then did not act on would be worse than reporting nothing. ``NULL`` has to be
    written in explicitly: SQL three-valued logic makes ``glossary_fp != 'x'`` unknown rather
    than true for a ``NULL``, so the plain inequality silently excludes every document indexed
    before the column existed — which is the whole population the first release has to repair.
    """
    return (models.Document.glossary_fp.is_(None)) | (models.Document.glossary_fp != fingerprint)


def _relation_is_not(fingerprint: str) -> ColumnElement[bool]:
    """Documents whose relation lineage is not ``fingerprint``, ``NULL`` included.

    :func:`_glossary_is_not` one stage over, and the ``NULL`` clause matters more here rather
    than less: until something has scanned a document its relation lineage is ``NULL``, so on
    the run that first configures an extractor the ``NULL`` half **is** the corpus. A plain
    inequality would select nothing at all and report a backfill that had finished before it
    started.
    """
    return (models.Document.relation_fp.is_(None)) | (models.Document.relation_fp != fingerprint)


def _parse_is_not_current(current: Collection[str]) -> ColumnElement[bool]:
    """Documents whose parse lineage is not one of ``current``, ``NULL`` included.

    Shared by the selection and its count so a plan and the run it plans cannot disagree about
    what stale means. An empty ``current`` selects everything, which is the ``notin_`` of an
    empty list.
    """
    return (models.Document.parse_fp.is_(None)) | (models.Document.parse_fp.notin_(list(current)))


LISTABLE_FILTER_FIELDS: Final = frozenset(
    {
        "workspace_ids",
        "sources",
        "document_ids",
        "media_types",
        "updated_after",
        "updated_before",
        "readers",
    }
)
""":class:`~manicule.core.retrieval.Filter` fields :meth:`SqliteDocStore.list_documents` honors.

Document-level fields only. ``kinds`` and ``langs`` are properties of a chunk and have no
meaning in a list of documents; ``collection_ids`` and ``tag_ids`` need join tables this query
does not touch. All four are refused rather than ignored, for the same reason
:func:`~manicule.storage.vectors.predicate_for` refuses: a dropped restriction returns rows the
filter was written to exclude, and the listing still looks like it worked.
"""

SEARCHABLE_FILTER_FIELDS: Final = LISTABLE_FILTER_FIELDS | {"kinds", "langs"}
""":class:`~manicule.core.retrieval.Filter` fields :meth:`SqliteDocStore.search_lexical` honors.

The lexical leg is one statement against the authoritative store, so it applies the whole
filter inline, before ``LIMIT`` (``docs/retrieval.md`` §3.3). Only ``collection_ids`` and
``tag_ids`` remain, and those are resolved into ``document_ids`` before either store is
reached.
"""


@dataclass
class _LexicalReuse:
    """One request's raw lexical leg, before merging with either dense ranking."""

    store: SqliteDocStore
    match: str
    key: tuple[Filter | None, int, int, object, int] | None = None
    candidates: tuple[Candidate, ...] = ()


_lexical_reuse: ContextVar[_LexicalReuse | None] = ContextVar("lexical_reuse", default=None)


class SqliteDocStore(
    SourceLifecycleMixin,
    AcquisitionJournalMixin,
    ReconciliationJournalMixin,
    CollectionsMixin,
    TagsMixin,
    VersionsMixin,
    TrashMixin,
    RelationsMixin,
    GlossaryMixin,
    ReadersMixin,
    WorkspaceScoped,
):
    """Every relational protocol manicule has, over SQLite.

    Bound to one workspace. Every read and write carries that scope, so tenancy is a property
    of the handle rather than a parameter each call site has to remember.

    Satisfies :class:`~manicule.core.protocols.DocStore`,
    :class:`~manicule.core.protocols.CollectionStore`,
    :class:`~manicule.core.protocols.TagStore`,
    :class:`~manicule.core.protocols.VersionStore`,
    :class:`~manicule.core.protocols.TrashStore`,
    :class:`~manicule.core.protocols.ChunkRelationStore` and
    :class:`~manicule.retrieval.ports.GlossarySource`.
    """

    _share_cache: tuple[float, float | None] | None = None
    """When this workspace's share of the installation's documents was read, and what it was."""

    # --- documents ------------------------------------------------------------------------

    async def get_document(self, document_id: str) -> Document | None:
        """One live document of this workspace, carrying its reader gates.

        Takes no reader set, as it takes no workspace: the gates come back on the document, and
        the caller that knows who is asking checks them (:func:`~manicule.core.readers.admits`).
        """
        async with self._sessions() as session:
            row = await self._live_document(session, document_id)
            if row is None:
                return None
            access = await access_for(session, self._workspace_id, [row])
            return to_document(row, access=access[row.id])

    async def find_document(self, source: str, source_id: SourceId) -> Document | None:
        """Look a document up by where it came from.

        Identity is ``(workspace, source, source_id)`` — never the URI, which is display data
        a source is free to change.
        """
        async with self._sessions() as session:
            row = (
                await session.execute(
                    select(models.Document).where(
                        models.Document.workspace_id == self._workspace_id,
                        models.Document.source == source,
                        models.Document.source_id == source_id,
                        models.Document.deleted_at.is_(None),
                    )
                )
            ).scalar_one_or_none()
            return None if row is None else to_document(row)

    async def container_members(self, container_id: str) -> Sequence[Document]:
        """Every live document currently owned by one container, in ``source_id`` order.

        Ordered so that a container re-expanded twice retires its absent members in the same
        order both times, which is what makes the run report comparable rather than merely
        correct. ``ix_documents_container_id`` covers the predicate.
        """
        async with self._sessions() as session:
            rows = (
                await session.execute(
                    select(models.Document)
                    .where(
                        models.Document.workspace_id == self._workspace_id,
                        models.Document.container_id == container_id,
                        models.Document.deleted_at.is_(None),
                    )
                    .order_by(models.Document.source_id)
                )
            ).scalars()
            return [to_document(row) for row in rows]

    async def find_documents_by_uri(self, uri: str) -> Sequence[Document]:
        """Live documents of this workspace whose URI is exactly ``uri``.

        The counterpart to :meth:`find_document`, and the docstring there is the reason this
        one returns a sequence: the URI is display data a source is free to change, so nothing
        makes it unique. Two connectors mirroring one page, or a source reissuing a path, both
        produce several rows here — and picking one would be picking whichever the database
        listed first.

        Ordered by ``source`` then ``source_id`` so an ambiguous answer is reported the same
        way twice. Unordered, a caller comparing two identical requests would see them differ.

        ``ix_documents_workspace_id_uri`` covers this predicate.
        """
        async with self._sessions() as session:
            rows = (
                await session.execute(
                    select(models.Document)
                    .where(
                        models.Document.workspace_id == self._workspace_id,
                        models.Document.uri == uri,
                        models.Document.deleted_at.is_(None),
                    )
                    .order_by(models.Document.source, models.Document.source_id)
                )
            ).scalars()
            return [to_document(row) for row in rows]

    async def dependent_documents(
        self, source: str, source_ids: Collection[SourceId]
    ) -> Sequence[Document]:
        """Live parent documents whose rendered content includes one of ``source_ids``."""
        targets = tuple(sorted(set(source_ids)))
        if not targets:
            return ()
        async with self._sessions() as session:
            rows = (
                await session.execute(
                    select(models.Document)
                    .distinct()
                    .join(
                        models.SourceDependency,
                        models.SourceDependency.parent_document_id == models.Document.id,
                    )
                    .where(
                        models.Document.workspace_id == self._workspace_id,
                        models.Document.source == source,
                        models.Document.deleted_at.is_(None),
                        models.SourceDependency.workspace_id == self._workspace_id,
                        models.SourceDependency.source == source,
                        models.SourceDependency.target_source_id.in_(targets),
                    )
                    .order_by(models.Document.source_id, models.Document.id)
                )
            ).scalars()
            return tuple(to_document(row) for row in rows)

    async def deleted_dependency_targets(self, source: str, *, limit: int) -> Sequence[SourceId]:
        """Dependency targets removed by reconciliation but still named by a live parent."""
        if limit < 1:
            return ()
        target = models.Document.__table__.alias("dependency_target")
        parent = models.Document.__table__.alias("dependency_parent")
        async with self._sessions() as session:
            rows = await session.execute(
                select(models.SourceDependency.target_source_id)
                .select_from(models.SourceDependency)
                .join(
                    parent,
                    and_(
                        parent.c.workspace_id == models.SourceDependency.workspace_id,
                        parent.c.id == models.SourceDependency.parent_document_id,
                        parent.c.deleted_at.is_(None),
                    ),
                )
                .join(
                    target,
                    and_(
                        target.c.workspace_id == models.SourceDependency.workspace_id,
                        target.c.source == models.SourceDependency.source,
                        target.c.source_id == models.SourceDependency.target_source_id,
                        target.c.deleted_at.is_not(None),
                    ),
                )
                .where(
                    models.SourceDependency.workspace_id == self._workspace_id,
                    models.SourceDependency.source == source,
                )
                .distinct()
                .order_by(models.SourceDependency.target_source_id)
                .limit(limit)
            )
            return tuple(rows.scalars())

    @admitted_writer
    async def upsert_document(self, document: Document) -> Document:
        async with self._sessions.begin() as session:
            return await self._write_document(session, document)

    @admitted_writer
    async def commit_document(self, document: Document, *, expected: DocumentRevision) -> Commit:
        """Replace a document's row, but only while it still reads as ``expected``.

        **The compare and the swap are one transaction, and the compare is itself a write.**
        The first statement is a conditional ``UPDATE`` whose ``WHERE`` clause is the expected
        revision; its row count is the answer. Doing it that way rather than reading the row and
        branching on it is what makes this a compare-and-swap rather than a check followed by a
        hopeful write: a ``SELECT`` takes no lock, so a concurrent writer can land between the
        read and the write, and the guard would then pass on a document that had already moved.
        The ``UPDATE`` takes SQLite's write lock at the moment it runs, so everything after it in
        this transaction — including the source-record comparison, which lives in a JSON column
        and cannot be a ``WHERE`` clause — is protected by that lock rather than racing it.

        The touched column is ``updated_at``, which the guard would move anyway on the write it
        is guarding. There is no separate lock column and no revision counter, so this needs no
        migration and cannot drift out of step with the fields it compares.
        """
        async with self._sessions.begin() as session:
            matched = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.Document)
                    .where(
                        models.Document.id == document.id,
                        models.Document.workspace_id == self._workspace_id,
                        models.Document.deleted_at.is_(None),
                        models.Document.publication_id == expected.publication_id,
                        models.Document.content_hash == expected.content_hash,
                        # Three of these are nullable, and in SQL `column = NULL` is never
                        # true — not even of a `NULL`. Written out it would miss on every
                        # document with no version token, which is most of a corpus, and the
                        # symptom would be a sweep reporting the whole index superseded by
                        # nobody. `==` is nonetheless right here: SQLAlchemy renders
                        # `column == None` as `column IS NULL`, checked by compiling it and
                        # pinned by `test_the_stores_guard_reads_an_absent_field_as_absent`.
                        models.Document.version_token == expected.version_token,
                        models.Document.original_ref == expected.original_ref,
                        models.Document.parse_fp == expected.parse_fp,
                    )
                    .values(updated_at=utcnow()),
                ),
            )
            row = await session.get(models.Document, document.id)
            if row is not None and row.workspace_id != self._workspace_id:
                # Before the row is read out, and not only on the path that writes. The
                # ``UPDATE`` above is workspace-scoped, so an id belonging to another tenant
                # misses it — and reporting that as an ordinary supersession would answer a
                # caller in this workspace with another workspace's document attached. It is the
                # same programming error :meth:`upsert_document` has always refused, and it gets
                # the same refusal rather than a plausible-looking result.
                raise CrossWorkspaceCollisionError(
                    _cross_workspace(document.id, row.workspace_id, self._workspace_id)
                )
            stored = None if row is None else to_document(row)
            if matched.rowcount != 1:
                return Commit(committed=False, stored=stored)
            if stored is not None and stored.provenance != expected.source_record:
                # The half of the revision that is not a column. Compared here, under the write
                # lock the `UPDATE` above just took, because a source record can be corrected
                # over bytes that never moved — same hash, same token, same retained ref — and a
                # guard that only looked at columns would let a stale snapshot write that
                # correction away.
                return Commit(committed=False, stored=stored)
            return Commit(committed=True, stored=await self._write_document(session, document))

    @admitted_writer
    async def fenced_publish_record(
        self,
        fence: AcquisitionFence,
        document: Document,
        *,
        expected: DocumentRevision | None,
    ) -> Commit:
        """Publish one document row under the run fence and optional revision CAS."""
        async with self._sessions.begin() as session:
            await self._fence_acquisition_mutation(session, fence)
            _, refused = await self._publication_target(session, document, expected)
            if refused is not None:
                return refused
            stored = await self._write_document(session, document)
            return Commit(committed=True, stored=stored)

    async def _fence_derived_reset(
        self, session: AsyncSession, expected_reset_epoch: int | None
    ) -> None:
        """Take SQLite's write lock while proving this publisher predates no reset."""
        if expected_reset_epoch is None:
            return
        result = cast(
            "CursorResult[Any]",
            await session.execute(
                update(models.Workspace)
                .where(
                    models.Workspace.id == self._workspace_id,
                    models.Workspace.derived_reset_epoch == expected_reset_epoch,
                )
                .values(derived_reset_epoch=models.Workspace.derived_reset_epoch)
            ),
        )
        if not result.rowcount:
            raise DerivedResetFenceLostError(
                "the workspace was reset after this derived writer was assembled; "
                "discard the stale writer and retry with a fresh runtime handle"
            )

    async def assert_derived_reset_epoch(self, expected_reset_epoch: int) -> None:
        """Refuse a stale pipeline before it can perform its first source or document write."""
        async with self._sessions() as session:
            actual = await session.scalar(
                select(models.Workspace.derived_reset_epoch).where(
                    models.Workspace.id == self._workspace_id
                )
            )
        if actual != expected_reset_epoch:
            raise DerivedResetFenceLostError(
                "the workspace was reset after this derived writer was assembled; "
                "discard the stale writer and retry with a fresh runtime handle"
            )

    @admitted_writer
    async def stage_vectors(
        self,
        publication_id: str,
        chunks: Sequence[Chunk],
        *,
        expected_reset_epoch: int | None = None,
    ) -> None:
        """Write cleanup records before a publication's vectors can exist."""
        if not chunks:
            return
        async with self._sessions.begin() as session:
            await self._fence_derived_reset(session, expected_reset_epoch)
            await self._stage_vectors_in(session, publication_id, chunks)

    @admitted_writer
    async def fenced_stage_vectors(
        self,
        fence: AcquisitionFence,
        publication_id: str,
        chunks: Sequence[Chunk],
        *,
        expected_reset_epoch: int | None = None,
    ) -> None:
        """Stage cleanup evidence in the same transaction that validates ownership."""
        async with self._sessions.begin() as session:
            await self._fence_derived_reset(session, expected_reset_epoch)
            await self._fence_acquisition_mutation(session, fence)
            await self._stage_vectors_in(session, publication_id, chunks)

    async def _stage_vectors_in(
        self, session: AsyncSession, publication_id: str, chunks: Sequence[Chunk]
    ) -> None:
        if not chunks:
            return
        state = await session.get(models.IndexState, self._workspace_id)
        namespace = "workspace" if state is None else state.vector_namespace
        vector_table = None if state is None else state.vector_table
        deleted_at = utcnow()
        for start in range(0, len(chunks), _VECTOR_TOMBSTONE_BATCH):
            page = chunks[start : start + _VECTOR_TOMBSTONE_BATCH]
            await session.execute(
                sqlite_insert(models.VectorTombstone).on_conflict_do_nothing(
                    index_elements=[models.VectorTombstone.chunk_id]
                ),
                [
                    {
                        "chunk_id": vector_id(publication_id, chunk.id),
                        "workspace_id": self._workspace_id,
                        "vector_namespace": namespace,
                        "vector_table": vector_table,
                        "deleted_at": deleted_at,
                    }
                    for chunk in page
                ],
            )

    @admitted_writer
    async def publish_document(
        self,
        document: Document,
        chunks: Sequence[Chunk],
        *,
        expected: DocumentRevision | None,
        chunk_fp: str | None,
        embed_fp: str | None,
        parse_fp: str | None,
        glossary_entries: Sequence[GlossaryEntry] | None,
        glossary_fp: str | None,
        original_omitted_reason: str | None,
        source_dependencies: Sequence[SourceId] | None = None,
        expected_reset_epoch: int | None = None,
    ) -> Commit:
        """Flip the active publication and every relational derivative in one transaction."""
        async with self._sessions.begin() as session:
            await self._fence_derived_reset(session, expected_reset_epoch)
            return await self._publish_document_in(
                session,
                document,
                chunks,
                expected=expected,
                chunk_fp=chunk_fp,
                embed_fp=embed_fp,
                parse_fp=parse_fp,
                glossary_entries=glossary_entries,
                glossary_fp=glossary_fp,
                original_omitted_reason=original_omitted_reason,
                source_dependencies=source_dependencies,
            )

    @admitted_writer
    async def fenced_publish_document(
        self,
        fence: AcquisitionFence,
        document: Document,
        chunks: Sequence[Chunk],
        *,
        expected: DocumentRevision | None,
        chunk_fp: str | None,
        embed_fp: str | None,
        parse_fp: str | None,
        glossary_entries: Sequence[GlossaryEntry] | None,
        glossary_fp: str | None,
        original_omitted_reason: str | None,
        source_dependencies: Sequence[SourceId] | None = None,
        expected_reset_epoch: int | None = None,
    ) -> Commit:
        async with self._sessions.begin() as session:
            await self._fence_derived_reset(session, expected_reset_epoch)
            await self._fence_acquisition_mutation(session, fence)
            committed = await self._publish_document_in(
                session,
                document,
                chunks,
                expected=expected,
                chunk_fp=chunk_fp,
                embed_fp=embed_fp,
                parse_fp=parse_fp,
                glossary_entries=glossary_entries,
                glossary_fp=glossary_fp,
                original_omitted_reason=original_omitted_reason,
                source_dependencies=source_dependencies,
            )
            await self._refresh_acquisition_fence(session, fence)
            return committed

    async def _publish_document_in(
        self,
        session: AsyncSession,
        document: Document,
        chunks: Sequence[Chunk],
        *,
        expected: DocumentRevision | None,
        chunk_fp: str | None,
        embed_fp: str | None,
        parse_fp: str | None,
        glossary_entries: Sequence[GlossaryEntry] | None,
        glossary_fp: str | None,
        original_omitted_reason: str | None,
        source_dependencies: Sequence[SourceId] | None,
    ) -> Commit:
        row, refused = await self._publication_target(session, document, expected)
        if refused is not None:
            return refused
        await self._write_document(session, document)
        row = await session.get(models.Document, document.id)
        if row is None:  # pragma: no cover - _write_document creates or returns this row
            msg = f"document {document.id!r} vanished inside its publication transaction"
            raise RuntimeError(msg)
        row.original_omitted_reason = original_omitted_reason
        if source_dependencies is not None:
            await self._replace_source_dependencies(session, document, source_dependencies)
        await session.execute(delete(models.Chunk).where(models.Chunk.document_id == document.id))
        await session.flush()
        if chunks:
            # **One statement, not one per chunk.** `session.add` in a loop cannot batch here:
            # `Chunk.seq` is a server-generated INTEGER PRIMARY KEY, so the unit of work needs
            # the generated keys back in parameter order and asks for RETURNING, and the SQLite
            # dialect declares no insertmanyvalues sentinel — so it emits one INSERT per row.
            # Measured at fifty chunks: fifty statements, each with RETURNING, against one for
            # the Core insert. A document of fifty chunks was fifty round trips inside the
            # publication transaction, on every document of every ingest.
            #
            # Nothing here reads `seq` afterwards. The FTS index is external-content over this
            # table and is maintained by the triggers, which fire per row either way.
            await session.execute(
                insert(models.Chunk),
                [chunk_values(chunk, document.id, document.publication_id) for chunk in chunks],
            )
        await session.flush()
        if chunks:
            for start in range(0, len(chunks), _VECTOR_TOMBSTONE_BATCH):
                page = chunks[start : start + _VECTOR_TOMBSTONE_BATCH]
                await self._clear_tombstones_in(
                    session, [vector_id(document.publication_id, chunk.id) for chunk in page]
                )
        if glossary_entries is not None:
            await self._replace_entries(session, document.id, glossary_entries)
        if glossary_fp is not None:
            row.glossary_fp = glossary_fp
        row.chunk_fp = chunk_fp
        row.embed_fp = embed_fp
        row.parse_fp = parse_fp
        # **Cleared here, stamped later, and the gap between the two is the point.** This
        # publication replaces the document's chunks, and `chunk_relations` cascades from them —
        # so the edges an extractor derived are gone the moment this commits, while the hooks
        # that would rebuild them run afterwards, in `after_store`. Carrying the previous value
        # through would leave a window in which the document claims edges it no longer has, and
        # anything that ended the run inside that window — a failing hook, a killed process —
        # would leave the claim standing for ever, because the repair selects on this column and
        # the old value can equal the current one. `NULL` is the fail-safe direction: the worst
        # a cleared lineage costs is one document rescanned that did not need it.
        row.relation_fp = None
        await session.flush()
        return Commit(committed=True, stored=to_document(row))

    async def _replace_source_dependencies(
        self, session: AsyncSession, document: Document, targets: Sequence[SourceId]
    ) -> None:
        """Replace a page's include edges within the document's publication transaction.

        ``source`` is in the predicate for the *index*, not for the result. The primary key is
        ``(workspace_id, source, parent_document_id, target_source_id)`` and the table is
        ``WITHOUT ROWID``, so naming the first two columns and skipping the second breaks the
        prefix: the only usable seek left is ``workspace_id``, and the query plan says so —

            SEARCH source_dependencies USING COVERING INDEX
                ix_source_dependencies_target (workspace_id=?)

        which is every dependency row in the workspace, scanned once per document published.
        Over a space where a third of the pages carry an include that is quadratic in the size
        of the run. With ``source`` present the plan seeks the key directly:

            SEARCH source_dependencies USING PRIMARY KEY
                (workspace_id=? AND source=? AND parent_document_id=?)

        It cannot change *which* rows go: ``documents.id`` is a primary key in its own right, so
        a parent document has exactly one source and every row already carries it.
        """
        await session.execute(
            delete(models.SourceDependency).where(
                models.SourceDependency.workspace_id == self._workspace_id,
                models.SourceDependency.source == document.source,
                models.SourceDependency.parent_document_id == document.id,
            )
        )
        for target in dict.fromkeys(item for item in targets if item):
            session.add(
                models.SourceDependency(
                    workspace_id=self._workspace_id,
                    source=document.source,
                    parent_document_id=document.id,
                    target_source_id=target,
                )
            )

    @admitted_writer
    async def publish_failure(
        self,
        document: Document,
        *,
        expected: DocumentRevision | None,
        original_omitted_reason: str | None,
        expected_reset_epoch: int | None = None,
    ) -> Commit:
        """Publish a failed row and retention outcome as one guarded transaction."""
        async with self._sessions.begin() as session:
            await self._fence_derived_reset(session, expected_reset_epoch)
            return await self._publish_failure_in(
                session,
                document,
                expected=expected,
                original_omitted_reason=original_omitted_reason,
            )

    @admitted_writer
    async def fenced_publish_failure(
        self,
        fence: AcquisitionFence,
        document: Document,
        *,
        expected: DocumentRevision | None,
        original_omitted_reason: str | None,
        expected_reset_epoch: int | None = None,
    ) -> Commit:
        async with self._sessions.begin() as session:
            await self._fence_derived_reset(session, expected_reset_epoch)
            await self._fence_acquisition_mutation(session, fence)
            return await self._publish_failure_in(
                session,
                document,
                expected=expected,
                original_omitted_reason=original_omitted_reason,
            )

    async def _publish_failure_in(
        self,
        session: AsyncSession,
        document: Document,
        *,
        expected: DocumentRevision | None,
        original_omitted_reason: str | None,
    ) -> Commit:
        _, refused = await self._publication_target(session, document, expected)
        if refused is not None:
            return refused
        stored = await self._write_document(session, document)
        row = await session.get(models.Document, document.id)
        if row is None:  # pragma: no cover - _write_document creates or returns this row
            msg = f"document {document.id!r} vanished inside its failure transaction"
            raise RuntimeError(msg)
        row.original_omitted_reason = original_omitted_reason
        await session.flush()
        return Commit(committed=True, stored=stored)

    async def _publication_target(
        self,
        session: AsyncSession,
        document: Document,
        expected: DocumentRevision | None,
    ) -> tuple[models.Document | None, Commit | None]:
        """Take the publication lock and resolve the guarded row before any other SQL."""
        if expected is not None:
            # This must be the transaction's first SQL statement. The conditional write takes
            # SQLite's writer lock before any snapshot read can go stale beneath it.
            matched = cast(
                "CursorResult[Any]",
                await session.execute(
                    update(models.Document)
                    .where(
                        models.Document.id == document.id,
                        models.Document.workspace_id == self._workspace_id,
                        models.Document.deleted_at.is_(None),
                        models.Document.publication_id == expected.publication_id,
                        models.Document.content_hash == expected.content_hash,
                        models.Document.version_token == expected.version_token,
                        models.Document.original_ref == expected.original_ref,
                        models.Document.parse_fp == expected.parse_fp,
                    )
                    .values(updated_at=utcnow()),
                ),
            )
            row = await session.get(models.Document, document.id, populate_existing=True)
            if row is not None and row.workspace_id != self._workspace_id:
                raise CrossWorkspaceCollisionError(
                    _cross_workspace(document.id, row.workspace_id, self._workspace_id)
                )
            stored = None if row is None else to_document(row)
            if (
                matched.rowcount != 1
                or stored is None
                or stored.provenance != expected.source_record
            ):
                return row, Commit(committed=False, stored=stored)
            return row, None

        row = await session.get(models.Document, document.id)
        if row is not None and row.workspace_id != self._workspace_id:
            raise CrossWorkspaceCollisionError(
                _cross_workspace(document.id, row.workspace_id, self._workspace_id)
            )
        return row, None

    async def _require_own_container(self, session: AsyncSession, document: Document) -> None:
        """Refuse a container that belongs to another workspace, or to nothing.

        ``document_id`` carries the workspace, so an id built the ordinary way cannot cross the
        boundary — but ``container_id`` arrives as a field on a caller's value and is copied onto
        the row verbatim. The consequence is not a stale pointer: the column is a foreign key
        with ``ON DELETE CASCADE``, so hard-deleting a container in workspace A would take a
        child in workspace B with it, which is a tenant deleting another tenant's documents by
        removing one of their own.

        The migration adopts existing parents within each workspace and the column is a
        single-column foreign key, so nothing in the schema prevents the next write from getting
        it wrong. This does, at the one point every write goes through.
        """
        if document.container_id is None:
            return
        owner = await session.get(models.Document, document.container_id)
        if owner is None or owner.workspace_id != self._workspace_id:
            held = "no workspace" if owner is None else repr(owner.workspace_id)
            msg = (
                f"document {document.id!r} names container {document.container_id!r}, which "
                f"belongs to {held} rather than {self._workspace_id!r}. A container and its "
                f"members are one cascade, so they have to be one tenant's."
            )
            raise CrossWorkspaceCollisionError(msg)

    async def _write_document(self, session: AsyncSession, document: Document) -> Document:
        """The write both :meth:`upsert_document` and :meth:`commit_document` perform.

        One body, so that a guarded write and an unguarded one cannot come to store different
        things — history in particular, which is written here or nowhere.
        """
        row = await session.get(models.Document, document.id)
        if row is not None and row.workspace_id != self._workspace_id:
            raise CrossWorkspaceCollisionError(
                _cross_workspace(document.id, row.workspace_id, self._workspace_id)
            )
        await self._require_own_container(session, document)
        if row is None:
            row = models.Document(id=document.id, workspace_id=self._workspace_id)
            session.add(row)
        else:
            # **History is written here or nowhere.** This is the one place both states of
            # a document are visible at once, and it is inside the transaction that
            # replaces one with the other — so the version and the change it explains
            # either both land or neither does. A caller-driven "record a version" would
            # be two transactions with a crash window between them, and the crash loses
            # exactly the record that exists to explain the change.
            await self._record_supersession(session, row, document)
        apply_document(row, document)
        row.last_seen_at = next_observation(row.last_seen_at, utcnow())
        await session.flush()
        return to_document(row)

    @admitted_writer
    async def set_status(self, document_id: str, status: DocumentStatus, detail: str = "") -> None:
        """Record an outcome, keeping ``failed_stage`` consistent with ``status``.

        A batch records failures and keeps going, so this never raises for an unknown
        document — a document deleted underneath a run is not an error in the run.

        Raises:
            ValueError: For :attr:`~manicule.core.content.DocumentStatus.FAILED`, which this
                method cannot express: it takes no stage, and the schema's
                ``failed_stage_iff_failed`` constraint requires one. Without this the call
                reaches the database and comes back as an ``IntegrityError`` naming a
                constraint rather than the missing argument — the right outcome by luck and the
                wrong diagnosis. Write the whole document through :meth:`upsert_document`,
                which carries the stage.
        """
        if status is DocumentStatus.FAILED:
            msg = (
                "set_status cannot record 'failed': the schema requires a failed_stage with it "
                "and this method takes none. Use upsert_document with status, status_detail and "
                "failed_stage together."
            )
            raise ValueError(msg)
        async with self._sessions.begin() as session:
            row = await session.get(models.Document, document_id)
            if row is None:
                return
            row.status = status
            row.status_detail = detail or None
            # Unconditional, because the guard above has already refused the one status that
            # may carry a stage. Leaving a stale `failed_stage` behind on a document that has
            # since moved on would break the schema's own iff constraint on the next write.
            row.failed_stage = None
            if status is DocumentStatus.INDEXED:
                row.indexed_at = utcnow()

    @admitted_writer
    async def fenced_set_status(
        self, fence: AcquisitionFence, document_id: str, status: DocumentStatus, detail: str = ""
    ) -> None:
        if status is DocumentStatus.FAILED:
            msg = "fenced_set_status cannot record 'failed'; publish the complete document"
            raise ValueError(msg)
        async with self._sessions.begin() as session:
            await self._fence_acquisition_mutation(session, fence)
            row = await self._live_document(session, document_id)
            if row is None:
                return
            row.status = status
            row.status_detail = detail or None
            row.failed_stage = None
            if status is DocumentStatus.INDEXED:
                row.indexed_at = utcnow()

    async def matching_document_ids(self, scope: Filter, *, limit: int) -> list[str]:
        """A bounded, unordered probe for the dense leg's pushdown decision.

        The caller either takes the whole set or discards it on overflow. Ordering by
        creation time here made SQLite walk the workspace even for a short list of ids.
        """
        self._require_honorable(scope, LISTABLE_FILTER_FIELDS, "list documents")
        statement = select(models.Document.id).where(*self._live_document_conditions(scope))
        async with self._sessions() as session:
            return list(await session.scalars(statement.limit(limit)))

    async def list_documents(
        self,
        filter: Filter | None = None,  # noqa: A002 - mirrors the protocol
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[Document]:
        self._require_honorable(filter, LISTABLE_FILTER_FIELDS, "list documents")
        # Hydration names the documents. Sorting that bounded set beats walking
        # the workspace in creation order hoping to encounter the requested ids.
        created = models.Document.created_at
        order = after_lookup(created) if filter is not None and filter.document_ids else created
        statement = (
            select(models.Document)
            .where(*self._live_document_conditions(filter))
            .order_by(order.desc(), models.Document.id)
            .limit(limit)
            .offset(offset)
        )
        async with self._sessions() as session:
            rows = (await session.execute(statement)).scalars().all()
            # Every listed document carries the gates it was admitted under, so the surface
            # can re-check readability on the row in hand rather than trusting the clause above.
            access = await access_for(session, self._workspace_id, rows)
            return [to_document(row, access=access[row.id]) for row in rows]

    async def delete_document(self, document_id: str) -> None:
        """Hard-delete a document and everything hanging off it. Idempotent.

        The cascade reaches ``chunks``, whose delete trigger removes FTS rows and records each
        row's physical publication vector id. Because the id lives on the chunk, the same rule
        holds when this delete cascades through container members or begins at a workspace.
        """
        async with self._sessions.begin() as session:
            await session.execute(
                delete(models.Document).where(
                    models.Document.id == document_id,
                    models.Document.workspace_id == self._workspace_id,
                )
            )

    async def delete_source_documents(self, source: str) -> int:
        """Hard-delete every document this workspace holds from ``source``, in any state.

        Live, soft-deleted and purged rows all go: a purged row stays in ``documents`` with
        status ``deleted`` and still carries its title, so it is no less a copy of the source
        than a live one. There is no ``deleted_at`` or status filter here for that reason.
        Container members of the same source match too, and members cascade by foreign key
        either way. The cascade and its triggers are those of :meth:`delete_document`.

        Returns:
            How many of this source's ``documents`` rows were removed, counted before the delete
            so cascaded container members are included. Idempotent: ``0`` when there were none.
        """
        async with self._sessions.begin() as session:
            # Counted first, in the same transaction: `rowcount` omits rows a foreign-key cascade
            # removes, so an archive's members would be deleted and not reported.
            matching = (
                models.Document.source == source,
                models.Document.workspace_id == self._workspace_id,
            )
            counted = (
                await session.execute(
                    select(func.count()).select_from(models.Document).where(*matching)
                )
            ).scalar_one()
            await session.execute(delete(models.Document).where(*matching))
            return int(counted)

    # --- ingest bookkeeping -----------------------------------------------------------------

    @admitted_writer
    async def record_seen(self, document_id: str, *, version_token: str | None = None) -> None:
        """Mark a document as still present at the source. The write a skip must not omit.

        Without ``last_seen_at`` a skip and a deletion are indistinguishable to reconciliation.
        Without advancing the token when the *bytes* were unchanged, a source that touches its
        modification date on every save is fetched again on every sync, forever.
        """
        async with self._sessions.begin() as session:
            row = await self._live_document(session, document_id)
            if row is None:
                return
            row.last_seen_at = next_observation(row.last_seen_at, utcnow())
            if version_token is not None:
                row.version_token = version_token

    @admitted_writer
    async def fenced_record_seen(
        self,
        fence: AcquisitionFence,
        document_id: str,
        *,
        version_token: str | None = None,
    ) -> None:
        async with self._sessions.begin() as session:
            await self._fence_acquisition_mutation(session, fence)
            row = await self._live_document(session, document_id)
            if row is None:
                return
            row.last_seen_at = next_observation(row.last_seen_at, utcnow())
            if version_token is not None:
                row.version_token = version_token

    @admitted_writer
    async def annotate(self, document_id: str, updates: Mapping[str, Any]) -> None:
        """Merge keys into a document's metadata, leaving everything else alone.

        A whole-object replace would lose whatever a middleware annotated a moment earlier, and
        lose it silently — the two writers are in different stages and neither can see the
        other.
        """
        async with self._sessions.begin() as session:
            row = await self._live_document(session, document_id)
            if row is None:
                return
            merged: dict[str, Any] = dict(cast("Any", row.doc_metadata) or {})
            merged.update(updates)
            row.doc_metadata = cast("Any", merged)

    @admitted_writer
    async def fenced_annotate(
        self, fence: AcquisitionFence, document_id: str, updates: Mapping[str, Any]
    ) -> None:
        async with self._sessions.begin() as session:
            await self._fence_acquisition_mutation(session, fence)
            row = await self._live_document(session, document_id)
            if row is None:
                return
            merged: dict[str, Any] = dict(cast("Any", row.doc_metadata) or {})
            merged.update(updates)
            row.doc_metadata = cast("Any", merged)

    @admitted_writer
    async def set_lineage(
        self,
        document_id: str,
        *,
        chunk_fp: str | None,
        embed_fp: str | None,
        parse_fp: str | None = None,
        glossary_fp: str | None = None,
        relation_fp: str | None = None,
    ) -> None:
        """Record which fingerprints this document was last built with.

        ``None`` leaves a lineage unchanged rather than clearing it: re-embedding moves only the
        embedding lineage, and clearing the chunk one would make "which documents need
        re-chunking" answer "none" about documents that do. The same holds for ``parse_fp``,
        which no path other than a re-parse is entitled to move, and for ``glossary_fp``, which
        this path moves only when detection did not run — when it did, the fingerprint is
        written beside the rows it describes by
        :meth:`~manicule.storage.glossary.GlossaryMixin.replace_glossary_entries`.

        ``relation_fp`` is the one lineage this path is the *only* writer of, because relation
        extraction happens after publication — in ``after_store``, over a document already
        committed — so there is no publish transaction left for it to travel in. It is written
        only when the extractor chain completed, which is what keeps a failed extraction
        selected rather than stamped.
        """
        async with self._sessions.begin() as session:
            row = await self._live_document(session, document_id)
            if row is None:
                return
            if parse_fp is not None:
                row.parse_fp = parse_fp
            if chunk_fp is not None:
                row.chunk_fp = chunk_fp
            if embed_fp is not None:
                row.embed_fp = embed_fp
            if glossary_fp is not None:
                row.glossary_fp = glossary_fp
            if relation_fp is not None:
                row.relation_fp = relation_fp

    @admitted_writer
    async def set_original(
        self, document_id: str, *, ref: str | None, omitted_reason: str | None
    ) -> None:
        """Point a document at its retained bytes, or record why it has none."""
        async with self._sessions.begin() as session:
            row = await self._live_document(session, document_id)
            if row is None:
                return
            row.original_ref = ref
            row.original_omitted_reason = omitted_reason

    async def requeue_stale(
        self,
        statuses: Collection[DocumentStatus],
        older_than: datetime,
        *,
        detail: str = "",
    ) -> int:
        """Return documents stuck in ``statuses`` to ``pending``, and say how many.

        ``statuses`` is used exactly as given — an allowlist the caller chose. It is never
        inverted here, because a denylist would requeue terminal documents forever: a
        ``container`` has zero chunks by design, and so does a document that yielded no text.
        """
        wanted = list(statuses)
        if not wanted:
            return 0
        async with self._sessions.begin() as session:
            rows = (
                (
                    await session.execute(
                        select(models.Document).where(
                            models.Document.workspace_id == self._workspace_id,
                            models.Document.deleted_at.is_(None),
                            models.Document.status.in_(wanted),
                            models.Document.updated_at < older_than,
                        )
                    )
                )
                .scalars()
                .all()
            )
            for row in rows:
                row.status = DocumentStatus.PENDING
                row.status_detail = detail or None
                row.failed_stage = None
            return len(rows)

    async def ping(self) -> None:
        """Answer one constant query, to show the database opens and responds.

        What a readiness probe asks instead of :meth:`count_documents`, which scans every live
        document of the workspace: on a large index kept on network storage that is seconds
        of I/O spent to learn nothing a ``SELECT 1`` does not. It still takes a pooled
        connection, so a database that cannot be opened or read fails here exactly as it
        would for a real request.
        """
        async with self._sessions() as session:
            await session.execute(select(1))

    async def count_documents(
        self,
        *,
        source: str | None = None,
        statuses: Collection[DocumentStatus] | None = None,
        parse_fp_current: Collection[str] | None = None,
        unretained: bool = False,
        glossary_fp_other_than: str | None = None,
        glossary_fp_unrecorded: bool = False,
        relation_fp_other_than: str | None = None,
        relation_fp_unrecorded: bool = False,
    ) -> int:
        """How many live documents match, counted in the database.

        ``parse_fp_current`` and ``unretained`` are :meth:`select_documents`' predicates of the
        same names, here so a plan of a corpus-wide re-parse is one count rather than a walk:
        on a few hundred thousand documents paging the selection with a growing ``OFFSET`` is
        quadratic, and a dry run that never finishes tells the operator nothing.

        ``glossary_fp_other_than`` answers ``doctor``'s question — how many documents hold
        entries the installed detector did not produce — over the indexed column alone, so the
        check costs one count rather than a walk of the corpus, and reads no glossary text to
        do it.

        ``glossary_fp_unrecorded`` narrows that to the ``NULL`` half, and the two are worth
        telling apart because they are two different sentences to an operator. "Your detector
        changed" is routine and clears itself; "this index predates glossary lineage" is a
        one-time migration and is what somebody upgrading needs to be told, once, rather than
        having it folded into a number that looks like ordinary staleness.

        ``relation_fp_other_than`` and ``relation_fp_unrecorded`` are the same pair for the
        extractor, and the second is the larger number by far on any index that has not run one:
        every document reads ``NULL`` until something has scanned it.
        """
        statement = (
            select(func.count())
            .select_from(models.Document)
            .where(
                models.Document.workspace_id == self._workspace_id,
                models.Document.deleted_at.is_(None),
            )
        )
        if source is not None:
            statement = statement.where(models.Document.source == source)
        if statuses is not None:
            statement = statement.where(models.Document.status.in_(list(statuses)))
        if parse_fp_current is not None:
            statement = statement.where(_parse_is_not_current(parse_fp_current))
        if unretained:
            statement = statement.where(models.Document.original_ref.is_(None))
        if glossary_fp_other_than is not None:
            statement = statement.where(_glossary_is_not(glossary_fp_other_than))
        if glossary_fp_unrecorded:
            statement = statement.where(models.Document.glossary_fp.is_(None))
        if relation_fp_other_than is not None:
            statement = statement.where(_relation_is_not(relation_fp_other_than))
        if relation_fp_unrecorded:
            statement = statement.where(models.Document.relation_fp.is_(None))
        async with self._sessions() as session:
            return (await session.execute(statement)).scalar_one()

    async def document_statistics(self) -> dict[str, dict[str, int]]:
        """Live document counts grouped by source, media type and status.

        Three ``GROUP BY`` queries rather than a listing the caller counts itself. A page of
        documents answers a different question, and summing one reports the page while looking
        exactly like a total — the same class of quiet wrongness as a filter a store dropped.

        Scoped like every other read here: the workspace is on the handle, and the trash is
        excluded, so a soft-deleted document is not counted as one that is in the index.
        """
        columns = {
            "by_source": models.Document.source,
            "by_media_type": models.Document.media_type,
            "by_status": models.Document.status,
        }
        grouped: dict[str, dict[str, int]] = {}
        async with self._sessions() as session:
            for label, column in columns.items():
                statement = (
                    select(column, func.count())
                    .where(
                        models.Document.workspace_id == self._workspace_id,
                        models.Document.deleted_at.is_(None),
                    )
                    .group_by(column)
                )
                rows = (await session.execute(statement)).all()
                grouped[label] = {
                    (value.value if isinstance(value, DocumentStatus) else str(value)): count
                    for value, count in rows
                }
        return grouped

    async def select_documents(
        self,
        *,
        source: str | None = None,
        statuses: Collection[DocumentStatus] | None = None,
        media_types: Collection[str] | None = None,
        chunk_fp_other_than: str | None = None,
        parse_fp_current: Collection[str] | None = None,
        glossary_fp_other_than: str | None = None,
        relation_fp_other_than: str | None = None,
        unretained: bool = False,
        limit: int | None = None,
        offset: int = 0,
        after: tuple[datetime, str] | None = None,
    ) -> Sequence[Document]:
        """The selection a repair verb runs over. A query, never a scan.

        ``unretained`` keeps only documents with no retained original, the ones a re-parse
        cannot reach.

        ``chunk_fp_other_than`` is what makes invalidation set-valued: "everything a different
        chunker built" is one indexed predicate, so a grammar upgrade repairs the documents in
        that language and leaves the corpus alone.

        ``parse_fp_current`` is the same idea one stage earlier, and it takes a *set* because
        parsing has no single corpus-wide identity: the complement of "every parse fingerprint
        that is current" is exactly the documents a library bump changed the text of. A
        ``NULL`` lineage is in that complement deliberately — no recorded fingerprint means no
        evidence the stored text is current, and a repair selector that assumed it was would
        skip precisely the documents predating the column.

        An empty collection is not the same as ``None``: ``None`` means "do not filter on
        parse lineage", while an empty set means "nothing is current", which selects every
        document. Both are reachable — the second from an installation with no parsers
        configured — so they are kept distinct rather than collapsed by a falsy test.

        ``glossary_fp_other_than`` is that idea one stage further on, and it is written as an
        exclusion for the same reason: the documents that most need repairing are the ones with
        ``NULL`` there, and a predicate spelled ``= current`` would leave every one of them out
        of the selection it exists to find.

        ``relation_fp_other_than`` is the same again for the extractor that derived a document's
        ``chunk_relations`` rows. **Every predicate here is ANDed**, which is worth saying out
        loud for this one: passing it together with ``parse_fp_current`` selects the documents
        that are stale in *both* stages, not the union. A caller repairing one stage passes that
        stage's fingerprint and no other.

        ``offset`` pages through the selection, and the ``ORDER BY`` above is what makes that
        mean anything: ``created_at`` alone is not unique, so two documents written in the same
        millisecond could swap places between pages and one of them would never be returned.
        The id breaks the tie, so the order is total and stable across calls.

        ``after`` is the same cursor without the counting: documents strictly past a
        ``(created_at, id)`` position, found by seeking ``ix_documents_workspace_id_created_at_id``
        rather than by reading and discarding ``offset`` rows. Use it for a sweep over a corpus
        too large for the offset to be cheap, which :meth:`selection_cursor` supplies.
        """
        statement = (
            select(models.Document)
            .where(
                models.Document.workspace_id == self._workspace_id,
                models.Document.deleted_at.is_(None),
            )
            .order_by(models.Document.created_at, models.Document.id)
        )
        if source is not None:
            statement = statement.where(models.Document.source == source)
        if statuses is not None:
            statement = statement.where(models.Document.status.in_(list(statuses)))
        if media_types is not None:
            statement = statement.where(models.Document.media_type.in_(list(media_types)))
        if chunk_fp_other_than is not None:
            statement = statement.where(
                (models.Document.chunk_fp.is_(None))
                | (models.Document.chunk_fp != chunk_fp_other_than)
            )
        if parse_fp_current is not None:
            statement = statement.where(_parse_is_not_current(parse_fp_current))
        if glossary_fp_other_than is not None:
            statement = statement.where(_glossary_is_not(glossary_fp_other_than))
        if relation_fp_other_than is not None:
            statement = statement.where(_relation_is_not(relation_fp_other_than))
        if unretained:
            statement = statement.where(models.Document.original_ref.is_(None))
        if after is not None:
            position_at, position_id = after
            # A row value, not `created_at > x OR (created_at = x AND id > y)`: SQLite seeks the
            # index for the first and only filters from the start of the workspace for the
            # second, which is the scan this cursor exists to avoid.
            statement = statement.where(
                tuple_(models.Document.created_at, models.Document.id)
                > tuple_(type_coerce(position_at, UtcDateTime()), literal(position_id, String()))
            )
        if limit is not None:
            statement = statement.limit(limit)
        if offset:
            statement = statement.offset(offset)
        async with self._sessions() as session:
            rows = (await session.execute(statement)).scalars().all()
            return [to_document(row) for row in rows]

    async def selection_cursor(self, document_id: str) -> tuple[datetime, str] | None:
        """Where a document sits in :meth:`select_documents`' order, or ``None`` if it is gone.

        Soft-deleted rows still have a position: it is the row, not its visibility, that the
        order is made of.
        """
        statement = select(models.Document.created_at).where(
            models.Document.workspace_id == self._workspace_id,
            models.Document.id == document_id,
        )
        async with self._sessions() as session:
            created_at = (await session.execute(statement)).scalar_one_or_none()
        return None if created_at is None else (created_at, document_id)

    # --- index state ------------------------------------------------------------------------

    async def index_fingerprints(self) -> IndexFingerprints:
        """What this index says it was built with, or an empty answer if it has said nothing."""
        async with self._sessions() as session:
            row = await session.get(models.IndexState, self._workspace_id)
            if row is None:
                return IndexFingerprints()
            return IndexFingerprints(
                embed=(
                    EmbedFingerprint.model_validate_json(row.embed_fingerprint)
                    if row.embed_fingerprint
                    else None
                ),
                chunk=(
                    ChunkFingerprint.model_validate_json(row.chunk_fingerprint)
                    if row.chunk_fingerprint
                    else None
                ),
                vector_table=row.vector_table,
            )

    @admitted_writer
    async def record_index_fingerprints(
        self, state: IndexFingerprints, *, expected_reset_epoch: int | None = None
    ) -> None:
        """Commit the index to a shape. One row, because there is one index."""
        async with self._sessions.begin() as session:
            await self._fence_derived_reset(session, expected_reset_epoch)
            row = await session.get(models.IndexState, self._workspace_id)
            if row is None:
                row = models.IndexState(
                    workspace_id=self._workspace_id, vector_namespace="workspace"
                )
                session.add(row)
            row.embed_fingerprint = state.embed.model_dump_json() if state.embed else None
            row.chunk_fingerprint = state.chunk.model_dump_json() if state.chunk else None
            row.vector_table = state.vector_table

    # --- the vector sweep ---------------------------------------------------------------------

    async def take_tombstones(self, limit: int) -> Sequence[str]:
        """Chunk ids whose vectors have not yet been swept, oldest first.

        Read, never deleted here. The vectors go first and the tombstones are cleared second,
        so a crash between the two leaves a tombstone for a vector that is already gone — which
        the next pass handles as a no-op. The reverse order would leave a live vector with
        nothing left to record that it should go.
        """
        async with self._sessions() as session:
            rows = (
                (
                    await session.execute(
                        select(models.VectorTombstone.chunk_id)
                        .where(models.VectorTombstone.workspace_id == self._workspace_id)
                        .order_by(
                            models.VectorTombstone.deleted_at, models.VectorTombstone.chunk_id
                        )
                        .limit(limit)
                    )
                )
                .scalars()
                .all()
            )
            return list(rows)

    async def clear_tombstones(self, chunk_ids: Sequence[str]) -> None:
        """Retire tombstones whose vectors are gone. Idempotent."""
        if not chunk_ids:
            return
        async with self._sessions.begin() as session:
            await self._clear_tombstones_in(session, chunk_ids)

    async def _clear_tombstones_in(self, session: AsyncSession, chunk_ids: Sequence[str]) -> None:
        # A batch of 100 ids made SQLite walk the entire workspace's cleanup backlog
        # via the oldest-first sweep index once per page of every publication.
        await session.execute(
            delete(models.VectorTombstone).where(
                models.VectorTombstone.chunk_id.in_(chunk_ids),
                after_lookup(models.VectorTombstone.workspace_id) == self._workspace_id,
            )
        )

    async def soft_deleted_before(self, cutoff: datetime, *, limit: int = 1000) -> Sequence[str]:
        """Documents whose grace period has expired and whose content is still present.

        **Already-purged documents are excluded, and that is what makes the sweep terminate.**
        Purging removes chunks and vectors; it does not touch ``deleted_at``, because the row is
        retained so a citation can still explain itself. A selection keyed only on ``deleted_at``
        would therefore return the same documents on every pass — re-deleting vectors that are
        gone and re-emptying chunks that are already empty, forever — and, because the ``LIMIT``
        is over an ordered query, would return the *same first thousand* every time, so nothing
        past them would ever be purged at all. ``status = 'deleted'`` is what the sweep sets when
        it is done with a document, so it is what this excludes.
        """
        async with self._sessions() as session:
            rows = (
                (
                    await session.execute(
                        select(models.Document.id)
                        .where(
                            models.Document.workspace_id == self._workspace_id,
                            models.Document.deleted_at.is_not(None),
                            models.Document.deleted_at < cutoff,
                            models.Document.status != DocumentStatus.DELETED,
                        )
                        .order_by(models.Document.deleted_at, models.Document.id)
                        .limit(limit)
                    )
                )
                .scalars()
                .all()
            )
            return list(rows)

    # --- chunks ---------------------------------------------------------------------------

    @admitted_writer
    async def replace_chunks(self, document_id: str, chunks: Sequence[Chunk]) -> None:
        """Replace a document's chunks wholesale. Re-parsing is not additive.

        Deleting first and inserting second means a chunk that survived a re-parse unchanged
        keeps its id — and therefore its vector — because the id is derived from its content.
        """
        async with self._sessions.begin() as session:
            document = await session.get(models.Document, document_id)
            await session.execute(
                delete(models.Chunk).where(models.Chunk.document_id == document_id)
            )
            if chunks:
                # One statement rather than one per chunk, for the reason `_publish` gives:
                # `Chunk.seq` is server-generated, so the ORM asks for RETURNING in parameter
                # order and SQLite has no insertmanyvalues sentinel to satisfy it with.
                publication = document.publication_id if document is not None else "legacy"
                await session.execute(
                    insert(models.Chunk),
                    [chunk_values(chunk, document_id, publication) for chunk in chunks],
                )

    async def get_chunks(self, chunk_ids: Sequence[str]) -> Sequence[Chunk]:
        if not chunk_ids:
            return []
        async with self._sessions() as session:
            rows = (
                (
                    await session.execute(
                        select(models.Chunk).where(models.Chunk.id.in_(list(chunk_ids)))
                    )
                )
                .scalars()
                .all()
            )
            by_id = {row.id: to_chunk(row) for row in rows}
            return [by_id[cid] for cid in chunk_ids if cid in by_id]

    async def document_chunks(self, document_id: str) -> Sequence[Chunk]:
        """Every live chunk of one document in this workspace, in position order.

        Returned whole rather than as ids because both readers — repair and re-embed — need
        ``embed_text`` and ``token_count``, and fetching ids only to fetch the rows again is a
        round trip for data already found.

        **Joined to ``documents`` for the scope.** ``chunks`` carries no ``workspace_id`` of its
        own, so a query on ``document_id`` alone answers about any tenant's document and about
        soft-deleted ones. Today every caller passes an id that came from a scoped query, which
        makes this an unguarded boundary rather than a leak — but this is the read that feeds
        ``reindex --re-embed``, and a repair verb that can be pointed at an id is exactly where
        an unscoped read stops being theoretical.
        """
        async with self._sessions() as session:
            rows = (
                (
                    await session.execute(
                        select(models.Chunk)
                        .join(models.Document, models.Document.id == models.Chunk.document_id)
                        .where(
                            models.Chunk.document_id == document_id,
                            models.Document.workspace_id == self._workspace_id,
                            models.Document.deleted_at.is_(None),
                        )
                        .order_by(models.Chunk.position, models.Chunk.seq)
                    )
                )
                .scalars()
                .all()
            )
            return [to_chunk(row) for row in rows]

    async def count_chunks(self, document_id: str | None = None) -> int:
        statement = (
            select(func.count())
            .select_from(models.Chunk)
            .join(models.Document, models.Document.id == models.Chunk.document_id)
            .where(models.Document.workspace_id == self._workspace_id)
        )
        if document_id is not None:
            statement = statement.where(models.Chunk.document_id == document_id)
        async with self._sessions() as session:
            return (await session.execute(statement)).scalar_one()

    async def count_document_chunks(self, document_ids: Sequence[str]) -> int:
        """Sum the same counts as count_chunks(id) for a checked page of members."""
        if not document_ids:
            return 0
        statement = (
            select(func.count())
            .select_from(models.Chunk)
            .join(models.Document, models.Document.id == models.Chunk.document_id)
            .where(
                models.Chunk.document_id.in_(document_ids),
                after_lookup(models.Document.workspace_id) == self._workspace_id,
            )
        )
        async with self._sessions() as session:
            return (await session.execute(statement)).scalar_one()

    async def live_chunk_count(self) -> int:
        """Chunks a search in this workspace could legitimately return.

        The numerator of the dense leg's over-fetch factor (``docs/retrieval.md`` §4.3): the
        vector table holds a row per chunk with no column for tenancy, liveness or status, so
        the fraction of its rows that survive the hydrating join is what says how far past
        ``k`` the leg has to reach. Deliberately narrower than :meth:`count_chunks`, which
        includes soft-deleted rows in this workspace — using that as the numerator would report
        a diluted index as clean and under-fetch on exactly the deployments that need it most.

        One aggregate over an indexed join, computed once per generation rather than per query.
        """
        statement = (
            select(func.count())
            .select_from(models.Chunk)
            .join(models.Document, models.Document.id == models.Chunk.document_id)
            .where(
                models.Document.workspace_id == self._workspace_id,
                models.Document.deleted_at.is_(None),
                models.Document.status == DocumentStatus.INDEXED,
            )
        )
        async with self._sessions() as session:
            return (await session.execute(statement)).scalar_one()

    # --- lexical search -------------------------------------------------------------------

    @contextmanager
    def reuse_lexical(self, original: str, expanded: str) -> Generator[None]:
        """Allow reuse for just these passes, independently of the retrieval cache."""
        match = escape_match_query(original)
        reuse = _LexicalReuse(self, match) if match == escape_match_query(expanded) else None
        with _lexical_reuse.set(reuse):
            yield

    async def search_lexical(
        self,
        text: str,
        k: int,
        filter: Filter | None = None,  # noqa: A002 - mirrors the protocol
    ) -> list[Candidate]:
        """BM25 over stored chunk text, best first.

        One joined statement, so ``LIMIT`` applies after the workspace, soft-delete and status
        filters rather than before them. Filtering afterwards silently returns fewer than
        ``k`` live rows, because deferred deletion leaves soft-deleted chunks in the index
        competing for the same slots.

        Which of the statements in :mod:`manicule.storage.fts` runs is a speed decision and
        never a result one: every one carries every predicate, scores with the same weights and
        returns the same rows. :func:`~manicule.storage.fts.choose_lexical_plan` makes it.
        """
        self._require_honorable(filter, SEARCHABLE_FILTER_FIELDS, "search")
        match = escape_match_query(text)
        if not match:
            return []

        predicates = lexical_predicates(self._workspace_id, filter)
        params: dict[str, Any] = {"match": match, "limit": k, **predicates.params}
        # At least one: a benchmark that swaps `escape_match_query` can make a match this
        # function's count does not see, and a plan is a speed choice that a wrong count only
        # makes slower.
        terms = max(len(match_terms(text)), 1)
        scoped = len(predicates.document_ids)
        # **The session closes before the hydration, and that is hold-and-wait rather than
        # tidiness.** `get_chunks` opens a session of its own, so calling it inside this one
        # meant a single search held two of the engine's connections at once. The engine's pool
        # is sized by SQLAlchemy's defaults for `sqlite+aiosqlite` over a file, an
        # `AsyncAdaptedQueuePool` of 5 plus 10 overflow — fifteen for the whole process. Eight
        # concurrent searches therefore each held one connection and queued for a second that
        # only another holder could release, and every one of them blocked until the pool's
        # 30-second timeout expired. A busy server deadlocked its own search.
        #
        # `.all()` has already materialized the rows, and a `Row` from a textual statement
        # holds values rather than a live identity-map reference, so nothing here needs the
        # session to stay open. The scope probe runs in this session too, ahead of the
        # statement and never beside it, so a search still holds exactly one connection.
        key = None
        reuse = _lexical_reuse.get()
        if reuse is not None and (reuse.store is not self or reuse.match != match):
            reuse = None
        async with self._sessions() as session:
            if reuse is not None:
                # The engine counter sees local writes. data_version also catches a
                # separate writer, but is only comparable on the same physical connection.
                # Never hold a connection across hydration or the expanded dense pass.
                conn = await session.connection()
                token = conn.info.setdefault("manicule.lexical.connection", object())
                version = int((await session.execute(sql("PRAGMA data_version"))).scalar_one())
                key = (filter, k, self.generation, token, version)
                if reuse.key == key:
                    return list(reuse.candidates)
            probe_rowids = terms > 1 and 0 < scoped <= MAX_ROWID_DOCUMENTS
            scoped_chunks = (
                await self._scoped_chunk_count(
                    session,
                    predicates.document_ids,
                    limit=MAX_ROWID_CHUNKS + 1 if probe_rowids else SCOPE_PROBE_LIMIT,
                )
                if probe_rowids or needs_scope_probe(terms, scoped)
                else None
            )
            share = (
                await self._workspace_share(session)
                if needs_workspace_share(terms, scoped, narrowed=predicates.narrowed)
                else None
            )
            plan = choose_lexical_plan(
                terms=terms,
                scoped_documents=scoped,
                scoped_chunks=scoped_chunks,
                narrowed=predicates.narrowed,
                workspace_share=share,
            )
            large_scope = scoped > MAX_ROWID_DOCUMENTS or (
                scoped_chunks is not None and scoped_chunks > MAX_ROWID_CHUNKS
            )
            templates = {
                LexicalPlan.DIRECT: SEARCH_SQL_SCOPED if large_scope else SEARCH_SQL,
                LexicalPlan.RANKED: SEARCH_SQL_RANKED,
                LexicalPlan.DOCUMENT_FIRST: SEARCH_SQL_DOCUMENT_FIRST,
            }
            statement = predicates.statement(
                templates[plan],
                document_first=plan is LexicalPlan.DOCUMENT_FIRST,
                filter_rowids=(
                    plan is LexicalPlan.DIRECT
                    and probe_rowids
                    and scoped_chunks is not None
                    and scoped_chunks <= MAX_ROWID_CHUNKS
                ),
            )
            rows = (await session.execute(statement, params)).all()
        chunk_ids = [str(row.chunk_id) for row in rows]
        chunks = {chunk.id: chunk for chunk in await self.get_chunks(chunk_ids)}

        candidates: list[Candidate] = []
        for row in rows:
            chunk = chunks.get(str(row.chunk_id))
            if chunk is None:  # pragma: no cover - the join guarantees the row exists
                continue
            # bm25() is negative and more negative is better; negate so higher is better.
            candidates.append(
                Candidate(
                    chunk=chunk,
                    score=-float(row.rank_score),
                    scores={"bm25": -float(row.rank_score)},
                )
            )
        if reuse is not None and key is not None:
            reuse.key = key
            reuse.candidates = tuple(candidates)
        return candidates

    async def _workspace_share(self, session: AsyncSession) -> float | None:
        """This workspace's share of the installation's live documents, or ``None`` if unknown.

        A hint for choosing a statement and nothing else: it changes which statement runs and
        never what any returns, so a stale or wrong share costs time at worst. One grouped
        count over ``ix_documents_workspace_live_id``, which covers it (1 ms at 50,000
        documents, 6 ms at 200,000), kept for :data:`SHARE_TTL_SECONDS` so a busy workspace
        pays it once a minute. It runs in the search's own session, ahead of the statement. An
        installation with no live documents answers ``None`` (unknown), which keeps the ranked
        statement; a database error is not caught, because the statement that follows would
        fail the same way.
        """
        now = _monotonic()
        cached = self._share_cache
        if cached is not None and now - cached[0] < SHARE_TTL_SECONDS:
            return cached[1]
        statement = sql(
            "SELECT workspace_id, count(*) FROM documents WHERE deleted_at IS NULL "
            "GROUP BY workspace_id"
        )
        counts = {str(ws): int(n) for ws, n in (await session.execute(statement)).all()}
        total = sum(counts.values())
        share = counts.get(self._workspace_id, 0) / total if total else None
        self._share_cache = (now, share)
        return share

    async def _scoped_chunk_count(
        self, session: AsyncSession, document_ids: Sequence[str], *, limit: int
    ) -> int:
        """How many chunks the live documents among ``document_ids`` hold here, up to a bound.

        A hint for choosing the statement and never a restriction on it: the search that
        follows carries every predicate whatever this returns, so a count of zero or a wrong one
        costs time and cannot admit or hide a row.
        """
        names = _bind_names("scope_document", len(document_ids))
        statement = sql(SCOPE_PROBE_SQL.format(ids=", ".join(":" + name for name in names)))
        params: dict[str, Any] = {
            "workspace_id": self._workspace_id,
            "probe_limit": limit,
            **dict(zip(names, document_ids, strict=True)),
        }
        return int((await session.execute(statement, params)).scalar_one())

    # --- sync state -----------------------------------------------------------------------

    async def get_watermark(self, connector: str) -> Watermark | None:
        async with self._sessions() as session:
            row = await self._connector_row(session, connector)
            if row is None or row.watermark is None:
                return None
            return _WATERMARK.validate_python(row.watermark)

    @admitted_writer
    async def set_watermark(self, connector: str, watermark: Watermark) -> None:
        """Record how far a sync got.

        Advanced only on a clean run, which is what makes an interrupted sync resume from the
        last good point rather than from the beginning.
        """
        async with self._sessions.begin() as session:
            row = await self._connector_row(session, connector)
            if row is None:
                row = models.Connector(
                    id=f"{self._workspace_id}:{connector}",
                    workspace_id=self._workspace_id,
                    name=connector,
                    type=connector,
                    config={},
                )
                session.add(row)
            row.watermark = watermark.model_dump(mode="json")
            row.watermark_scope_fingerprint = None
            row.last_synced_at = utcnow()

    async def marked_sensitive_sources(self) -> frozenset[str]:
        """Sources of this workspace that a sensitive connector has synced."""
        async with self._sessions() as session:
            rows = await session.execute(
                select(models.Connector.name).where(
                    models.Connector.workspace_id == self._workspace_id,
                    models.Connector.sensitive_synced_at.is_not(None),
                )
            )
            return frozenset(rows.scalars().all())

    @admitted_writer
    async def mark_source_sensitive(self, connector: str) -> None:
        """Record, once, that a sensitive connector has synced this source.

        Idempotent and monotonic: the first call stamps the time and every later one leaves it
        alone, and nothing here ever clears it. The row is created if the source has none, so
        the mark can be written before the first document, the first watermark or the first
        acquisition run exists — a sync that fails halfway through still leaves it.
        """
        async with self._sessions.begin() as session:
            row = await self._connector_row(session, connector)
            if row is None:
                row = models.Connector(
                    id=f"{self._workspace_id}:{connector}",
                    workspace_id=self._workspace_id,
                    name=connector,
                    type=connector,
                    config={},
                )
                session.add(row)
            if row.sensitive_synced_at is None:
                row.sensitive_synced_at = utcnow()

    async def connector_metadata(self, connector: str) -> dict[str, Any]:
        """A connector's diagnostic state: last run's counters, last clean reconcile."""
        async with self._sessions() as session:
            row = await self._connector_row(session, connector)
            if row is None:
                return {}
            metadata = dict(cast("Any", row.run_metadata) or {})
            metadata.update(
                {
                    "last_synced_at": (
                        row.last_synced_at.isoformat() if row.last_synced_at is not None else None
                    ),
                    "status": row.status,
                    "error_message": row.error_message or "",
                }
            )
            return metadata

    @admitted_writer
    async def record_connector_metadata(self, connector: str, updates: Mapping[str, Any]) -> None:
        """Merge keys into a connector's metadata, dropping any set to ``None``.

        Overwritten rather than accumulated: run history is diagnostic, not relational, and a
        table that only ever grows needs a retention policy nobody has asked for. Dropping on
        ``None`` is what lets a confirmed proposal be *removed* rather than left as a null that
        every reader then has to interpret.
        """
        async with self._sessions.begin() as session:
            row = await self._connector_row(session, connector)
            if row is None:
                row = models.Connector(
                    id=f"{self._workspace_id}:{connector}",
                    workspace_id=self._workspace_id,
                    name=connector,
                    type=connector,
                    config={},
                )
                session.add(row)
            merged: dict[str, Any] = dict(cast("Any", row.run_metadata) or {})
            for key, value in updates.items():
                if value is None:
                    merged.pop(key, None)
                else:
                    merged[key] = value
            row.run_metadata = cast("Any", merged)

    async def known_source_ids(self, connector: str) -> AsyncIterator[SourceId]:
        """Every source id a connector itself supplied, currently indexed.

        **Derived documents are excluded, and that is the whole point of the predicate.** A
        member of an archive has a ``zip:<container>!/<path>`` source id that no connector
        reported and none ever could, so including it puts every member of every container
        permanently in reconciliation's missing set — where the only thing standing between a
        current document and deletion is the ceiling. A container's own members are reconciled
        against the container that owns them, by the expansion that derives them.

        Streamed rather than collected: reconciliation runs over whole corpora, and the diff
        does not need the list in memory at once.

        **Close it.** This is an async generator holding an open session while suspended, so a
        consumer that stops early leaves the session open until the generator is finalized —
        which happens at garbage-collection time, through the event loop's async-generator
        hook, possibly after the loop it belongs to has closed. Wrap consumption in
        :func:`contextlib.aclosing` rather than draining it bare, and the session closes when
        the block does.
        """
        async with self._sessions() as session:
            result = await session.stream(
                select(models.Document.source_id).where(
                    models.Document.workspace_id == self._workspace_id,
                    models.Document.source == connector,
                    models.Document.deleted_at.is_(None),
                    models.Document.container_id.is_(None),
                )
            )
            async for (source_id,) in result:
                yield source_id

    async def known_mail_message_ids(self, sources: Sequence[str]) -> AsyncIterator[str]:
        """The ``Message-ID`` of every live mail document the named sources hold.

        ``docs/connectors/mbox.md`` §6. A document records its id under ``mail_message_id``
        (the mbox connector does), or else carries it in its link (a Gmail message does,
        ``gmail.md`` §2), so both are read in SQL and :func:`message_id_of` decides which counts.
        Members of a container are not messages and are excluded; so are trashed documents, so
        mail the owner deleted stops suppressing its archived copy.

        Only two columns' worth of JSON per row is selected, and rows are streamed. **Close it**
        with :func:`contextlib.aclosing`, as :meth:`known_source_ids` says and for its reason.
        """
        if not sources:
            return
        recorded = models.Document.doc_metadata[MAIL_MESSAGE_ID_KEY].as_string()
        link = models.Document.doc_metadata[PROVENANCE_KEY]["source"]["canonical_uri"].as_string()
        async with self._sessions() as session:
            result = await session.stream(
                select(recorded, link).where(
                    models.Document.workspace_id == self._workspace_id,
                    models.Document.source.in_(list(sources)),
                    models.Document.deleted_at.is_(None),
                    models.Document.container_id.is_(None),
                    or_(recorded.is_not(None), link.is_not(None)),
                )
            )
            async for mail_id, canonical_uri in result:
                found = message_id_of(
                    {MAIL_MESSAGE_ID_KEY: mail_id} if mail_id else {}, canonical_uri or ""
                )
                if found is not None:
                    yield found

    # --- internals ------------------------------------------------------------------------

    async def _connector_row(
        self, session: AsyncSession, connector: str
    ) -> models.Connector | None:
        return (
            await session.execute(
                select(models.Connector).where(
                    models.Connector.workspace_id == self._workspace_id,
                    models.Connector.name == connector,
                    models.Connector.deleted_at.is_(None),
                )
            )
        ).scalar_one_or_none()


_FILTERS_NOT_TO_SEEK_ON = frozenset({"d.source", "d.id"})
"""Unary plus keeps the MATCH-driven statements from seeking the entire source or
probing once per listed id for every matching chunk. Test membership on the chunk
side of the equality so that out-of-scope matches need no document lookup."""

_LISTED = "AND +c.document_id IN ("


SHARE_TTL_SECONDS: Final = 60.0
"""How long a workspace's share of the installation's documents is trusted for choosing a
statement. Ingest moves a share slowly, and a share only matters near its threshold."""

_monotonic = time.monotonic
"""The clock the share cache reads; a test replaces it rather than waiting."""


@dataclass(frozen=True)
class LexicalPredicates:
    """The caller's restriction on a lexical search, as SQL fragments over ``d`` and ``c``."""

    clauses: tuple[str, ...]
    params: dict[str, Any]
    timestamps: tuple[str, ...]
    document_ids: tuple[str, ...]
    narrowed: bool
    """Whether a source, media type, chunk kind, language or time bound restricts the search.

    Not a document list, which has a plan of its own, and not a reader set, which removes rows
    but was measured to leave the ranked statement the faster one (``choose_lexical_plan``)."""

    def text(
        self, template: str, *, document_first: bool = False, filter_rowids: bool = False
    ) -> str:
        """``template`` with this restriction spliced in.

        ``document_first`` is for the one statement that drives from ``documents``
        (:data:`~manicule.storage.fts.SEARCH_SQL_DOCUMENT_FIRST`), which wants the document
        list as its driving loop and so takes it as written.
        """
        clauses = self.clauses
        if document_first:
            clauses = tuple(clause.replace(_LISTED, "AND d.id IN (") for clause in clauses)
        elif filter_rowids:
            # Use the covering (document_id, position) index. Unary plus keeps MATCH
            # driving the loop instead of probing posting lists once per eligible seq.
            ids = ", ".join(":" + key for key in _bind_names("d_id", len(self.document_ids)))
            rowids = SCOPED_ROWIDS_SQL.format(ids=ids)
            clauses = tuple(
                f"AND +chunks_fts.rowid IN ({rowids})" if clause.startswith(_LISTED) else clause
                for clause in clauses
            )
        return template.format(extra="\n  ".join(clauses))

    def statement(
        self, template: str, *, document_first: bool = False, filter_rowids: bool = False
    ) -> TextClause:
        """:meth:`text`, ready to execute."""
        statement = sql(
            self.text(template, document_first=document_first, filter_rowids=filter_rowids)
        )
        if self.timestamps:
            # Textual SQL binds nothing by type on its own, so a datetime would reach the
            # driver as whatever sqlite3 makes of it rather than in the one encoding
            # `UtcDateTime` writes. Same column, same conversion, one representation.
            statement = statement.bindparams(
                *(bindparam(name, type_=UtcDateTime()) for name in self.timestamps)
            )
        return statement


def lexical_predicates(workspace_id: str, filter: Filter | None) -> LexicalPredicates:  # noqa: A002
    """Every predicate :meth:`SqliteDocStore.search_lexical` adds to the statement's own.

    The workspace is always the first; the rest are the filter's, each one a conjunct. Public
    so that the benchmark and the tests build the restriction the store builds rather than a
    copy of it.
    """
    clauses = ["AND d.workspace_id = :workspace_id"]
    params: dict[str, Any] = {"workspace_id": workspace_id}
    timestamps: list[str] = []
    documents: list[str] = []
    narrowed = False
    if filter is not None:
        for column, values in (
            ("d.source", sorted(filter.sources)),
            ("d.id", sorted(filter.document_ids)),
            ("d.media_type", sorted(filter.media_types)),
            ("c.kind", sorted(kind.value for kind in filter.kinds)),
            ("c.lang", sorted(filter.langs)),
        ):
            if not values:
                continue
            names = _bind_names(column.replace(".", "_"), len(values))
            params.update(dict(zip(names, values, strict=True)))
            if column == "d.id":
                documents = values
            else:
                narrowed = True
            written = column
            if column in _FILTERS_NOT_TO_SEEK_ON:
                written = "+c.document_id" if column == "d.id" else "+d.source"
            clauses.append(f"AND {written} IN ({', '.join(':' + n for n in names)})")
        for name, comparison, moment in (
            ("updated_after", ">", filter.updated_after),
            ("updated_before", "<", filter.updated_before),
        ):
            if moment is None:
                continue
            clauses.append(f"AND d.updated_at {comparison} :{name}")
            params[name] = moment
            timestamps.append(name)
            narrowed = True
        if filter.readers is not None:
            fragment, bound = readable_sql(filter.readers)
            clauses.append(f"AND {fragment}")
            params.update(bound)
    return LexicalPredicates(
        clauses=tuple(clauses),
        params=params,
        timestamps=tuple(timestamps),
        document_ids=tuple(documents),
        narrowed=narrowed,
    )


def _bind_names(prefix: str, count: int) -> list[str]:
    """Named bind parameters, so a set never reaches SQL as interpolated text."""
    return [f"{prefix}_{index}" for index in range(count)]


__all__ = [
    "DEFAULT_WORKSPACE",
    "LISTABLE_FILTER_FIELDS",
    "SEARCHABLE_FILTER_FIELDS",
    "SHARE_TTL_SECONDS",
    "CrossWorkspaceCollisionError",
    "LexicalPredicates",
    "SqliteDocStore",
    "lexical_predicates",
]
