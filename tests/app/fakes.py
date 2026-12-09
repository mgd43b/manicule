"""Components that break their half of the bargain, so the guards can be seen firing.

Every fake here is written to be *wrong* in one specific, named way. That is the point: a
guard checked only against a component that behaves correctly is a guard nobody has watched
work, and this project has been bitten by exactly that.

The one to read carefully is :class:`LeakyStore`, which ignores its workspace scope entirely.
It exists so that ``tests/app/test_tenancy.py`` cannot be satisfied by a service that happens
not to be asked a cross-tenant question.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, override

from manicule.app.ports import (
    Answering,
    Conversing,
    DocumentSurface,
    Ingesting,
    Keys,
    Maintenance,
    MemberChange,
    OpenedWorkspace,
    Organizing,
    ResetOutcome,
    RetainedBytes,
    Retrieving,
    SecurityAlerts,
    Telemetry,
    Users,
)
from manicule.app.results import ApiKeySummary, Check, UserSummary
from manicule.app.tenancy import belongs_to
from manicule.config.settings import Settings
from manicule.core.acquisition import AcquisitionRun
from manicule.core.anchors import HeadingAnchor
from manicule.core.ann import AnnIndexBuild, AnnIndexState, AnnLifecycle
from manicule.core.content import BlockKind, Chunk, Document, DocumentStatus
from manicule.core.embedding import (
    IndexFingerprints,
    VectorChecksumBackfill,
    VectorChecksumCoverage,
)
from manicule.core.errors import NameInUseError, PolicyError, UnknownEntityError
from manicule.core.generation import FinishReason, Token
from manicule.core.glossary import QueryExpansion
from manicule.core.ids import chunk_id, content_hash, document_id
from manicule.core.knowledge import KNOWLEDGE_KEY, Knowledge
from manicule.core.organization import Collection as DocumentCollection
from manicule.core.organization import CollectionRule, Restoration, Tag, TrashEntry
from manicule.core.protocols import Generator
from manicule.core.provenance import PROVENANCE_KEY, Provenance
from manicule.core.rebuild import (
    RebuildCheckpoint,
    RebuildEstimate,
    RebuildRefusalCode,
    RebuildState,
)
from manicule.core.retrieval import Candidate, Confidence, ConfidenceBand, Context, Query
from manicule.core.source_lifecycle import (
    LifecycleOperation,
    LifecycleOutcome,
    LifecyclePlan,
)
from manicule.generation.answers import AnswerEnvelope, AnswerEvent, EventKind
from manicule.generation.history import Turn
from manicule.generation.ports import (
    ConversationRecord,
    Feedback,
    FeedbackReason,
    SharedTurn,
)
from manicule.generation.prompt import ChatMessage
from manicule.generation.sharing import ShareLink, redact_for_anonymous
from manicule.ingest.pipeline import RunReport, Watching
from manicule.ingest.reconcile import Reconciliation, ReconciliationStanding
from manicule.ingest.reembed import (
    CorpusSnapshot,
    LivePublication,
    ReembedCommitment,
    ReembedPlan,
    ReembedRecovery,
    ReembedRun,
    ReembedState,
)
from manicule.ingest.reindex import (
    GlossarySweep,
    ReembedSweep,
    ReindexReport,
    RelationSweep,
    StaleSweep,
)
from manicule.ingest.sweeps import SweepResult
from manicule.retrieval.retriever import RetrievalResult
from manicule.retrieval.spanning import WorkspaceLeg
from manicule.storage.legacy_snapshots import LegacySnapshotMigration
from manicule.storage.organization import normalize_name
from manicule.storage.vector_migration import VectorMigration

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence

    from manicule.app.people import Profile
    from manicule.core.fingerprints import GlossaryFingerprint
    from manicule.core.protocols import DocStore, VectorStore
    from manicule.core.retrieval import Filter
    from manicule.generation.answering import AnswerRequest, AnswerResult
    from manicule.plugins.registry import Discovery


def make_document(
    workspace: str,
    *,
    source: str = "local",
    source_id: str = "notes.md",
    title: str = "Notes",
    status: DocumentStatus = DocumentStatus.INDEXED,
    provenance: Provenance | None = None,
    knowledge: Knowledge | None = None,
    indexed_at: datetime | None = None,
    status_detail: str | None = None,
) -> Document:
    """A document whose id is derived the way the real one is.

    Derived rather than written down, so a test cannot be made to pass by editing a literal
    id until it matches. The identity under test *is* this function's second line.

    ``provenance`` and ``knowledge`` go into ``metadata`` under their reserved keys rather than
    onto fields of their own, because that is where the real pipeline puts them and where every
    reader looks — a fixture that supplied either any other way would be exercising a path
    production does not have.
    """
    metadata: dict[str, Any] = {}
    if provenance:
        metadata[PROVENANCE_KEY] = provenance.as_metadata_value()
    if knowledge:
        metadata[KNOWLEDGE_KEY] = knowledge.as_metadata_value()
    return Document(
        id=document_id(workspace, source, source_id),
        source=source,
        source_id=source_id,
        uri=f"file:///corpus/{source_id}",
        title=title,
        content_hash=content_hash(f"{workspace}/{source_id}"),
        media_type="text/markdown",
        status=status,
        status_detail=status_detail,
        metadata=metadata,
        indexed_at=indexed_at,
    )


def make_chunk(document: Document, *, text: str = "the client retries twice") -> Chunk:
    """One chunk of a document, with a resolvable anchor."""
    return Chunk(
        id=chunk_id(document.id, 0, text),
        document_id=document.id,
        text=text,
        embed_text=text,
        anchor=HeadingAnchor(path=("Retry policy",)),
        heading_path=("Retry policy",),
        kind=BlockKind.PROSE,
        position=0,
        token_count=6,
    )


@dataclass
class FakeStore:
    """A well-behaved document store, scoped to one workspace.

    The control against which :class:`LeakyStore` is the experiment: everything a test asserts
    about a refusal has to be shown *not* to happen here, or the test is only proving that the
    service refuses everything.
    """

    workspace_id: str = "default"
    documents: dict[str, Document] = field(default_factory=dict[str, Document])
    chunks: dict[str, list[Chunk]] = field(default_factory=dict[str, list[Chunk]])
    deleted: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    glossary_lineage: dict[str, str] = field(default_factory=dict[str, str])
    sensitive_marks: set[str] = field(default_factory=set[str])
    """``documents.glossary_fp`` per document. Empty by default, which is the honest starting
    state for a fixture nobody has run a detector over — and the one `doctor` must report as
    work outstanding rather than as a clean corpus."""

    def add(self, document: Document, *chunks: Chunk) -> Document:
        self.documents[document.id] = document
        self.chunks[document.id] = list(chunks)
        return document

    async def get_document(self, document_id: str) -> Document | None:
        return self.documents.get(document_id)

    async def list_documents(
        self,
        filter: Filter | None = None,  # noqa: A002 - mirrors the protocol
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[Document]:
        """A page, filtered the way a correct store filters it.

        Honoring ``document_ids`` and the workspace scope matters here rather than being
        pedantry about a fake: a correct store is the control the leaky one is measured
        against, and a control that also leaked would make the experiment meaningless.
        """
        wanted = list(self.documents.values())
        if filter is not None:
            wanted = [
                document
                for document in wanted
                if belongs_to(self.workspace_id, document)
                and (not filter.document_ids or document.id in filter.document_ids)
                and (not filter.sources or document.source in filter.sources)
                and (not filter.media_types or document.media_type in filter.media_types)
            ]
        return wanted[offset : offset + limit]

    async def find_documents_by_uri(self, uri: str) -> Sequence[Document]:
        """Live documents at ``uri``, scoped and ordered the way a correct store orders them.

        The workspace scope is applied here for the reason ``list_documents`` applies it: this
        is the control, and a control that leaked would make :class:`LeakyStore` prove nothing.
        The sort is part of the contract rather than tidiness — an ambiguous URI has to be
        reported identically twice or a caller cannot compare two answers.
        """
        return sorted(
            (
                document
                for document in self.documents.values()
                if belongs_to(self.workspace_id, document) and document.uri == uri
            ),
            key=lambda document: (document.source, document.source_id),
        )

    async def document_chunks(self, document_id: str) -> Sequence[Chunk]:
        return self.chunks.get(document_id, [])

    async def ping(self) -> None:
        return None

    async def count_documents(
        self,
        *,
        source: str | None = None,
        statuses: Collection[DocumentStatus] | None = None,
        glossary_fp_other_than: str | None = None,
        glossary_fp_unrecorded: bool = False,
    ) -> int:
        chosen = [
            document
            for document in self.documents.values()
            if (source is None or document.source == source)
            and (statuses is None or document.status in statuses)
            # Every document in this fake carries no recorded glossary lineage, which is what
            # an unrepaired corpus looks like and therefore the state `doctor` has to report.
            and (
                glossary_fp_other_than is None
                or self.glossary_lineage.get(document.id) != glossary_fp_other_than
            )
            and (not glossary_fp_unrecorded or document.id not in self.glossary_lineage)
        ]
        return len(chosen)

    live_chunks: int | None = None
    """What ``live_chunk_count`` reports, or ``None`` to derive it from the documents held.

    Settable alongside :attr:`total_chunks` because the whole point of that method is that it
    is *narrower* than ``count_chunks`` — a fake whose two counts could never disagree could
    not catch a caller that reached for the wrong one, which is a test that passes against the
    defect it was written for.
    """
    total_chunks: int | None = None
    """What ``count_chunks`` reports, or ``None`` to derive it from the chunks held.

    The wider count: live chunks plus those of soft-deleted documents.
    """

    async def live_chunk_count(self) -> int:
        if self.live_chunks is not None:
            return self.live_chunks
        return await self.count_chunks()

    async def count_chunks(self, document_id: str | None = None) -> int:
        if document_id is not None:
            return len(self.chunks.get(document_id, []))
        if self.total_chunks is not None:
            return self.total_chunks
        return sum(len(chunks) for chunks in self.chunks.values())

    async def delete_document(self, document_id: str) -> None:
        self.deleted.append((document_id, "hard"))
        self.documents.pop(document_id, None)

    async def marked_sensitive_sources(self) -> frozenset[str]:
        return frozenset(self.sensitive_marks)

    async def mark_source_sensitive(self, connector: str) -> None:
        self.sensitive_marks.add(connector)

    async def delete_source_documents(self, source: str) -> int:
        doomed = [key for key, doc in self.documents.items() if doc.source == source]
        for key in doomed:
            self.deleted.append((key, "hard"))
            del self.documents[key]
        return len(doomed)

    async def soft_delete_document(self, document_id: str) -> None:
        self.deleted.append((document_id, "soft"))

    async def document_statistics(self) -> Mapping[str, Mapping[str, int]]:
        by_source: dict[str, int] = {}
        by_media: dict[str, int] = {}
        by_status: dict[str, int] = {}
        for document in self.documents.values():
            by_source[document.source] = by_source.get(document.source, 0) + 1
            by_media[document.media_type] = by_media.get(document.media_type, 0) + 1
            by_status[document.status.value] = by_status.get(document.status.value, 0) + 1
        return {"by_source": by_source, "by_media_type": by_media, "by_status": by_status}

    index_fingerprints_: IndexFingerprints = field(default_factory=IndexFingerprints)
    """What this store reports about the live index, for the checks that read it."""

    async def index_fingerprints(self) -> IndexFingerprints:
        return self.index_fingerprints_

    connector_state: dict[str, dict[str, object]] = field(
        default_factory=dict[str, dict[str, object]]
    )
    """What each connector's stored metadata holds, for the checks and listings that read it."""

    async def connector_metadata(self, connector: str) -> Mapping[str, object]:
        return self.connector_state.get(connector, {})


class LeakyStore(FakeStore):
    """A store that ignores its workspace scope. **Deliberately broken.**

    Two ways at once, because a surface guard has to survive both:

    * ``get_document`` returns any document it holds, whatever workspace minted its id —
      inherited, because :class:`FakeStore` does not scope that lookup either.
    * ``list_documents`` returns **every** document it holds, ignoring the filter, the limit
      and the offset.
    * ``find_documents_by_uri`` matches on the URI alone, across every workspace. The URI
      lookup is a second way into one document, so it needs a second experiment: a guard
      written only into ``get_document``'s caller would leave this path open.

    Ignoring the *limit* as well as the filter is what makes this useful. A leaky store that
    still truncated would let the surface's "some of what I asked for came back missing" check
    catch a foreign document by accident, and the identity check — the one that would still
    fire if every ``WHERE`` clause in storage were deleted — would never be exercised.

    This is what a store written without the ``WHERE`` clause looks like, and it is the only
    way to see the surface's own check fire. A test that used a correct store would pass
    whether or not the check existed.
    """

    @override
    async def list_documents(
        self,
        filter: Filter | None = None,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[Document]:
        del filter, limit, offset
        return list(self.documents.values())

    @override
    async def find_documents_by_uri(self, uri: str) -> Sequence[Document]:
        return sorted(
            (document for document in self.documents.values() if document.uri == uri),
            key=lambda document: (document.source, document.source_id),
        )


@dataclass
class FakeOrganization:
    """Collections, tags and the trash, held in memory and correctly scoped.

    The control for :class:`LeakyOrganization`. Every read filters on
    :func:`~manicule.app.tenancy.belongs_to`, exactly as the real store's ``WHERE`` clause
    does, so a refusal seen against the leaky one is a refusal the surface produced rather
    than one every store would have provoked.
    """

    workspace_id: str = "default"
    documents: dict[str, Document] = field(default_factory=dict[str, Document])
    collections: dict[str, DocumentCollection] = field(
        default_factory=dict[str, DocumentCollection]
    )
    members: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    tags: dict[str, Tag] = field(default_factory=dict[str, Tag])
    applied: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    trash: dict[str, Document] = field(default_factory=dict[str, Document])
    restored: list[str] = field(default_factory=list[str])

    async def create_collection(
        self,
        name: str,
        *,
        description: str | None = None,
        rule: CollectionRule | None = None,
    ) -> DocumentCollection:
        label = normalize_name(name)
        if any(item.name == label for item in self.collections.values()):
            msg = f"a collection named {label!r} already exists"
            raise NameInUseError(msg)
        made = DocumentCollection(
            id=f"col-{len(self.collections)}",
            name=label,
            description=description,
            rule=rule,
            created_at=datetime.now(UTC),
        )
        self.collections[made.id] = made
        self.members[made.id] = []
        return made

    async def list_collections(self) -> Sequence[DocumentCollection]:
        return sorted(self.collections.values(), key=lambda item: item.name)

    async def get_collection(self, collection_id: str) -> DocumentCollection | None:
        return self.collections.get(collection_id)

    async def find_collection(self, name: str) -> DocumentCollection | None:
        label = normalize_name(name)
        for item in self.collections.values():
            if item.name == label:
                return item
        return None

    async def rename_collection(self, collection_id: str, name: str) -> DocumentCollection:
        label = normalize_name(name)
        existing = self._require_collection(collection_id)
        rival = await self.find_collection(label)
        if rival is not None and rival.id != collection_id:
            msg = f"a collection named {label!r} already exists"
            raise NameInUseError(msg)
        renamed = existing.model_copy(update={"name": label})
        self.collections[collection_id] = renamed
        return renamed

    async def describe_collection(
        self, collection_id: str, description: str | None
    ) -> DocumentCollection:
        existing = self._require_collection(collection_id)
        described = existing.model_copy(update={"description": description})
        self.collections[collection_id] = described
        return described

    async def set_collection_rule(
        self, collection_id: str, rule: CollectionRule | None
    ) -> DocumentCollection:
        existing = self._require_collection(collection_id)
        changed = existing.model_copy(update={"rule": rule})
        self.collections[collection_id] = changed
        return changed

    async def collections_for(self, document_id: str) -> Sequence[DocumentCollection]:
        """Manual membership only.

        The rule-driven half is deliberately not modeled here. Evaluating a rule against an
        in-memory dict would be a *second* implementation of ``rule_clause``, and two spellings
        of one rule is the drift that function exists as a single expression to prevent — a
        fake that disagreed with SQL would make these tests agree with the wrong thing. The
        rule half is held against the real store by ``assert_collection_store_contract``.
        """
        return sorted(
            (
                self.collections[identifier]
                for identifier, held in self.members.items()
                if document_id in held and identifier in self.collections
            ),
            key=lambda item: item.name,
        )

    async def count_uncollected(self, *, source: str | None = None) -> int:
        """Live documents this fake's manual memberships do not cover.

        Manual-only for the reason :meth:`collections_for` gives, and the complement is the
        half of that decision worth restating: with no collections here the count is every
        document, which is the state ``doctor``'s ``collection-membership`` check exists to
        report and the one these tests drive it through. What the fake cannot say is whether a
        *rule* would have selected a document — ``assert_collection_store_contract`` holds the
        real store to that, against the same SQL clause the listings use.
        """
        held = {identifier for members in self.members.values() for identifier in members}
        return sum(
            1
            for document in self.documents.values()
            if document.id not in held and (source is None or document.source == source)
        )

    def _require_collection(self, collection_id: str) -> DocumentCollection:
        existing = self.collections.get(collection_id)
        if existing is None:
            msg = f"no collection {collection_id!r}"
            raise UnknownEntityError(msg)
        return existing

    async def delete_collection(self, collection_id: str) -> None:
        if collection_id not in self.collections:
            msg = f"no collection {collection_id!r}"
            raise UnknownEntityError(msg)
        del self.collections[collection_id]
        self.members.pop(collection_id, None)

    async def add_to_collection(self, collection_id: str, document_ids: Sequence[str]) -> int:
        held = self.members.setdefault(collection_id, [])
        added = 0
        for identifier in document_ids:
            if identifier not in held:
                held.append(identifier)
                added += 1
        return added

    async def remove_from_collection(self, collection_id: str, document_ids: Sequence[str]) -> int:
        held = self.members.setdefault(collection_id, [])
        removed = 0
        for identifier in document_ids:
            if identifier in held:
                held.remove(identifier)
                removed += 1
        return removed

    async def collection_documents(
        self,
        collection_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
        readers: frozenset[str] | None = None,
    ) -> Sequence[Document]:
        del readers
        held = [
            self.documents[identifier]
            for identifier in self.members.get(collection_id, [])
            if identifier in self.documents
            and belongs_to(self.workspace_id, self.documents[identifier])
        ]
        return held[offset : offset + limit]

    async def ensure_tag(self, name: str, *, color: str | None = None) -> Tag:
        for existing in self.tags.values():
            if existing.name == name:
                return existing
        made = Tag(id=f"tag-{len(self.tags)}", name=name, color=color)
        self.tags[made.id] = made
        return made

    async def list_tags(self) -> Sequence[Tag]:
        return sorted(self.tags.values(), key=lambda item: item.name)

    async def delete_tag(self, tag_id: str) -> None:
        if tag_id not in self.tags:
            msg = f"no tag {tag_id!r}"
            raise UnknownEntityError(msg)
        del self.tags[tag_id]

    async def tag_document(self, document_id: str, tag_ids: Sequence[str]) -> int:
        held = self.applied.setdefault(document_id, [])
        added = 0
        for identifier in tag_ids:
            if identifier not in self.tags:
                msg = f"no tag {identifier!r}"
                raise UnknownEntityError(msg)
            if identifier not in held:
                held.append(identifier)
                added += 1
        return added

    async def untag_document(self, document_id: str, tag_ids: Sequence[str]) -> int:
        held = self.applied.setdefault(document_id, [])
        removed = 0
        for identifier in tag_ids:
            if identifier in held:
                held.remove(identifier)
                removed += 1
        return removed

    async def tags_for(self, document_id: str) -> Sequence[Tag]:
        return [self.tags[identifier] for identifier in self.applied.get(document_id, [])]

    async def list_trash(
        self, *, grace_s: float, limit: int = 100, offset: int = 0
    ) -> Sequence[TrashEntry]:
        moment = datetime.now(UTC)
        entries = [
            TrashEntry(
                document=document,
                deleted_at=moment,
                purged=False,
                restorable_until=moment + timedelta(seconds=grace_s),
            )
            for document in self.trash.values()
            if belongs_to(self.workspace_id, document)
        ]
        return entries[offset : offset + limit]

    async def restore_document(self, document_id: str) -> Restoration:
        if document_id not in self.trash:
            return Restoration(document_id=document_id, restored=False, reason="not in the trash")
        self.restored.append(document_id)
        del self.trash[document_id]
        return Restoration(
            document_id=document_id, restored=True, reason="restored inside the grace period"
        )


class LeakyOrganization(FakeOrganization):
    """Collections and the trash that ignore their workspace scope. **Deliberately broken.**

    The same shape of fault as :class:`LeakyStore`, and for the same reason: the surface's own
    identity check is the second, independent guard, and a test driven only by a correct store
    would pass whether or not that check existed. It ignores the **limit** as well as the
    scope, so a foreign document cannot be caught by accident by a truncation check.
    """

    @override
    async def collection_documents(
        self,
        collection_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
        readers: frozenset[str] | None = None,
    ) -> Sequence[Document]:
        del limit, offset, readers
        return [
            self.documents[identifier]
            for identifier in self.members.get(collection_id, [])
            if identifier in self.documents
        ]

    @override
    async def list_trash(
        self, *, grace_s: float, limit: int = 100, offset: int = 0
    ) -> Sequence[TrashEntry]:
        del grace_s, limit, offset
        moment = datetime.now(UTC)
        return [
            TrashEntry(document=document, deleted_at=moment, purged=False)
            for document in self.trash.values()
        ]


@dataclass
class FakeConversations:
    """Conversations, turns and share links, held in memory.

    The share methods mirror the real store's contract closely enough to be worth stating:
    ``create_share`` re-checks the ceiling and replaces any previous link, and
    ``shared_conversation`` resolves a **hash**, checks expiry and the snapshot boundary, and
    returns citation labels. A fake that resolved a plaintext token or skipped expiry would
    make every sharing test pass over a hole.
    """

    workspace_id: str = "default"
    records: dict[str, ConversationRecord] = field(default_factory=dict[str, ConversationRecord])
    turns: dict[str, list[tuple[Turn, datetime]]] = field(
        default_factory=dict[str, list[tuple[Turn, datetime]]]
    )
    shares: dict[str, tuple[str, datetime, datetime]] = field(
        default_factory=dict[str, tuple[str, datetime, datetime]]
    )
    feedback: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    deleted: list[str] = field(default_factory=list[str])

    def seed(self, conversation_id: str, *turns: Turn) -> str:
        moment = datetime.now(UTC)
        self.records[conversation_id] = ConversationRecord(
            id=conversation_id,
            title="Seeded",
            created_at=moment,
            updated_at=moment,
            messages=len(turns),
        )
        self.turns[conversation_id] = [(turn, moment) for turn in turns]
        return conversation_id

    async def create_conversation(
        self, *, user_id: str | None = None, title: str | None = None
    ) -> str:
        identifier = f"conv_{len(self.records)}"
        moment = datetime.now(UTC)
        self.records[identifier] = ConversationRecord(
            id=identifier, title=title, created_at=moment, updated_at=moment, user_id=user_id
        )
        self.turns[identifier] = []
        return identifier

    async def list_conversations(
        self, *, limit: int = 50, offset: int = 0, owner: str | None = None
    ) -> Sequence[ConversationRecord]:
        ordered = sorted(
            (item for item in self.records.values() if owner is None or item.user_id == owner),
            key=lambda item: item.id,
        )
        return ordered[offset : offset + limit]

    async def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        return self.records.get(conversation_id)

    async def rename_conversation(self, conversation_id: str, title: str) -> bool:
        record = self.records.get(conversation_id)
        if record is None:
            return False
        self.records[conversation_id] = record.model_copy(update={"title": title})
        return True

    async def soft_delete_conversation(self, conversation_id: str) -> bool:
        if conversation_id not in self.records:
            return False
        self.deleted.append(conversation_id)
        del self.records[conversation_id]
        self.shares.pop(conversation_id, None)
        return True

    async def history(self, conversation_id: str, *, limit: int = 20) -> Sequence[Turn]:
        return [turn for turn, _ in self.turns.get(conversation_id, [])][-limit:]

    async def record_feedback(
        self,
        message_id: str,
        *,
        feedback: Feedback,
        reason: FeedbackReason | None = None,
        comment: str = "",
        owner: str | None = None,
    ) -> bool:
        del reason, comment, owner
        if not message_id.startswith("msg"):
            return False
        self.feedback.append((message_id, feedback.value))
        return True

    async def create_share(self, link: ShareLink, *, maximum_ttl_s: int) -> bool:
        if link.expires_at > datetime.now(UTC) + timedelta(seconds=maximum_ttl_s):
            msg = f"the share link for {link.conversation_id!r} outlives the ceiling"
            raise ValueError(msg)
        if link.conversation_id not in self.records:
            return False
        self.shares[link.conversation_id] = (
            link.token_hash,
            link.expires_at,
            min(link.shared_at, datetime.now(UTC)),
        )
        return True

    async def revoke_share(self, conversation_id: str) -> bool:
        if conversation_id not in self.records:
            return False
        self.shares.pop(conversation_id, None)
        return True

    async def shared_conversation(
        self, token_hash: str, *, now: datetime, sharing_enabled: bool
    ) -> Sequence[SharedTurn]:
        if not sharing_enabled or not token_hash:
            return []
        for conversation_id, (stored, expires, boundary) in self.shares.items():
            if stored != token_hash or expires <= now:
                continue
            return [
                SharedTurn(
                    role=turn.role,
                    content=turn.content,
                    citations=tuple(redact_for_anonymous(citation) for citation in turn.citations),
                )
                for turn, written in self.turns.get(conversation_id, [])
                if written <= boundary
            ]
        return []


@dataclass
class FakeTelemetry:
    """Query logs and audit entries, recorded in memory.

    ``fails`` makes every write raise, which is what a busy SQLite writer looks like from
    here. It exists so that "a search does not fail because a telemetry insert did" is a
    property a test can watch rather than a claim in a docstring.
    """

    queries: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    audits: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    fails: bool = False

    def _refuse(self) -> None:
        if self.fails:
            msg = "database is locked"
            raise OSError(msg)

    async def record_query(
        self,
        query: str,
        *,
        profile: str,
        chunk_ids: Sequence[str],
        confidence: float | None,
        elapsed_ms: int,
    ) -> str:
        self._refuse()
        identifier = f"q-{len(self.queries)}"
        self.queries.append(
            {
                "id": identifier,
                "query": query,
                "profile": profile,
                "chunks": len(list(chunk_ids)),
                "confidence": confidence,
                "elapsed_ms": elapsed_ms,
                "created_at": datetime.now(UTC).isoformat(),
            }
        )
        return identifier

    async def settle(self) -> None:
        """Nothing to wait for: rows are recorded synchronously."""

    async def query_logs(
        self, *, limit: int = 50, offset: int = 0
    ) -> tuple[Sequence[Mapping[str, object]], int]:
        newest = list(reversed(self.queries))
        return newest[offset : offset + limit], len(self.queries)

    async def record_audit(
        self,
        event_type: str,
        *,
        details: Mapping[str, object],
        actor: str | None = None,
        ip_address: str | None = None,
    ) -> None:
        self._refuse()
        self.audits.append(
            {
                "id": f"a-{len(self.audits)}",
                "event_type": event_type,
                "actor": actor,
                "ip_address": ip_address,
                "details": dict(details),
                "created_at": datetime.now(UTC).isoformat(),
            }
        )

    async def audit_logs(
        self, *, limit: int = 50, offset: int = 0, event_type: str | None = None
    ) -> tuple[Sequence[Mapping[str, object]], int]:
        chosen = [
            entry
            for entry in reversed(self.audits)
            if event_type is None or entry["event_type"] == event_type
        ]
        return chosen[offset : offset + limit], len(chosen)


@dataclass
class FakeRetriever:
    """A retriever that returns exactly the candidates it was given."""

    candidates: list[Candidate] = field(default_factory=list[Candidate])
    seen: list[Query] = field(default_factory=list[Query])
    expansion: QueryExpansion | None = None
    """What the glossary said, when a test is about that.

    ``None`` by default, which is what a directly-routed query carries — so every test that
    does not care about the glossary exercises the branch where there is nothing to report."""

    async def retrieve(self, query: Query) -> RetrievalResult:
        self.seen.append(query)
        return RetrievalResult(
            context=Context(query=query, passages=tuple(self.candidates)),
            candidates=list(self.candidates),
            confidence=Confidence(
                score=0.5, band=ConfidenceBand.MEDIUM, reason="a fake, so this is a constant"
            ),
            expansion=self.expansion,
        )


@dataclass
class FakeGenerator:
    """A generator that replies with a fixed script, one entry per call.

    Declares ``messages`` because that is the keyword the research loop refuses a generator for
    lacking — a fake without it could exercise neither the refusal nor the happy path, and the
    happy path would silently be testing a prompt nobody built.
    """

    replies: list[str] = field(default_factory=list[str])
    model_id: str = "fake/model"
    context_window: int = 32768
    seen: list[list[ChatMessage]] = field(default_factory=list[list[ChatMessage]])

    def generate(
        self,
        query: Query,
        context: Context,
        *,
        history: Sequence[ChatMessage] = (),
        documents: Mapping[str, Document] | None = None,
        messages: Sequence[ChatMessage] | None = None,
    ) -> AsyncIterator[Token]:
        del query, context, history, documents
        self.seen.append(list(messages or ()))
        return self._stream(self.replies.pop(0) if self.replies else "{}")

    async def _stream(self, reply: str) -> AsyncIterator[Token]:
        yield Token(text=reply)
        yield Token(finish_reason=FinishReason.STOP)


@dataclass
class FakeAnswerer:
    """An answerer that emits one delta and a final envelope."""

    text: str = "The client retries twice."
    calls: list[object] = field(default_factory=list[object])
    envelope: AnswerEnvelope | None = None
    """The final envelope, for a test the default cannot express.

    The default carries **no citations**, which is right for the tests about confidence, streaming
    and tenancy and wrong for anything asserting what a citation *reports* — and the difference was
    invisible until a guard was disabled and nothing went red, because no test on any surface had
    ever constructed an ``AnswerCitation`` through this path. A test needing a real citation sets
    one here rather than reaching past the service, so the payload is assembled by the code that
    assembles it in production.
    """

    def answer(
        self, request: AnswerRequest, result: AnswerResult | None = None
    ) -> AsyncIterator[AnswerEvent]:
        """Record the request, then hand back the stream.

        A plain function returning a generator rather than an async generator function,
        because the two have different *declared* return types and the protocol asks for an
        ``AsyncIterator``. The recording therefore happens when ``answer`` is called rather
        than when the stream is first iterated — which is what
        ``tests/app/test_tenancy.py`` relies on to prove the model was never reached.
        """
        del result
        self.calls.append(request)
        return self._events()

    async def _events(self) -> AsyncIterator[AnswerEvent]:
        final = self.envelope or AnswerEnvelope(
            text=self.text, corpus_consulted=True, confidence=0.5
        )
        yield AnswerEvent(kind=EventKind.DELTA, text=final.text)
        yield AnswerEvent(kind=EventKind.FINAL, envelope=final)


@dataclass
class FakeIngestion:
    """An ingest surface that records what it was asked to do."""

    report: RunReport = field(default_factory=lambda: RunReport(connector="local", discovered=1))
    paths: list[Path] = field(default_factory=list[Path])
    synced: list[str] = field(default_factory=list[str])
    sync_acquire_only: list[bool] = field(default_factory=list[bool])
    sync_retention: list[bool | None] = field(default_factory=list[bool | None])
    reindexed: list[str] = field(default_factory=list[str])
    reembed_runs: dict[str, ReembedRun] = field(default_factory=dict[str, ReembedRun])
    reembed_recoveries: int = 0
    reembed_recovery_outcome: ReembedRecovery | None = None
    legacy_migrations: int = 0
    """How many times a migration pass was started, whether or not it finished."""
    legacy_migration_results: list[LegacySnapshotMigration | BaseException] = field(
        default_factory=list[LegacySnapshotMigration | BaseException]
    )
    """Consumed one per call, first to last: a result is returned, an exception is raised. Once
    empty, every call returns an empty (nothing left to do) result."""
    legacy_migration_gate: asyncio.Event | None = None
    """When set, a call blocks on it after being counted, which is how a test holds the
    migration open mid-run."""
    imported: list[Path] = field(default_factory=list[Path])
    connectors: dict[str, object] = field(default_factory=dict[str, object])
    snapshot: AcquisitionRun | None = None
    snapshot_verified: bool = True
    vector_sweep: SweepResult = field(default_factory=SweepResult)
    """What one pass of the vector sweep reports. A clean index by default."""
    vector_sweeps: list[tuple[int, float]] = field(default_factory=list[tuple[int, float]])
    """Every pass asked for, as ``(batch, soft_delete_grace_s)``.

    Both recorded because both are settings, and a setting that parses but never reaches the
    sweep is indistinguishable from one that works until somebody changes it.
    """
    """Constructed connectors, by instance name, for :meth:`connector`.

    Deliberately populated by the test with an object built through the **real** factory rather
    than with a stub, because the thing under test is that sidecar generation reads a source's
    root and profiles from the connector a sync would run. A hand-built stand-in holding two
    attributes would make that assertion true by construction and false in the product.
    """

    asked: list[str] = field(default_factory=list[str])
    """Which instances :meth:`connector` was asked for, so a test can show it was consulted."""

    sweeps: list[tuple[int, bool]] = field(default_factory=list[tuple[int, bool]])
    """``(batch, dry_run)`` per corpus-wide re-parse, so a test can show what reached the port."""

    sweep: StaleSweep = field(
        default_factory=lambda: StaleSweep(
            selected=2, reparsed=2, unchanged=1, changed=1, chunks_new=1, chunks_kept=4
        )
    )
    """What the sweep reports. Deliberately not all-zeroes: a payload that dropped a field would
    still compare equal across surfaces if every count were the same number."""

    glossary_sweeps: list[tuple[int, bool]] = field(default_factory=list[tuple[int, bool]])
    """``(batch, dry_run)`` per glossary sweep, so a test can show what reached the port."""

    glossary_sweep: GlossarySweep = field(
        default_factory=lambda: GlossarySweep(
            selected=9,
            redetected=3,
            unchanged=1,
            changed=2,
            entries_before=5,
            entries_after=7,
            failed=4,
            superseded=6,
            unrepairable=8,
        )
    )
    """What the glossary sweep reports, and every number here is different for the same reason
    the one above gives: a payload that dropped ``changed`` would still compare equal across
    three surfaces if ``changed`` and ``unchanged`` happened to match."""

    def authoring_lease(self, source: str) -> nullcontext[None]:
        return nullcontext()

    async def index_authored_path(self, path: Path, *, name: str, force: bool = False) -> RunReport:
        return await self.index_path(path, name=name, force=force)

    async def index_path(
        self,
        path: Path,
        *,
        name: str,
        limit: int | None = None,
        force: bool = False,
        watching: Watching | None = None,
    ) -> RunReport:
        del name, limit, force
        self.paths.append(path)
        if watching is not None:
            # Reported once, so that a caller streaming progress sees this fake do the thing
            # the real one does rather than a silence a test would have to know to expect.
            watching(f"{path}: 1 indexed, 0 unchanged, 0 failed")
        return self.report

    failure: Exception | None = None
    """What the next sync raises instead of reporting, or ``None`` to report the run.

    A field rather than a subclass per failure, because what a caller does with a refusal depends
    on the refusal's *type* — the scheduler tells "nobody has signed in" from "the instance is
    down" that way — and a test of that has to be able to choose which one arrives. Recorded
    before it is raised, so ``synced`` still says the sync was attempted.
    """

    async def sync(
        self,
        connector: str,
        *,
        limit: int | None = None,
        watching: Watching | None = None,
        acquire_only: bool = False,
        retain_source_bytes: bool | None = None,
    ) -> RunReport:
        del limit
        self.synced.append(connector)
        self.sync_acquire_only.append(acquire_only)
        self.sync_retention.append(retain_source_bytes)
        if self.failure is not None:
            raise self.failure
        if watching is not None:
            watching(f"{connector}: 1 indexed, 0 unchanged, 0 failed")
        return self.report

    async def connector(self, name: str) -> Any:
        """The constructed connector for a configured source.

        Raises:
            UnknownComponentError: Nothing was registered under that name — the container's own
                failure, raised here so a service that lets it escape untranslated is visible.
        """
        from manicule.core.errors import UnknownComponentError  # noqa: PLC0415

        self.asked.append(name)
        built = self.connectors.get(name)
        if built is None:
            msg = f"no connector named {name!r} in configuration"
            raise UnknownComponentError(msg)
        return built

    reconcile_result: Reconciliation | None = None
    """What the next pass reports, or ``None`` for a clean pass over a connector with ids to hide.

    The default names source ids on purpose: the port is allowed to carry them, the service is
    not allowed to pass them on, and a test of that needs ids there to leak.
    """
    reconcile_failure: Exception | None = None
    reconcile_calls: list[tuple[str, bool, float]] = field(
        default_factory=list[tuple[str, bool, float]]
    )
    """``(connector, dry_run, max_delete_fraction)`` per pass asked for."""
    resolve_result: Reconciliation | None = None
    resolve_calls: list[tuple[str, bool]] = field(default_factory=list[tuple[str, bool]])
    """``(connector, confirm)`` per proposal resolution asked for."""

    eligibility_state: ReconciliationStanding | None = None
    """What the fake tells an ``eligible`` test the connector's standing is, when one is given.

    ``None`` means the real answer: eligible. A test sets it to the state another pass just left
    behind, to show an automatic pass stepping aside after it queued for the guard.
    """

    async def reconcile(
        self,
        connector: str,
        *,
        dry_run: bool,
        max_delete_fraction: float,
        eligible: Callable[[ReconciliationStanding], bool] | None = None,
    ) -> Reconciliation:
        if (
            eligible is not None
            and self.eligibility_state is not None
            and not eligible(self.eligibility_state)
        ):
            return Reconciliation(connector=connector, skipped=True)
        self.reconcile_calls.append((connector, dry_run, max_delete_fraction))
        if self.reconcile_failure is not None:
            raise self.reconcile_failure
        if self.reconcile_result is not None:
            return self.reconcile_result
        return Reconciliation(
            connector=connector,
            seen=11,
            deleted=() if dry_run else ("secret-id-1", "secret-id-2"),
            live_count=13,
            missing_count=2,
            applied_count=0 if dry_run else 2,
            dry_run=dry_run,
        )

    async def resolve_proposal(self, connector: str, *, confirm: bool) -> Reconciliation:
        self.resolve_calls.append((connector, confirm))
        if self.resolve_result is not None:
            return self.resolve_result
        return Reconciliation(
            connector=connector,
            live_count=13,
            missing_count=5,
            applied_count=5 if confirm else 0,
        )

    async def snapshot_status(self, connector: str) -> tuple[AcquisitionRun, bool] | None:
        if self.snapshot is None or self.snapshot.connector != connector:
            return None
        return self.snapshot, False

    async def snapshot_verify(self, run_id: str) -> tuple[AcquisitionRun, bool] | None:
        if self.snapshot is None or self.snapshot.id != run_id:
            return None
        return self.snapshot, self.snapshot_verified

    rebuild_missing_count: int = 0
    rebuild_failure: Exception | None = None
    rebuild_lease: tuple[str, datetime] | None = None
    """Owner and expiry of the generation :meth:`rebuild_status` reports, when one is held.

    Unset by default, because that is what a generation left behind by a dead worker looks
    like: a durable row still describing unfinished work with nobody on it.
    """

    async def rebuild_plan(self, snapshot_run_id: str) -> RebuildEstimate:
        if self.rebuild_failure is not None:
            raise self.rebuild_failure
        return RebuildEstimate(
            generation_id="aggregate-generation",
            snapshot_run_id=snapshot_run_id,
            documents=2,
            expected_items=2,
            known_source_bytes=101,
            estimated_chunks=7,
            estimated_seconds=3.5,
            estimated_peak_memory_bytes=2048,
            estimated_temporary_bytes=4096,
            missing_count=self.rebuild_missing_count,
            refusal=(
                RebuildRefusalCode.MISSING_LOCAL_INPUT if self.rebuild_missing_count else None
            ),
        )

    async def rebuild_run(self, snapshot_run_id: str, owner: str) -> RebuildCheckpoint:
        del snapshot_run_id, owner
        if self.rebuild_failure is not None:
            raise self.rebuild_failure
        return RebuildCheckpoint(
            generation_id="aggregate-generation",
            state=RebuildState.PUBLISHED,
            expected_items=2,
            next_sequence=2,
            documents_built=2,
            chunks_built=7,
            vectors_reused=0,
            vectors_embedded=7,
        )

    async def rebuild_status(self, generation_id: str) -> RebuildCheckpoint | None:
        if self.rebuild_failure is not None:
            raise self.rebuild_failure
        owner, expires_at = self.rebuild_lease or (None, None)
        return RebuildCheckpoint(
            generation_id=generation_id,
            state=RebuildState.BUILDING,
            expected_items=2,
            next_sequence=1,
            documents_built=1,
            chunks_built=3,
            vectors_reused=0,
            vectors_embedded=3,
            lease_owner=owner,
            lease_generation=1 if owner else 0,
            lease_expires_at=expires_at,
        )

    async def reindex(self, document_id: str) -> ReindexReport:
        self.reindexed.append(document_id)
        return ReindexReport(documents=1, chunks=3)

    @staticmethod
    def _reembed_run(run_id: str) -> ReembedRun:
        live = LivePublication("live", "old-fingerprint", "inventory")
        return ReembedRun(
            id=run_id,
            commitment=ReembedCommitment(
                plan=ReembedPlan(
                    documents=2,
                    chunks=7,
                    input_bytes=101,
                    estimated_seconds=3.5,
                    peak_memory_bytes=2048,
                    temporary_disk_bytes=4096,
                ),
                snapshot=CorpusSnapshot("private-snapshot", "revision", live),
                target_fingerprint="private-target-config",
                target_config="private-weights-path",
                target_dimension=5,
                inventory_digest="private-inventory",
                chunk_inventory_digest="private-chunks",
            ),
        )

    async def reembed_plan(self) -> tuple[ReembedPlan, str, int]:
        run = self._reembed_run("dry-run")
        return run.commitment.plan, "aggregate-target-identity", 5

    async def reembed_start(self, run_id: str, owner_token: str) -> ReembedRun:
        del owner_token
        run = self._reembed_run(run_id)
        self.reembed_runs[run_id] = run
        return run

    async def reembed_resume(self, run_id: str, owner_token: str) -> ReembedRun:
        del owner_token
        run = self.reembed_runs.get(run_id)
        if run is None:
            raise UnknownEntityError("no durable re-embedding run has that id")
        run = replace(
            run,
            state=ReembedState.PUBLISHED,
            documents_completed=run.commitment.plan.documents,
            chunks_completed=run.commitment.plan.chunks,
            workspace_documents_completed=run.commitment.plan.documents,
            workspace_chunks_completed=run.commitment.plan.chunks,
        )
        self.reembed_runs[run_id] = run
        return run

    async def reembed_status(self, run_id: str) -> ReembedRun | None:
        return self.reembed_runs.get(run_id)

    async def reembed_abandon(self, run_id: str, owner_token: str) -> ReembedRun:
        del owner_token
        run = self.reembed_runs.get(run_id)
        if run is None:
            raise UnknownEntityError("no durable re-embedding run has that id")
        run = replace(run, state=ReembedState.FAILED, failure="abandoned")
        self.reembed_runs[run_id] = run
        return run

    async def reembed_cleanup(self, run_id: str) -> bool:
        return self.reembed_runs.pop(run_id, None) is not None

    async def reembed_recover_pending(self) -> ReembedRecovery:
        self.reembed_recoveries += 1
        return self.reembed_recovery_outcome or ReembedRecovery(recovered=len(self.reembed_runs))

    async def migrate_legacy_snapshots(self) -> LegacySnapshotMigration:
        self.legacy_migrations += 1
        if self.legacy_migration_gate is not None:
            await self.legacy_migration_gate.wait()
        if not self.legacy_migration_results:
            return LegacySnapshotMigration()
        outcome = self.legacy_migration_results.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def reparse_stale(self, *, batch: int, dry_run: bool = False) -> StaleSweep:
        self.sweeps.append((batch, dry_run))
        if dry_run:
            return StaleSweep(dry_run=True, selected=self.sweep.selected)
        return self.sweep

    async def drain_acquisition_history(self) -> None:
        """The fake backend has no durable journal to prune."""

    async def sweep_vectors(
        self, *, batch: int, soft_delete_grace_s: float, opportunistic: bool = False
    ) -> SweepResult:
        self.vector_sweeps.append((batch, soft_delete_grace_s))
        return self.vector_sweep

    async def glossary_fingerprint(self) -> GlossaryFingerprint:
        """The real one, deliberately, rather than a stand-in with made-up fields.

        ``status`` renders it and ``doctor`` compares a stored column against it, so a fake
        value here would let a payload carry a shape the product never produces — and this is
        the surface where the two are asserted equal across CLI, HTTP and MCP.
        """
        from manicule.ingest.glossary_lineage import glossary_fingerprint  # noqa: PLC0415

        return glossary_fingerprint()

    async def configured_index_fingerprints(self) -> tuple[str, str]:
        return "", ""

    async def physical_index_fingerprint(self) -> str | None:
        return None

    relation_sweeps: list[tuple[int, bool]] = field(default_factory=list[tuple[int, bool]])
    """``(batch, dry_run)`` per relation sweep, so a test can show what reached the port."""

    relation_sweep: RelationSweep = field(
        default_factory=lambda: RelationSweep(selected=7, rescanned=4, failed=2, unrepairable=1)
    )
    """What the relation sweep reports. Every number different, for the reason the two above
    give: a payload that dropped a field would still compare equal across surfaces if two of
    them happened to match."""

    async def rescan_stale_relations(self, *, batch: int, dry_run: bool = False) -> RelationSweep:
        self.relation_sweeps.append((batch, dry_run))
        return replace(self.relation_sweep, dry_run=dry_run)

    reembed_sweeps: list[tuple[int, bool]] = field(default_factory=list[tuple[int, bool]])
    """``(batch, dry_run)`` per in-place re-embed, so a test can show what reached the port."""

    reembed_sweep: ReembedSweep = field(
        default_factory=lambda: ReembedSweep(
            selected=9, reembedded=6, chunks=23, failed=2, unrepairable=1
        )
    )
    """What the in-place re-embed reports. Every number different, on the relation sweep's
    reasoning above."""

    async def reembed_all(self, *, batch: int, dry_run: bool = False) -> ReembedSweep:
        self.reembed_sweeps.append((batch, dry_run))
        return replace(self.reembed_sweep, dry_run=dry_run)

    async def redetect_stale_glossary(self, *, batch: int, dry_run: bool = False) -> GlossarySweep:
        self.glossary_sweeps.append((batch, dry_run))
        if dry_run:
            return GlossarySweep(dry_run=True, selected=self.glossary_sweep.selected)
        return self.glossary_sweep

    async def import_archive(self, path: Path, *, force: bool = False) -> RunReport:
        del force
        self.imported.append(path)
        return self.report


@dataclass
class FakeMaintenance:
    """Whole-installation operations, recorded rather than performed."""

    revision: str | None = "abc123"
    workspace_rows: list[tuple[str, str, str]] = field(
        default_factory=lambda: [("default", "default", "personal")]
    )
    reset: ResetOutcome = field(default_factory=ResetOutcome)
    resets: int = 0
    """How many times the index was actually emptied.

    Counted so a test can assert that a command which *refused* wrote nothing. An exit status
    says the command stopped; it does not say it stopped before doing the thing.
    """
    backups: list[tuple[Path, bool]] = field(default_factory=list[tuple[Path, bool]])
    """Every backup asked for, with the target and whether an insecure one was consented to.

    Recorded because ``--allow-insecure-target`` crosses four layers to reach storage, and a
    flag that parses but never arrives is indistinguishable from one that works right up until
    somebody needs it.
    """
    exports: list[tuple[Path, bool]] = field(default_factory=list[tuple[Path, bool]])
    """Every export asked for, on the same terms and for the same reason as :attr:`backups`."""
    backup_error: Exception | None = None
    """Raised instead of writing, for tests about how a refusal reaches the caller."""
    migrations: list[bool] = field(default_factory=list[bool])
    """Every vector migration asked for, and whether it was a plan.

    Recorded rather than counted, because the thing worth asserting is that a plan stayed a
    plan: a command that reported "would copy" having actually copied looks identical in an
    exit status.
    """
    migration_error: Exception | None = None
    """Raised instead of copying, for tests about how each refusal reaches the caller."""
    vector_index: AnnIndexState | None = field(
        default_factory=lambda: AnnIndexState(
            lifecycle=AnnLifecycle.EXHAUSTIVE, threshold=100_000, rows=1
        )
    )
    """What the vector store reports about its ANN index, or ``None`` for a store with none.

    Defaults to a small corpus below the threshold, which is what a fake backend's corpus is:
    exhaustive, exact, and nothing due. Tests about the transition set it themselves.
    """
    vector_index_builds: list[tuple[bool, bool]] = field(default_factory=list[tuple[bool, bool]])
    """Every build asked for, as ``(force, dry_run)``.

    A dry run that reached storage as a real build is the failure this records — the same
    reason :attr:`backups` records its flag.
    """
    vector_checksums: VectorChecksumCoverage | None = field(
        default_factory=lambda: VectorChecksumCoverage(rows=1, recorded=1)
    )
    """Coverage the vector store reports, or ``None`` for a store that keeps no checksums.

    Defaults to a fully covered one-row corpus, which is what a fake backend's corpus is after
    a write by any build that has this contract. Tests about an upgrade set it themselves.
    """
    vector_checksum_backfills: list[tuple[int, bool]] = field(
        default_factory=list[tuple[int, bool]]
    )
    """Every backfill asked for, as ``(limit, dry_run)``, on the same terms as the index build."""

    async def schema_revision(self) -> str | None:
        return self.revision

    async def backup(
        self, target: Path, *, allow_insecure_target: bool = False
    ) -> Mapping[str, object]:
        self.backups.append((target, allow_insecure_target))
        if self.backup_error is not None:
            raise self.backup_error
        return {
            "created_at": "2026-01-01T00:00:00Z",
            "files": [],
            "counts": {},
            "path": str(target),
        }

    async def restore(self, source: Path, *, force: bool = False) -> Mapping[str, object]:
        del force
        return {"files": [], "path": str(source)}

    async def reset_index(self) -> ResetOutcome:
        self.resets += 1
        return self.reset

    async def vector_index_state(self) -> AnnIndexState | None:
        return self.vector_index

    async def build_vector_index(
        self, *, force: bool = False, dry_run: bool = False
    ) -> AnnIndexBuild | None:
        self.vector_index_builds.append((force, dry_run))
        if self.vector_index is None:
            return None
        return AnnIndexBuild(
            before=self.vector_index,
            after=self.vector_index,
            built=not dry_run and self.vector_index.due,
            dry_run=dry_run,
        )

    async def vector_checksum_coverage(
        self, *, recompute: bool = False
    ) -> VectorChecksumCoverage | None:
        coverage = self.vector_checksums
        if coverage is None or not recompute:
            return coverage
        return replace(coverage, verified=coverage.recorded, recomputed=True)

    async def backfill_vector_checksums(
        self, *, limit: int, dry_run: bool = False
    ) -> VectorChecksumBackfill | None:
        self.vector_checksum_backfills.append((limit, dry_run))
        coverage = self.vector_checksums
        if coverage is None:
            return None
        return VectorChecksumBackfill(remaining=coverage.unverified, dry_run=dry_run)

    async def migrate_vectors(
        self, *, report: Callable[[str], None] | None = None, dry_run: bool = True
    ) -> VectorMigration:
        if self.migration_error is not None:
            raise self.migration_error
        if report is not None:
            report("copying 2 vector(s)")
        self.migrations.append(dry_run)
        return VectorMigration(
            storage_name="manicule_0123456789abcdef_chunks__deadbeef",
            generation="legacy",
            dimension=8,
            source_rows=2,
            copied=0 if dry_run else 2,
            unverified=0,
            dry_run=dry_run,
        )

    async def plan_reset_derived(self) -> LifecyclePlan:
        return LifecyclePlan(operation=LifecycleOperation.RESET_DERIVED)

    async def reset_derived(self) -> LifecycleOutcome:
        self.resets += 1
        return LifecycleOutcome(operation=LifecycleOperation.RESET_DERIVED)

    async def plan_derived_generation_cleanup(self) -> LifecyclePlan:
        return LifecyclePlan(operation=LifecycleOperation.CLEANUP_DERIVED_GENERATIONS)

    async def cleanup_derived_generations(self) -> LifecycleOutcome:
        return LifecycleOutcome(operation=LifecycleOperation.CLEANUP_DERIVED_GENERATIONS)

    async def plan_source_history_release(self, cutoff: datetime) -> LifecyclePlan:
        del cutoff
        return LifecyclePlan(operation=LifecycleOperation.RELEASE_SOURCE_HISTORY)

    async def release_source_history(self, cutoff: datetime) -> LifecycleOutcome:
        del cutoff
        return LifecycleOutcome(operation=LifecycleOperation.RELEASE_SOURCE_HISTORY)

    async def plan_snapshot_deletion(self, run_id: str) -> LifecyclePlan:
        del run_id
        return LifecyclePlan(
            operation=LifecycleOperation.DELETE_SNAPSHOT,
            confirmation="fake-confirmation",
        )

    async def delete_snapshot(self, run_id: str, *, confirmation: str) -> LifecycleOutcome:
        del run_id, confirmation
        return LifecycleOutcome(operation=LifecycleOperation.DELETE_SNAPSHOT)

    async def export_corpus(
        self, target: Path, *, allow_insecure_target: bool = False
    ) -> tuple[int, int]:
        self.exports.append((target, allow_insecure_target))
        return 0, 0

    async def workspaces(self) -> Sequence[tuple[str, str, str]]:
        return list(self.workspace_rows)


@dataclass
class FakeKeys:
    """API keys, held in memory.

    A key's owner is its summary's ``user_id``; ``None`` is the operator at the command line, as
    ``api_keys.user_id`` is NULL. ``memberships`` stands in for the real store's join against
    :class:`~manicule.storage.models.WorkspaceMember`: a mapping from user id to that person's
    current role, or absent for a person who is not a member here at all. ``None`` for a role
    means "a member row exists and is disabled" — present in the map, unusable — which is a
    state a test needs to be able to construct and that plain absence cannot represent.
    """

    issued: list[ApiKeySummary] = field(default_factory=list[ApiKeySummary])
    workspace: str = "default"
    secrets: dict[str, ApiKeySummary] = field(default_factory=dict[str, ApiKeySummary])
    revoked: set[str] = field(default_factory=set[str])
    memberships: dict[str, str | None] = field(default_factory=dict[str, "str | None"])
    people: FakeUsers | None = None
    """The people store, when a test wants an owner's standing read from it.

    ``memberships`` above is for a test that seeds a role by hand. When it names nobody and a
    people store is attached, the owner's role is whatever that store says it is, as the real
    store's join reads the one ``workspace_members`` table both halves share.
    """

    def _owner_role(self, user_id: str) -> str | None:
        if user_id in self.memberships:
            return self.memberships[user_id]
        if self.people is None:
            return None
        membership = self.people.memberships.get((self.workspace, user_id))
        if membership is None or membership.get("disabled"):
            return None
        return str(membership["role"])

    async def issue(
        self,
        name: str,
        *,
        role: str,
        expires_days: int | None = None,
        user_id: str | None = None,
        allowed_ips: Sequence[str] = (),
        rate_limit: int | None = None,
    ) -> tuple[ApiKeySummary, str]:
        summary = ApiKeySummary(
            id=f"key-{len(self.issued)}",
            name=name,
            prefix="mnk_abc",
            role=role,
            workspace=self.workspace,
            created_at=datetime.now(UTC).isoformat(),
            expires_at=(
                (datetime.now(UTC) + timedelta(days=expires_days)).isoformat()
                if expires_days
                else None
            ),
            user_id=user_id,
            allowed_ips=tuple(allowed_ips),
            rate_limit=rate_limit,
        )
        self.issued.append(summary)
        secret = f"mnk_secret_{summary.id}"
        self.secrets[secret] = summary
        return summary, secret

    async def list_keys(self, *, owner: str | None = None) -> Sequence[ApiKeySummary]:
        if owner is None:
            return list(self.issued)
        return [summary for summary in self.issued if summary.user_id == owner]

    async def revoke(
        self, name_or_id: str, *, restrict_to_owner: str | None = None
    ) -> ApiKeySummary:
        for summary in self.issued:
            if name_or_id in {summary.id, summary.name}:
                if restrict_to_owner is not None and summary.user_id != restrict_to_owner:
                    break
                self.revoked.add(summary.id)
                return summary
        msg = f"no API key named {name_or_id!r} in workspace {self.workspace!r}"
        raise UnknownEntityError(msg)

    async def verify(self, secret: str, *, address: str = "") -> ApiKeySummary | None:
        """Resolve a secret the same way the real store does: by lookup, then by predicate.

        Revoked and expired keys are refused here rather than merely absent from ``issued``,
        because "the key exists and is no longer usable" is the case a surface test has to be
        able to construct. An owned key additionally resolves only while ``memberships`` names a
        live role for its owner, capped at the lesser of the two roles — see ``memberships``'
        own docstring for what a disabled membership looks like here.
        """
        summary = self.secrets.get(secret)
        if summary is None or summary.id in self.revoked:
            return None
        if summary.expires_at and datetime.fromisoformat(summary.expires_at) <= datetime.now(UTC):
            return None
        if summary.allowed_ips and not _address_in(address, summary.allowed_ips):
            return None
        if summary.user_id is None:
            return summary
        member_role = self._owner_role(summary.user_id)
        if member_role is None:
            return None
        rank = {"viewer": 0, "member": 1, "admin": 2}
        effective = summary.role if rank[summary.role] <= rank[member_role] else member_role
        return summary.model_copy(update={"role": effective})


def _address_in(address: str, allowed_ips: Sequence[str]) -> bool:
    from ipaddress import ip_address, ip_network  # noqa: PLC0415 - only this fake needs it

    if not address:
        return False
    try:
        parsed = ip_address(address)
    except ValueError:
        return False
    return any(parsed in ip_network(entry, strict=False) for entry in allowed_ips)


@dataclass
class FakeSecurityAlerts:
    """Recorded security alerts, held in memory."""

    alerts: list[dict[str, object]] = field(default_factory=list[dict[str, object]])

    async def record_alert(self, kind: str, subject: str, *, details: Mapping[str, object]) -> str:
        identifier = f"alert-{len(self.alerts)}"
        self.alerts.append(
            {
                "id": identifier,
                "kind": kind,
                "subject": subject,
                "details": dict(details),
                "created_at": datetime.now(UTC).isoformat(),
                "acknowledged_at": None,
                "acknowledged_by": None,
            }
        )
        return identifier

    async def list_alerts(
        self, *, unacknowledged_only: bool = False, limit: int = 50, offset: int = 0
    ) -> tuple[Sequence[Mapping[str, object]], int]:
        chosen = [
            row
            for row in reversed(self.alerts)
            if not unacknowledged_only or row["acknowledged_at"] is None
        ]
        return chosen[offset : offset + limit], len(chosen)

    async def acknowledge_alert(self, alert_id: str, *, by: str) -> Mapping[str, object] | None:
        for row in self.alerts:
            if row["id"] == alert_id:
                row["acknowledged_at"] = datetime.now(UTC).isoformat()
                row["acknowledged_by"] = by
                return row
        return None


@dataclass
class FakeUsers:
    """People, memberships and sessions, held in memory and scoped the way the real store is.

    ``workspace`` is this handle's tenant, and every membership and session read filters on it.
    ``resolves`` counts every call to :meth:`resolve_session`, so a surface test can prove a
    forged cookie was refused *before* anything was looked up rather than by the lookup.

    ``guards_last_admin`` is the store's own last-administrator check, on by default like the
    real store's. A test that wants to see the *service's* check fire turns it off, which is the
    fake breaking its half of the bargain on purpose.
    """

    workspace: str = "default"
    people: dict[str, dict[str, object]] = field(default_factory=dict[str, dict[str, object]])
    memberships: dict[tuple[str, str], dict[str, object]] = field(
        default_factory=dict[tuple[str, str], dict[str, object]]
    )
    sessions: dict[str, dict[str, object]] = field(default_factory=dict[str, dict[str, object]])
    keys: Keys | None = None
    resolves: int = 0
    guards_last_admin: bool = True

    def _summary(self, user_id: str, workspace: str) -> UserSummary:
        person = self.people[user_id]
        membership = self.memberships[(workspace, user_id)]
        return UserSummary(
            id=user_id,
            provider=str(person["provider"]),
            email=str(person.get("email") or ""),
            name=str(person.get("name") or ""),
            role=str(membership["role"]),
            workspace=workspace,
            disabled=bool(membership.get("disabled")),
            created_at=str(membership.get("created_at", "")),
            last_login_at=str(person.get("last_login_at", "")),
            has_password=person.get("password_hash") is not None,
            sessions=self._live(user_id, workspace),
        )

    def _live(self, user_id: str, workspace: str) -> int:
        now = datetime.now(UTC)
        return sum(
            1
            for record in self.sessions.values()
            if record["user_id"] == user_id
            and record["workspace"] == workspace
            and not record.get("revoked")
            and cast("datetime", record["expires_at"]) > now
        )

    def _by_subject(self, provider: str, subject: str) -> str | None:
        for user_id, person in self.people.items():
            if person["provider"] == provider and person["subject"] == subject:
                return user_id
        return None

    async def member_by_subject(self, provider: str, subject: str) -> UserSummary | None:
        user_id = self._by_subject(provider, subject)
        if user_id is None or (self.workspace, user_id) not in self.memberships:
            return None
        return self._summary(user_id, self.workspace)

    async def admit(self, profile: Profile, *, role: str, must_be_new: bool = False) -> UserSummary:
        user_id = self._by_subject(profile.provider, profile.subject)
        if (
            must_be_new
            and user_id is not None
            and ((self.workspace, user_id) in self.memberships or profile.provider == "local")
        ):
            msg = f"{profile.subject!r} is already a member of workspace {self.workspace!r}"
            raise NameInUseError(msg)
        now = datetime.now(UTC).isoformat()
        if user_id is None:
            user_id = f"user-{len(self.people)}"
            self.people[user_id] = {"provider": profile.provider, "subject": profile.subject}
        self.people[user_id].update(
            email=profile.verified_email or None, name=profile.name or None, last_login_at=now
        )
        self.memberships.setdefault(
            (self.workspace, user_id), {"role": role, "disabled": False, "created_at": now}
        )
        return self._summary(user_id, self.workspace)

    def add_member(
        self,
        user_id: str,
        *,
        role: str = "member",
        email: str = "",
        provider: str = "google",
        workspace: str | None = None,
        disabled: bool = False,
    ) -> None:
        """Seed one member directly, for a test that is not about signing in."""
        self.people.setdefault(
            user_id,
            {"provider": provider, "subject": f"sub-{user_id}", "email": email, "name": ""},
        )
        self.memberships[(workspace or self.workspace, user_id)] = {
            "role": role,
            "disabled": disabled,
            "created_at": datetime.now(UTC).isoformat(),
        }

    async def begin_session(
        self, user_id: str, *, max_age_s: int, key_id: str | None = None
    ) -> tuple[str, str, str]:
        token = f"session-token-{len(self.sessions)}"
        expires = datetime.now(UTC) + timedelta(seconds=max_age_s)
        self.sessions[token] = {
            "id": f"session-{len(self.sessions)}",
            "user_id": user_id,
            "workspace": self.workspace,
            "expires_at": expires,
            "revoked": False,
            "key_id": key_id,
        }
        return str(self.sessions[token]["id"]), expires.isoformat(), token

    async def resolve_session(self, token: str, *, address: str = "") -> UserSummary | None:
        self.resolves += 1
        record = self.sessions.get(token)
        if record is None or record["workspace"] != self.workspace or record.get("revoked"):
            return None
        if cast("datetime", record["expires_at"]) <= datetime.now(UTC):
            return None
        membership = self.memberships.get((self.workspace, str(record["user_id"])))
        if membership is None or membership.get("disabled"):
            return None
        summary = self._summary(str(record["user_id"]), self.workspace)
        key_id = record.get("key_id")
        if key_id is None:
            return summary
        # A session a key started is only as good as the key, as the real store joins it.
        role = self._key_session_role(str(key_id), summary.role, address)
        if role is None or not isinstance(self.keys, FakeKeys):
            return None
        key = next(k for k in self.keys.issued if k.id == key_id)
        return summary.model_copy(
            update={
                "role": role,
                "session_key_id": key.id,
                "session_rate_limit": key.rate_limit,
            }
        )

    def _key_session_role(self, key_id: str, member_role: str, address: str) -> str | None:
        """The role a key-started session carries, or ``None`` when the key no longer allows it."""
        keys = self.keys
        if not isinstance(keys, FakeKeys):
            return None
        key = next((k for k in keys.issued if k.id == key_id), None)
        expired = bool(
            key and key.expires_at and datetime.fromisoformat(key.expires_at) <= datetime.now(UTC)
        )
        misplaced = bool(key and key.allowed_ips and not _address_in(address, key.allowed_ips))
        if key is None or key.id in keys.revoked or expired or misplaced:
            return None
        rank = {"viewer": 0, "member": 1, "admin": 2}
        return key.role if rank[key.role] <= rank[member_role] else member_role

    async def end_session(self, token: str) -> bool:
        record = self.sessions.get(token)
        if record is None or record["workspace"] != self.workspace or record.get("revoked"):
            return False
        record["revoked"] = True
        return True

    async def end_sessions(self, user_id: str) -> int:
        ended = 0
        for record in self.sessions.values():
            if (
                record["user_id"] == user_id
                and record["workspace"] == self.workspace
                and not record.get("revoked")
            ):
                record["revoked"] = True
                ended += 1
        return ended

    async def password_hash_for(self, user_id: str) -> str | None:
        person = self.people.get(user_id)
        membership = self.memberships.get((self.workspace, user_id))
        if person is None or membership is None or membership.get("disabled"):
            return None
        if person.get("provider") != "local":
            return None
        stored = person.get("password_hash")
        return str(stored) if stored is not None else None

    async def set_password(
        self,
        user_id: str,
        password_hash: str | None,
        *,
        expected: str | None = None,
        require_expected: bool = False,
    ) -> bool:
        person = self.people.get(user_id)
        if person is None or person.get("provider") != "local":
            return False
        if require_expected and person.get("password_hash") != expected:
            return False
        person["password_hash"] = password_hash
        for record in self.sessions.values():
            if record["user_id"] == user_id:
                record["revoked"] = True
        return True

    async def list_members(self) -> Sequence[UserSummary]:
        return [
            self._summary(user_id, workspace)
            for (workspace, user_id) in self.memberships
            if workspace == self.workspace
        ]

    async def find_members(self, user_or_email: str) -> Sequence[UserSummary]:
        wanted = user_or_email.strip().lower()
        return [
            member
            for member in await self.list_members()
            if member.id.lower() == wanted
            or (member.email and member.email.lower() == wanted)
            or (
                member.provider == "local"
                and str(self.people[member.id].get("subject", "")).lower() == wanted
            )
        ]

    async def count_admins(self) -> int:
        return sum(
            1
            for (workspace, _), membership in self.memberships.items()
            if workspace == self.workspace
            and membership["role"] == "admin"
            and not membership.get("disabled")
        )

    async def standing_in(self, user_id: str, workspaces: Sequence[str]) -> frozenset[str]:
        return frozenset(
            workspace
            for (workspace, member), membership in self.memberships.items()
            if member == user_id and workspace in workspaces and not membership.get("disabled")
        )

    async def update_member(
        self, user_id: str, *, role: str | None = None, disabled: bool | None = None
    ) -> MemberChange:
        membership = self.memberships.get((self.workspace, user_id))
        if membership is None:
            msg = f"no member {user_id!r} in workspace {self.workspace!r}"
            raise UnknownEntityError(msg)
        previous_role = str(membership["role"])
        previously_disabled = bool(membership.get("disabled"))
        new_role = role if role is not None else previous_role
        new_disabled = disabled if disabled is not None else previously_disabled
        was_admin = previous_role == "admin" and not previously_disabled
        stays_admin = new_role == "admin" and not new_disabled
        if (
            self.guards_last_admin
            and was_admin
            and not stays_admin
            and await self.count_admins() <= 1
        ):
            msg = f"{user_id} is the last enabled administrator"
            raise PolicyError(msg)
        membership["role"] = new_role
        membership["disabled"] = new_disabled
        sessions_revoked = keys_revoked = 0
        if new_disabled and not previously_disabled:
            sessions_revoked = await self.end_sessions(user_id)
            if self.people[user_id].get("provider") == "local":
                self.people[user_id]["password_hash"] = None
            if isinstance(self.keys, FakeKeys):
                for summary in self.keys.issued:
                    owned = summary.user_id == user_id
                    if owned and summary.id not in self.keys.revoked:
                        self.keys.revoked.add(summary.id)
                        keys_revoked += 1
        return MemberChange(
            member=self._summary(user_id, self.workspace),
            previous_role=previous_role,
            previously_disabled=previously_disabled,
            sessions_revoked=sessions_revoked,
            keys_revoked=keys_revoked,
        )


@dataclass
class LeakyUsers(FakeUsers):
    """A people store that ignores its workspace scope. **Deliberately broken.**

    It resolves a session whatever workspace minted it, and lists every membership it holds,
    whichever workspace it belongs to — what the store looks like written without the
    ``WHERE workspace_id = ...`` its every statement carries. It exists so the service's own
    check on the way out can be seen to fire; against a correct store that check never would.
    """

    @override
    async def resolve_session(self, token: str, *, address: str = "") -> UserSummary | None:
        self.resolves += 1
        record = self.sessions.get(token)
        if record is None:
            return None
        return self._summary(str(record["user_id"]), str(record["workspace"]))

    @override
    async def list_members(self) -> Sequence[UserSummary]:
        return [self._summary(user_id, workspace) for (workspace, user_id) in self.memberships]


@dataclass
class FakeRetained:
    """Retained bytes over a plain map, keyed by digest exactly as the real store is.

    Content-addressed and therefore workspace-blind, which is not a simplification: the real
    :class:`~manicule.storage.blobs.BlobStore` is too, because one blob is shared by every
    workspace that indexed the same bytes. The scoping that matters happens before this is
    reached, when the caller proves it owns the document whose ``original_ref`` it is about to
    look up — so a test that reaches a digest any other way is testing the wrong boundary.

    A digest that is absent returns ``None`` rather than raising, which is the real store's
    answer for bytes the retention sweep has reclaimed.
    """

    data: dict[str, bytes] = field(default_factory=dict[str, bytes])

    async def get(self, digest: str) -> bytes | None:
        return self.data.get(digest)


@dataclass
class FakeBackend:
    """Everything the service is given, assembled from the fakes above."""

    settings: Settings = field(default_factory=Settings)
    store: FakeStore = field(default_factory=FakeStore)
    retriever_: FakeRetriever = field(default_factory=FakeRetriever)
    answerer_: FakeAnswerer = field(default_factory=FakeAnswerer)
    ingestion_: FakeIngestion = field(default_factory=FakeIngestion)
    maintenance_: FakeMaintenance = field(default_factory=FakeMaintenance)
    organization_: FakeOrganization = field(default_factory=FakeOrganization)
    conversations_: FakeConversations = field(default_factory=FakeConversations)
    telemetry_: FakeTelemetry = field(default_factory=FakeTelemetry)
    keys_: FakeKeys = field(default_factory=FakeKeys)
    users_: FakeUsers = field(default_factory=FakeUsers)
    security_alerts_: FakeSecurityAlerts = field(default_factory=FakeSecurityAlerts)
    retained_: FakeRetained = field(default_factory=FakeRetained)
    generator_: FakeGenerator = field(default_factory=FakeGenerator)
    discovery: Discovery | None = None
    checks: list[Check] = field(default_factory=list[Check])

    @property
    def workspace(self) -> str:
        return self.settings.workspace

    async def documents(self) -> DocumentSurface:
        return self.store

    async def retained(self) -> RetainedBytes:
        return self.retained_

    async def retriever(self) -> Retrieving:
        return self.retriever_

    async def answerer(self) -> Answering:
        return self.answerer_

    async def generator(self) -> Generator:
        return self.generator_

    async def ingestion(self) -> Ingesting:
        return self.ingestion_

    async def maintenance(self) -> Maintenance:
        return self.maintenance_

    async def organization(self) -> Organizing:
        return self.organization_

    async def conversations(self) -> Conversing:
        return self.conversations_

    async def telemetry(self) -> Telemetry:
        return self.telemetry_

    async def keys(self) -> Keys:
        self.keys_.people = self.users_
        return self.keys_

    async def users(self) -> Users:
        # The same key store the backend hands the service, so a disable here revokes the keys
        # a test minted there — which is the property being tested, not a convenience.
        self.users_.keys = self.keys_
        self.keys_.people = self.users_
        return self.users_

    async def security_alerts(self) -> SecurityAlerts:
        return self.security_alerts_

    async def component_checks(self) -> Sequence[Check]:
        return list(self.checks)


@dataclass
class SpanningRetriever(FakeRetriever):
    """A retriever that can span workspaces, returning scripted attributed candidates.

    ``across`` is ``(origins, candidate)`` per candidate, in ranked order: the workspaces whose
    search returned it, as a real merge records them. Scripting the origins rather than deriving
    them is what lets a test hand the service a hit claimed by the wrong workspace, by none, or
    by two — the attributions a real merge only produces over a store that ignored its scope.
    """

    across: list[tuple[tuple[str, ...], Candidate]] = field(
        default_factory=list[tuple[tuple[str, ...], Candidate]]
    )
    seen_across: list[tuple[Query, list[str]]] = field(
        default_factory=list[tuple[Query, list[str]]]
    )

    async def retrieve_across(self, query: Query, legs: Sequence[WorkspaceLeg]) -> RetrievalResult:
        self.seen_across.append((query, [leg.workspace for leg in legs]))
        candidates = [candidate for _, candidate in self.across]
        return RetrievalResult(
            context=Context(query=query, passages=tuple(candidates)),
            candidates=candidates,
            confidence=Confidence(score=0.4, band=ConfidenceBand.LOW, reason="scripted"),
            origins={candidate.chunk.id: origins for origins, candidate in self.across},
        )


@dataclass
class SpanningBackend(FakeBackend):
    """A backend whose data directory holds other workspaces, which it can open.

    The serving workspace opens as this backend's own store and organization, as the runtime's
    registry opens it; every other name opens from :attr:`others` or is refused as unknown.
    """

    others: dict[str, tuple[FakeStore, FakeOrganization]] = field(
        default_factory=dict[str, tuple[FakeStore, FakeOrganization]]
    )
    opened: list[list[str]] = field(default_factory=list[list[str]])
    """Every request to open workspaces, in order — empty when a refusal came first."""

    async def open_workspaces(self, names: Sequence[str]) -> Sequence[OpenedWorkspace]:
        self.opened.append(list(names))
        handles: list[OpenedWorkspace] = []
        for name in names:
            if name == self.workspace:
                store, organization = self.store, self.organization_
            elif name in self.others:
                store, organization = self.others[name]
            else:
                msg = f"no workspace {name!r} on this data directory"
                raise UnknownEntityError(msg)
            handles.append(
                OpenedWorkspace(
                    name=name,
                    documents=store,
                    organization=organization,
                    leg=WorkspaceLeg(
                        workspace=name,
                        docstore=cast("DocStore", store),
                        vectors=cast("VectorStore", object()),
                    ),
                )
            )
        return handles

    @property
    def spanning(self) -> SpanningRetriever:
        """The retriever, typed as the spanning one it always is here."""
        retriever = self.retriever_
        if not isinstance(retriever, SpanningRetriever):  # pragma: no cover - a test replaced it
            msg = "this backend's retriever was replaced with one that cannot span"
            raise TypeError(msg)
        return retriever


def spanning_backend(
    serving: str = "alpha", other: str = "beta", **settings: Any
) -> SpanningBackend:
    """``serving`` and ``other`` side by side, one runbook each, and a retriever spanning both.

    The scripted ranking puts ``other``'s runbook first, so an attribution a surface got wrong
    shows up as the first hit rather than hiding at the end.
    """
    serving_store = FakeStore(workspace_id=serving)
    serving_doc = serving_store.add(
        make_document(serving, source_id=f"{serving}.md", title=f"{serving.title()} runbook")
    )
    other_store = FakeStore(workspace_id=other)
    other_doc = other_store.add(
        make_document(other, source_id=f"{other}.md", title=f"{other.title()} runbook")
    )
    backend = SpanningBackend(
        settings=Settings(workspace=serving, **settings),
        store=serving_store,
        organization_=FakeOrganization(workspace_id=serving),
        retriever_=SpanningRetriever(),
        others={other: (other_store, FakeOrganization(workspace_id=other))},
    )
    backend.keys_.workspace = serving
    backend.maintenance_.workspace_rows = [
        (serving, serving, "team"),
        (other, other, "team"),
    ]

    def candidate(document: Document, score: float) -> Candidate:
        return Candidate(chunk=make_chunk(document), score=score, scores={"dense": score})

    backend.spanning.across = [
        ((other,), candidate(other_doc, 0.9)),
        ((serving,), candidate(serving_doc, 0.7)),
    ]
    backend.spanning.candidates = [candidate(serving_doc, 0.7)]
    return backend


__all__ = [
    "FakeAnswerer",
    "FakeBackend",
    "FakeIngestion",
    "FakeKeys",
    "FakeMaintenance",
    "FakeRetained",
    "FakeRetriever",
    "FakeStore",
    "FakeUsers",
    "LeakyStore",
    "LeakyUsers",
    "SpanningBackend",
    "SpanningRetriever",
    "make_chunk",
    "make_document",
    "spanning_backend",
]
