"""What the application service needs, stated as protocols rather than as imports.

The service is the layer both surfaces call, and it is the only layer with any behavior in
it. Writing it against protocols buys the two properties that make that worth doing:

**The service imports no database, no model runtime and no web framework.** Those arrive
through :class:`Backend`, which :mod:`manicule.app.runtime` implements over the container.

**Every guard can be checked against a component that breaks its half of the bargain.** A
store that ignores its workspace scope, a retriever that returns another tenant's chunk, an
ingest run that reports success having indexed nothing — each is a dozen lines here and
impossible against a migrated database.

The shapes deliberately mirror the components they stand for, so the production
implementations satisfy them structurally with no adapter in between.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

# Imported for real rather than under TYPE_CHECKING, because it is re-exported: `answering()`
# already declares the one method the answer path needs, and a second protocol of the same
# shape here would be a copy to keep in step. The module loads no provider library.
from manicule.generation.answering import SupportsAnswer as Answering

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager
    from datetime import datetime
    from pathlib import Path

    from manicule.app.people import Profile
    from manicule.app.results import ApiKeySummary, Check, UserSummary
    from manicule.config.settings import Settings
    from manicule.core.acquisition import AcquisitionRun
    from manicule.core.ann import AnnIndexBuild, AnnIndexState
    from manicule.core.content import Chunk, Document, DocumentStatus
    from manicule.core.embedding import (
        IndexFingerprints,
        VectorChecksumBackfill,
        VectorChecksumCoverage,
    )
    from manicule.core.fingerprints import GlossaryFingerprint
    from manicule.core.organization import Collection as DocumentCollection
    from manicule.core.organization import CollectionRule, Restoration, Tag, TrashEntry
    from manicule.core.protocols import Connector, Generator
    from manicule.core.readers import ReadableTotals, ReaderGroup
    from manicule.core.rebuild import RebuildCheckpoint, RebuildEstimate
    from manicule.core.retrieval import Filter, Query
    from manicule.core.source_lifecycle import LifecycleOutcome, LifecyclePlan
    from manicule.generation.history import Turn
    from manicule.generation.ports import (
        ConversationRecord,
        Feedback,
        FeedbackReason,
        SharedTurn,
    )
    from manicule.generation.sharing import ShareLink
    from manicule.ingest.pipeline import RunReport, Watching
    from manicule.ingest.reconcile import Reconciliation, ReconciliationStanding
    from manicule.ingest.reembed import ReembedPlan, ReembedRecovery, ReembedRun
    from manicule.ingest.reindex import (
        GlossarySweep,
        ReembedSweep,
        ReindexReport,
        RelationSweep,
        StaleSweep,
    )
    from manicule.ingest.sweeps import SweepResult
    from manicule.plugins.registry import Discovery
    from manicule.retrieval.retriever import RetrievalResult
    from manicule.retrieval.spanning import WorkspaceLeg
    from manicule.storage.legacy_snapshots import LegacySnapshotMigration
    from manicule.storage.vector_migration import VectorMigration


@runtime_checkable
class DocumentSurface(Protocol):
    """The reads and writes the service performs against the relational store.

    A subset of what :class:`~manicule.storage.docstore.SqliteDocStore` offers, chosen so the
    service cannot reach past what a surface legitimately does — it lists, reads, deletes and
    counts, and it cannot write a chunk or advance a watermark.
    """

    @property
    def workspace_id(self) -> str:
        """Which tenant this handle serves. Never a parameter, so it cannot be forgotten."""
        ...

    async def get_document(self, document_id: str) -> Document | None: ...

    async def list_documents(
        self,
        filter: Filter | None = None,  # noqa: A002 - mirrors the protocol it narrows
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[Document]: ...

    async def find_documents_by_uri(self, uri: str) -> Sequence[Document]:
        """Every live document of this workspace whose URI is exactly ``uri``.

        **Plural, and that is the whole point.** A URI is display data a source is free to
        change — :meth:`~manicule.storage.docstore.SqliteDocStore.find_document` says so, and
        nothing constrains it to be unique. Two connectors may mirror one page, and a source
        may reissue a URI it once gave something else. Returning one document would make the
        caller's answer depend on which row the database happened to hand back first.

        Identity is still ``(workspace, source, source_id)``. This is a lookup, never a key.
        """
        ...

    async def document_chunks(self, document_id: str) -> Sequence[Chunk]: ...

    async def ping(self) -> None:
        """Return if the store opens and answers a constant query; raise if it does not.

        Constant on purpose: the readiness probe asks it, and a probe must not cost a scan of
        the index.
        """
        ...

    async def count_documents(
        self,
        *,
        source: str | None = None,
        statuses: Collection[DocumentStatus] | None = None,
        glossary_fp_other_than: str | None = None,
        glossary_fp_unrecorded: bool = False,
    ) -> int:
        """How many live documents match.

        ``glossary_fp_other_than`` is the one lineage predicate this surface can reach, and it
        is here because ``doctor`` has to be able to say "this corpus is serving definitions the
        installed detector did not produce" without being handed the ability to repair anything.
        It is a count over an indexed column: no glossary text is read to answer it.

        ``glossary_fp_unrecorded`` narrows it to the documents nothing has ever versioned, which
        is the one-time migration an index predating the column needs and a different thing to
        tell somebody than "your detector moved".
        """
        ...

    async def count_chunks(self, document_id: str | None = None) -> int: ...

    async def live_chunk_count(self) -> int:
        """Chunks a search in this workspace could legitimately return.

        Narrower than :meth:`count_chunks`, which counts soft-deleted documents' chunks too.
        The two are not interchangeable and the difference is not cosmetic: anything comparing
        the corpus against a derived index wants this one, because a trashed document's chunks
        are rows the index is *correct* not to hold.
        """
        ...

    async def delete_document(self, document_id: str) -> None: ...

    async def marked_sensitive_sources(self) -> frozenset[str]:
        """Sources of this workspace a sensitive connector has synced."""
        ...

    async def mark_source_sensitive(self, connector: str) -> None:
        """Record, once and for good, that a sensitive connector has synced this source."""
        ...

    async def delete_source_documents(self, source: str) -> int:
        """Hard-delete this workspace's documents from ``source`` in every state; the count."""
        ...

    async def soft_delete_document(self, document_id: str) -> None: ...

    async def document_statistics(self) -> Mapping[str, Mapping[str, int]]:
        """Document counts grouped by ``source``, ``media_type`` and ``status``.

        Three aggregates rather than a listing the surface counts itself: a page of documents
        answers a different question, and summing one would report the page rather than the
        corpus while looking exactly like a total.
        """
        ...

    async def index_fingerprints(self) -> IndexFingerprints: ...

    async def connector_metadata(self, connector: str) -> Mapping[str, object]: ...


@runtime_checkable
class Retrieving(Protocol):
    """One workspace's retrieval, end to end.

    :class:`~manicule.retrieval.retriever.Retriever` satisfies this. The service holds the
    narrower shape so a test can drive ``search`` and ``ask`` without assembling a pipeline.
    """

    async def retrieve(self, query: Query) -> RetrievalResult: ...


@runtime_checkable
class RetrievingAcross(Protocol):
    """Retrieval that can span several workspaces, one scoped leg each, merged.

    Separate from :class:`Retrieving` rather than a method on it, so that a retriever which can
    only ever search its own workspace — every test double, and any retrieval a plugin supplies
    — is still a complete one. The service asks for this capability by name and refuses a
    cross-workspace search when it is absent, rather than falling back to searching one.
    """

    async def retrieve_across(
        self, query: Query, legs: Sequence[WorkspaceLeg]
    ) -> RetrievalResult: ...


@dataclass(frozen=True, slots=True)
class OpenedWorkspace:
    """One workspace on this data directory, opened for reading by a search that spans several.

    Every handle is scoped to :attr:`name` by construction. :attr:`documents` and
    :attr:`organization` are what the service reads through — the collections a name resolves
    to, and the documents a hit's identity is checked against — and :attr:`leg` is what
    retrieval searches.
    """

    name: str
    documents: DocumentSurface
    organization: Organizing
    leg: WorkspaceLeg


@runtime_checkable
class CountsDocumentChunks(Protocol):
    """Count chunks for a whole page of checked collection members in one call."""

    async def count_document_chunks(self, document_ids: Sequence[str]) -> int: ...


@runtime_checkable
class CountsVectorReuse(Protocol):
    """A backend that keeps the operator's count of vectors borrowed from other workspaces.

    Optional on the terms :class:`SpansWorkspaces` is: a backend that cannot reach any other
    workspace does not implement it, and the count is then reported as absent rather than as a
    zero nobody counted. A backend that implements it answers ``0`` for a workspace that has
    borrowed nothing, including one that is currently the only workspace on the installation,
    because it did count and the answer was none.
    """

    async def vectors_from_other_workspaces(self) -> int:
        """How many vectors this workspace has copied from another one's store, cumulatively.

        ``docs/storage.md`` §6.2.6. A tally of forward passes that were not made, so it is not
        reduced when the workspace's derived index is later reset: those passes were still saved.
        Read only on behalf of the operator at this machine.
        """
        ...


@runtime_checkable
class SpansWorkspaces(Protocol):
    """A backend that can open the other workspaces on its data directory for reading.

    The workspace registry an administrator's cross-workspace search needs, and optional for the
    reason :class:`RetrievingAcross` is: a backend that serves one workspace and can open no
    other is a complete backend, and the service refuses the search rather than narrowing it.
    """

    async def open_workspaces(self, names: Sequence[str]) -> Sequence[OpenedWorkspace]:
        """Read handles on each named workspace, in the order named.

        Raises:
            UnknownEntityError: A name is not a workspace on this data directory. The message
                lists the ones that are.
            VectorStoreStateError: A named workspace has no index yet, so there is nothing of
                it to search.
            FingerprintMismatchError: A named workspace's index was embedded by a different
                model than the one this process searches with, so its cosines are not on the
                scale the merge compares.
        """
        ...


@runtime_checkable
class Ingesting(Protocol):
    """The ingest operations a surface can start."""

    def authoring_lease(self, source: str) -> AbstractAsyncContextManager[None]:
        """Prevent a same-source sync from publishing during authored removal."""
        ...

    async def index_authored_path(self, path: Path, *, name: str, force: bool = False) -> RunReport:
        """Publish one authored file under its source lease, with configured provenance."""
        ...

    async def index_path(
        self,
        path: Path,
        *,
        name: str,
        limit: int | None = None,
        force: bool = False,
        watching: Watching | None = None,
    ) -> RunReport:
        """Ingest a file or a directory as the source called ``name``."""
        ...

    async def sync(
        self,
        connector: str,
        *,
        limit: int | None = None,
        watching: Watching | None = None,
        acquire_only: bool = False,
        retain_source_bytes: bool | None = None,
    ) -> RunReport:
        """Run one configured connector.

        ``watching`` is called with one sentence per document reaching a terminal outcome, so a
        caller streaming to a person can show a long sync moving. It is called from inside the
        pipeline and must neither block nor raise. ``retain_source_bytes`` is resolved from the
        connector configuration at the service boundary and remains fixed for this run.
        """
        ...

    async def connector(self, name: str) -> Connector:
        """The constructed connector for a configured source, without running it.

        The **same object** :meth:`sync` runs, from the same container, built by the same factory
        over the same validated configuration. That is the whole reason this is on the port
        rather than being a settings lookup in the service: sidecar generation needs a
        filesystem source's resolved root and its ``enriched_profiles``, and reading those out of
        ``settings.connectors[name].options`` would be a *second* interpretation of a profile.
        Two interpretations of one profile is precisely the defect — a conversion written under
        one reading and a sync performed under another put manifests on disk for pages the
        connector then declines to read, and neither report mentions the other.

        Raises:
            UnknownComponentError: Configuration has no connector by that name. Surfaces
                translate it; the container raises it.
        """
        ...

    async def reconcile(
        self,
        connector: str,
        *,
        dry_run: bool,
        max_delete_fraction: float,
        eligible: Callable[[ReconciliationStanding], bool] | None = None,
    ) -> Reconciliation:
        """Enumerate one connector's source and soft-delete what is no longer there.

        Returns what happened rather than raising for a source-side failure, a refusal by the
        deletion ceiling, or a backup holding the data: each is a field of the result. A
        ``dry_run`` consumes its inventory and changes nothing. The result names source ids in
        ``deleted`` and ``proposed``; the service reduces them to counts.

        ``eligible`` is for an automatic pass. It is asked, with the connector's standing, only
        *after* the pass holds the derived-index barrier, because two automatic passes can both
        see 'due' and queue for it: the second would otherwise start a new inventory that
        cancels the proposal the first just recorded, replacing a set an operator may be
        reviewing. When it answers False the result has ``skipped`` set and nothing ran. A
        manual pass passes none and may replace a proposal deliberately.
        """
        ...

    async def resolve_proposal(self, connector: str, *, confirm: bool) -> Reconciliation:
        """Apply (``confirm``) or throw away the deletion proposal the ceiling refused.

        Applies exactly the reviewed set, not a fresh enumeration. ``refused`` on the result
        says no proposal was waiting for this connector's current scope.
        """
        ...

    async def snapshot_status(self, connector: str) -> tuple[AcquisitionRun, bool] | None: ...

    async def snapshot_verify(self, run_id: str) -> tuple[AcquisitionRun, bool] | None: ...

    async def rebuild_plan(self, snapshot_run_id: str) -> RebuildEstimate: ...

    async def rebuild_run(self, snapshot_run_id: str, owner: str) -> RebuildCheckpoint: ...

    async def rebuild_status(self, generation_id: str) -> RebuildCheckpoint | None: ...

    async def reembed_plan(self) -> tuple[ReembedPlan, str, int]: ...

    async def reembed_start(self, run_id: str, owner_token: str) -> ReembedRun: ...

    async def reembed_resume(self, run_id: str, owner_token: str) -> ReembedRun: ...

    async def reembed_status(self, run_id: str) -> ReembedRun | None: ...

    async def reembed_abandon(self, run_id: str, owner_token: str) -> ReembedRun: ...

    async def reembed_cleanup(self, run_id: str) -> bool: ...

    async def reembed_recover_pending(self) -> ReembedRecovery: ...

    async def migrate_legacy_snapshots(self) -> LegacySnapshotMigration:
        """Run the legacy retained-source ownership migration once, as a background job.

        Not part of opening the store: serving does not wait for it. Each connector is migrated
        under its own source lease, so a result with ``deferred > 0`` means another process
        holds a lease and the caller should retry later. A reader returns an empty result.
        """
        ...

    async def reindex(self, document_id: str) -> ReindexReport:
        """Re-parse one document from its retained bytes. No network."""
        ...

    async def reparse_stale(self, *, batch: int, dry_run: bool = False) -> StaleSweep:
        """Re-parse every document whose recorded parse lineage is no longer installed.

        The corpus-wide end of :meth:`reindex`, and it is on the port rather than assembled in
        the service for one reason: the selection is a query over lineage columns that
        :class:`DocumentSurface` deliberately cannot reach, and the pipeline it runs through
        has to be the *same* object a sync would use so that the two share one embedding lock.
        A service that built either for itself would be a second answer to a question the
        runtime already answers.

        Which fingerprints count as current is decided here rather than passed in. A partial
        set makes every document its parser produced look stale, which is a repair that cannot
        end, so no surface is given the chance to supply one.
        """
        ...

    async def reembed_all(self, *, batch: int, dry_run: bool = False) -> ReembedSweep:
        """Re-parse every indexed document from retained bytes and embed all of it again.

        On this port beside :meth:`reparse_stale` for the reason that one is here: the run goes
        through the *same* pipeline a sync would, so it is refused by that pipeline's
        fingerprint check and shares its embedding lock. The plan builds no pipeline, so an
        index the configured model disagrees with can still be priced.

        Not ``manicule reembed``, which stages a whole replacement generation and needs a
        vector store with named generations. Each document here publishes its new vectors the
        way a sync does, so it runs on any store — and it is for a model whose vectors moved
        while its fingerprint did not, which is the one case every other path reuses its way
        past.
        """
        ...

    async def drain_acquisition_history(self) -> None:
        """Prune expired acquisition history, releasing the SQLite writer between pages."""
        ...

    async def sweep_vectors(
        self, *, batch: int, soft_delete_grace_s: float, opportunistic: bool = False
    ) -> SweepResult:
        """Remove the vectors SQLite has already forgotten, and purge expired soft deletes.

        On this port beside the other two sweeps rather than on :class:`Maintenance`, because
        it is the same shape of thing: a bounded pass over derived rows that has to reach a
        store :class:`DocumentSurface` cannot — the tombstone list — and has to use the *same*
        vector handle a sync would, so the two are never writing to two different resolutions
        of the publication pointer.

        Bounded by ``batch`` rather than run to completion. One pass cannot monopolize the
        writer, and the work is idempotent, so a corpus with a large backlog drains over
        several passes instead of blocking one caller for all of them.
        """
        ...

    async def glossary_fingerprint(self) -> GlossaryFingerprint:
        """What the installed detector would produce under this configuration.

        On this port rather than derived by the service, and it is the one accessor that keeps
        the whole feature coherent: ``status`` reports it, ``doctor`` counts the documents that
        disagree with it, :meth:`redetect_stale_glossary` repairs them, and the pipeline stamps
        it. Four readers of one fact, and any two of them computing it separately would
        disagree the first time a middleware chain was read a second way — which would report a
        whole corpus stale and repair it into a state ``doctor`` still called stale.

        **It builds nothing.** The answer is a digest of two source files and one configuration
        flag, so a health check can ask it without constructing an embedder — which is the whole
        difference between a diagnostic and something that needs the system working.
        """
        ...

    async def configured_index_fingerprints(self) -> tuple[str, str]:
        """Canonical configured embed/chunk identities, resolved from metadata without models."""
        ...

    async def physical_index_fingerprint(self) -> str | None:
        """Existing vector metadata identity, read without loading a model or creating a table."""
        ...

    async def rescan_stale_relations(self, *, batch: int, dry_run: bool = False) -> RelationSweep:
        """Rebuild the chunk relations of every document the configured extractor did not derive.

        The same cost boundary :meth:`redetect_stale_glossary` keeps, one stage further on: the
        hooks read stored chunks and write rows, so no pipeline is built and no model is loaded.

        **It is the only thing that reaches an existing corpus.** Extraction runs at ingest, a
        re-sync of unchanged bytes skips before it, and no other fingerprint moves when an
        extraction rule does — so installing the middleware, or correcting one of its rules,
        reaches nothing already stored until this runs.

        Raises:
            PolicyError: Nothing configured derives relations, so there is no extractor for the
                corpus to be brought up to date with.
        """
        ...

    async def redetect_stale_glossary(self, *, batch: int, dry_run: bool = False) -> GlossarySweep:
        """Recompute the glossary of every document the installed detector did not produce.

        **The cheapest repair on this port, and separate from :meth:`reparse_stale` so that it
        can be.** It reads stored chunk text and writes rows: no connector, no retained bytes,
        no parser, no embedder, no vector. Detection is a stage of its own with rules that move
        independently of all three of those, so a corrected detector has to be able to reach a
        corpus without charging it a re-parse — which is what folding this into the parse sweep
        would have done.

        Which fingerprint counts as current is decided here for the same reason it is there:
        the answer is a fact about the installed build, and a surface allowed to supply one
        could stamp a corpus with a detector that never ran over it.

        Raises:
            PolicyError: Detection is switched off, so there is no detector to be current with.
        """
        ...

    async def import_archive(self, path: Path, *, force: bool = False) -> RunReport:
        """Ingest an exported corpus archive.

        The archive carries retained source bytes and document metadata, never chunks or
        vectors, so the importing installation produces both with **its own** fingerprints.
        Copying chunks across machines would move an index built by another chunker and
        another embedder into a store whose fingerprint says otherwise.
        """
        ...


@dataclass(frozen=True, slots=True)
class ResetOutcome:
    """Truthful aggregate result of relational, physical, identity, and runtime cleanup."""

    documents: int = 0
    chunks: int = 0
    memberships: int = 0
    vector_rows: int = 0
    publications: int = 0
    generations_terminalized: int = 0
    snapshots_retained: int = 0
    vector_store_removed: bool = False
    fingerprints_cleared: bool = False
    runtime_cache_invalidated: bool = False


@runtime_checkable
class Maintenance(Protocol):
    """Whole-installation operations: the ones that touch files rather than rows."""

    async def schema_revision(self) -> str | None: ...

    async def backup(
        self, target: Path, *, allow_insecure_target: bool = False
    ) -> Mapping[str, object]:
        """Snapshot the installation into ``target``. Returns the manifest.

        A group- or world-readable ``target`` is refused: a snapshot is a verbatim second
        copy of the corpus, retained source bytes included, and the flag is on the port
        rather than buried in storage because refusing is the default and consenting is a
        decision an operator makes out loud.
        """
        ...

    async def restore(self, source: Path, *, force: bool = False) -> Mapping[str, object]: ...

    async def reset_index(self) -> ResetOutcome:
        """Reset one workspace's complete derived identity and return aggregate evidence."""
        ...

    async def vector_index_state(self) -> AnnIndexState | None:
        """Whether dense search is exhaustive, indexed or stale — ``None`` if unsupported.

        ``None`` is the answer for a vector store with no ANN lifecycle at all, and it is a
        different claim from :attr:`~manicule.core.ann.AnnLifecycle.EXHAUSTIVE`: one backend
        has chosen exact search, the other cannot report on the question. A status surface
        that collapsed them would show a fabricated "exact" for a store nobody asked.
        """
        ...

    async def build_vector_index(
        self, *, force: bool = False, dry_run: bool = False
    ) -> AnnIndexBuild | None:
        """Perform whatever ANN build is due, or report what one would do.

        Returns ``None`` on a store without the capability, on the same terms as
        :meth:`vector_index_state`.
        """
        ...

    async def vector_checksum_coverage(
        self, *, recompute: bool = False
    ) -> VectorChecksumCoverage | None:
        """How much of the live generation's numerical integrity is established.

        ``None`` for a vector store that keeps no checksums at all, which is a different claim
        from a coverage of zero: one backend cannot answer the question, the other has a corpus
        that is owed a backfill.
        """
        ...

    async def backfill_vector_checksums(
        self, *, limit: int, dry_run: bool = False
    ) -> VectorChecksumBackfill | None:
        """Run one bounded, resumable checksum backfill pass, or report what one would do.

        Returns ``None`` on a store without the capability, on the same terms as
        :meth:`vector_checksum_coverage`.
        """
        ...

    async def migrate_vectors(
        self, *, report: Callable[[str], None] | None = None, dry_run: bool = True
    ) -> VectorMigration:
        """Carry the embedded index's vectors into the configured Qdrant collection.

        No ``None`` return, unlike the capability-shaped methods above, and the difference is
        deliberate: those ask a store whether it can do something, while this is an operation
        between two named backends that either applies or refuses with a reason. A ``None``
        here would have to stand for four unrelated situations — not configured for Qdrant, no
        embedded directory, a generation still in flight, a destination already populated — and
        each of them is something an operator has to be told in words.
        """
        ...

    async def plan_reset_derived(self) -> LifecyclePlan: ...

    async def reset_derived(self) -> LifecycleOutcome: ...

    async def plan_derived_generation_cleanup(self) -> LifecyclePlan: ...

    async def cleanup_derived_generations(self) -> LifecycleOutcome: ...

    async def plan_source_history_release(self, cutoff: datetime) -> LifecyclePlan: ...

    async def release_source_history(self, cutoff: datetime) -> LifecycleOutcome: ...

    async def plan_snapshot_deletion(self, run_id: str) -> LifecyclePlan: ...

    async def delete_snapshot(self, run_id: str, *, confirmation: str) -> LifecycleOutcome: ...

    async def export_corpus(
        self, target: Path, *, allow_insecure_target: bool = False
    ) -> tuple[int, int]:
        """Write a portable archive of this workspace's retained bytes and metadata.

        Returns the number of documents written and the number of bytes they occupy.

        A group- or world-readable ``target`` is refused on the same terms as :meth:`backup`,
        and for a stronger reason: an archive is written *in order to be carried somewhere*,
        so it is the copy most likely to be read by somebody the corpus was never shared with.
        """
        ...

    async def workspaces(self) -> Sequence[tuple[str, str, str]]:
        """Every workspace this installation knows about: ``(id, name, mode)``.

        Names and modes only. A cross-workspace *listing* is configuration; a cross-workspace
        *read* is a tenancy breach, and this handle cannot perform one.
        """
        ...


@runtime_checkable
class Organizing(Protocol):
    """Collections, tags and the trash, for one workspace.

    Separate from :class:`DocumentSurface` rather than folded into it, because the two are
    satisfied by the same object and required by different callers: retrieval needs a store
    that lists documents and has no business needing one that can rename a tag.
    """

    async def create_collection(
        self, name: str, *, description: str | None = None, rule: CollectionRule | None = None
    ) -> DocumentCollection: ...

    async def list_collections(self) -> Sequence[DocumentCollection]: ...

    async def get_collection(self, collection_id: str) -> DocumentCollection | None: ...

    async def find_collection(self, name: str) -> DocumentCollection | None: ...

    async def rename_collection(self, collection_id: str, name: str) -> DocumentCollection: ...

    async def describe_collection(
        self, collection_id: str, description: str | None
    ) -> DocumentCollection: ...

    async def set_collection_rule(
        self, collection_id: str, rule: CollectionRule | None
    ) -> DocumentCollection: ...

    async def collections_for(self, document_id: str) -> Sequence[DocumentCollection]: ...

    async def count_uncollected(self, *, source: str | None = None) -> int: ...

    async def delete_collection(self, collection_id: str) -> None: ...

    async def add_to_collection(self, collection_id: str, document_ids: Sequence[str]) -> int: ...

    async def remove_from_collection(
        self, collection_id: str, document_ids: Sequence[str]
    ) -> int: ...

    async def collection_documents(
        self,
        collection_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
        readers: frozenset[str] | None = None,
    ) -> Sequence[Document]: ...

    async def ensure_tag(self, name: str, *, color: str | None = None) -> Tag: ...

    async def list_tags(self) -> Sequence[Tag]: ...

    async def delete_tag(self, tag_id: str) -> None: ...

    async def tag_document(self, document_id: str, tag_ids: Sequence[str]) -> int: ...

    async def untag_document(self, document_id: str, tag_ids: Sequence[str]) -> int: ...

    async def tags_for(self, document_id: str) -> Sequence[Tag]: ...

    async def list_trash(
        self, *, grace_s: float, limit: int = 100, offset: int = 0
    ) -> Sequence[TrashEntry]: ...

    async def restore_document(self, document_id: str) -> Restoration: ...


@runtime_checkable
class Conversing(Protocol):
    """Conversations, their turns, and the share links over them.

    Every method is scoped to the handle's workspace, and the sharing ones are deliberately
    the concrete store's shapes rather than a convenience layer: ``create_share`` takes the
    whole minted link and the ceiling, so nothing here can install a link on a conversation it
    was not minted for or outlive ``security.sharing.link_ttl_s``.
    """

    async def create_conversation(
        self, *, user_id: str | None = None, title: str | None = None
    ) -> str: ...

    async def list_conversations(
        self, *, limit: int = 50, offset: int = 0, owner: str | None = None
    ) -> Sequence[ConversationRecord]: ...

    async def get_conversation(self, conversation_id: str) -> ConversationRecord | None: ...

    async def rename_conversation(self, conversation_id: str, title: str) -> bool: ...

    async def soft_delete_conversation(self, conversation_id: str) -> bool: ...

    async def history(self, conversation_id: str, *, limit: int = 20) -> Sequence[Turn]: ...

    async def record_feedback(
        self,
        message_id: str,
        *,
        feedback: Feedback,
        reason: FeedbackReason | None = None,
        comment: str = "",
        owner: str | None = None,
    ) -> bool: ...

    async def create_share(self, link: ShareLink, *, maximum_ttl_s: int) -> bool: ...

    async def revoke_share(self, conversation_id: str) -> bool: ...

    async def shared_conversation(
        self, token_hash: str, *, now: datetime, sharing_enabled: bool
    ) -> Sequence[SharedTurn]:
        """The turns a live token names, already projected for an anonymous reader.

        The projection happens in the implementation, not here and not in a surface. A
        redaction a caller has to remember to apply is one a caller forgets.
        """
        ...


@runtime_checkable
class Telemetry(Protocol):
    """Query logs and the audit trail, for one workspace.

    Both are written by the service and read by the admin surface. Neither is written by a
    surface: a record only one surface produces describes only that surface's traffic, and an
    audit trail with holes in it is worse than none because the holes are invisible.
    """

    async def record_query(
        self,
        query: str,
        *,
        profile: str,
        chunk_ids: Sequence[str],
        confidence: float | None,
        elapsed_ms: int,
    ) -> str:
        """Record one retrieval and return the row's id.

        An implementation may queue the write rather than wait for it — the built-in one does,
        so that a search never waits on the database writer to describe itself. Until
        :meth:`settle` returns, the id may name a row that does not exist yet.
        """
        ...

    async def settle(self) -> None:
        """Wait until every query recorded so far is stored.

        What a caller does before storing a returned id where a foreign key will check it. An
        implementation that writes synchronously has nothing to wait for and returns at once.
        Bound it with ``asyncio.timeout`` where waiting is optional.
        """
        ...

    async def query_logs(
        self, *, limit: int = 50, offset: int = 0
    ) -> tuple[Sequence[Mapping[str, object]], int]:
        """A page of retrieval telemetry, newest first, and the total row count."""
        ...

    async def record_audit(
        self,
        event_type: str,
        *,
        details: Mapping[str, object],
        actor: str | None = None,
        ip_address: str | None = None,
    ) -> None:
        """Record one security-relevant event."""
        ...

    async def audit_logs(
        self, *, limit: int = 50, offset: int = 0, event_type: str | None = None
    ) -> tuple[Sequence[Mapping[str, object]], int]:
        """A page of the audit trail, newest first, and the total row count."""
        ...


@runtime_checkable
class Keys(Protocol):
    """API keys for one workspace.

    Workspace-scoped like everything else, and for the same reason: a key is an identity, and
    an identity that can be minted in one tenant and used in another is not isolation.
    """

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
        """Mint a key. Returns its record and the secret, which exists only here.

        The secret is returned once and never stored — only a digest is. A lost key is
        reissued rather than recovered, which is the property that makes a leaked backup not
        also a leaked credential.

        Args:
            user_id: The person who owns this key, or ``None`` for a key minted on behalf of
                the installation — by an administrator or the local operator. An owned key's
                effective role is capped by its owner's current membership; see :meth:`verify`.
            allowed_ips: CIDR ranges the key may be presented from. Empty means anywhere.
                Validated by the service before this is called.
            rate_limit: Requests per minute for this key, replacing the installation's
                default. Validated by the service before this is called.
        """
        ...

    async def list_keys(self, *, owner: str | None = None) -> Sequence[ApiKeySummary]:
        """Every key in this workspace, or only those owned by ``owner`` when one is given."""
        ...

    async def revoke(
        self, name_or_id: str, *, restrict_to_owner: str | None = None
    ) -> ApiKeySummary:
        """Revoke a key by name or id. Immediate.

        Args:
            restrict_to_owner: When given, only a key owned by this user may be revoked; a key
                that exists but belongs to somebody else is reported the same way a key that
                does not exist at all is, so a non-admin caller cannot use this to discover
                what keys other people hold.

        Raises:
            UnknownEntityError: No such key in this workspace, or it exists but
                ``restrict_to_owner`` does not own it.
        """
        ...

    async def verify(self, secret: str, *, address: str = "") -> ApiKeySummary | None:
        """Which key this secret is, or ``None`` if it is not a usable one.

        ``None`` covers unknown, revoked, expired, belonging-to-another-workspace, presented
        from outside its ``allowed_ips``, and owned by a person whose membership here is gone
        or disabled — and deliberately does not say which. Telling a caller that the key they
        presented is merely *expired* confirms it was once real, which is a fact worth having
        if you are collecting them.

        The comparison is over a digest, so nothing here can be timed into a byte at a time.

        The returned summary's ``role`` is the *effective* role: for an owned key this is
        ``min(key.role, owner's current membership role)``, so a demoted owner's keys are
        demoted with them without a second write.

        Args:
            address: The presenting client's address, checked against ``allowed_ips`` when the
                key has any. Treated as outside every range when empty.
        """
        ...


@dataclass(frozen=True, slots=True)
class MemberChange:
    """A membership after one change, and what the change took with it.

    ``sessions_revoked`` and ``keys_revoked`` are non-zero only for a disable, which ends every
    browser session the person held in this workspace and revokes every key they minted in it —
    in the same transaction as the disable, so there is no moment at which a disabled person
    still holds a working credential.
    """

    member: UserSummary
    previous_role: str
    previously_disabled: bool
    sessions_revoked: int = 0
    keys_revoked: int = 0


@runtime_checkable
class Users(Protocol):
    """People, their memberships of one workspace, and their browser sessions.

    **A person is installation-wide; everything else here is scoped.** One person signing in to
    two workspaces is one ``users`` row and two memberships, and every read and write of a
    membership or a session carries this handle's workspace as a predicate — a session minted
    for one workspace does not authenticate in another, for the reason an API key does not.

    Identified by id everywhere. ``find_members`` accepts an address as a convenience for a
    person at a terminal, and resolves it among *this* workspace's members only.
    """

    async def member_by_subject(self, provider: str, subject: str) -> UserSummary | None:
        """This workspace's membership for one provider account, or ``None`` if it has none."""
        ...

    async def admit(self, profile: Profile, *, role: str, must_be_new: bool = False) -> UserSummary:
        """Record a sign-in: create or refresh the person, and make them a member if they are not.

        ``role`` is used only when the membership is created. After that a person's role is
        whatever an administrator has made it, and a sign-in never overwrites it — otherwise
        every demotion would last until the demoted person next signed in.

        Args:
            must_be_new: Refuse, rather than refresh, a person who is already a member here.
                The check and the insert are one operation, so two concurrent creations of the
                same person cannot both succeed.

        Raises:
            NameInUseError: ``must_be_new`` and the person is already a member here.
        """
        ...

    async def begin_session(
        self, user_id: str, *, max_age_s: int, key_id: str | None = None
    ) -> tuple[str, str, str]:
        """Start a browser session. Returns its id, its expiry, and the only copy of its token.

        Args:
            key_id: The API key the browser exchanged for this session, or ``None`` for an
                identity-provider sign-in. A session a key started ends when the key is revoked
                or expires, and is capped at the key's role.
        """
        ...

    async def resolve_session(self, token: str, *, address: str = "") -> UserSummary | None:
        """Which member this session token is, or ``None`` if it is not a usable one.

        ``None`` covers unknown, revoked, expired, another workspace's, and a disabled or
        removed membership, and deliberately does not say which — the reasoning
        :meth:`Keys.verify` gives. Every one of those is a predicate of one statement over a
        digest of the token, so there is no branch here to time.

        For a session a key started, ``None`` also covers that key being revoked, expired or
        presented from outside its ``allowed_ips``, and the returned ``role`` is the key's
        capped by the membership's — see :meth:`Keys.verify`, whose rule this is.

        Args:
            address: The presenting client's address, held against the starting key's
                ``allowed_ips`` when it has any.
        """
        ...

    async def end_session(self, token: str) -> bool:
        """Revoke one session by its token. ``False`` when it named nothing live here."""
        ...

    async def end_sessions(self, user_id: str) -> int:
        """Revoke every live session one person holds in this workspace. Returns how many."""
        ...

    async def password_hash_for(self, user_id: str) -> str | None:
        """The stored password hash of a local person who is an enabled member here, else ``None``.

        ``None`` is deliberately every reason at once — no such person, an identity-provider
        person, no password set, a disabled or foreign membership — so the caller cannot tell
        them apart and neither can anyone it answers to.
        """
        ...

    async def set_password(
        self,
        user_id: str,
        password_hash: str | None,
        *,
        expected: str | None = None,
        require_expected: bool = False,
    ) -> bool:
        """Set, or with ``None`` clear, a local person's password hash. ``False`` when none.

        With ``require_expected`` the write happens only if the stored hash is still
        ``expected`` (``None`` meaning no password), so a change that verified the old password
        cannot overwrite a reset made meanwhile.

        Ends every live session the person holds, **in every workspace**, in the same
        transaction: the password is the person's across the installation.
        """
        ...

    async def list_members(self) -> Sequence[UserSummary]:
        """Every member of this workspace, with a count of live sessions each."""
        ...

    async def find_members(self, user_or_email: str) -> Sequence[UserSummary]:
        """Members whose id is ``user_or_email``, whose address is, or — for a local person —
        whose handle is, ignoring case.

        A sequence rather than one, because two accounts at two providers can report the same
        address, and the caller — not this store — decides that two matches is a refusal.
        """
        ...

    async def count_admins(self) -> int:
        """Enabled administrators of this workspace."""
        ...

    async def standing_in(self, user_id: str, workspaces: Sequence[str]) -> frozenset[str]:
        """Which of ``workspaces`` this person holds an enabled membership of.

        **The one read here that is not scoped to this handle's workspace**, and it is narrow on
        purpose: one person, the workspaces a caller already named, and nothing back but the
        names that matched. It exists so that an administrator's search spanning workspaces
        reaches only workspaces that person was admitted to — being an administrator *here* is
        not standing *there*.
        """
        ...

    async def update_member(
        self, user_id: str, *, role: str | None = None, disabled: bool | None = None
    ) -> MemberChange:
        """Change one membership's role or standing, in one transaction.

        Disabling revokes the person's sessions and their keys in the same transaction. A change
        that would leave a workspace which has an enabled administrator with none is refused
        inside that transaction too, so two administrators demoting each other at once cannot
        both succeed.

        Raises:
            UnknownEntityError: No such member **in this workspace**.
            PolicyError: The change would remove the last enabled administrator.
        """
        ...


@runtime_checkable
class ReaderStore(Protocol):
    """Reader groups, source grants, and what one reader set may read, for one workspace.

    Optional, and in one direction only: a document store without it can hold no grant, so
    every document it holds is readable by every reader of its workspace — which is exactly
    what an installation that configured no readers reads anyway.
    """

    async def has_reader_gates(self) -> bool:
        """Whether any document here could be refused to any reader of this workspace."""
        ...

    async def reader_principals(self, user_id: str) -> frozenset[str]:
        """The principals one person holds here: themself, and each reader group they are in."""
        ...

    async def readable_document_ids(
        self, document_ids: Iterable[str], readers: frozenset[str]
    ) -> frozenset[str]:
        """Which of ``document_ids``, in any state, ``readers`` may read here."""
        ...

    async def readable_totals(self, readers: frozenset[str]) -> ReadableTotals:
        """The workspace's counts, over only what ``readers`` may read."""
        ...

    async def may_read_source(self, source: str, readers: frozenset[str]) -> bool:
        """Whether ``readers`` may read a document of ``source`` here."""
        ...

    async def create_reader_group(self, name: str) -> ReaderGroup: ...

    async def list_reader_groups(self) -> Sequence[ReaderGroup]: ...

    async def find_reader_group(self, name_or_id: str) -> ReaderGroup | None: ...

    async def delete_reader_group(self, name_or_id: str) -> ReaderGroup: ...

    async def add_reader_group_members(
        self, name_or_id: str, user_ids: Sequence[str]
    ) -> ReaderGroup: ...

    async def remove_reader_group_members(
        self, name_or_id: str, user_ids: Sequence[str]
    ) -> ReaderGroup: ...

    async def grant_source(self, source: str, groups: Sequence[str]) -> tuple[str, ...]: ...

    async def revoke_source(self, source: str, groups: Sequence[str]) -> tuple[str, ...]: ...

    async def source_grants(self) -> dict[str, tuple[str, ...]]: ...


class RetainedBytes(Protocol):
    """Reading back the bytes a connector delivered, and nothing else.

    One method, deliberately. :class:`~manicule.ingest.pipeline.BlobSink` is the pipeline's
    view of the same store and carries six, because ingest writes, stages and reconciles;
    a surface serving a cached document only ever reads one digest it already holds a
    reference to. Handing the service the wider protocol would hand it retention and
    acquisition-marker reconciliation as well, for a read.

    ``get`` is content-addressed and therefore carries no workspace scope of its own — which
    is exactly why the caller must arrive with a ``digest`` read off a document it has already
    proven it owns. A blob is shared by every workspace that indexed the same bytes, so a
    digest reached any other way is a cross-tenant read wearing a hash.
    """

    async def get(self, digest: str) -> bytes | None:
        """The retained bytes, or ``None`` when the store no longer holds them.

        ``None`` rather than raising, because "collected since" is an ordinary state on the
        retention path rather than a failure — see ``docs/storage.md`` §7.
        """
        ...


@runtime_checkable
class SecurityAlerts(Protocol):
    """Recorded patterns — brute force, key abuse, export volume — for one workspace.

    Written by :class:`~manicule.app.service.ApplicationService` when
    :class:`~manicule.app.alerts.AlertMonitor` fires, and read by the admin surface. No
    foreign keys, on :class:`AuditLog`'s own reasoning restated for a second table: an alert
    about a key must outlive the key it names.
    """

    async def record_alert(self, kind: str, subject: str, *, details: Mapping[str, object]) -> str:
        """Persist one alert and return its id."""
        ...

    async def list_alerts(
        self, *, unacknowledged_only: bool = False, limit: int = 50, offset: int = 0
    ) -> tuple[Sequence[Mapping[str, object]], int]:
        """A page of alerts, newest first, and the total row count."""
        ...

    async def acknowledge_alert(self, alert_id: str, *, by: str) -> Mapping[str, object] | None:
        """Mark one alert acknowledged, or ``None`` if no such alert exists in this workspace."""
        ...


class Backend(Protocol):
    """Everything the service is given, built lazily and never by the service itself.

    Each accessor is async and may be expensive: ``retriever`` constructs an embedder,
    ``answerer`` loads a provider library. ``doctor`` and ``stats`` must not pay for either,
    which is why they are separate calls rather than fields — a field would be built by
    whoever assembled the backend, for every command.
    """

    @property
    def settings(self) -> Settings: ...

    @property
    def workspace(self) -> str: ...

    @property
    def discovery(self) -> Discovery | None:
        """What plugin discovery found, or ``None`` if it has not run."""
        ...

    async def documents(self) -> DocumentSurface: ...

    async def retained(self) -> RetainedBytes: ...

    async def retriever(self) -> Retrieving: ...

    async def answerer(self) -> Answering: ...

    async def generator(self) -> Generator:
        """The configured generator itself, for the one caller that is not the answer path.

        A research run has to *plan* before it has anything to answer from, which is a model
        call with no context and no citations. That cannot go through ``answerer``: the answer
        path exists to bind and verify citations, and a planning call has no slots to bind.
        """
        ...

    async def ingestion(self) -> Ingesting: ...

    async def maintenance(self) -> Maintenance: ...

    async def organization(self) -> Organizing: ...

    async def conversations(self) -> Conversing: ...

    async def telemetry(self) -> Telemetry: ...

    async def keys(self) -> Keys: ...

    async def users(self) -> Users:
        """People, memberships and browser sessions for this workspace."""
        ...

    async def security_alerts(self) -> SecurityAlerts: ...

    async def component_checks(self) -> Sequence[Check]:
        """Health of whatever is already constructed, without constructing anything else."""
        ...


__all__ = [
    "Answering",
    "Backend",
    "Conversing",
    "CountsDocumentChunks",
    "DocumentSurface",
    "Ingesting",
    "Keys",
    "Maintenance",
    "MemberChange",
    "OpenedWorkspace",
    "Organizing",
    "ReaderStore",
    "RetainedBytes",
    "Retrieving",
    "RetrievingAcross",
    "SecurityAlerts",
    "SpansWorkspaces",
    "Telemetry",
    "Users",
]
