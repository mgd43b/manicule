"""The composition root for a process: configuration and plugins into a running system.

:class:`Runtime` is the production :class:`~manicule.app.ports.Backend`. It owns the container,
the database engine and the lifecycle, and it builds each expensive part **the first time it is
asked for and never before** — so ``manicule doctor`` loads no model runtime, ``manicule
document list`` loads no provider library, and a completion script loads neither.

It contains no policy. Everything a surface can decide is in
:class:`~manicule.app.service.ApplicationService`; everything a plugin can decide is in the
container. What is left here is wiring, and wiring that is only ever exercised one way is
wiring nobody can test — which is why the service takes a protocol and this is one
implementation of it.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import secrets
import shutil
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from time import monotonic
from types import TracebackType
from typing import TYPE_CHECKING, Any, Final, Self, cast, override

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    ValidationError,
    model_serializer,
)

from manicule.app.barrier import OTHER_SLOT, DerivedBarrier
from manicule.app.results import ApiKeySummary, Check, CheckState, UserSummary
from manicule.app.sensitive import sensitive_instances as configured_sensitive_instances
from manicule.config.loader import load_settings
from manicule.config.settings import AuthMode
from manicule.container import keys
from manicule.container.container import Container, build_container
from manicule.core.content import RawDocument
from manicule.core.errors import (
    ConfigError,
    FingerprintMismatchError,
    ManiculeError,
    NameInUseError,
    PolicyError,
    UnknownEntityError,
    VectorMigrationError,
    VectorStoreStateError,
)
from manicule.core.lifecycle import HealthReport, HealthState
from manicule.ingest.capacity import CapacityRefusedError
from manicule.ingest.recovery import InstanceLock
from manicule.plugins.manifest import ComponentKind

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Sequence
    from contextlib import AbstractAsyncContextManager

    from sqlalchemy.engine import CursorResult
    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

    from manicule.app.people import Profile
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
    from manicule.config.settings import Settings
    from manicule.core.acquisition import AcquisitionRun
    from manicule.core.ann import AnnIndexBuild, AnnIndexState
    from manicule.core.embedding import (
        EmbedFingerprint,
        VectorChecksumBackfill,
        VectorChecksumCoverage,
    )
    from manicule.core.fingerprints import GlossaryFingerprint
    from manicule.core.protocols import (
        AdoptingVectorStore,
        Connector,
        DocStore,
        Embedder,
        Generator,
        InspectableVectorStore,
        Parser,
        PublicationBoundVectorStore,
        ResettableVectorStore,
        VectorStore,
    )
    from manicule.core.source_lifecycle import LifecycleOutcome, LifecyclePlan
    from manicule.generation.verification import Stragglers
    from manicule.ingest.middleware import MiddlewareRunner
    from manicule.ingest.pipeline import BlobSink, IngestPipeline, RunReport, Watching
    from manicule.ingest.ports import IngestStore
    from manicule.ingest.reconcile import Reconciliation, ReconciliationStanding
    from manicule.ingest.reembed import ReembedPlan, ReembedRecovery, ReembedRun
    from manicule.ingest.reindex import (
        GlossarySweep,
        ReembedSweep,
        ReindexReport,
        RelationSweep,
        StaleSweep,
    )
    from manicule.ingest.shared_vectors import Donor
    from manicule.ingest.sweeps import SweepResult
    from manicule.plugins.registry import Discovery
    from manicule.storage.backup_lock import MaintenanceHold
    from manicule.storage.docstore import SqliteDocStore
    from manicule.storage.legacy_snapshots import LegacySnapshotMigration
    from manicule.storage.reembed import (
        LanceShadowGenerations,
        SqliteReembedCorpus,
        SqliteReembedStore,
    )
    from manicule.storage.source_lifecycle import ResetPreparation
    from manicule.storage.vector_migration import VectorMigration
    from manicule.storage.vectors import LanceVectorStore, PublishedLanceVectorStore

_LOG = logging.getLogger(__name__)

_QUERY_LOG_BACKLOG: Final = 256
"""How many ``query_logs`` writes may be in flight before the next search waits for its own.

Generous enough that a writer holding SQLite for a few seconds costs searches nothing, and
bounded so that a writer that never lets go turns into slow searches rather than into memory
growing one task per query."""

_QUERY_LOG_READ_WAIT_S: Final = 1.0
"""How long a read of ``query_logs`` waits for this process's queued writes to land."""

ARCHIVE_MANIFEST = "manicule-export.json"
"""The file that makes an exported directory an archive rather than a pile of blobs."""

ARCHIVE_VERSION = 1
"""Bumped when the archive layout changes in a way an older import cannot read."""


async def _recover_reembed_runs(
    run_ids: Sequence[str], resume: Callable[[str], Awaitable[object]]
) -> ReembedRecovery:
    """Attempt every run independently and expose only aggregate error classes."""
    from manicule.ingest.reembed import ReembedRecovery  # noqa: PLC0415

    recovered = 0
    failures = 0
    failure_types: set[str] = set()
    for run_id in run_ids:
        try:
            await resume(run_id)
        except Exception as error:  # noqa: BLE001 - each durable run is an isolation boundary
            failures += 1
            failure_types.add(type(error).__name__)
        else:
            recovered += 1
    return ReembedRecovery(
        recovered=recovered,
        failures=failures,
        failure_types=tuple(sorted(failure_types)),
    )


KEY_PREFIX = "mnk_"
"""What every API key starts with.

A recognizable prefix so a leaked key is greppable — by its owner, and by a secret scanner
that has been taught the pattern. The prefix plus six characters is what is stored in the
clear, which is enough to tell two keys apart and not enough to be one.
"""


class AssemblyError(ManiculeError):
    """Something the runtime could not assemble."""


class ArchiveEntry(BaseModel):
    """One document in an exported archive: where it came from, and where its bytes are."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = "import"
    source_id: str = Field(min_length=1)
    uri: str = Field(min_length=1)
    title: str = ""
    media_type: str = Field(min_length=1)
    version_token: str | None = None
    blob: str = Field(min_length=1, description="Path to the retained bytes, inside the archive.")
    sensitive: bool = False
    """Whether a sensitive connector had synced this entry's source where it was exported.

    Carried so that an import into another installation marks the source as the exporting one
    had, and the refusal to serve it without authentication follows the documents instead of
    being left behind with the configuration. Written only when ``True``, so an archive holding
    nothing sensitive is byte-for-byte what it was and older builds still read it.
    """

    @model_serializer(mode="wrap")
    def _omit_default_sensitive(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        serialized = handler(self)
        if not self.sensitive:
            serialized.pop("sensitive", None)
        return serialized


class ArchiveManifest(BaseModel):
    """What an export wrote, and what an import validates before reading a single byte.

    **No chunks and no vectors, by construction.** There is nowhere in this model to put
    them, so an archive cannot carry an index built by another chunker or another embedder
    into a store whose fingerprints say something else.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int
    workspace: str = ""
    documents: tuple[ArchiveEntry, ...] = ()


@dataclass(slots=True)
class _Lazy:
    """One built-once component, with the lock that keeps it built once.

    A plain ``if self._x is None`` is a race the moment two tool calls arrive together, and
    the thing being built here is a model runtime — building it twice is not a wasted object,
    it is a second copy of a multi-gigabyte model.
    """

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    value: object | None = None


COMPONENT_HEALTH_TTL_S: Final = 10.0
"""How long one component-health sweep answers for before it is taken again.

Long enough that a page and its refresh do not each go out to every configured source; short
enough that an operator who has just fixed something sees it, rather than learning to distrust
the page and go to a terminal.
"""


@dataclass(frozen=True, slots=True)
class _Observation:
    """One component-health sweep: what it found, when, and of what.

    ``scope`` is what was constructed at the time. Kept because a sweep is only an answer
    about the components it actually asked.
    """

    report: HealthReport
    at: float
    scope: tuple[str, ...]


class Runtime:
    """A whole manicule, assembled from configuration and what plugins registered."""

    def __init__(
        self,
        settings: Settings,
        *,
        discovery: Discovery | None = None,
        writer: bool = True,
    ) -> None:
        self._settings = settings
        self._container = build_container(settings, discovery=discovery)
        self._slots: dict[str, _Lazy] = {}
        self._engine: AsyncEngine | None = None
        self._migrated = False
        self._writer = writer
        self._lock: InstanceLock | None = None
        self._barrier = DerivedBarrier(authoring_source=self._authoring_source)
        self._health: _Observation | None = None
        self._health_lock = asyncio.Lock()
        self._workspaces = _Workspaces(self)
        self._stragglers: Stragglers | None = None
        """Citation checks an answer stopped waiting for. Made with the first answer path and kept
        across rebuilds of it, so a check outlives the verifier that started it."""

    # --- lifecycle --------------------------------------------------------------------------

    @classmethod
    def open(
        cls,
        *,
        writer: bool = True,
        **overrides: Any,  # noqa: ANN401 - mirrors Settings
    ) -> Runtime:
        """Load configuration, verify it against what is installed, and return the runtime.

        Args:
            writer: Whether this process may mutate the data directory. **The default, and it
                is the default deliberately**: a caller that has not thought about it gets the
                exclusion rather than silently going without, and the cost of being wrong that
                way round is a refusal an operator can read. ``docs/ingest.md`` 8.6 has the
                classification and :func:`~manicule.app.dispatch.writes` applies it.
            **overrides: Settings fields.

        Raises:
            ConfigError: The configuration is malformed.
            PolicyError: It is individually valid and jointly unrunnable, or it names a
                component nothing installed provides. Everything wrong is listed at once.
        """
        return cls(load_settings(**overrides), writer=writer)

    async def __aenter__(self) -> Self:
        """Take the data directory, if this runtime is one that writes.

        **Here rather than at the first write, and that ordering is the whole point.** The lock
        has to be held before recovery, before the schema migration and before anything opens
        the database — a lock acquired after recovery has already requeued another process's
        in-flight documents has protected nothing that mattered. This is the earliest moment
        that exists: the runtime is constructed and nothing has been resolved yet.

        There is no check-then-acquire gap because there is no check. The lock is taken
        unconditionally for a writer, and `flock` either grants it or does not.

        Raises:
            InstanceLockedError: Another process holds this data directory.
        """
        self.acquire()
        return self

    def acquire(self) -> None:
        """Take the data directory now rather than when the runtime is entered. Idempotent.

        For the callers that are servers. A long-lived process wants the refusal *before* it
        starts announcing itself — before a port is bound, before a banner is printed — and it
        wants it as its own one-line report rather than as a traceback out of an ``async with``
        whose body is a hundred lines of serving. Calling this first gets that; entering the
        runtime afterwards finds the lock already held and does nothing.

        A reader takes nothing here and nothing later, which is what makes this safe to call
        unconditionally: whether it locks is the runtime's decision, not the caller's.

        Raises:
            InstanceLockedError: Another process holds this data directory.
        """
        if self._writer and self._lock is None:
            self._lock = InstanceLock(self._settings.data_dir).acquire()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, tb
        await self.aclose(pending=exc)

    async def aclose(self, *, pending: BaseException | None = None) -> None:
        """Tear everything down, and dispose the engine last.

        The engine is disposed after the container because a component's teardown may still
        write — a cache flush, a final status — and an engine disposed first turns that into a
        connection error during shutdown, which is reported as a teardown failure and is not
        one.

        Before either, the citation checks an answer's close stopped waiting for are waited
        out (:class:`~manicule.generation.verification.Stragglers`). They read through the
        engine and a parser from the container, and a check still running when those close
        would be reading from something already gone.
        """
        try:
            if self._stragglers is not None:
                await self._stragglers.wait()
            # Queued query-log writes go through the engine, so they land before it is disposed.
            telemetry = self._slots.get("telemetry")
            if telemetry is not None and isinstance(telemetry.value, _Telemetry):
                await telemetry.value.settle()
            close_error: Exception | None = None
            try:
                # First, while the engine they read their publication pointers through is open.
                await self._workspaces.aclose()
            except Exception as error:  # noqa: BLE001 - teardown must still close the rest
                close_error = error
            try:
                await self._close_components()
            except Exception as error:
                if close_error is None:
                    raise
                close_error.add_note(f"closing this workspace's components also failed: {error}")
            if close_error is not None:
                raise close_error  # noqa: TRY301 - preserve the first exception
        except Exception as during_teardown:
            if pending is None:
                raise
            pending.add_note(f"shutting down also failed: {during_teardown}")
        finally:
            try:
                if self._engine is not None:
                    await self._engine.dispose()
                    self._engine = None
            finally:
                # Released last, after the container and after the engine, so the lock outlives
                # every storage operation it was taken to exclude. Giving it up first would
                # open the directory to a second writer while this one was still flushing —
                # which is the window the lock exists to close, moved to the end of the run.
                if self._lock is not None:
                    self._lock.release()
                    self._lock = None

    async def _close_components(self) -> None:
        """Close the container, then the published vector handle it does not own."""
        close_error: Exception | None = None
        try:
            await self._container.aclose()
        except Exception as error:  # noqa: BLE001 - teardown must still close vector handles
            close_error = error
        try:
            vectors = self._slots.get("vectors")
            if vectors is not None and vectors.value is not None:
                from manicule.core.protocols import PublicationBoundVectorStore  # noqa: PLC0415

                if isinstance(vectors.value, PublicationBoundVectorStore):
                    await vectors.value.teardown()
        except Exception as vector_error:
            if close_error is None:
                raise
            close_error.add_note(f"closing the published vector handle also failed: {vector_error}")
        if close_error is not None:
            raise close_error

    # --- what the service is given ----------------------------------------------------------

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def writable(self) -> bool:
        """Whether this process may mutate the data directory (it holds the writer lock)."""
        return self._writer

    @property
    def container(self) -> Container:
        """Configured component graph shared by ingestion and offline derivation assembly."""
        return self._container

    def sensitive_instances(self) -> frozenset[str]:
        """Configured connector instances whose registered type is sensitive.

        What the pipeline marks on a sync, resolved from the registry's flag so that no
        connector has to declare it about itself — one that forgot would fail open.
        """
        return configured_sensitive_instances(
            self._settings, self._container.registry.sensitive_names(ComponentKind.CONNECTOR)
        )

    @property
    def workspace(self) -> str:
        return self._settings.workspace

    def _authoring_source(self) -> str | None:
        authoring = self._settings.authoring
        return authoring.source if authoring.configured else None

    @property
    def derived_barrier(self) -> DerivedBarrier:
        """Process-local half of the filesystem-pinned derived mutation barrier."""
        return self._barrier

    def derived_mutation_guard(
        self, operation: str = "exclusive_maintenance", *, opportunistic: bool = False
    ) -> AbstractAsyncContextManager[None]:
        """Hold every derived publication off, and wait for the running ones, reentrantly.

        The exclusive side of :class:`~manicule.app.barrier.DerivedBarrier`, and what reset,
        rebuild, re-embed, reconciliation, the sweeps and a standalone or forced publication
        take. It waits for every source lease to drain and closes admission while it does.
        """
        return self._barrier.exclusive(operation, opportunistic=opportunistic)

    def derived_source_lease(
        self, source: str, *, operation: str = "source_sync"
    ) -> AbstractAsyncContextManager[None]:
        """One run of ``source`` for its whole lifecycle, alongside runs of other slots."""
        return self._barrier.source(source, operation=operation)

    def derived_publication_guard(self, source: str) -> AbstractAsyncContextManager[None]:
        """One document of ``source``: covered by its run's lease, exclusive when standalone."""
        return self._barrier.publication(source)

    @asynccontextmanager
    async def maintenance_hold(self) -> AsyncGenerator[MaintenanceHold]:
        """Hold the data directory's backup lock shared, without waiting, for the body.

        The primitive under :meth:`maintenance_window` and the scheduled sweep, yielding the
        :class:`~manicule.storage.backup_lock.MaintenanceHold` itself — which the sweep needs
        because it is the :class:`~manicule.ingest.sweeps.SweepGate` too. Releases on every
        exit, including cancellation.
        """
        from manicule.storage.backup_lock import MaintenanceHold  # noqa: PLC0415

        hold = MaintenanceHold(self._settings.data_dir)
        hold.acquire()
        try:
            yield hold
        finally:
            hold.release()

    @asynccontextmanager
    async def maintenance_window(self) -> AsyncGenerator[str]:
        """Hold off a hot backup for the body of a pass that removes data.

        **The contract:** the value yielded is ``""`` when the window is held and the body may
        remove data, and a non-empty sentence saying what is in the way when it is not — a
        backup is running, or the lock file cannot be opened or locked. It never raises for a
        lock that is merely taken, and it never waits: a pass that finds a backup running
        declines, exactly as the scheduled sweep does, and is expected to report the yielded
        sentence as the reason. **A body that sees a non-empty value must not remove anything.**
        The lock is released when the ``async with`` exits, however it exits.

        The lock is shared, so passes taking this window do not exclude each other, and it is
        the very lock :func:`~manicule.storage.backup.create_backup` takes exclusively: a backup
        waits for an open window (up to its own bound) rather than copying beside it. The
        window is advisory and cross-process (``flock`` on ``<data_dir>/backup.lock``,
        :mod:`manicule.storage.backup_lock`). It does not take the derived-index barrier, the
        instance lock or any in-process lock; a pass that needs those takes them itself.

        Used as::

            async with runtime.maintenance_window() as blocked:
                if blocked:
                    return declined(blocked)
                ...  # remove data
        """
        async with self.maintenance_hold() as hold:
            yield hold.blocked_by

    @property
    def discovery(self) -> Discovery | None:
        return self._container.discovery

    @property
    def container_view(self) -> object:
        """The container, for a caller that legitimately needs to resolve something else."""
        return self._container

    async def documents(self) -> DocumentSurface:
        """The relational store, migrated before it is ever read."""
        return await self._once("documents", self._build_documents)

    async def retained(self) -> RetainedBytes:
        """The blob store, narrowed to the one read a surface is allowed to make.

        The *same* store :meth:`blobs` returns rather than a second one over the same
        directory, for the reason given there. What differs is the protocol it arrives as:
        :class:`~manicule.app.ports.RetainedBytes` is a single ``get``, so the service cannot
        retain, stage or reconcile through a handle it was given in order to read a document.
        """
        return await self.blobs()

    async def vectors(self) -> VectorStore:
        """The vector store, opened but not yet committed to a dimension.

        Deliberately unprepared. Deleting from a store that has never held a vector is a
        no-op, and preparing one would mean loading the embedding model to find out its
        dimension — which is a multi-second, multi-gigabyte cost for a command that is only
        removing rows.
        """
        return await self._once("vectors", self._build_vectors)

    async def vector_directory(self) -> Path:
        """Physical vector root selected by this workspace's compatibility marker."""
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import VECTORS_DIRNAME  # noqa: PLC0415
        from manicule.storage.vector_paths import workspace_vector_directory  # noqa: PLC0415

        await self.documents()
        root = self._settings.data_dir / VECTORS_DIRNAME
        async with self.require_engine().connect() as connection:
            namespace = (
                await connection.execute(
                    select(models.IndexState.vector_namespace).where(
                        models.IndexState.workspace_id == self.workspace
                    )
                )
            ).scalar_one_or_none()
        return root if namespace == "legacy" else workspace_vector_directory(root, self.workspace)

    async def derived_reset_epoch(self) -> int:
        """Return the durable workspace fence captured by newly assembled derived writers."""
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415

        await self.documents()
        async with self.require_engine().connect() as connection:
            epoch = (
                await connection.execute(
                    select(models.Workspace.derived_reset_epoch).where(
                        models.Workspace.id == self.workspace
                    )
                )
            ).scalar_one()
        return int(epoch)

    async def invalidate_derived_runtime(self) -> None:
        """Close and evict every cached object that can retain an old index identity."""
        pipeline = self._slots.get("pipeline")
        if pipeline is not None and pipeline.value is not None:
            await cast("IngestPipeline", pipeline.value).aclose()
        vectors = self._slots.get("vectors")
        if vectors is not None and vectors.value is not None:
            from manicule.core.protocols import PublicationBoundVectorStore  # noqa: PLC0415

            if isinstance(vectors.value, PublicationBoundVectorStore):
                await vectors.value.teardown()
        for slot in ("pipeline", "prepared_vectors", "vectors", "retriever", "answerer"):
            self._slots.pop(slot, None)

    async def embedder(self) -> Embedder:
        """The configured embedder, exposed for index-maintenance orchestration."""
        return await self._container.aget(keys.EMBEDDER)

    async def warm(self) -> None:
        """Pay for what the first search would otherwise pay for, before anyone is waiting.

        Building retrieval loads the model — weights on an in-process backend, the served-model
        probe on Ollama — and the first forward pass compiles what the backend compiles. Both
        are seconds, and both used to land inside the first query's ``elapsed_ms``. One query
        embedding runs here, through the same prefix a search uses; nothing is searched,
        nothing is logged to ``query_logs`` and no ranking is cached, so the first real search
        reads the corpus exactly as it would have.
        """
        await self.retriever()
        embedder = await self.embedder()
        await embedder.embed([embedder.fingerprint.prefix_scheme.query("warm-up")])

    async def prepared_vectors(self) -> VectorStore:
        """The vector store, committed to the configured embedder's space.

        Both paths that touch vectors for real — ingest and retrieval — come through here, and
        this is the only place ``ensure_ready`` is called. Without it the store never learns
        which space it holds: the first upsert fails, the document is recorded ``failed`` at
        the ``store`` stage, and nothing about the message says the index was never prepared.

        It is also where a directory holding another model's vectors is refused, before a
        single vector is written into a space it does not belong to.
        """
        built = self._built("prepared_vectors")
        if built is not None:
            return cast("VectorStore", built)
        async with self.derived_mutation_guard("vector_initialization"):
            return await self._once("prepared_vectors", self._build_prepared_vectors)

    async def retriever(self) -> Retrieving:
        """The whole of retrieval. Builds the embedder, so it is not built for a listing."""
        return await self._once("retriever", self._build_retriever)

    async def generator(self) -> Generator:
        """The configured generator, memoized by the container.

        Not a second construction: :meth:`answerer` resolves the same container key, so a
        research run's planning calls and its report reach one model through one object.
        """
        return await self._container.aget(keys.GENERATOR)

    async def answerer(self) -> Answering:
        """The answer path. Builds the generator, so it is not built for a search."""
        return await self._once("answerer", self._build_answerer)

    async def ingestion(self) -> Ingesting:
        """The ingest operations. The pipeline itself is built on first use."""
        return await self._once("ingestion", self._build_ingestion)

    async def maintenance(self) -> Maintenance:
        """Backup, restore, export and reset, over this runtime's engine."""
        return await self._once("maintenance", self._build_maintenance)

    async def organization(self) -> Organizing:
        """Collections, tags and the trash.

        The **same object** the document store is. Two handles over one workspace would be two
        opinions about which documents are live, and the collection reads join against exactly
        the predicate the document reads use.
        """
        return await self._once("organization", self._build_organization)

    async def conversations(self) -> Conversing:
        """Conversations, turns and share links, over this runtime's engine.

        One slot, shared with the answer path. A second store over the same engine would be a
        second session factory writing turns into the same rows, and — more to the point — a
        second place a share link could be minted from.
        """
        return await self._once("conversations", self._build_conversations)

    async def telemetry(self) -> Telemetry:
        """Query logs and the audit trail."""
        return await self._once("telemetry", self._build_telemetry)

    async def keys(self) -> Keys:
        """API keys for this workspace."""
        return await self._once("keys", self._build_keys)

    async def open_workspaces(self, names: Sequence[str]) -> Sequence[OpenedWorkspace]:
        """Read handles on each named workspace of this data directory, for a spanning search.

        Satisfies :class:`~manicule.app.ports.SpansWorkspaces`; the registry behind it is
        :class:`_Workspaces`, whose docstring says what is shared and what is opened.
        """
        return await self._workspaces.open(names)

    async def vectors_from_other_workspaces(self) -> int:
        """How many vectors this workspace copied from another one's store instead of embedding.

        Satisfies :class:`~manicule.app.ports.CountsVectorReuse`. The ledger
        :class:`_VectorReuseLedger` writes; zero for a workspace that has borrowed nothing.
        """
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415

        await self.documents()
        async with self.require_engine().connect() as connection:
            counted = (
                await connection.execute(
                    select(models.VectorReuseLedger.vectors).where(
                        models.VectorReuseLedger.workspace_id == self.workspace
                    )
                )
            ).scalar_one_or_none()
        return 0 if counted is None else int(counted)

    async def users(self) -> Users:
        """People, their memberships of this workspace, and their browser sessions."""
        return await self._once("users", self._build_users)

    async def security_alerts(self) -> SecurityAlerts:
        """Recorded security alerts for this workspace."""
        return await self._once("security_alerts", self._build_security_alerts)

    async def component_checks(self) -> Sequence[Check]:
        """Health of what is already constructed. Constructs nothing.

        ``doctor`` runs before anything is built in the common case, so this is usually empty
        — and an empty list is the honest answer to "how are the components you have not made
        yet", where a fabricated "ok" would be a diagnostic that reports health it never
        measured.

        **Recent observations are reused rather than re-measured**, because this is the one
        part of ``doctor`` that leaves the machine, and ordinary navigation asks for it
        repeatedly: a dashboard, a refresh, the settings page beside it. What that buys is
        paid for honestly — every check says how long ago it was observed, and one that was
        not measured just now says so rather than presenting an old green as a new one.
        """
        observation, fresh = await self._component_health()
        age = max(0.0, monotonic() - observation.at)
        return [
            Check(
                name=f"component:{check.name}",
                state=_state_name(check.state),
                detail=check.detail if fresh else f"{check.detail} (observed {age:.0f}s ago)",
                facts={"observed_seconds_ago": round(age, 3), "freshly_measured": fresh},
            )
            for check in sorted(observation.report.checks, key=lambda check: check.name)
        ]

    async def _component_health(self) -> tuple[_Observation, bool]:
        """The last sweep while it is recent, or a new one. Never two at once.

        The lock is what makes a page cheap rather than merely cached: a dashboard runs its
        panels together, and without it the first two would each start their own fleet-wide
        sweep and the cache would be populated twice by the work it exists to avoid.

        The scope check is why the cache cannot go quietly stale in the way that matters.
        Components are built lazily, so the set of things worth asking grows during a process's
        life; an observation taken before a connector existed is not an observation of a
        healthy connector, and reusing it would report health for something nobody asked.
        """
        scope = tuple(self._container.describe())
        async with self._health_lock:
            current = self._health
            if (
                current is not None
                and current.scope == scope
                and monotonic() - current.at < COMPONENT_HEALTH_TTL_S
            ):
                return current, False
            observed = _Observation(
                report=await self._container.health(), at=monotonic(), scope=scope
            )
            self._health = observed
            return observed, True

    # --- construction -----------------------------------------------------------------------

    async def _once[T](self, slot: str, build: Callable[[], Awaitable[T]]) -> T:
        """Build ``slot`` once, under a lock, and hand back the same object thereafter."""
        lazy = self._slots.setdefault(slot, _Lazy())
        if lazy.value is not None:
            return cast("T", lazy.value)
        async with lazy.lock:
            if lazy.value is None:
                lazy.value = await build()
            return cast("T", lazy.value)  # pyright: ignore[reportUnnecessaryCast] - the slot is `object`

    async def _build_documents(self) -> DocumentSurface:
        # Imported here, not at module scope: Alembic is not a cheap import and a process
        # that never opens the index should not pay for it.
        from manicule.app.ports import DocumentSurface as Surface  # noqa: PLC0415

        store = await self._container.aget(keys.DOC_STORE)
        # Checked rather than cast. The container types this by `DocStore`, and the surface
        # needs more of it than that protocol promises; a cast would turn a store missing a
        # method into an AttributeError from inside a tool call.
        if not isinstance(store, Surface):
            msg = (
                f"the configured document store {type(store).__name__} does not provide the "
                f"reads the surfaces need (listing, counting, statistics, soft delete)."
            )
            raise AssemblyError(msg)
        engine = getattr(store, "engine", None)
        if engine is None:  # pragma: no cover - a store that is not the built-in one
            msg = (
                "the configured document store does not expose its engine, so migrations and "
                "backups have nothing to run against"
            )
            raise AssemblyError(msg)
        self._engine = engine
        await self._initialize_storage(store, engine)
        return store

    async def _initialize_storage(self, store: object, engine: AsyncEngine) -> None:
        """Migrate the schema and make sure this workspace has a row. Both are writes.

        **This is the boundary a reader can cross**, and naming it is most of what makes the
        reader classification honest. A command that only reads still has to meet a database
        that is at the right revision and a workspace row that exists, and on a directory that
        has never been used neither is true — so the first ``manicule search`` after an upgrade
        performs a migration, which is emphatically a write.

        So a reader does it **under the writer's lock**, and only when there is something to
        do. On an established directory both steps are no-ops, the check costs two statements,
        and no lock is taken at all — which is what keeps `doctor` and `search` runnable while
        a sweep holds the directory. On a directory that needs initializing, a reader takes the
        lock for exactly the length of the initialization and gives it back; if a writer holds
        it, the reader is refused with the same message a second writer gets, which is the
        honest answer because it genuinely cannot proceed.

        A writer is already holding the lock from :meth:`__aenter__` and simply proceeds.
        """
        ensure = getattr(store, "ensure_workspace", None)
        if self._writer:
            if not self._migrated:
                # Before the first read, always. A query against an un-migrated database fails
                # in whatever way SQLite happens to fail, at whichever statement happens to run
                # first.
                from manicule.storage.migrator import upgrade  # noqa: PLC0415 - Alembic

                await upgrade(engine)
                self._migrated = True
            if ensure is not None:
                await ensure()
                await self._record_mode(engine)
            # The legacy retained-source ownership migration is deliberately NOT part of
            # opening the store. It is a data-state-dependent pass over every legacy document
            # (hours on a large corpus) that must validate content-addressed files, so doing it
            # here made /readyz, search and every tool call wait for it, and made a restart
            # that met another process's migration lease refuse to start at all. Serving does
            # not depend on it: a served process runs it afterwards as a background job
            # (`_Ingestion.migrate_legacy_snapshots`, scheduled by `Scheduler`).
            return
        if not self._migrated:
            if await self._storage_needs_initializing(engine):
                # Imported only here, where it migrates: a reader that finds the schema current
                # never pays for Alembic.
                from manicule.storage.migrator import upgrade  # noqa: PLC0415 - Alembic

                with InstanceLock(self._settings.data_dir):
                    await upgrade(engine)
            self._migrated = True
        if ensure is not None:
            # Outside the lock, and the docstring above says why: one guarded insert of a row
            # nobody else is inserting, which no concurrent writer can be harmed by.
            await ensure()

    async def _record_mode(self, engine: AsyncEngine) -> None:
        """Write ``Settings.mode`` onto this workspace's row, when it says something else.

        **Here, on a writer's open, and not in** ``ensure_workspace``. That helper names only the
        columns the workspace table was created with, because the migration suites call it at
        older revisions; this runs after :func:`~manicule.storage.migrator.upgrade` has brought
        the schema to head, which is the only point at which the column is certainly there.

        A writer rather than every process, because a reader is not what the column records:
        ``workspace list`` wants the mode a workspace was last *used* under, and a ``search``
        run with a different configuration file has not used it for anything.

        Guarded by the value, so an unchanged mode costs one statement that matches nothing and
        writes no row.
        """
        from sqlalchemy import update  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415

        mode = self._settings.mode.value
        async with engine.begin() as connection:
            await connection.execute(
                update(models.Workspace)
                .where(models.Workspace.id == self.workspace, models.Workspace.mode != mode)
                .values(mode=mode)
            )

    async def _storage_needs_initializing(self, engine: AsyncEngine) -> bool:
        """Whether the schema is behind head. A read, and the only thing that decides the lock.

        Deliberately narrower than "would the initialization write anything". Creating a
        workspace row is a write too, but it is one statement guarded by its own transaction
        and it cannot corrupt anything a concurrent writer is doing; a migration rebuilds
        tables. Taking an exclusive lock to insert a row nobody else is inserting would refuse
        a reader for no gain, which is the failure mode this whole classification exists to
        avoid.
        """
        # Not `manicule.storage.migrator`: that imports Alembic and reads every migration script
        # to name the head, which a reader that finds the schema current never needed.
        from manicule.storage.revision import HEAD_REVISION, current_revision  # noqa: PLC0415

        async with engine.connect() as connection:
            at = await connection.run_sync(current_revision)
        return at != HEAD_REVISION

    async def _build_vectors(self) -> VectorStore:
        """Wrap the embedded store in the handle that follows SQLite's publication pointer.

        Two conditions, and they are not redundant. The configured backend has to be the
        built-in embedded one, because the wrapper resolves a *Lance directory* — a store that
        merely groups its rows into publications would be handed a path it never wrote. And the
        store has to actually offer the publication surface, because the name in the
        configuration only says which component was asked for, not what a plugin registered
        under it. Neither question imports LanceDB to ask it: ``manicule.storage.config`` is a
        pydantic module, and the protocol lives in core.
        """
        await self.documents()
        store = await self._container.aget(keys.VECTOR_STORE)
        if self.publishes_lance(store):
            return await self.published_vectors(self.workspace)
        return store

    def publishes_lance(self, store: object) -> bool:
        """Whether vectors are the embedded backend's, and so opened as a published directory."""
        from manicule.core.protocols import PublicationAwareVectorStore  # noqa: PLC0415
        from manicule.storage.config import VECTOR_STORE_NAME  # noqa: PLC0415

        return self._settings.storage.vector_db == VECTOR_STORE_NAME and isinstance(
            store, PublicationAwareVectorStore
        )

    async def published_vectors(self, workspace: str) -> PublishedLanceVectorStore:
        """The handle that follows ``workspace``'s publication pointer in the embedded backend.

        Parametrized by workspace because two callers need it: this workspace's vectors, and —
        for a search spanning several — another workspace's on the same data directory, which
        lives in its own directory under the same root and is bound to its own index identity
        and reset epoch in exactly the same way.
        """
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import VECTORS_DIRNAME  # noqa: PLC0415
        from manicule.storage.vector_paths import workspace_vector_directory  # noqa: PLC0415
        from manicule.storage.vectors import PublishedLanceVectorStore  # noqa: PLC0415

        async with self.require_engine().connect() as connection:
            row = (
                await connection.execute(
                    select(
                        models.IndexState.vector_namespace,
                        models.Workspace.derived_reset_epoch,
                    )
                    .select_from(models.Workspace)
                    .outerjoin(
                        models.IndexState,
                        models.IndexState.workspace_id == models.Workspace.id,
                    )
                    .where(models.Workspace.id == workspace)
                )
            ).one()
        identity_namespace = row.vector_namespace
        root = self._settings.data_dir / VECTORS_DIRNAME
        return PublishedLanceVectorStore(
            root if identity_namespace == "legacy" else workspace_vector_directory(root, workspace),
            self.require_engine(),
            workspace_id=workspace,
            identity_namespace=None if identity_namespace is None else str(identity_namespace),
            expected_reset_epoch=int(row.derived_reset_epoch),
        )

    async def _build_prepared_vectors(self) -> VectorStore:
        store = await self.vectors()
        embedder = await self._container.aget(keys.EMBEDDER)
        await store.ensure_ready(embedder.fingerprint)
        return store

    async def _build_retriever(self) -> Retrieving:
        from manicule.retrieval.retriever import build_retriever  # noqa: PLC0415 - heavy

        await self.documents()
        # Before the dense leg is ever asked a question. A store that has not been prepared
        # raises rather than returning nothing, so an empty index would answer every search
        # with an error about vector spaces.
        vectors = await self.prepared_vectors()
        return await build_retriever(self._container, vectors=vectors)

    async def _build_answerer(self) -> Answering:
        from manicule.generation.answering import Answerer  # noqa: PLC0415 - heavy
        from manicule.generation.policy import EgressPolicy  # noqa: PLC0415
        from manicule.generation.redaction import Redactor  # noqa: PLC0415
        from manicule.generation.verification import (  # noqa: PLC0415
            ChainRouter,
            CitationVerifier,
            RetainedBytesResolver,
            Stragglers,
        )
        from manicule.storage.conversations import SqliteConversationStore  # noqa: PLC0415

        settings = self._settings
        store = await self.documents()
        generator = await self._container.aget(keys.GENERATOR)
        resolver = RetainedBytesResolver(
            blobs=await self.blobs(),
            router=ChainRouter(chain=_ContainerChain(self._container)),
        )
        # The same handle the surfaces use, not a second one. Two stores over one engine is
        # two places a share link can be minted from and two opinions about what is deleted.
        conversations = cast("SqliteConversationStore", await self.conversations())
        if self._stragglers is None:
            self._stragglers = Stragglers()
        return Answerer(
            generator=generator,
            verifier=CitationVerifier(
                resolver,
                timeout_s=settings.llm.citation_verify_timeout_s,
                stragglers=self._stragglers,
            ),
            documents=store,
            settings=settings,
            policy=EgressPolicy.of(settings, settings.workspace),
            redactor=Redactor(settings.security.data_policy.auto_redact),
            conversations=conversations,
        )

    async def _build_ingestion(self) -> Ingesting:
        return _Ingestion(self)

    async def _build_maintenance(self) -> Maintenance:
        await self.documents()
        return _Maintenance(self)

    async def _build_organization(self) -> Organizing:
        from manicule.app.ports import Organizing as Surface  # noqa: PLC0415

        store = await self.documents()
        # Checked rather than cast, like the document surface itself. A store that does not
        # provide collections would otherwise become an AttributeError from inside a route.
        if not isinstance(store, Surface):
            msg = (
                f"the configured document store {type(store).__name__} does not provide "
                f"collections, tags and the trash, which the surfaces need."
            )
            raise AssemblyError(msg)
        return store

    async def _build_conversations(self) -> Conversing:
        from manicule.storage.conversations import SqliteConversationStore  # noqa: PLC0415

        await self.documents()
        store = SqliteConversationStore(
            self.require_engine(), workspace_id=self._settings.workspace
        )
        # Every table here cascades from `workspaces`, so a handle bound to a workspace with
        # no row is a foreign-key failure on the first conversation rather than at startup.
        await store.ensure_workspace()
        return store

    async def _build_telemetry(self) -> Telemetry:
        await self.documents()
        return _Telemetry(self)

    async def _build_keys(self) -> Keys:
        await self.documents()
        return _Keys(self)

    async def _build_users(self) -> Users:
        # After the document store, which is what migrates the schema and creates this
        # workspace's row — a membership is a foreign key to it.
        await self.documents()
        return _Users(self)

    async def _build_security_alerts(self) -> SecurityAlerts:
        await self.documents()
        return _SecurityAlerts(self)

    async def blobs(self) -> BlobSink:
        """The blob capability used by runs whose resolved policy retains source bytes.

        Public because two collaborators need the *same* one: re-parse reads bytes back
        through it and export copies them out of it, and a second blob store over the same
        directory would be a second opinion about what has been retained.
        """
        return await self._once("blobs", self._build_blobs)

    async def _build_blobs(self) -> BlobSink:
        from manicule.storage.blobs import BlobStore  # noqa: PLC0415

        await self.documents()
        return BlobStore(
            self.require_engine(),
            self._settings.data_dir,
            min_disk_headroom_bytes=self._settings.ingest.min_disk_headroom_bytes,
            max_acquired_blob_backlog_bytes=(self._settings.ingest.max_acquired_blob_backlog_bytes),
        )

    async def pipeline(self) -> IngestPipeline:
        """The ingest pipeline, refused before construction if it cannot write to this index."""
        built = self._built("pipeline")
        if built is not None:
            return cast("IngestPipeline", built)
        async with self.derived_mutation_guard("pipeline_initialization"):
            return await self._once("pipeline", self._build_pipeline)

    @asynccontextmanager
    async def leased_pipeline(
        self, source: str, *, acquire_only: bool = False
    ) -> AsyncGenerator[IngestPipeline]:
        """The pipeline for one run of ``source``, fetched *after* its lease is held.

        In that order because a reset that finishes between fetching a pipeline and leasing is
        what would hand a run a pipeline built against the index identity the reset just
        retired, and publication would then refuse it. A lease cannot begin while maintenance
        is waiting or running, and maintenance cannot begin while a lease is held, so a slot
        read under the lease is the current one.

        A pipeline that is not built yet is built *outside* the lease, because building takes
        the exclusive side and a lease holder asking for that would be waiting for itself.
        """
        if acquire_only:
            # Never a derived component, so there is nothing a reset can have retired.
            async with self.derived_source_lease(source):
                yield await self.acquisition_pipeline()
            return
        while True:
            async with self.derived_source_lease(source):
                current = self._slots.get("pipeline")
                if current is not None and current.value is not None:
                    yield cast("IngestPipeline", current.value)
                    return
            await self.pipeline()

    def _built(self, slot: str) -> object | None:
        """The component in ``slot`` if it is built and no maintenance can have retired it.

        A built component is handed back without the exclusive guard, because queueing behind
        a running sync to be told what already exists is what made a write wait for a fetch.
        It is refused while maintenance is pending or running, since a reset retires these
        slots and a caller arriving mid-reset must queue behind it and receive the new one —
        unless the caller is itself inside the barrier, which is what keeps maintenance out.
        """
        lazy = self._slots.get(slot)
        if lazy is None or lazy.value is None:
            return None
        if self._barrier.maintenance_pending and not self._barrier.holds():
            return None
        return lazy.value

    async def acquisition_pipeline(self) -> IngestPipeline:
        """The source-only pipeline, assembled without requesting any derived component."""
        return await self._once("acquisition_pipeline", self._build_acquisition_pipeline)

    async def _build_acquisition_pipeline(self) -> IngestPipeline:
        from manicule.ingest.pipeline import IngestPipeline  # noqa: PLC0415
        from manicule.ingest.ports import AcquisitionStore as AcquisitionSurface  # noqa: PLC0415
        from manicule.ingest.ports import FencedIngestStore  # noqa: PLC0415

        settings = self._settings
        store = await self.documents()
        if not isinstance(store, AcquisitionSurface) or not isinstance(store, FencedIngestStore):
            msg = (
                f"the configured document store {type(store).__name__} does not provide durable "
                "source acquisition"
            )
            raise AssemblyError(msg)
        return IngestPipeline(
            store=store,  # pyright: ignore[reportArgumentType] - checked surfaces above
            acquisitions=store,
            retain_source_bytes=True,
            workspace=settings.workspace,
            blobs=await self.blobs(),
            fetch_concurrency=settings.ingest.fetch_concurrency,
            parse_workers=1,
            queue_depth_factor=settings.ingest.queue_depth_factor,
            shutdown_grace_s=settings.ingest.shutdown_grace_s,
            max_fetch_bytes=settings.ingest.max_fetch_bytes,
            snapshot_policy=settings.ingest.snapshot_promotion_policy,
            mutation_guard=self.derived_mutation_guard,
            source_guard=self.derived_source_lease,
            publication_guard=self.derived_publication_guard,
            sensitive_sources=self.sensitive_instances(),
            local_evidence=settings.authoring.local_evidence,
        )

    async def _build_pipeline(self) -> IngestPipeline:
        from manicule.ingest.pipeline import IngestPipeline  # noqa: PLC0415
        from manicule.ingest.ports import (  # noqa: PLC0415
            AcquisitionStore as AcquisitionSurface,
        )
        from manicule.ingest.ports import FencedIngestStore  # noqa: PLC0415
        from manicule.ingest.refusals import check_before_run  # noqa: PLC0415
        from manicule.ingest.shared_vectors import SharedVectors  # noqa: PLC0415
        from manicule.ingest.workers import WorkerPool, worker_config  # noqa: PLC0415

        settings = self._settings
        store = await self.documents()
        expected_reset_epoch = (
            await self.derived_reset_epoch()
            if getattr(store, "assert_derived_reset_epoch", None) is not None
            else None
        )
        acquisitions: AcquisitionSurface | None = None
        if isinstance(store, AcquisitionSurface) and isinstance(store, FencedIngestStore):
            acquisitions = store
        elif settings.storage.retain_source_bytes or any(
            connector.retain_source_bytes is True for connector in settings.connectors.values()
        ):
            # Retention enables the durable journal path. Third-party document stores may
            # satisfy the application surfaces without implementing that separate protocol;
            # refuse them at assembly rather than failing inside a live ingest with an
            # AttributeError after source work has begun.
            msg = (
                f"the configured document store {type(store).__name__} does not provide "
                "durable source acquisition; disable source-byte retention or configure "
                "a store that implements AcquisitionStore and FencedIngestStore"
            )
            raise AssemblyError(msg)
        chunker = await self._container.aget(keys.CHUNKER)
        embedder = await self._container.aget(keys.EMBEDDER)
        vectors = await self.prepared_vectors()
        # Through the accessor rather than assembled here, so that the pipeline's chain and the
        # one glossary repair compares against are one reading of one configuration. Two
        # readings that agreed today would part company the first time either grew a filter.
        middleware = await self.middleware()
        fingerprint = chunker.fingerprint.with_middleware(middleware.declarations())
        # Prepared a second time, now that the middleware declarations are known. `ensure_ready`
        # is idempotent and the fingerprint is the same one; what this adds is the declaration
        # set the store folds into every embedding-input identity it writes. It is done here
        # rather than in `_build_prepared_vectors` because ingest is the only path that writes
        # vectors, and making retrieval load the middleware registry to answer a query would be
        # a cost paid by the wrong caller.
        await vectors.ensure_ready(
            embedder.fingerprint, embed_text_middleware=fingerprint.embed_text_middleware
        )
        # Before a single document is fetched. An index built by a different chunker or a
        # different embedder is refused here rather than discovered halfway through a run,
        # by which point half the corpus disagrees with the other half.
        await check_before_run(
            embed=embedder.fingerprint,
            chunk=fingerprint,
            # The concrete store satisfies both surfaces; the container hands it back typed by
            # the narrower one, and nothing at this seam can check the wider one statically.
            # `_build_documents` asserts the reads the surfaces need at construction time.
            store=cast("IngestStore", store),
            vectors=vectors,
            expected_reset_epoch=expected_reset_epoch,
        )
        pool = WorkerPool(
            worker_config(settings, chunker=chunker, embedder=embedder),
            workers=settings.ingest.parse_workers,
            timeout_s=settings.ingest.parse_timeout_s,
            poll_interval_s=settings.ingest.memory_poll_interval_s,
            max_documents=settings.ingest.max_documents_per_worker,
        )
        return IngestPipeline(
            store=store,  # pyright: ignore[reportArgumentType] - the store satisfies IngestStore
            acquisitions=acquisitions,
            retain_source_bytes=settings.storage.retain_source_bytes,
            chunker=chunker,
            embedder=embedder,
            vectors=vectors,
            runner=pool,
            resolve_chain=self._container.parser_chain_names,
            middleware=middleware,
            chunk_fingerprint=fingerprint,
            workspace=settings.workspace,
            blobs=await self.blobs(),
            fetch_concurrency=settings.ingest.fetch_concurrency,
            # The three that size the staged run, and all three were configurable and inert
            # until they arrived here. `parse_workers` is passed rather than read off the pool
            # because the pipeline sizes its own hand-offs from it and a `ParseRunner` is a
            # protocol with no size on it — reading one structurally would be a guess about the
            # implementation rather than a reading of the configuration.
            parse_workers=pool.size,
            queue_depth_factor=settings.ingest.queue_depth_factor,
            shutdown_grace_s=settings.ingest.shutdown_grace_s,
            max_fetch_bytes=settings.ingest.max_fetch_bytes,
            target_batch_tokens=settings.ingest.target_batch_tokens,
            max_embed_batch=settings.ingest.max_embed_batch,
            snapshot_policy=settings.ingest.snapshot_promotion_policy,
            mutation_guard=self.derived_mutation_guard,
            source_guard=self.derived_source_lease,
            publication_guard=self.derived_publication_guard,
            expected_reset_epoch=expected_reset_epoch,
            sensitive_sources=self.sensitive_instances(),
            local_evidence=settings.authoring.local_evidence,
            # Passed rather than defaulted, which it had been since the setting shipped. The
            # field is documented as the switch an operator throws while investigating a
            # detector that is producing rubbish, and nothing outside `settings.py` read it: a
            # configuration saying `detect_on_ingest = false` detected on ingest anyway. It has
            # to reach here now, because the glossary fingerprint records enablement, and a
            # fingerprint that recorded a state configuration could not actually reach would be
            # a lie told in a column rather than a setting quietly doing nothing.
            detect_glossary=settings.rag.glossary.detect_on_ingest,
            # Always on: no setting turns it off (`docs/storage.md` §6.2.6). What it costs a
            # document that no other workspace holds is one read per other indexed workspace.
            shared_vectors=SharedVectors(
                _RuntimeDonors(
                    self._workspaces, embedder.fingerprint, fingerprint.embed_text_middleware
                ),
                fingerprint=embedder.fingerprint,
                ledger=_VectorReuseLedger(self),
            ),
        )

    async def middleware(self) -> MiddlewareRunner:
        """The configured hook chain, as the pipeline would run it.

        Public because glossary repair needs the same chain the pipeline folds in, and reading
        it a second way is how two paths end up computing two fingerprints for one
        configuration — which would make every document stale the moment either of them ran.
        """
        from manicule.ingest.middleware import MiddlewareRunner  # noqa: PLC0415

        return MiddlewareRunner(await self._container.middleware())

    def require_engine(self) -> AsyncEngine:
        """The engine the document store opened.

        Public for the same reason :meth:`blobs` is: migrations, backups and the conversation
        store all have to be on the *same* engine, and a second one over the same file is a
        second connection pool with its own opinion about whether the schema is current.

        Raises:
            AssemblyError: The store has not been resolved yet, so no engine exists.
        """
        if self._engine is None:  # pragma: no cover - reached only by calling out of order
            msg = "the database engine has not been opened; resolve the document store first"
            raise AssemblyError(msg)
        return self._engine

    async def connector(self, name: str) -> Connector:
        """A configured connector, by the instance name configuration gave it."""
        return await self._container.connector(name)


class _LazyParsers(Mapping[str, "Parser"]):
    """Every registered parser, constructed only when one is actually asked for.

    Citation verification needs *the* parser a document was parsed with, and nothing else. A
    mapping built eagerly would load pdfium, tree-sitter, python-docx, python-pptx, selectolax,
    nbformat and calamine to resolve one anchor into a Markdown file.
    """

    def __init__(self, container: Container) -> None:
        self._container = container

    @override
    def __getitem__(self, name: str) -> Parser:
        from manicule.core.errors import UnknownComponentError  # noqa: PLC0415

        try:
            return self._container.get(keys.PARSER.named(name))
        except UnknownComponentError as exc:
            raise KeyError(name) from exc

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(self._container.registry.names(ComponentKind.PARSER))

    @override
    def __len__(self) -> int:
        return len(self._container.registry.names(ComponentKind.PARSER))


@dataclass(frozen=True, slots=True)
class _ContainerChain:
    """The configured parser chain, read off the container rather than rebuilt beside it.

    Satisfies :class:`~manicule.generation.verification.ParserChainLike`. Building a second
    :class:`~manicule.parsers.chain.ParserChain` here would be a second answer to "which
    parser reads this media type", and a citation verified by the wrong reader is a citation
    certified against text the document never had.
    """

    container: Container

    @property
    def parsers(self) -> Mapping[str, Parser]:
        return _LazyParsers(self.container)

    def resolve(self, media_type: str) -> tuple[str, ...]:
        return tuple(self.container.parser_chain_names(media_type))


async def _publication_bound_vectors(runtime: Runtime) -> PublicationBoundVectorStore | None:
    """The vector handle, but only when durable generations are genuinely available.

    Two operations ask, and they do different things with ``None``. A durable re-embed refuses,
    because shadow generations are the whole of what it does. A derived reset takes the other
    branch instead: deleting a workspace's rows and discarding its storage is something every
    backend can be asked for, and refusing there left an installation running the supported
    alternative backend with no working way to rebuild its index at all (#377).

    The configured name has to be the built-in embedded backend, because what this handle
    licenses is not backend-agnostic: the caller goes on to build ``LanceShadowGenerations``
    over a Lance directory and delete it. A third-party store that satisfied the protocol
    structurally would otherwise pass a capability check and then have Lance's on-disk
    generations manipulated in place of its own.

    And the handle still has to satisfy the protocol, because the configured name says only
    which component was asked for, not what a plugin registered under it.

    Neither half imports LanceDB to ask: ``manicule.storage.config`` is pydantic and the
    protocol lives in core. That matters because the import is ``SIGILL`` on a CPU without AVX2,
    which is what made the refusal itself unreachable there — ``tests/test_import_boundary.py``.
    """
    from manicule.core.protocols import PublicationBoundVectorStore  # noqa: PLC0415
    from manicule.storage.config import VECTOR_STORE_NAME  # noqa: PLC0415

    if runtime.settings.storage.vector_db != VECTOR_STORE_NAME:
        return None
    vectors = await runtime.vectors()
    return vectors if isinstance(vectors, PublicationBoundVectorStore) else None


async def _hold_pinned_identity(connector: Connector, store: IngestStore) -> None:
    """Hold a reconciliation to the identity its source synced as, before it reads anything.

    The rule is the pipeline's (:func:`~manicule.ingest.pipeline.hold_pinned_identity`), taken
    here directly because a pass does not construct a pipeline, which needs an embedder. Without
    it a replaced credential would diff one account's inventory against another account's
    documents.
    """
    from manicule.ingest.pipeline import hold_pinned_identity  # noqa: PLC0415
    from manicule.ingest.ports import AcquisitionStore  # noqa: PLC0415

    await hold_pinned_identity(
        connector, store, store if isinstance(store, AcquisitionStore) else None
    )


def _confirmed(connector: str, applied: Reconciliation | Sequence[str]) -> Reconciliation:
    """One result shape for confirming a proposal, whichever store kept it.

    The durable store answers with the counts it applied; a store without a durable journal
    answers with the source ids it removed. The ids stop here: nothing past this function
    carries them.
    """
    from manicule.ingest.reconcile import Reconciliation  # noqa: PLC0415

    if isinstance(applied, Reconciliation):
        return applied
    if not applied:
        # The in-memory path answers an absent proposal with an empty list, and a real proposal
        # always names at least one document, so empty means there was nothing to confirm.
        return Reconciliation(connector=connector, refused="no deletion proposal exists")
    return Reconciliation(connector=connector, applied_count=len(applied))


class _Ingestion:
    """The ingest operations a surface can start, over one runtime."""

    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime

    def authoring_lease(self, source: str) -> AbstractAsyncContextManager[None]:
        return self._runtime.derived_source_lease(source)

    async def index_authored_path(self, path: Path, *, name: str, force: bool = False) -> RunReport:
        from manicule.connectors.filesystem import FilesystemConnector  # noqa: PLC0415

        source = await self._runtime.connector(name)
        if not isinstance(source, FilesystemConnector):
            raise AssemblyError("the authoring source is not a filesystem connector")
        connector = await asyncio.to_thread(source.for_file, path)
        async with self._runtime.leased_pipeline(name) as pipeline:
            if force:
                return await self._forced(connector, pipeline, limit=None)
            return await pipeline.run(connector)

    async def index_path(
        self,
        path: Path,
        *,
        name: str,
        limit: int | None = None,
        force: bool = False,
        watching: Watching | None = None,
    ) -> RunReport:
        """Walk a path and ingest what is under it.

        The connector is constructed here rather than resolved from configuration, because the
        path is the argument. It is the **same class** the ``filesystem`` component builds, so
        a one-off index and a configured source cannot behave differently.
        """
        from manicule.connectors.filesystem import FilesystemConnector  # noqa: PLC0415

        connector = FilesystemConnector(path, name=name)
        if force:
            mutation_guard = getattr(self._runtime, "derived_mutation_guard", None)
            if mutation_guard is None:  # protocol test doubles; Runtime always supplies it
                pipeline = await self._runtime.pipeline()
                return await self._forced(connector, pipeline, limit=limit, watching=watching)
            # The guard first and the pipeline under it, so a reset that finishes while this
            # waits cannot leave it holding a pipeline built against the index it retired.
            async with mutation_guard():
                pipeline = await self._runtime.pipeline()
                return await self._forced(connector, pipeline, limit=limit, watching=watching)
        leased = getattr(self._runtime, "leased_pipeline", None)
        if leased is None:  # protocol test doubles; Runtime always supplies it
            return await (await self._runtime.pipeline()).run(
                connector, limit=limit, watching=watching
            )
        async with leased(name) as pipeline:
            return await pipeline.run(connector, limit=limit, watching=watching)

    async def _forced(
        self,
        connector: Connector,
        pipeline: IngestPipeline,
        *,
        limit: int | None,
        watching: Watching | None = None,
    ) -> RunReport:
        """Re-ingest every discovered document, skipping change detection.

        Separate from :meth:`~manicule.ingest.pipeline.IngestPipeline.run` rather than a flag
        on it, because forcing changes what a run *means*: the watermark must not advance from
        a pass that ignored change detection, and no ``--force`` should be able to make the
        next ordinary sync think it has already seen everything.
        """
        from manicule.ingest.pipeline import RunReport  # noqa: PLC0415

        report = RunReport(connector=connector.name)
        # **False up front, true only in the `else`, exactly as `_discover_into` does it.**
        # `enumeration_completed` defaults to True and `limited` to False, so a forced run that
        # stopped at `--limit` reported an enumeration that had finished and a run that was not
        # limited — which is to say, a partial index reported as complete. Only the capacity arm
        # below ever said otherwise. The non-forced path states all three endings explicitly;
        # this one stated none of them.
        report.enumeration_completed = False
        stream = connector.discover(None)
        try:
            async for discovered in stream:
                raw = await connector.fetch(discovered.ref)
                outcomes = await pipeline.ingest_raw(
                    raw,
                    source=connector.name,
                    version_token=discovered.version_token,
                    title=discovered.title,
                    force=True,
                )
                for position, outcome in enumerate(outcomes):
                    report.record(outcome, expanded=position > 0)
                if watching is not None:
                    watching(
                        f"{connector.name}: {report.indexed} of "
                        f"{report.discovered} discovered documents indexed"
                    )
                if limit is not None and report.discovered >= limit:
                    report.limited = True
                    break
            else:
                report.enumeration_completed = True
        except Exception as exc:  # noqa: BLE001 - an enumeration failure is not a crash
            if isinstance(exc, CapacityRefusedError):
                report.refuse_capacity(exc)
            else:
                report.error_type = type(exc).__name__
                report.error_message = str(exc)
                report.error = f"{type(exc).__name__}: {exc}"
        finally:
            closer = getattr(stream, "aclose", None)
            if closer is not None:
                await closer()
        return report

    async def sync(
        self,
        connector: str,
        *,
        limit: int | None = None,
        watching: Watching | None = None,
        acquire_only: bool = False,
        retain_source_bytes: bool | None = None,
    ) -> RunReport:
        resolved = await self._runtime.connector(connector)
        leased = getattr(self._runtime, "leased_pipeline", None)
        if leased is None:  # protocol test doubles; Runtime always supplies it
            pipeline = (
                await self._runtime.acquisition_pipeline()
                if acquire_only
                else await self._runtime.pipeline()
            )
            return await pipeline.run(
                resolved,
                limit=limit,
                watching=watching,
                acquire_only=acquire_only,
                retain_source_bytes=retain_source_bytes,
            )
        async with leased(resolved.name, acquire_only=acquire_only) as pipeline:
            return await pipeline.run(
                resolved,
                limit=limit,
                watching=watching,
                acquire_only=acquire_only,
                retain_source_bytes=retain_source_bytes,
            )

    async def connector(self, name: str) -> Connector:
        """The connector :meth:`sync` would run, handed back instead of run.

        One line, and it is deliberately the same line :meth:`sync` opens with rather than a
        parallel construction beside it. The container caches per instance, so a caller that
        asks for a source's profiles and then syncs it gets one object and cannot observe two
        readings of one configuration.
        """
        return await self._runtime.connector(name)

    async def reconcile(
        self,
        connector: str,
        *,
        dry_run: bool,
        max_delete_fraction: float,
        eligible: Callable[[ReconciliationStanding], bool] | None = None,
    ) -> Reconciliation:
        """Enumerate one connector's source and soft-delete what left it.

        Automatic passes for non-authoring sources lease their source through enumeration and
        apply. This still excludes same-source publishers and derived resets, while a remote
        inventory can run alongside authoring. Automatic passes for the authoring source wait
        for an ordinary-source boundary. Explicit passes take normal exclusive priority.

        Only the step that soft-deletes takes the backup window (``Runtime.maintenance_window``): a
        backup waits for that step, not for an enumeration that can take minutes, and a pass
        that finds a backup running declines with ``blocked`` set and deletes nothing.

        The connector is built first and outside the guard: building it is where a missing
        session surfaces, and a pass that cannot authenticate should not queue behind a sync
        to say so.
        """
        from manicule.core.sources import sync_scope  # noqa: PLC0415
        from manicule.ingest.ports import AcquisitionStore  # noqa: PLC0415
        from manicule.ingest.reconcile import (  # noqa: PLC0415
            Reconciliation,
            standing,
        )
        from manicule.ingest.reconcile import reconcile as run_reconcile  # noqa: PLC0415

        built = await self._runtime.connector(connector)
        store = cast("IngestStore", await self._runtime.documents())
        await _hold_pinned_identity(built, store)
        if eligible is not None and self._runtime.derived_barrier.slot_of(connector) == OTHER_SLOT:
            guard = self._runtime.derived_source_lease(connector, operation="reconciliation")
        else:
            guard = self._runtime.derived_mutation_guard(
                "reconciliation", opportunistic=eligible is not None
            )
        async with guard:
            # Offline derivation released its lease before this pass acquired the guard.
            # Never diff a newer publication against the previous snapshot's membership.
            scope = sync_scope.get()
            if scope is not None and scope.recovered_snapshot_id is not None:
                if not isinstance(store, AcquisitionStore):
                    return Reconciliation(connector=connector, skipped=True)
                latest = await store.latest_promoted_snapshot(connector, None)
                if (
                    latest is None
                    or latest.id != scope.recovered_snapshot_id
                    or await store.latest_unsettled_acquisition_run(connector) is not None
                ):
                    return Reconciliation(connector=connector, skipped=True)
            if eligible is not None:
                # Asked here, under the guard, and not before queuing for it: see the port.
                state = standing(
                    await store.connector_metadata(connector),
                    live_documents=await store.count_documents(source=connector),
                )
                if not eligible(state):
                    return Reconciliation(connector=connector, skipped=True)
            return await run_reconcile(
                built,
                store,
                max_delete_fraction=max_delete_fraction,
                dry_run=dry_run,
                window=self._runtime.maintenance_window,
            )

    async def resolve_proposal(self, connector: str, *, confirm: bool) -> Reconciliation:
        """Apply or discard the deletion proposal the ceiling refused.

        **Confirming** presents the scope the connector is configured with *now*, not the
        recorded proposal's, so a configuration change since the proposal was made cannot confirm
        a question about a different source (``docs/ingest.md`` §11.1). That needs the connector
        built, which for a source that authenticates with a browser session needs the session.

        **Discarding** deletes nothing, so it needs none of that: it presents the scope the
        proposal itself recorded and never builds the connector. An operator can therefore clear
        a proposal after a restart ended the session, and can clear one stranded by a
        configuration change, which confirming correctly refuses.
        """
        from manicule.ingest.ports import ReconciliationStore  # noqa: PLC0415
        from manicule.ingest.reconcile import (  # noqa: PLC0415
            PROPOSED_DELETION_KEY,
            Reconciliation,
            confirm_proposed_deletion,
            connector_scope,
            discard_proposed_deletion,
        )

        store = cast("IngestStore", await self._runtime.documents())
        if not confirm:
            held = (await store.connector_metadata(connector)).get(PROPOSED_DELETION_KEY)
            recorded = held.get("scope") if isinstance(held, dict) else None
            if isinstance(store, ReconciliationStore) and not isinstance(recorded, str):
                return Reconciliation(connector=connector, refused="no deletion proposal exists")
            async with self._runtime.derived_mutation_guard("reconciliation_proposal"):
                return await discard_proposed_deletion(
                    connector, store, scope=recorded if isinstance(recorded, str) else None
                )
        built = await self._runtime.connector(connector)
        await _hold_pinned_identity(built, store)
        scope = connector_scope(built)
        async with self._runtime.derived_mutation_guard("reconciliation_proposal"):
            # Only the apply takes the window: it removes documents, where discarding keeps them.
            async with self._runtime.maintenance_window() as blocked:
                if blocked:
                    return Reconciliation(connector=connector, blocked=blocked)
                confirmed = await confirm_proposed_deletion(connector, store, scope=scope)
            return _confirmed(connector, confirmed)

    async def snapshot_status(self, connector: str) -> tuple[AcquisitionRun, bool] | None:
        """Read the active or newest promoted manifest from durable local identity."""
        from manicule.ingest.ports import AcquisitionStore  # noqa: PLC0415

        store = await self._runtime.documents()
        if not isinstance(store, AcquisitionStore):
            return None
        run = await store.latest_unsettled_acquisition_run(connector)
        if run is None:
            run = await store.latest_promoted_snapshot(connector, None)
        if run is None:
            return None
        return run, False

    async def snapshot_verify(self, run_id: str) -> tuple[AcquisitionRun, bool] | None:
        """Verify one workspace-owned manifest by opaque id, without reading source content."""
        from manicule.ingest.ports import AcquisitionStore  # noqa: PLC0415

        store = await self._runtime.documents()
        if not isinstance(store, AcquisitionStore):
            return None
        run = await store.get_acquisition_run(run_id)
        if run is None:
            return None
        return run, await store.verify_snapshot_manifest(run.id)

    def _rebuild_target(self):  # noqa: ANN202
        """Resolve the configured rebuild identity from declarations, never components."""
        import json  # noqa: PLC0415

        from manicule.core.embedding import EmbedFingerprint  # noqa: PLC0415
        from manicule.core.fingerprints import ChunkFingerprint  # noqa: PLC0415
        from manicule.core.rebuild import RebuildTarget  # noqa: PLC0415
        from manicule.ingest.glossary_lineage import glossary_fingerprint  # noqa: PLC0415
        from manicule.parsers.versions import parse_fingerprint  # noqa: PLC0415
        from manicule.plugins.registry import MiddlewareMetadata  # noqa: PLC0415
        from manicule.storage import models  # noqa: PLC0415

        chunk = self._runtime.container.metadata(keys.CHUNKER)
        embed = self._runtime.container.metadata(keys.EMBEDDER)
        if not isinstance(chunk, ChunkFingerprint):
            raise ManiculeError("configured chunker metadata did not declare a fingerprint")
        if not isinstance(embed, EmbedFingerprint):
            raise ManiculeError("configured embedder metadata did not declare a fingerprint")
        if chunk.tokenizer_id != embed.tokenizer_id:
            raise ManiculeError(
                "configured chunker metadata names a tokenizer different from the embedder"
            )
        if chunk.max_tokens > embed.max_sequence_length:
            raise ManiculeError(
                f'plugins.config."chunker.structural".max_tokens is {chunk.max_tokens}, '
                f"but the configured embedder reads at most {embed.max_sequence_length} "
                "tokens. Lower that setting or choose a model with a longer context window; "
                "silently clamping it would make the derived fingerprint false."
            )
        middleware: list[MiddlewareMetadata] = []
        for name in self._runtime.settings.plugins.middleware:
            declaration = self._runtime.container.metadata(keys.MIDDLEWARE.named(name))
            if not isinstance(declaration, MiddlewareMetadata):
                raise ManiculeError(
                    f"middleware {name!r} metadata did not declare its fingerprint behavior"
                )
            middleware.append(declaration)
        chain = tuple(sorted(f"{item.name}@{item.version}" for item in middleware))
        embedded = tuple(
            sorted(
                f"{item.name}@{item.version}" for item in middleware if item.mutates_embedded_text
            )
        )
        chunk = chunk.with_middleware(embedded)
        settings = self._runtime.settings
        parser_names = tuple(self._runtime.container.registry.names(ComponentKind.PARSER))
        parser_set = tuple(
            fingerprint.canonical()
            for name in parser_names
            if (fingerprint := parse_fingerprint(name)) is not None
        )
        routing = hashlib.sha256(
            json.dumps(
                {"fallbacks": settings.parser_fallbacks, "parsers": parser_names},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        glossary = glossary_fingerprint(
            enabled=settings.rag.glossary.detect_on_ingest,
            middleware=chain,
        )
        return RebuildTarget(
            parser_routing=routing,
            parser_set=parser_set,
            chunk_fingerprint=chunk.canonical(),
            embedding_fingerprint=embed.canonical(),
            embedding_config=embed.model_dump_json(),
            glossary_fingerprint=glossary.canonical(),
            fts_tokenizer=models.FTS_TOKENIZER,
            batch_documents=max(1, min(32, settings.ingest.max_documents_per_worker)),
            max_memory_bytes=settings.ingest.parse_memory_limit_mb * 1024 * 1024,
            max_temporary_bytes=settings.ingest.max_acquired_blob_backlog_bytes,
        )

    async def _rebuild_components(self, snapshot_run_id: str):  # noqa: ANN202
        """Assemble the connector-free production offline rebuild stack and exact target."""
        from manicule.ingest.rebuild import build_offline_rebuilder  # noqa: PLC0415
        from manicule.ingest.workers import WorkerPool, worker_config  # noqa: PLC0415
        from manicule.parsers.chain import ParserChain  # noqa: PLC0415
        from manicule.storage.blobs import BlobStore  # noqa: PLC0415
        from manicule.storage.docstore import SqliteDocStore  # noqa: PLC0415
        from manicule.storage.rebuild import SqliteRebuildStore  # noqa: PLC0415

        documents = await self._runtime.documents()
        if not isinstance(documents, SqliteDocStore):
            raise ManiculeError("offline rebuild requires the built-in SQLite document store")
        snapshot = await documents.get_acquisition_run(snapshot_run_id)
        if snapshot is None:
            raise UnknownEntityError("no durable source snapshot has that id")
        blobs = await self._runtime.blobs()
        if not isinstance(blobs, BlobStore):
            raise ManiculeError("offline rebuild requires retained local source bytes")
        self._require_publication_inventory(await self._runtime.vectors())
        vectors = await self._runtime.prepared_vectors()
        store = SqliteRebuildStore(
            self._runtime.require_engine(),
            workspace_id=self._runtime.workspace,
            blobs=blobs,
            vectors=vectors,  # pyright: ignore[reportArgumentType]
            replay_page=self._runtime.settings.ingest.rebuild_replay_page,
            validation_page=self._runtime.settings.ingest.rebuild_validation_page,
        )
        chunker = await self._runtime.container.aget(keys.CHUNKER)
        embedder = await self._runtime.container.aget(keys.EMBEDDER)
        middleware = await self._runtime.middleware()
        chunk_fingerprint = chunker.fingerprint.with_middleware(middleware.declarations())
        settings = self._runtime.settings
        target = self._rebuild_target()
        routing = target.parser_routing
        actual_glossary = await self.glossary_fingerprint()
        mismatches: list[str] = []
        if (
            target.embedding_fingerprint != embedder.fingerprint.canonical()
            or target.embedding_config != embedder.fingerprint.model_dump_json()
        ):
            mismatches.append("embedder")
        if target.chunk_fingerprint != chunk_fingerprint.canonical():
            mismatches.append("chunker or middleware")
        if target.glossary_fingerprint != actual_glossary.canonical():
            mismatches.append("glossary middleware")
        if mismatches:
            raise ManiculeError(
                "component metadata disagrees with the executable rebuild stack: "
                + ", ".join(mismatches)
            )
        runner = WorkerPool(
            worker_config(settings, chunker=chunker, embedder=embedder),
            workers=settings.ingest.parse_workers,
            timeout_s=settings.ingest.parse_timeout_s,
            poll_interval_s=settings.ingest.memory_poll_interval_s,
            max_documents=settings.ingest.max_documents_per_worker,
        )
        rebuilder = build_offline_rebuilder(
            store=store,
            blobs=blobs,
            workspace_id=self._runtime.workspace,
            source=snapshot.connector,
            parser_chain=cast("ParserChain", _ContainerChain(self._runtime.container)),
            routing_identity=routing,
            chunker=chunker,
            embedder=embedder,
            vectors=vectors,
            chunk_fingerprint=chunk_fingerprint,
            middleware=middleware,
            parse_runner=runner,
            detect_glossary=settings.rag.glossary.detect_on_ingest,
        )
        return store, rebuilder, target

    def _require_publication_inventory(self, vectors: VectorStore) -> None:
        """Refuse an offline rebuild whose backend cannot count or copy a publication.

        Asked before the run rather than discovered inside it. A rebuild stages a whole
        generation into a publication of its own and validates the row count before anything is
        made live, so on a store that groups no rows into publications the first validation
        reached for a method that was not there — an ``AttributeError`` from deep inside a
        rebuild that had already parsed and embedded the corpus, rather than a refusal that
        names the backend before any of that work is done (#377).

        Asked of the *unprepared* handle, which is the same object ``prepared_vectors``
        returns and the only form of it this can be asked of without consequences:
        preparing constructs the embedder to read its fingerprint and hands that
        fingerprint to the store, which on a server backend creates the collection. An
        operation about to refuse should not leave one behind.

        The capability, not the configured name: unlike a derived reset or a durable re-embed,
        nothing downstream of here reaches into a particular backend's storage, so a plugin that
        genuinely implements the publication surface is genuinely able to run this.
        """
        from manicule.core.protocols import PublicationAwareVectorStore  # noqa: PLC0415

        if isinstance(vectors, PublicationAwareVectorStore):
            return
        raise ManiculeError(
            f"an offline rebuild stages its chunks into a publication of their own and proves "
            f"that publication complete before it is made live, and storage.vector_db is "
            f"{self._runtime.settings.storage.vector_db!r}, whose store holds one row per chunk "
            f"and has no publication to count, validate or copy. Re-index the sources instead, "
            f"which rebuilds the same derived state without a second generation."
        )

    async def rebuild_plan(self, snapshot_run_id: str):  # noqa: ANN202
        from manicule.ingest.rebuild import MAX_MISSING_DETAILS  # noqa: PLC0415
        from manicule.storage.blobs import BlobStore  # noqa: PLC0415
        from manicule.storage.docstore import SqliteDocStore  # noqa: PLC0415
        from manicule.storage.rebuild import SqliteRebuildStore  # noqa: PLC0415

        documents = await self._runtime.documents()
        if not isinstance(documents, SqliteDocStore):
            raise ManiculeError("offline rebuild requires the built-in SQLite document store")
        if await documents.get_acquisition_run(snapshot_run_id) is None:
            raise UnknownEntityError("no durable source snapshot has that id")
        blobs = await self._runtime.blobs()
        if not isinstance(blobs, BlobStore):
            raise ManiculeError("offline rebuild requires retained local source bytes")
        store = SqliteRebuildStore(
            self._runtime.require_engine(),
            workspace_id=self._runtime.workspace,
            blobs=blobs,
        )
        return await store.plan_rebuild(
            snapshot_run_id,
            self._rebuild_target(),
            missing_limit=MAX_MISSING_DETAILS,
            persist=False,
        )

    async def rebuild_run(self, snapshot_run_id: str, owner: str):  # noqa: ANN202
        async with self._runtime.derived_mutation_guard("rebuild"):
            return await self._rebuild_run_guarded(snapshot_run_id, owner)

    async def _rebuild_run_guarded(self, snapshot_run_id: str, owner: str):  # noqa: ANN202
        _, rebuilder, target = await self._rebuild_components(snapshot_run_id)
        return await rebuilder.run(snapshot_run_id, target, owner=owner)

    async def rebuild_status(self, generation_id: str):  # noqa: ANN202
        from manicule.storage.rebuild import SqliteRebuildStore  # noqa: PLC0415

        blobs = await self._runtime.blobs()
        vectors = await self._runtime.vectors()
        store = SqliteRebuildStore(
            self._runtime.require_engine(),
            workspace_id=self._runtime.workspace,
            blobs=blobs,  # pyright: ignore[reportArgumentType]
            vectors=vectors,  # pyright: ignore[reportArgumentType]
        )
        try:
            return await store.checkpoint(generation_id)
        except KeyError:
            return None

    async def reembed_plan(self) -> tuple[ReembedPlan, str, int]:
        async with self._runtime.derived_mutation_guard("reembed_plan"):
            return await self._reembed_plan_guarded()

    async def _reembed_plan_guarded(self) -> tuple[ReembedPlan, str, int]:
        """Price from a transient durable snapshot, with no embedding or source access."""
        from manicule.ingest.reembed import (  # noqa: PLC0415
            discard_reembed_snapshot,
            plan_reembed_commitment,
        )
        from manicule.storage.reembed import SqliteReembedCorpus  # noqa: PLC0415

        await self._require_reembed_backend()
        await self._runtime.documents()
        corpus = SqliteReembedCorpus(self._runtime.require_engine(), self._runtime.workspace)
        embedder = await self._runtime.embedder()
        commitment = await plan_reembed_commitment(
            corpus,
            embedder.fingerprint,
            target_batch_tokens=self._runtime.settings.ingest.target_batch_tokens,
            max_embed_batch=self._runtime.settings.ingest.max_embed_batch,
        )
        try:
            return (
                commitment.plan,
                hashlib.sha256(commitment.target_fingerprint.encode("utf-8")).hexdigest(),
                commitment.target_dimension,
            )
        finally:
            await discard_reembed_snapshot(corpus, commitment.snapshot.id)

    async def reembed_start(self, run_id: str, owner_token: str) -> ReembedRun:
        async with self._runtime.derived_mutation_guard("reembed"):
            return await self._reembed_start_guarded(run_id, owner_token)

    async def _reembed_start_guarded(self, run_id: str, owner_token: str) -> ReembedRun:
        from manicule.ingest.reembed import (  # noqa: PLC0415
            ReembedCapacityError,
            discard_reembed_snapshot,
            plan_reembed_commitment,
            start_reembed,
        )
        from manicule.storage.reembed import SqliteReembedStore  # noqa: PLC0415

        await self._require_reembed_backend()
        await self._runtime.documents()
        authority = SqliteReembedStore(self._runtime.require_engine(), self._runtime.workspace)
        existing = await authority.get(run_id)
        if existing is not None:
            return existing
        corpus, authority, _shadows, embedder = await self._reembed_components()
        commitment = await plan_reembed_commitment(
            corpus,
            embedder.fingerprint,
            target_batch_tokens=self._runtime.settings.ingest.target_batch_tokens,
            max_embed_batch=self._runtime.settings.ingest.max_embed_batch,
        )
        if not commitment.execution_plan.runnable:
            error = PolicyError(
                "one or more stored documents have no chunks. "
                "Re-embedding never falls back to a connector or parser; repair local inputs "
                "first."
            )
            await discard_reembed_snapshot(corpus, commitment.snapshot.id, error)
            raise error
        try:
            self._require_reembed_capacity_bytes(commitment.execution_plan.temporary_disk_bytes)
        except ReembedCapacityError as error:
            await discard_reembed_snapshot(corpus, commitment.snapshot.id, error)
            raise
        # Starting is deliberately a durable, non-embedding checkpoint.  The operator receives
        # the run id before the expensive step begins, so a process exit can always be recovered
        # with ``resume`` rather than losing the only handle to the journal row.
        try:
            return await start_reembed(
                run_id,
                owner_token=owner_token,
                corpus=corpus,
                target=embedder.fingerprint,
                journal=authority,
                commitment=commitment,
            )
        except BaseException as error:
            await discard_reembed_snapshot(corpus, commitment.snapshot.id, error)
            raise

    async def reembed_resume(self, run_id: str, owner_token: str) -> ReembedRun:
        async with self._runtime.derived_mutation_guard("reembed"):
            return await self._reembed_resume_guarded(run_id, owner_token)

    async def _reembed_resume_guarded(self, run_id: str, owner_token: str) -> ReembedRun:
        from manicule.storage.reembed import (  # noqa: PLC0415
            LanceShadowGenerations,
            SqliteReembedCorpus,
            SqliteReembedStore,
        )

        await self._require_reembed_backend()
        await self._runtime.documents()
        engine = self._runtime.require_engine()
        authority = SqliteReembedStore(engine, self._runtime.workspace)
        run = await authority.get(run_id)
        if run is None:
            raise UnknownEntityError("no durable re-embedding run has that id")
        # Refuse for local disk before constructing a potentially multi-gigabyte model runtime.
        self._require_reembed_capacity(run)
        corpus = SqliteReembedCorpus(engine, self._runtime.workspace)
        shadows = LanceShadowGenerations(
            await self._runtime.vector_directory(),
            authority,
            inspection_page=self._runtime.settings.ingest.reembed_validation_page,
        )
        embedder = await self._runtime.embedder()
        return await self._resume_reembed(
            run_id=run_id,
            owner_token=owner_token,
            corpus=corpus,
            authority=authority,
            shadows=shadows,
            embedder=embedder,
        )

    async def reembed_status(self, run_id: str) -> ReembedRun | None:
        from manicule.storage.reembed import SqliteReembedStore  # noqa: PLC0415

        await self._runtime.documents()
        return await SqliteReembedStore(
            self._runtime.require_engine(), self._runtime.workspace
        ).get(run_id)

    async def reembed_abandon(self, run_id: str, owner_token: str) -> ReembedRun:
        async with self._runtime.derived_mutation_guard("reembed"):
            return await self._reembed_abandon_guarded(run_id, owner_token)

    async def _reembed_abandon_guarded(self, run_id: str, owner_token: str) -> ReembedRun:
        from manicule.storage.reembed import SqliteReembedStore  # noqa: PLC0415

        await self._runtime.documents()
        authority = SqliteReembedStore(self._runtime.require_engine(), self._runtime.workspace)
        if await authority.get(run_id) is None:
            raise UnknownEntityError("no durable re-embedding run has that id")
        lease = await authority.acquire(run_id, owner_token, ttl_seconds=30.0)
        return await authority.abandon(run_id, lease=lease)

    async def reembed_cleanup(self, run_id: str) -> bool:
        async with self._runtime.derived_mutation_guard("reembed_cleanup"):
            return await self._reembed_cleanup_guarded(run_id)

    async def _reembed_cleanup_guarded(self, run_id: str) -> bool:
        from manicule.storage.reembed import (  # noqa: PLC0415
            LanceShadowGenerations,
            SqliteReembedStore,
        )

        await self._require_reembed_backend()
        await self._runtime.documents()
        authority = SqliteReembedStore(self._runtime.require_engine(), self._runtime.workspace)
        return await LanceShadowGenerations(
            await self._runtime.vector_directory(), authority
        ).cleanup_terminal(run_id)

    async def reembed_recover_pending(self) -> ReembedRecovery:
        """Resume ownerless runs after a serving-process restart, scoped to this workspace."""
        async with self._runtime.derived_mutation_guard("reembed_recovery", opportunistic=True):
            return await self._reembed_recover_pending_guarded()

    async def _reembed_recover_pending_guarded(self) -> ReembedRecovery:
        """Recover while reset cannot terminalize a run between listing and resumption.

        **The backend is required only once there is something to recover**, and the ordering
        is the whole of it. This runs unconditionally at startup in every served process, so
        asking first whether the backend *could* resume a run would make an installation that
        has never started one — every Qdrant installation, since it cannot — announce a failed
        re-embedding recovery on every boot, for a run that does not exist. A recovery with
        nothing to recover is a success on any backend.

        A saved run and a backend that cannot resume it is a real conflict, and still refuses:
        that corpus was re-embedded under the embedded store and its configuration has moved
        since.
        """
        import secrets  # noqa: PLC0415

        from manicule.ingest.reembed import ReembedRecovery  # noqa: PLC0415
        from manicule.storage.reembed import SqliteReembedStore  # noqa: PLC0415

        await self._runtime.documents()
        authority = SqliteReembedStore(self._runtime.require_engine(), self._runtime.workspace)
        recoverable = await authority.recoverable_run_ids()
        if not recoverable:
            return ReembedRecovery()
        await self._require_reembed_backend()
        return await _recover_reembed_runs(
            recoverable,
            lambda run_id: self.reembed_resume(run_id, secrets.token_urlsafe(24)),
        )

    async def migrate_legacy_snapshots(self) -> LegacySnapshotMigration:
        """Run the legacy retained-source ownership migration; a reader never does.

        **Not under** :meth:`Runtime.derived_mutation_guard`. That guard is exclusive and this
        pass can run for hours on a large corpus, so holding it would stop every sync and
        publication for the duration. The exclusion that matters is per connector: the migration
        takes each connector's source lease for that connector's sweep only, so a sync of the
        same connector waits, and everything else carries on.
        """
        from manicule.storage.blobs import BlobStore  # noqa: PLC0415
        from manicule.storage.docstore import SqliteDocStore  # noqa: PLC0415
        from manicule.storage.legacy_snapshots import (  # noqa: PLC0415
            LegacySnapshotMigration,
            migrate_legacy_snapshots,
        )

        store = await self._runtime.documents()
        if not self._runtime.writable or not isinstance(store, SqliteDocStore):
            return LegacySnapshotMigration()
        return await migrate_legacy_snapshots(
            store,
            BlobStore(self._runtime.require_engine(), self._runtime.settings.data_dir),
            lease=lambda source: self._runtime.derived_source_lease(
                source, operation="legacy_snapshot_migration"
            ),
            isolate_failures=True,
        )

    async def _reembed_components(
        self,
    ) -> tuple[SqliteReembedCorpus, SqliteReembedStore, LanceShadowGenerations, Embedder]:
        from manicule.storage.reembed import (  # noqa: PLC0415
            LanceShadowGenerations,
            SqliteReembedCorpus,
            SqliteReembedStore,
        )

        await self._runtime.documents()
        engine = self._runtime.require_engine()
        authority = SqliteReembedStore(engine, self._runtime.workspace)
        return (
            SqliteReembedCorpus(engine, self._runtime.workspace),
            authority,
            LanceShadowGenerations(
                await self._runtime.vector_directory(),
                authority,
                inspection_page=self._runtime.settings.ingest.reembed_validation_page,
            ),
            await self._runtime.embedder(),
        )

    async def _require_reembed_backend(self) -> None:
        """Refuse a durable re-embed on anything but the built-in embedded backend.

        The configured-name half of this check is not belt-and-braces. What the refusal guards
        is not "can this handle answer publication questions" but the orchestration behind it,
        which builds ``LanceShadowGenerations`` over a Lance directory outright — so a store
        that satisfied the protocol structurally and was configured as something else would pass
        a capability check and then have its re-embed run against Lance storage.
        """
        from manicule.ingest.reembed import ReembedError  # noqa: PLC0415

        if await _publication_bound_vectors(self._runtime) is None:
            raise ReembedError(
                f"durable re-embedding requires the built-in SQLite/Lance vector backend, and "
                f"storage.vector_db is {self._runtime.settings.storage.vector_db!r}. No other "
                f"vector store implements named shadow generations, atomic publication, "
                f"inspection and cleanup — the four things a re-embed swaps a whole generation "
                f"with — and ordinary VectorStore methods cannot emulate them safely. Re-index "
                f"instead, or move the corpus to 'lancedb' for the re-embed. If the model is "
                f"the one the index records and only its output moved, `manicule document "
                f"reindex --re-embed` re-embeds on any store."
            )

    def _require_reembed_capacity(self, run: ReembedRun) -> None:
        self._require_reembed_capacity_bytes(run.commitment.execution_plan.temporary_disk_bytes)

    def _require_reembed_capacity_bytes(self, required: int) -> None:
        from manicule.ingest.reembed import ReembedCapacityError  # noqa: PLC0415

        available = shutil.disk_usage(self._runtime.settings.data_dir).free
        if required > available:
            raise ReembedCapacityError(
                "re-embedding does not have enough local temporary disk capacity; free local "
                "disk space and retry (resume an existing durable run with the same id)"
            )

    async def _resume_reembed(
        self,
        *,
        run_id: str,
        owner_token: str,
        corpus: SqliteReembedCorpus,
        authority: SqliteReembedStore,
        shadows: LanceShadowGenerations,
        embedder: Embedder,
    ) -> ReembedRun:
        from manicule.ingest.reembed import ReembedState, resume_reembed  # noqa: PLC0415

        run = await resume_reembed(
            run_id,
            owner_token=owner_token,
            corpus=corpus,
            embedder=embedder,
            journal=authority,
            shadow=shadows,
            publisher=authority,
            target_batch_tokens=self._runtime.settings.ingest.target_batch_tokens,
            max_embed_batch=self._runtime.settings.ingest.max_embed_batch,
        )
        if run.state is ReembedState.PUBLISHED:
            vectors = await self._runtime.vectors()
            await vectors.ensure_ready(embedder.fingerprint)
        return run

    async def reindex(self, document_id: str) -> ReindexReport:
        async with self._runtime.derived_mutation_guard("document_reindex"):
            return await self._reindex_guarded(document_id)

    async def _reindex_guarded(self, document_id: str) -> ReindexReport:
        from manicule.ingest.reindex import reindex_document  # noqa: PLC0415

        store = await self._runtime.documents()
        return await reindex_document(
            document_id,
            store=store,  # pyright: ignore[reportArgumentType] - the store satisfies IngestStore
            pipeline=await self._runtime.pipeline(),
            blobs=await self._runtime.blobs(),
        )

    async def reembed_all(self, *, batch: int, dry_run: bool = False) -> ReembedSweep:
        from manicule.ingest.reindex import plan_re_embed, re_embed_all  # noqa: PLC0415

        store = await self._runtime.documents()
        if dry_run:
            # Before the pipeline, for the reason `_reparse_stale_guarded` gives: building one
            # refuses an index the configured model disagrees with, and a plan reads rows.
            return await plan_re_embed(
                store=store,  # pyright: ignore[reportArgumentType] - it satisfies IngestStore
                batch=batch,
            )
        async with self._runtime.derived_mutation_guard("reembed"):
            return await re_embed_all(
                store=store,  # pyright: ignore[reportArgumentType] - it satisfies IngestStore
                pipeline=await self._runtime.pipeline(),
                blobs=await self._runtime.blobs(),
                batch=batch,
            )

    async def reparse_stale(self, *, batch: int, dry_run: bool = False) -> StaleSweep:
        if dry_run:
            return await self._reparse_stale_guarded(batch=batch, dry_run=True)
        async with self._runtime.derived_mutation_guard("reparse"):
            return await self._reparse_stale_guarded(batch=batch, dry_run=False)

    async def _reparse_stale_guarded(self, *, batch: int, dry_run: bool = False) -> StaleSweep:
        """Sweep the corpus for documents an installed parser has moved past.

        ``current_parse_fingerprints`` is read here, once per run, and it *raises* when a
        declared distribution is missing. That is the right place for it to raise: a partial
        set of current fingerprints makes every document the absent parser produced look
        stale, and a sweep that reparsed them would rebuild a corpus with a parser that is not
        there. Failing before the first document beats reporting a repair that could not have
        happened.
        """
        from manicule.ingest.reindex import plan_stale, re_parse_stale  # noqa: PLC0415
        from manicule.parsers.versions import current_parse_fingerprints  # noqa: PLC0415

        store = await self._runtime.documents()
        current = current_parse_fingerprints()
        if dry_run:
            # Before the pipeline, deliberately. Building one constructs a chunker, an
            # embedder, a vector store and a pool of parse workers, and then refuses outright
            # if the index disagrees with any of them — which is right for a run that is about
            # to write and wrong for a survey of what it would touch. A plan reads rows.
            return await plan_stale(
                store=store,  # pyright: ignore[reportArgumentType] - it satisfies IngestStore
                parse_fingerprints=current,
            )
        return await re_parse_stale(
            store=store,  # pyright: ignore[reportArgumentType] - the store satisfies IngestStore
            pipeline=await self._runtime.pipeline(),
            blobs=await self._runtime.blobs(),
            parse_fingerprints=current,
            batch=batch,
        )

    async def drain_acquisition_history(self) -> None:
        """Catch up on expired journal rows outside the derived publication barrier."""
        from manicule.core.acquisition import DEFAULT_ACQUISITION_HISTORY_S  # noqa: PLC0415
        from manicule.storage.docstore import SqliteDocStore  # noqa: PLC0415
        from manicule.storage.types import utcnow  # noqa: PLC0415

        store = await self._runtime.documents()
        if not self._runtime.writable or not isinstance(store, SqliteDocStore):
            return
        async with self._runtime.maintenance_hold() as hold:
            if not hold.held:
                return
            blobs = await self._runtime.blobs()
            if not await blobs.reconcile_acquisition_markers():
                return
        cutoff = utcnow() - timedelta(seconds=DEFAULT_ACQUISITION_HISTORY_S)
        while True:
            async with self._runtime.maintenance_hold() as hold:
                if not hold.held:
                    return
                runs, records = await store.prune_acquisition_history_page(cutoff)
            if not runs and not records:
                return
            # Each page releases SQLite and the backup lock before asking for them again.
            await asyncio.sleep(0)

    async def sweep_vectors(
        self, *, batch: int, soft_delete_grace_s: float, opportunistic: bool = False
    ) -> SweepResult:
        """One bounded pass of the tombstone sweep, the soft-delete purge and blob collection.

        Holds the backup lock shared for the whole pass (:meth:`maintenance_hold`), so a hot
        backup waits for it and a pass that finds a backup running declines with the reason in
        ``blocked_by``. Collection of unreferenced blobs is the last step; it is what turns the
        references a purge released into freed files (``docs/storage.md`` §7, §8.2).

        Guarded like the other two sweeps, which is what serializes it against a reset, a
        rebuild and a re-embed publication — the operations that move the publication pointer
        underneath it. The exclusive side of the barrier also waits for every running sync and
        keeps new ones out, so a sync in this process delays the pass and the pass delays the
        next one. The tombstone design would make a concurrent sync safe — the list only ever
        names ids that were already deleted, so a vector written after the pass began cannot be
        in it — so that is the cost of sharing the barrier, not something the sweep needs
        (``docs/storage.md`` §8.2).

        The plain vector handle rather than the prepared one. Deleting a row needs the
        directory's own recorded fingerprint and no embedder, and a sweep that constructed a
        model runtime would be unable to run on exactly the machine whose index most needs
        draining.
        """
        from manicule.ingest.sweeps import (  # noqa: PLC0415
            BlobCollector,
            SweepResult,
            VectorSweepTarget,
            sweep_vectors,
        )

        async with self._runtime.derived_mutation_guard(
            "vector_sweep", opportunistic=opportunistic
        ):
            vectors = await self._runtime.vectors()
            if not isinstance(vectors, VectorSweepTarget):
                # Said rather than skipped. `VectorStore` does not require chunk-level
                # deletion, so a plugin backend can legitimately lack it — and a sweep that
                # reported "0 removed" for a store it could not address would read exactly
                # like a clean index.
                return SweepResult(
                    blocked_by=(
                        f"the configured vector store ({type(vectors).__name__}) cannot delete "
                        f"individual chunks, so tombstoned vectors cannot be swept from it"
                    )
                )
            async with self._runtime.maintenance_hold() as hold:
                if not hold.held:
                    return SweepResult(blocked_by=hold.blocked_by)
                store = await self._runtime.documents()
                blobs = await self._runtime.blobs()
                return await sweep_vectors(
                    store,  # pyright: ignore[reportArgumentType] - the store satisfies IngestStore
                    vectors,
                    batch=batch,
                    soft_delete_grace_s=soft_delete_grace_s,
                    gate=hold,
                    # `_build_blobs` is the only builder, and it makes a `BlobStore`; the check
                    # narrows the type rather than guarding against a store that cannot happen.
                    blobs=blobs if isinstance(blobs, BlobCollector) else None,
                )

    async def glossary_fingerprint(self) -> GlossaryFingerprint:
        """What the installed detector would produce under this configuration.

        The single reader of the two inputs, and the reason it is a method rather than three
        lines repeated at four call sites: ``status``, ``doctor``, the repair and the pipeline
        all need this string, and a second reading of the middleware chain in any one of them
        would report a corpus stale that the others called current.

        Builds nothing. The container is asked for its hooks, which are already-constructed
        objects, and the digest is read off two source files.
        """
        from manicule.ingest.glossary_lineage import glossary_fingerprint  # noqa: PLC0415

        middleware = await self._runtime.middleware()
        return glossary_fingerprint(
            enabled=self._runtime.settings.rag.glossary.detect_on_ingest,
            middleware=middleware.chain(),
        )

    async def configured_index_fingerprints(self) -> tuple[str, str]:
        """Return declaration-only target identities; do not construct an embedder or parser."""
        target = self._rebuild_target()
        return target.embedding_fingerprint, target.chunk_fingerprint

    async def physical_index_fingerprint(self) -> str | None:
        """Inspect only existing vector metadata; never prepare a fresh table."""
        vectors = await self._runtime.vectors()
        inspect = getattr(vectors, "physical_fingerprint", None)
        if inspect is None:
            return None
        fingerprint = await inspect()
        return None if fingerprint is None else fingerprint.canonical()

    async def rescan_stale_relations(self, *, batch: int, dry_run: bool = False) -> RelationSweep:
        if dry_run:
            return await self._rescan_stale_relations_guarded(batch=batch, dry_run=True)
        async with self._runtime.derived_mutation_guard("relation_rescan"):
            return await self._rescan_stale_relations_guarded(batch=batch, dry_run=False)

    async def _rescan_stale_relations_guarded(
        self, *, batch: int, dry_run: bool = False
    ) -> RelationSweep:
        """Bring every document's chunk relations up to the configured chain. Reads chunks only.

        **No pipeline on either path**, which is the same cost boundary
        :meth:`_redetect_stale_glossary_guarded` keeps and for the same reason: the hooks read
        stored chunks and write rows, so there is no chunker, no embedder, no vector store, no
        pool of parse workers and no blob store in it. What it needs is the middleware chain —
        built here on its own, which the container already supports — and the document store.

        The fingerprint refusals that guard a writing run are deliberately not run, exactly as
        they are not for the glossary: they exist because a corpus must not have *chunks or
        vectors* written by components that disagree with it, and this writes neither.
        """
        from manicule.ingest.reindex import (  # noqa: PLC0415
            plan_stale_relations,
            rescan_stale_relations,
        )

        store = await self._runtime.documents()
        middleware = await self._runtime.middleware()
        fingerprint = middleware.relation_lineage()
        if dry_run:
            return await plan_stale_relations(
                store=store,  # pyright: ignore[reportArgumentType] - it satisfies IngestStore
                fingerprint=fingerprint,
                batch=batch,
            )
        return await rescan_stale_relations(
            store=store,  # pyright: ignore[reportArgumentType] - it satisfies IngestStore
            middleware=middleware,
            fingerprint=fingerprint,
            batch=batch,
        )

    async def redetect_stale_glossary(self, *, batch: int, dry_run: bool = False) -> GlossarySweep:
        if dry_run:
            return await self._redetect_stale_glossary_guarded(batch=batch, dry_run=True)
        async with self._runtime.derived_mutation_guard("glossary_redetect"):
            return await self._redetect_stale_glossary_guarded(batch=batch, dry_run=False)

    async def _redetect_stale_glossary_guarded(
        self, *, batch: int, dry_run: bool = False
    ) -> GlossarySweep:
        """Bring every document's glossary up to the installed detector. Reads chunks only.

        **No pipeline is built on either path, and that is the cost boundary rather than a
        convenience.** :meth:`reparse_stale` constructs one for its real run because it parses;
        this never does, so it never constructs a chunker, an embedder, a vector store or a
        pool of parse workers, and it never opens the blob store. What it needs is the document
        store, twice — once as the thing that answers the selection and reads chunks, once as
        the thing that holds entries — and the same object is both.

        The consequence worth stating: the fingerprint refusals that guard a writing run are not
        run here, deliberately. They exist because a corpus must not be *written* to by a
        different chunker or embedder, and this writes neither chunks nor vectors. An index
        whose embedder disagrees with configuration is one an operator must still be able to
        bring on to current detection rules.
        """
        from manicule.ingest.reindex import (  # noqa: PLC0415
            plan_stale_glossary,
            redetect_stale_glossary,
        )

        store = await self._runtime.documents()
        fingerprint = await self.glossary_fingerprint()
        if dry_run:
            return await plan_stale_glossary(
                store=store,  # pyright: ignore[reportArgumentType] - it satisfies IngestStore
                fingerprint=fingerprint,
                batch=batch,
            )
        return await redetect_stale_glossary(
            store=store,  # pyright: ignore[reportArgumentType] - it satisfies IngestStore
            glossary=store,  # pyright: ignore[reportArgumentType] - and GlossaryStore
            fingerprint=fingerprint,
            batch=batch,
        )

    async def import_archive(self, path: Path, *, force: bool = False) -> RunReport:
        mutation_guard = getattr(self._runtime, "derived_mutation_guard", None)
        if mutation_guard is None:  # protocol test doubles; Runtime always supplies it
            return await self._import_archive_guarded(path, force=force)
        async with mutation_guard():
            return await self._import_archive_guarded(path, force=force)

    async def _import_archive_guarded(self, path: Path, *, force: bool = False) -> RunReport:
        """Ingest an exported archive through the ordinary pipeline.

        Chunks and vectors are produced **here**, by this installation's chunker and embedder.
        The archive carries source bytes and metadata and nothing derived, so an import can
        never introduce an index built by something else.
        """
        from manicule.ingest.pipeline import RunReport  # noqa: PLC0415

        manifest_path, manifest = await asyncio.to_thread(_open_archive, path)
        root = manifest_path.parent
        pipeline = await self._runtime.pipeline()
        sensitive = sorted({entry.source for entry in manifest.documents if entry.sensitive})
        if sensitive and self._runtime.settings.security.auth.mode is AuthMode.NONE:
            # Refused whole, before a document is written. This process is already serving, and
            # it started without a sensitive source, so nothing refused it: importing now would
            # put mail in front of whoever can reach the port until the next restart.
            msg = (
                f"refusing to import: the archive carries sensitive source(s) "
                f"{', '.join(map(repr, sensitive))} and this installation has "
                f"security.auth.mode = 'none'. Set it to 'api_key' or 'oauth' and restart, then "
                f"import again."
            )
            raise PolicyError(msg)
        report = RunReport(connector="import")
        marked: set[str] = set()
        for entry in manifest.documents:
            # Before the document is written, for the reason a sync marks first: the archive says
            # this source held mail where it came from, and nothing else on this installation
            # would otherwise know.
            if entry.sensitive and entry.source not in marked:
                await (await self._runtime.documents()).mark_source_sensitive(entry.source)
                marked.add(entry.source)
            blob = root / entry.blob
            content = await asyncio.to_thread(_read_blob, blob)
            if content is None:
                report.error = f"archive entry {entry.source_id!r} has no bytes at {blob}"
                continue
            raw = RawDocument(
                source_id=entry.source_id,
                uri=entry.uri,
                media_type=entry.media_type,
                content=content,
            )
            try:
                outcomes = await pipeline.ingest_raw(
                    raw,
                    source=entry.source,
                    version_token=entry.version_token,
                    title=entry.title,
                    force=force,
                )
            except CapacityRefusedError as error:
                report.enumeration_completed = False
                report.refuse_capacity(error)
                break
            for position, outcome in enumerate(outcomes):
                report.record(outcome, expanded=position > 0)
        return report


_ROLE_RANK: dict[str, int] = {"viewer": 0, "member": 1, "admin": 2}
"""Least authority first, over the plain strings the schema stores.

A second copy of :data:`manicule.app.caller.RANK` rather than an import of it: that table is
keyed by the :class:`~manicule.config.settings.Role` enum, and this module compares role columns
straight out of the database, where a `CHECK` constraint has already proven they are one of
these three strings — converting to the enum and back would buy nothing but an import cycle risk
between the composition root and the caller module it constructs callers for.
"""


def _capped_role(key_role: str, member_role: str) -> str:
    """The lesser of a key's own role and its owner's current membership role."""
    return key_role if _ROLE_RANK[key_role] <= _ROLE_RANK[member_role] else member_role


def _address_permitted(address: str, allowed_ips: object) -> bool:
    """Whether ``address`` falls inside one of ``allowed_ips``. Empty ``allowed_ips`` means any.

    Not expressible in the SQL statement — SQLite has no CIDR containment operator — so it is
    checked here, in Python, after the statement has already ruled out every key this address
    could not possibly matter for. An address that fails to parse, or an empty one, matches
    nothing: the safe direction for a predicate whose failure mode is admitting a caller.
    """
    from ipaddress import ip_address, ip_network  # noqa: PLC0415

    if not isinstance(allowed_ips, list) or not allowed_ips:
        return True
    if not address:
        return False
    try:
        parsed = ip_address(address)
    except ValueError:
        return False
    for entry in cast("list[object]", allowed_ips):
        try:
            if parsed in ip_network(str(entry), strict=False):
                return True
        except ValueError:  # pragma: no cover - the service validates entries before storing
            continue
    return False


class _Keys:
    """API keys, over one runtime's engine and workspace.

    The secret is generated here, hashed here, and returned exactly once. Only the digest
    reaches the database, so a copy of the database — a backup, an export, a support bundle —
    is not a copy of the credentials.
    """

    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime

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
        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415
        from manicule.storage.types import utcnow  # noqa: PLC0415

        secret = f"{KEY_PREFIX}{secrets.token_urlsafe(32)}"
        digest = hashlib.sha256(secret.encode("utf-8")).hexdigest()
        created = utcnow()
        expires = created + timedelta(days=expires_days) if expires_days else None
        row = models.ApiKey(
            id=secrets.token_hex(8),
            name=name,
            key_hash=digest,
            key_prefix=secret[: len(KEY_PREFIX) + 6],
            workspace_id=self._runtime.workspace,
            user_id=user_id,
            role=role,
            allowed_ips=list(allowed_ips),
            rate_limit=rate_limit,
            expires_at=expires,
            created_at=created,
        )
        sessions = session_factory(self._runtime.require_engine())
        async with sessions.begin() as session:
            session.add(row)
        return _key_summary(row), secret

    async def list_keys(self, *, owner: str | None = None) -> Sequence[ApiKeySummary]:
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415

        clauses = [models.ApiKey.workspace_id == self._runtime.workspace]
        if owner is not None:
            clauses.append(models.ApiKey.user_id == owner)
        sessions = session_factory(self._runtime.require_engine())
        async with sessions() as session:
            rows = (
                (
                    await session.execute(
                        select(models.ApiKey).where(*clauses).order_by(models.ApiKey.created_at)
                    )
                )
                .scalars()
                .all()
            )
        return [_key_summary(row) for row in rows]

    async def verify(self, secret: str, *, address: str = "") -> ApiKeySummary | None:
        """Resolve a presented secret to its key, or ``None``.

        Every predicate that SQL can express is in the one statement: the digest matches, the
        key belongs to **this** workspace, it has not been revoked, it has not expired, and —
        for a key a person owns — that person's membership here exists and is not disabled. The
        last of those is a ``LEFT JOIN`` against :class:`~manicule.storage.models.WorkspaceMember`
        rather than a second query, so an owner who was removed or disabled fails resolution in
        the same round trip as an expired key rather than in a branch after it.

        An unowned key (``user_id IS NULL``) has no membership to check, and the ``OR`` in the
        ``WHERE`` clause is what lets the join's absence for that row satisfy the predicate
        trivially — it is not a special case, it is the join finding nothing to disqualify.

        ``allowed_ips`` cannot be expressed in SQL — see :func:`_address_permitted` — so it is
        the one predicate checked in Python, after the statement has already narrowed to at
        most one row.

        The digest is what is compared — the plaintext is never stored — so there is no string
        comparison here to time a byte at a time, and no branch that treats an unknown key
        differently from a revoked one, an expired one, or one presented from the wrong place:
        all of them return ``None``.

        ``last_used_at`` is deliberately **not** updated. It would turn every authenticated
        read into a write, serializing the whole API behind SQLite's single writer, and
        "when was this key last used" is a question the audit trail answers without that cost.
        """
        from sqlalchemy import and_, or_, select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415
        from manicule.storage.types import utcnow  # noqa: PLC0415

        if not secret:
            return None
        digest = hashlib.sha256(secret.encode("utf-8")).hexdigest()
        now = utcnow()
        sessions = session_factory(self._runtime.require_engine())
        async with sessions() as session:
            row = (
                await session.execute(
                    select(
                        models.ApiKey,
                        models.WorkspaceMember.role,
                        models.User.email,
                        models.User.name,
                    )
                    .outerjoin(
                        models.WorkspaceMember,
                        and_(
                            models.WorkspaceMember.workspace_id == models.ApiKey.workspace_id,
                            models.WorkspaceMember.user_id == models.ApiKey.user_id,
                            models.WorkspaceMember.disabled_at.is_(None),
                        ),
                    )
                    .outerjoin(models.User, models.User.id == models.ApiKey.user_id)
                    .where(
                        models.ApiKey.key_hash == digest,
                        models.ApiKey.workspace_id == self._runtime.workspace,
                        models.ApiKey.revoked_at.is_(None),
                        or_(
                            models.ApiKey.expires_at.is_(None),
                            models.ApiKey.expires_at > now,
                        ),
                        or_(
                            models.ApiKey.user_id.is_(None),
                            models.WorkspaceMember.role.is_not(None),
                        ),
                    )
                )
            ).first()
        if row is None:
            return None
        key_row, member_role, user_email, user_name = row
        if not _address_permitted(address, key_row.allowed_ips):
            return None
        effective_role = (
            key_row.role if member_role is None else _capped_role(key_row.role, member_role)
        )
        return _key_summary(
            key_row, role=effective_role, user_email=user_email, user_name=user_name
        )

    async def revoke(
        self, name_or_id: str, *, restrict_to_owner: str | None = None
    ) -> ApiKeySummary:
        from sqlalchemy import or_, select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415
        from manicule.storage.types import utcnow  # noqa: PLC0415

        clauses = [
            # Scoped to this workspace, and not as a courtesy: a revoke that could reach
            # another tenant's key is a denial-of-service across the boundary the whole design
            # exists to hold.
            models.ApiKey.workspace_id == self._runtime.workspace,
            or_(models.ApiKey.id == name_or_id, models.ApiKey.name == name_or_id),
        ]
        if restrict_to_owner is not None:
            clauses.append(models.ApiKey.user_id == restrict_to_owner)
        sessions = session_factory(self._runtime.require_engine())
        async with sessions.begin() as session:
            row = (await session.execute(select(models.ApiKey).where(*clauses))).scalars().first()
            if row is None:
                msg = f"no API key named {name_or_id!r} in workspace {self._runtime.workspace!r}"
                raise UnknownEntityError(msg)
            row.revoked_at = utcnow()
            return _key_summary(row)


def _recorded_matches(recorded: str | None, fingerprint: EmbedFingerprint) -> bool:
    """Whether a recorded embedding is ``fingerprint``'s. An unreadable record is not."""
    from manicule.core.embedding import EmbedFingerprint as Fingerprint  # noqa: PLC0415

    if recorded is None:
        return False
    try:
        return Fingerprint.model_validate_json(recorded).matches(fingerprint)
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class _RuntimeDonors:
    """The other workspaces of this data directory that may lend vectors, asked when needed.

    Satisfies :class:`~manicule.ingest.shared_vectors.Donors`. Resolved per question through
    the registry, so a workspace indexed after this pipeline was built lends from then on.
    """

    registry: _Workspaces
    fingerprint: EmbedFingerprint
    middleware: Sequence[str]

    async def donors(self, *, source: str, source_id: str) -> Sequence[Donor]:
        return await self.registry.donors(
            self.fingerprint, self.middleware, source=source, source_id=source_id
        )


class _VectorReuseLedger:
    """The operator's count of vectors this workspace copied from another one.

    Satisfies :class:`~manicule.ingest.shared_vectors.BorrowLedger`. One upsert per committed
    document that borrowed anything, in the engine's writer queue like every other write here.
    It names the receiving workspace and nothing else (``docs/storage.md`` §6.2.6).
    """

    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime

    async def record(self, vectors: int) -> None:
        from sqlalchemy.dialects.sqlite import insert  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory, writer_slot  # noqa: PLC0415
        from manicule.storage.types import utcnow  # noqa: PLC0415

        if vectors <= 0:
            return
        engine = self._runtime.require_engine()
        now = utcnow()
        statement = insert(models.VectorReuseLedger).values(
            workspace_id=self._runtime.workspace, vectors=vectors, updated_at=now
        )
        statement = statement.on_conflict_do_update(
            index_elements=[models.VectorReuseLedger.workspace_id],
            set_={
                "vectors": models.VectorReuseLedger.vectors + statement.excluded.vectors,
                "updated_at": now,
            },
        )
        async with (
            writer_slot(engine, "record_vector_reuse"),
            session_factory(engine).begin() as session,
        ):
            await session.execute(statement)


@dataclass(slots=True)
class _OpenedVectors:
    """One other workspace's vector handle, and the index state it was opened against."""

    state: tuple[str, str | None, int]
    """``(embedding fingerprint, vector namespace, reset epoch)`` when this handle was opened.

    Compared on every search rather than trusted: another process may reset that workspace or
    re-embed it under another model, and a handle bound to the old identity would either refuse
    with a message about rebuilding the runtime or — worse — search a space nobody checked.
    """

    vectors: VectorStore


class _Workspaces:
    """The workspace registry: read handles on the other workspaces of this data directory.

    What an administrator's cross-workspace search needs (``docs/retrieval.md`` §3.2), and the
    storage half of it only — the fan-out and the merge are retrieval's. Three things are true of
    every handle it hands out, and each is why it is built this way rather than as a second
    :class:`Runtime` per workspace.

    **The engine is shared.** Every workspace's rows are in the one SQLite file, so each
    workspace's document store is the ordinary scoped store over this runtime's engine — one
    connection pool, one opinion about the schema, and a commit counter that already sees every
    workspace's writes (``manicule.storage.scoped``).

    **The embedder is shared, and that is what the fingerprint check licenses.** A cross-workspace
    merge compares cosines, which are comparable only when one model produced every vector. So a
    workspace is opened only if the embedding fingerprint its index recorded matches the one this
    process searches with, and then the query is embedded once, by this process's model, for every
    workspace. A second runtime per workspace would load a second copy of the same model to embed
    the same query into the same space — gigabytes, for nothing — and would make it possible to
    search a workspace in a space the others are not in.

    **Nothing here writes.** A workspace that has recorded no index is refused rather than
    prepared, and one whose vectors came from another model is refused rather than searched: a
    cross-workspace search is a read of corpora the caller is not ingesting into. The serving
    workspace is the one exception to "opened here" — it is this runtime's own documents and
    prepared vectors, not a second handle on them.

    Handles are cached for the life of the runtime and closed with it. The document store never
    goes stale — it carries a workspace, not an index — and a vector handle is reopened whenever
    the index state it was opened against has moved.
    """

    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime
        self._stores: dict[str, SqliteDocStore] = {}
        self._vectors: dict[str, _OpenedVectors] = {}
        # Handles opened to lend vectors to this workspace's ingest (`docs/storage.md` §6.2.6),
        # cached apart from the search handles above. They are prepared with this pipeline's
        # middleware declaration, which a search never loads, and a shared slot would tear one
        # kind down to open the other while a caller of the first was still using it.
        self._donor_vectors: dict[str, _OpenedVectors] = {}
        # Donor handles superseded by a newer index state. Closed with the registry rather than
        # when superseded: several documents lend at once, and closing a handle under one of
        # them would fail its read part-way and quietly send it to the model.
        self._retired_donors: list[VectorStore] = []
        # The index state each donor last failed to open under, so a workspace whose vectors are
        # missing is tried once per state rather than once per document of every sync.
        self._donor_failures: dict[str, tuple[str | None, str | None, int]] = {}
        self._lock = asyncio.Lock()

    async def open(self, names: Sequence[str]) -> Sequence[OpenedWorkspace]:
        """Open each named workspace, in order, or refuse the whole request.

        All or nothing, and checked before anything is searched: a workspace that is unknown,
        unindexed or in another model's space refuses the search that named it, because a
        merged ranking with one workspace silently missing is a partial answer reported as a
        whole one.
        """
        from manicule.app.ports import OpenedWorkspace as Opened  # noqa: PLC0415
        from manicule.retrieval.spanning import WorkspaceLeg  # noqa: PLC0415

        runtime = self._runtime
        await runtime.documents()
        async with self._lock:
            # Names first, then the model, then every workspace's index, and only then a single
            # handle: an unknown name is refused without loading an embedder to refuse it, and
            # an unsearchable workspace is refused before any other workspace has been opened.
            states = await self._states(names)
            embedder = await runtime.embedder()
            for name in names:
                self._require_searchable(name, states[name], embedder.fingerprint)
            opened: list[OpenedWorkspace] = []
            for name in names:
                state = states[name]
                if name == runtime.workspace:
                    documents: DocumentSurface = await runtime.documents()
                    organization: Organizing = await runtime.organization()
                    docstore = cast("DocStore", documents)
                    vectors = await runtime.prepared_vectors()
                else:
                    store = self._store(name)
                    documents, organization, docstore = store, store, store
                    vectors = await self._vectors_for(name, state, embedder.fingerprint)
                opened.append(
                    Opened(
                        name=name,
                        documents=documents,
                        organization=organization,
                        leg=WorkspaceLeg(workspace=name, docstore=docstore, vectors=vectors),
                    )
                )
            return opened

    async def aclose(self) -> None:
        """Release every vector handle this registry opened. The engine is the runtime's."""
        opened = [
            *self._vectors.values(),
            *self._donor_vectors.values(),
            *(_OpenedVectors(state=("", None, 0), vectors=old) for old in self._retired_donors),
        ]
        self._vectors.clear()
        self._donor_vectors.clear()
        self._retired_donors.clear()
        failures: list[Exception] = []
        for handle in opened:
            teardown = getattr(handle.vectors, "teardown", None)
            if teardown is None:
                continue
            try:
                await teardown()
            except Exception as error:  # noqa: BLE001 - collected, then reported together
                failures.append(error)
        if failures:
            msg = "errors while closing other workspaces' vector handles"
            raise ExceptionGroup(msg, failures)

    async def _states(self, names: Sequence[str]) -> dict[str, tuple[str | None, str | None, int]]:
        """Each named workspace's recorded embedding, vector namespace and reset epoch.

        One statement for every workspace this data directory holds, so an unknown name can be
        refused with the list of known ones in the same breath.

        Raises:
            UnknownEntityError: A name is not a workspace here.
        """
        known = await self._known_states()
        unknown = [name for name in names if name not in known]
        if unknown:
            named = ", ".join(repr(name) for name in unknown)
            msg = (
                f"no workspace {named} on this data directory. Workspaces here: "
                f"{', '.join(sorted(known)) or 'none'}. Nothing was searched: a search that "
                f"quietly skipped a workspace it was asked for would report a partial answer as "
                f"a whole one."
            )
            raise UnknownEntityError(msg)
        return {name: known[name] for name in names}

    async def _known_states(self) -> dict[str, tuple[str | None, str | None, int]]:
        """Every workspace's recorded embedding, vector namespace and reset epoch, in one read."""
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415

        async with self._runtime.require_engine().connect() as connection:
            rows = (
                await connection.execute(
                    select(
                        models.Workspace.id,
                        models.IndexState.embed_fingerprint,
                        models.IndexState.vector_namespace,
                        models.Workspace.derived_reset_epoch,
                    )
                    .select_from(models.Workspace)
                    .outerjoin(
                        models.IndexState,
                        models.IndexState.workspace_id == models.Workspace.id,
                    )
                )
            ).all()
        return {
            str(row.id): (
                None if row.embed_fingerprint is None else str(row.embed_fingerprint),
                None if row.vector_namespace is None else str(row.vector_namespace),
                int(row.derived_reset_epoch),
            )
            for row in rows
        }

    async def donors(
        self,
        fingerprint: EmbedFingerprint,
        middleware: Sequence[str],
        *,
        source: str,
        source_id: str,
    ) -> Sequence[Donor]:
        """Read handles on every other workspace that could lend this one ``source_id``'s vectors.

        ``docs/storage.md`` §6.2.6. A workspace qualifies when it has recorded an index built by
        exactly ``fingerprint``'s model and holds a live document for the same
        ``(source, source_id)``; anything else is **skipped, never refused**. That is the
        difference from :meth:`open`: a search names its workspaces and a missing one makes the
        answer partial, while a donor is an optimization nobody asked for by name, and a
        workspace that cannot lend leaves the document to the model rather than failing it.

        **The document check is what keeps a first sync cheap.** It is one primary-key read of
        ``documents`` for every candidate at once, and it means a vector store is asked only by
        the workspaces that could possibly answer. Without it, every document of every sync
        would cost one identity lookup in every other indexed workspace's vectors, almost all of
        them finding nothing. A document the check admits can still lend nothing: the vector
        store's own verdict decides that.

        Ordered by name, so which donor answers first does not depend on how rows came back.
        """
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.core.ids import document_id  # noqa: PLC0415
        from manicule.ingest.shared_vectors import Donor as Lending  # noqa: PLC0415
        from manicule.storage import models  # noqa: PLC0415

        runtime = self._runtime
        # Both reads outside the registry lock: they are plain reads of the shared engine, and
        # holding the lock across them would queue every document of a sync, and any spanning
        # search, behind work that answers nothing for most of them. Only opening a handle,
        # which mutates the cache, is serialized.
        known = await self._known_states()
        eligible = {
            document_id(name, source, source_id): name
            for name, (recorded, _namespace, _epoch) in known.items()
            if name != runtime.workspace and _recorded_matches(recorded, fingerprint)
        }
        if not eligible:
            return []
        async with runtime.require_engine().connect() as connection:
            holding = {
                str(row.workspace_id)
                for row in await connection.execute(
                    select(models.Document.workspace_id).where(
                        models.Document.id.in_(sorted(eligible)),
                        models.Document.deleted_at.is_(None),
                    )
                )
            }
        found: list[Donor] = []
        async with self._lock:
            for name in sorted(holding & set(eligible.values())):
                state = known[name]
                if self._donor_failures.get(name) == state:
                    continue
                try:
                    vectors = await self._vectors_for(
                        name,
                        state,
                        fingerprint,
                        middleware=middleware,
                        cache=self._donor_vectors,
                        retire=self._retired_donors,
                    )
                except Exception as exc:  # noqa: BLE001 - a donor that cannot be opened lends nothing
                    self._donor_failures[name] = state
                    _LOG.warning(
                        "skipped another workspace as a source of reusable vectors until its "
                        "index changes: %s",
                        type(exc).__name__,
                    )
                    continue
                self._donor_failures.pop(name, None)
                found.append(Lending(workspace=name, vectors=vectors))
        return found

    @staticmethod
    def _require_searchable(
        name: str, state: tuple[str | None, str | None, int], searching: EmbedFingerprint
    ) -> None:
        """Refuse a workspace with no index, or one embedded by a different model.

        Raises:
            VectorStoreStateError: It has recorded no index.
            FingerprintMismatchError: It records a different embedding model.
        """
        from manicule.core.embedding import EmbedFingerprint as Fingerprint  # noqa: PLC0415

        recorded, _namespace, _epoch = state
        if recorded is None:
            msg = (
                f"workspace {name!r} has no index yet — nothing in it has been embedded — so "
                f"there is nothing of it to search. Index into it first (`manicule -w {name} "
                f"index <path>`), or leave it out of the search."
            )
            raise VectorStoreStateError(msg)
        built = Fingerprint.model_validate_json(recorded)
        if not built.matches(searching):
            msg = (
                f"workspace {name!r} was embedded with {built.describe()}, and this process "
                f"searches with {searching.describe()}. Cosines from two models are not one "
                f"scale, so the two cannot be merged into one ranking; the search is refused "
                f"rather than run without {name!r}. Re-embed one of them onto the other's model, "
                f"or search them separately."
            )
            raise FingerprintMismatchError(msg)

    def _store(self, name: str) -> SqliteDocStore:
        """``name``'s scoped document store, over this runtime's engine. Built once."""
        from manicule.storage.docstore import SqliteDocStore  # noqa: PLC0415

        store = self._stores.get(name)
        if store is None:
            settings = self._runtime.settings
            store = SqliteDocStore(
                self._runtime.require_engine(),
                workspace_id=name,
                data_dir=settings.data_dir,
                max_journal_records=settings.ingest.max_journal_records,
                max_journal_metadata_bytes=settings.ingest.max_journal_metadata_bytes,
                max_acquired_blob_backlog_bytes=settings.ingest.max_acquired_blob_backlog_bytes,
                min_disk_headroom_bytes=settings.ingest.min_disk_headroom_bytes,
            )
            self._stores[name] = store
        return store

    async def _vectors_for(
        self,
        name: str,
        state: tuple[str | None, str | None, int],
        searching: EmbedFingerprint,
        *,
        middleware: Sequence[str] = (),
        cache: dict[str, _OpenedVectors] | None = None,
        retire: list[VectorStore] | None = None,
    ) -> VectorStore:
        """``name``'s vectors, opened for reading in ``searching``'s space.

        ``middleware`` is the embed-text declaration a handle folds into every embedding-input
        identity it derives. A search derives none and passes nothing; a lender's handle has
        to derive the identities ``name``'s own ingest recorded, so it is given the declaration
        this installation ingests under. ``cache`` is which slot the handle lives in, and
        ``retire``, when given, is where a superseded handle goes instead of being closed now,
        for a caller whose handles may still be in use when the state moves.

        The embedded backend opens the workspace's own directory, bound to its index identity
        and reset epoch as this runtime's own handle is. Any other backend is asked to open it,
        through :class:`~manicule.core.protocols.MultiWorkspaceVectorStore`, because only the
        store knows how its workspaces are laid out — and a backend that cannot is refused by
        name rather than guessed at.

        Raises:
            ConfigError: The configured vector store cannot open another workspace.
            VectorStoreStateError: The workspace's vectors are not there to open.
            FingerprintMismatchError: The vectors on disk are another model's.
        """
        from manicule.core.protocols import MultiWorkspaceVectorStore  # noqa: PLC0415

        opened = self._vectors if cache is None else cache
        key = (searching.canonical(), state[1], state[2])
        cached = opened.get(name)
        if cached is not None and cached.state == key:
            return cached.vectors
        if cached is not None:
            del opened[name]
            if retire is not None:
                retire.append(cached.vectors)
            else:
                teardown = getattr(cached.vectors, "teardown", None)
                if teardown is not None:
                    await teardown()

        configured = await self._runtime.container.aget(keys.VECTOR_STORE)
        vectors: VectorStore
        if self._runtime.publishes_lance(configured):
            published = await self._runtime.published_vectors(name)
            physical = await published.physical_fingerprint()
            if physical is None:
                await published.teardown()
                msg = (
                    f"workspace {name!r} records an index, and its vector directory holds none. "
                    f"The record and the disk disagree; reset that workspace's index rather than "
                    f"searching half of it."
                )
                raise VectorStoreStateError(msg)
            try:
                physical.require_match(searching)
                await published.ensure_ready(searching, embed_text_middleware=middleware)
            except BaseException:
                await published.teardown()
                raise
            vectors = published
        elif isinstance(configured, MultiWorkspaceVectorStore):
            vectors = await configured.open_workspace(name, searching)
        else:
            msg = (
                f"the configured vector store ({type(configured).__name__}) cannot open another "
                f"workspace's vectors, so a search spanning workspaces cannot run on it. Search "
                f"each workspace on its own."
            )
            raise ConfigError(msg)
        opened[name] = _OpenedVectors(state=key, vectors=vectors)
        return vectors


class _Users:
    """People, memberships and browser sessions, over one runtime's engine and workspace.

    Persons are installation-wide rows and are read and written without a workspace predicate —
    a person is the same person in every workspace. **Every membership and every session carries
    this runtime's workspace in every statement**, and that is the whole of what makes a session
    minted in one workspace useless in another.

    A session token is generated here, hashed here and returned exactly once, the way
    :class:`_Keys` treats a key: only the digest reaches the database, so a copy of it is not a
    copy of anybody's session.
    """

    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime

    async def member_by_subject(self, provider: str, subject: str) -> UserSummary | None:
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415

        sessions = session_factory(self._runtime.require_engine())
        async with sessions() as session:
            row = (
                await session.execute(
                    select(models.User, models.WorkspaceMember)
                    .join(models.WorkspaceMember, models.WorkspaceMember.user_id == models.User.id)
                    .where(
                        models.User.provider == provider,
                        models.User.subject == subject,
                        models.WorkspaceMember.workspace_id == self._runtime.workspace,
                    )
                )
            ).first()
        return None if row is None else _user_summary(row[0], row[1])

    async def admit(self, profile: Profile, *, role: str, must_be_new: bool = False) -> UserSummary:
        """Create or refresh the person, and make them a member of this workspace if needed.

        **Twice at most.** Two first sign-ins of one account at the same moment — two tabs, a
        person who clicked twice — both find no row, and the second insert loses to the
        unique constraint on ``(provider, subject)`` or on the membership's key. That is not a
        failure of anything the person did, so the loser runs again and finds the row the
        winner wrote. A second loss would be something else, and propagates.
        """
        from sqlalchemy.exc import IntegrityError  # noqa: PLC0415

        try:
            return await self._admit_once(profile, role=role, must_be_new=must_be_new)
        except IntegrityError:
            return await self._admit_once(profile, role=role, must_be_new=must_be_new)

    async def _admit_once(self, profile: Profile, *, role: str, must_be_new: bool) -> UserSummary:
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415
        from manicule.storage.types import utcnow  # noqa: PLC0415

        now = utcnow()
        sessions = session_factory(self._runtime.require_engine())
        async with sessions.begin() as session:
            user = (
                await session.execute(
                    select(models.User).where(
                        models.User.provider == profile.provider,
                        models.User.subject == profile.subject,
                    )
                )
            ).scalar_one_or_none()
            if user is not None and must_be_new and profile.provider == "local":
                # A local person is one account for the whole installation, with one password.
                # Creating "the same" handle from another workspace would reuse that account
                # and let this workspace's administrator choose a password that signs in to
                # the other.
                msg = f"the handle {profile.subject!r} already belongs to a person here"
                raise NameInUseError(msg)
            if user is None:
                user = models.User(
                    id=secrets.token_hex(8),
                    provider=profile.provider,
                    subject=profile.subject,
                    created_at=now,
                )
                session.add(user)
            # What the provider says *now*, every time. An address that is no longer verified
            # is no longer the address this person is known by, so it is cleared rather than
            # kept from a sign-in when it was.
            user.email = profile.verified_email or None
            user.name = profile.name.strip() or None
            user.last_login_at = now
            await session.flush()
            membership = (
                await session.execute(
                    select(models.WorkspaceMember).where(
                        models.WorkspaceMember.workspace_id == self._runtime.workspace,
                        models.WorkspaceMember.user_id == user.id,
                    )
                )
            ).scalar_one_or_none()
            if membership is not None and must_be_new:
                msg = (
                    f"{profile.subject!r} is already a member of workspace "
                    f"{self._runtime.workspace!r}"
                )
                raise NameInUseError(msg)
            if membership is None:
                # The provider's role, on the first sign-in only. After this it is whatever an
                # administrator has made it, and nothing on this path writes it again.
                membership = models.WorkspaceMember(
                    workspace_id=self._runtime.workspace,
                    user_id=user.id,
                    role=role,
                    created_at=now,
                )
                session.add(membership)
                await session.flush()
            return _user_summary(user, membership)

    async def begin_session(
        self, user_id: str, *, max_age_s: int, key_id: str | None = None
    ) -> tuple[str, str, str]:
        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415
        from manicule.storage.types import utcnow  # noqa: PLC0415

        # 256 bits from the operating system's generator. The cookie that carries it is also
        # signed, but the signature is what refuses a forgery cheaply; this is what makes a
        # session impossible to guess even for somebody holding the signing key.
        token = secrets.token_urlsafe(32)
        created = utcnow()
        expires = created + timedelta(seconds=max_age_s)
        row = models.AuthSession(
            id=secrets.token_hex(8),
            token_hash=_digest(token),
            user_id=user_id,
            workspace_id=self._runtime.workspace,
            created_at=created,
            expires_at=expires,
            key_id=key_id,
        )
        sessions = session_factory(self._runtime.require_engine())
        async with sessions.begin() as session:
            session.add(row)
        return row.id, expires.isoformat(), token

    async def resolve_session(self, token: str, *, address: str = "") -> UserSummary | None:
        """Resolve a presented session token to its member, or ``None``.

        Six predicates, all in the one statement: the digest matches, the session is **this**
        workspace's, it has not been revoked, it has not expired, the person is a member of
        this workspace, and that membership is not disabled. There is no branch that treats an
        unknown token differently from a revoked one or a disabled person's, for the reason
        :meth:`_Keys.verify` gives, and the comparison is over a digest, so nothing here can be
        timed a byte at a time.

        **A session a key started is only as good as the key.** Its ``key_id`` is joined, and a
        key that has been revoked or has expired ends the browser it signed in the moment it
        does; the key's ``allowed_ips`` are held against ``address`` exactly as
        :meth:`_Keys.verify` holds them; and the role returned is the key's, capped by the
        membership's, so a browser signed in with a viewer key is a viewer however senior its
        owner is. A session an identity provider started has no key and none of this applies.

        The membership is joined rather than trusted from the session row, so a role changed by
        an administrator is the role the very next request carries.
        """
        from sqlalchemy import and_, or_, select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415
        from manicule.storage.types import utcnow  # noqa: PLC0415

        if not token:
            return None
        now = utcnow()
        workspace = self._runtime.workspace
        sessions = session_factory(self._runtime.require_engine())
        async with sessions() as session:
            row = (
                await session.execute(
                    select(models.User, models.WorkspaceMember, models.ApiKey)
                    .select_from(models.AuthSession)
                    .join(models.User, models.User.id == models.AuthSession.user_id)
                    .join(
                        models.WorkspaceMember,
                        and_(
                            models.WorkspaceMember.user_id == models.AuthSession.user_id,
                            models.WorkspaceMember.workspace_id == models.AuthSession.workspace_id,
                        ),
                    )
                    .outerjoin(models.ApiKey, models.ApiKey.id == models.AuthSession.key_id)
                    .where(
                        models.AuthSession.token_hash == _digest(token),
                        models.AuthSession.workspace_id == workspace,
                        models.AuthSession.revoked_at.is_(None),
                        models.AuthSession.expires_at > now,
                        models.WorkspaceMember.disabled_at.is_(None),
                        or_(
                            models.AuthSession.key_id.is_(None),
                            and_(
                                models.ApiKey.revoked_at.is_(None),
                                or_(
                                    models.ApiKey.expires_at.is_(None),
                                    models.ApiKey.expires_at > now,
                                ),
                            ),
                        ),
                    )
                )
            ).first()
        if row is None:
            return None
        user, membership, key = row
        summary = _user_summary(user, membership)
        if key is None:
            return summary
        if not _address_permitted(address, key.allowed_ips):
            return None
        return summary.model_copy(
            update={
                "role": _capped_role(key.role, membership.role),
                "session_key_id": key.id,
                "session_rate_limit": key.rate_limit,
            }
        )

    async def end_session(self, token: str) -> bool:
        from sqlalchemy import update  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415
        from manicule.storage.types import utcnow  # noqa: PLC0415

        if not token:
            return False
        sessions = session_factory(self._runtime.require_engine())
        async with sessions.begin() as session:
            result = cast(
                "CursorResult[object]",
                await session.execute(
                    update(models.AuthSession)
                    .where(
                        models.AuthSession.token_hash == _digest(token),
                        models.AuthSession.workspace_id == self._runtime.workspace,
                        models.AuthSession.revoked_at.is_(None),
                    )
                    .values(revoked_at=utcnow())
                ),
            )
        return bool(result.rowcount)

    async def end_sessions(self, user_id: str) -> int:
        from manicule.storage.engine import session_factory  # noqa: PLC0415
        from manicule.storage.types import utcnow  # noqa: PLC0415

        sessions = session_factory(self._runtime.require_engine())
        async with sessions.begin() as session:
            return await self._revoke_sessions(session, user_id, utcnow())

    async def password_hash_for(self, user_id: str) -> str | None:
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415

        sessions = session_factory(self._runtime.require_engine())
        async with sessions() as session:
            return (
                await session.execute(
                    select(models.User.password_hash)
                    .join(models.WorkspaceMember, models.WorkspaceMember.user_id == models.User.id)
                    .where(
                        models.User.id == user_id,
                        models.User.provider == "local",
                        models.WorkspaceMember.workspace_id == self._runtime.workspace,
                        models.WorkspaceMember.disabled_at.is_(None),
                    )
                )
            ).scalar_one_or_none()

    async def set_password(
        self,
        user_id: str,
        password_hash: str | None,
        *,
        expected: str | None = None,
        require_expected: bool = False,
    ) -> bool:
        from sqlalchemy import update  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415
        from manicule.storage.types import utcnow  # noqa: PLC0415

        conditions = [models.User.id == user_id, models.User.provider == "local"]
        if require_expected:
            # Compare-and-swap: only if the hash is still the one the caller verified, so a
            # change that checked the old password cannot overwrite a reset that landed while
            # it was being hashed.
            conditions.append(
                models.User.password_hash == expected
                if expected is not None
                else models.User.password_hash.is_(None)
            )
        sessions = session_factory(self._runtime.require_engine())
        async with sessions.begin() as session:
            result = await session.execute(
                update(models.User).where(*conditions).values(password_hash=password_hash)
            )
            if result.rowcount == 0:  # type: ignore[attr-defined]
                return False
            # The password is the person's across the installation, so every browser they hold
            # in any workspace ends, in the same transaction.
            await session.execute(
                update(models.AuthSession)
                .where(
                    models.AuthSession.user_id == user_id,
                    models.AuthSession.revoked_at.is_(None),
                )
                .values(revoked_at=utcnow())
            )
            return True

    async def list_members(self) -> Sequence[UserSummary]:
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415

        sessions = session_factory(self._runtime.require_engine())
        async with sessions() as session:
            rows = (
                await session.execute(
                    select(models.User, models.WorkspaceMember)
                    .join(models.WorkspaceMember, models.WorkspaceMember.user_id == models.User.id)
                    .where(models.WorkspaceMember.workspace_id == self._runtime.workspace)
                    .order_by(models.WorkspaceMember.created_at, models.User.id)
                )
            ).all()
            live = await self._live_sessions(session)
        return [_user_summary(row[0], row[1], sessions=live.get(row[0].id, 0)) for row in rows]

    async def find_members(self, user_or_email: str) -> Sequence[UserSummary]:
        from sqlalchemy import and_, func, or_, select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415

        wanted = user_or_email.strip()
        if not wanted:
            return []
        sessions = session_factory(self._runtime.require_engine())
        async with sessions() as session:
            rows = (
                await session.execute(
                    select(models.User, models.WorkspaceMember)
                    .join(models.WorkspaceMember, models.WorkspaceMember.user_id == models.User.id)
                    .where(
                        # Among this workspace's members only. An address resolved across the
                        # installation would let a lookup here confirm who is a member elsewhere.
                        models.WorkspaceMember.workspace_id == self._runtime.workspace,
                        or_(
                            models.User.id == wanted,
                            func.lower(models.User.email) == wanted.lower(),
                            # A local person is known by the handle they were given, which
                            # they have in place of an address.
                            and_(
                                models.User.provider == "local",
                                models.User.subject == wanted.lower(),
                            ),
                        ),
                    )
                    .order_by(models.User.id)
                )
            ).all()
            live = await self._live_sessions(session)
        return [_user_summary(row[0], row[1], sessions=live.get(row[0].id, 0)) for row in rows]

    async def count_admins(self) -> int:
        from manicule.storage.engine import session_factory  # noqa: PLC0415

        sessions = session_factory(self._runtime.require_engine())
        async with sessions() as session:
            return await self._enabled_admins(session)

    async def standing_in(self, user_id: str, workspaces: Sequence[str]) -> frozenset[str]:
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415

        if not workspaces:
            return frozenset()
        sessions = session_factory(self._runtime.require_engine())
        async with sessions() as session:
            rows = (
                await session.execute(
                    select(models.WorkspaceMember.workspace_id).where(
                        models.WorkspaceMember.user_id == user_id,
                        models.WorkspaceMember.workspace_id.in_(list(workspaces)),
                        models.WorkspaceMember.disabled_at.is_(None),
                    )
                )
            ).scalars()
            return frozenset(str(row) for row in rows)

    async def update_member(
        self, user_id: str, *, role: str | None = None, disabled: bool | None = None
    ) -> MemberChange:
        from sqlalchemy import select, update  # noqa: PLC0415

        from manicule.app.people import LAST_ADMIN  # noqa: PLC0415
        from manicule.app.ports import MemberChange  # noqa: PLC0415
        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory, writer_admission  # noqa: PLC0415
        from manicule.storage.types import utcnow  # noqa: PLC0415

        workspace = self._runtime.workspace
        now = utcnow()
        engine = self._runtime.require_engine()
        sessions = session_factory(engine)
        # In the engine's one writer queue, for the whole transaction. The last-administrator
        # count below is read before the change is written, and SQLite takes no lock for a
        # read: without the queue two demotions each count two administrators, both write, and
        # the workspace is left with none.
        async with writer_admission(engine), sessions.begin() as session:
            row = (
                await session.execute(
                    select(models.User, models.WorkspaceMember)
                    .join(models.WorkspaceMember, models.WorkspaceMember.user_id == models.User.id)
                    .where(
                        models.WorkspaceMember.workspace_id == workspace,
                        models.WorkspaceMember.user_id == user_id,
                    )
                )
            ).first()
            if row is None:
                msg = f"no member {user_id!r} in workspace {workspace!r}"
                raise UnknownEntityError(msg)
            user, membership = row[0], row[1]
            previous_role = membership.role
            previously_disabled = membership.disabled_at is not None
            new_role = role if role is not None else previous_role
            new_disabled = disabled if disabled is not None else previously_disabled
            was_admin = previous_role == "admin" and not previously_disabled
            stays_admin = new_role == "admin" and not new_disabled
            # In this transaction, after reading the row it is about to change. The service
            # asked the same question a moment ago; asking it again here is what stops two
            # administrators demoting each other at once from both being told yes.
            if was_admin and not stays_admin and await self._enabled_admins(session) <= 1:
                raise PolicyError(LAST_ADMIN.format(who=user_id, workspace=workspace))
            membership.role = new_role
            sessions_revoked = keys_revoked = 0
            if new_disabled and not previously_disabled:
                membership.disabled_at = now
                sessions_revoked = await self._revoke_sessions(session, user_id, now)
                revoked_keys = cast(
                    "CursorResult[object]",
                    await session.execute(
                        update(models.ApiKey)
                        .where(
                            models.ApiKey.workspace_id == workspace,
                            models.ApiKey.user_id == user_id,
                            models.ApiKey.revoked_at.is_(None),
                        )
                        .values(revoked_at=now)
                    ),
                )
                keys_revoked = int(revoked_keys.rowcount or 0)
                # A password is a credential, so it goes with the keys: enabling a person
                # restores their membership and not what they may have lost control of, and an
                # administrator sets a new one when they come back.
                await session.execute(
                    update(models.User)
                    .where(models.User.id == user_id, models.User.provider == "local")
                    .values(password_hash=None)
                )
            elif previously_disabled and not new_disabled:
                membership.disabled_at = None
            await session.flush()
            live = await self._live_sessions(session)
            summary = _user_summary(user, membership, sessions=live.get(user.id, 0))
        return MemberChange(
            member=summary,
            previous_role=previous_role,
            previously_disabled=previously_disabled,
            sessions_revoked=sessions_revoked,
            keys_revoked=keys_revoked,
        )

    async def _revoke_sessions(self, session: AsyncSession, user_id: str, now: datetime) -> int:
        from sqlalchemy import update  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415

        result = cast(
            "CursorResult[object]",
            await session.execute(
                update(models.AuthSession)
                .where(
                    models.AuthSession.workspace_id == self._runtime.workspace,
                    models.AuthSession.user_id == user_id,
                    models.AuthSession.revoked_at.is_(None),
                )
                .values(revoked_at=now)
            ),
        )
        return int(result.rowcount or 0)

    async def _enabled_admins(self, session: AsyncSession) -> int:
        from sqlalchemy import func, select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415

        return int(
            (
                await session.execute(
                    select(func.count()).where(
                        models.WorkspaceMember.workspace_id == self._runtime.workspace,
                        models.WorkspaceMember.role == "admin",
                        models.WorkspaceMember.disabled_at.is_(None),
                    )
                )
            ).scalar_one()
        )

    async def _live_sessions(self, session: AsyncSession) -> dict[str, int]:
        """Unrevoked, unexpired sessions per person, in this workspace."""
        from sqlalchemy import func, select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.types import utcnow  # noqa: PLC0415

        rows = (
            await session.execute(
                select(models.AuthSession.user_id, func.count())
                .where(
                    models.AuthSession.workspace_id == self._runtime.workspace,
                    models.AuthSession.revoked_at.is_(None),
                    models.AuthSession.expires_at > utcnow(),
                )
                .group_by(models.AuthSession.user_id)
            )
        ).all()
        return {str(row[0]): int(row[1]) for row in rows}


class _Telemetry:
    """Query logs and the audit trail, over one runtime's engine and workspace.

    The two tables differ in one way that matters and is easy to get backwards.
    ``query_logs.workspace_id`` is a foreign key that cascades — query text is user content,
    and keeping it past its workspace's deletion is a retention problem. ``audit_logs`` has
    **no** foreign keys at all: an audit trail that cascades away with the thing it audits is
    not an audit trail. So one is filtered by a joinable column and the other by a plain one,
    and neither is written the way the other is.
    """

    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime
        self._pending: set[asyncio.Task[None]] = set()

    async def record_query(
        self,
        query: str,
        *,
        profile: str,
        chunk_ids: Sequence[str],
        confidence: float | None,
        elapsed_ms: int,
    ) -> str:
        """Queue one ``query_logs`` row and return its id without waiting for the write.

        The row is written by a background task, behind the engine's one writer queue, because
        the alternative put a SQLite write on every search's response path: with a sync or a
        maintenance writer holding the database, the insert sat in SQLite's busy handler for up
        to ``busy_timeout`` while the caller waited for an answer that was already computed.
        The id is chosen here, but the row it names exists only once :meth:`settle` has run:
        a caller about to store the id somewhere that references ``query_logs`` — a message's
        ``query_log_id`` is a foreign key — settles first. :meth:`query_logs` settles, bounded,
        and the runtime's close settles fully. Past :data:`_QUERY_LOG_BACKLOG` writes in
        flight, the next one is awaited instead — backpressure rather than an unbounded pile of
        tasks behind a stalled writer.
        """
        identifier = secrets.token_hex(8)
        write = self._write_query(
            identifier,
            query=query,
            profile=profile,
            chunk_ids=list(chunk_ids),
            confidence=confidence,
            elapsed_ms=elapsed_ms,
        )
        if len(self._pending) >= _QUERY_LOG_BACKLOG:
            await write
            return identifier
        task = asyncio.create_task(write, name="manicule-query-log")
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)
        return identifier

    async def _write_query(
        self,
        identifier: str,
        *,
        query: str,
        profile: str,
        chunk_ids: list[str],
        confidence: float | None,
        elapsed_ms: int,
    ) -> None:
        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory, writer_slot  # noqa: PLC0415

        try:
            engine = self._runtime.require_engine()
            async with writer_slot(engine, "query_log"), session_factory(engine).begin() as s:
                s.add(
                    models.QueryLog(
                        id=identifier,
                        workspace_id=self._runtime.workspace,
                        query=query,
                        profile=profile,
                        retrieved_chunk_ids=chunk_ids,
                        confidence_score=confidence,
                        response_time_ms=elapsed_ms,
                    )
                )
        except Exception as exc:  # noqa: BLE001 - telemetry never fails the read it describes
            # Nobody awaits this task, so an exception left to escape would surface only as
            # asyncio's "never retrieved" noise. The type alone, never the message: an insert
            # failure from SQLAlchemy renders its bound parameters, and one of them is the query
            # text — user content, which `security.storage.redact_logs_content` keeps out of logs.
            _LOG.warning("could not record query telemetry: %s", type(exc).__name__)

    async def settle(self) -> None:
        """Wait for every queued ``query_logs`` write, including any queued while waiting.

        Waiting here never cancels a write: a caller that bounds this with ``asyncio.timeout``
        stops waiting, and the write still lands.
        """
        while self._pending:
            await asyncio.wait(set(self._pending))

    async def query_logs(
        self, *, limit: int = 50, offset: int = 0
    ) -> tuple[Sequence[Mapping[str, object]], int]:
        from sqlalchemy import func, select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415

        # Read-your-writes within the process, bounded: a page asked for after a search includes
        # it, unless the write is stuck behind another writer, when the page is not held for it.
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(_QUERY_LOG_READ_WAIT_S):
                await self.settle()
        sessions = session_factory(self._runtime.require_engine())
        scope = models.QueryLog.workspace_id == self._runtime.workspace
        async with sessions() as session:
            total = (
                await session.execute(select(func.count(models.QueryLog.id)).where(scope))
            ).scalar_one()
            rows = (
                (
                    await session.execute(
                        select(models.QueryLog)
                        .where(scope)
                        .order_by(models.QueryLog.created_at.desc(), models.QueryLog.id)
                        .limit(max(limit, 0))
                        .offset(max(offset, 0))
                    )
                )
                .scalars()
                .all()
            )
        return [
            {
                "id": row.id,
                "query": row.query,
                "profile": row.profile or "",
                # The count, not the ids. A page of telemetry is read by a person looking for
                # slow or low-confidence queries, and a list of chunk ids is corpus structure
                # that has no business traveling with it.
                "chunks": _length(row.retrieved_chunk_ids),
                "confidence": row.confidence_score,
                "elapsed_ms": row.response_time_ms,
                "created_at": row.created_at.isoformat(),
            }
            for row in rows
        ], int(total)

    async def record_audit(
        self,
        event_type: str,
        *,
        details: Mapping[str, object],
        actor: str | None = None,
        ip_address: str | None = None,
    ) -> None:
        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415

        sessions = session_factory(self._runtime.require_engine())
        async with sessions.begin() as session:
            session.add(
                models.AuditLog(
                    id=secrets.token_hex(8),
                    workspace_id=self._runtime.workspace,
                    user_id=actor,
                    event_type=event_type,
                    details=dict(details),
                    ip_address=ip_address,
                )
            )

    async def audit_logs(
        self, *, limit: int = 50, offset: int = 0, event_type: str | None = None
    ) -> tuple[Sequence[Mapping[str, object]], int]:
        from sqlalchemy import func, select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415

        sessions = session_factory(self._runtime.require_engine())
        clauses = [models.AuditLog.workspace_id == self._runtime.workspace]
        if event_type:
            clauses.append(models.AuditLog.event_type == event_type)
        async with sessions() as session:
            total = (
                await session.execute(select(func.count(models.AuditLog.id)).where(*clauses))
            ).scalar_one()
            rows = (
                (
                    await session.execute(
                        select(models.AuditLog)
                        .where(*clauses)
                        .order_by(models.AuditLog.created_at.desc(), models.AuditLog.id)
                        .limit(max(limit, 0))
                        .offset(max(offset, 0))
                    )
                )
                .scalars()
                .all()
            )
        return [
            {
                "id": row.id,
                "event_type": row.event_type,
                "actor": row.user_id,
                "ip_address": row.ip_address,
                "details": row.details if isinstance(row.details, dict) else {},
                "created_at": row.created_at.isoformat(),
            }
            for row in rows
        ], int(total)


class _SecurityAlerts:
    """Recorded alerts, over one runtime's engine and workspace.

    No foreign keys, on :class:`~manicule.app.runtime._Telemetry`'s own reasoning for the audit
    log: an alert about a key or an address must outlive the row it names.
    """

    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime

    async def record_alert(self, kind: str, subject: str, *, details: Mapping[str, object]) -> str:
        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415

        identifier = secrets.token_hex(8)
        sessions = session_factory(self._runtime.require_engine())
        async with sessions.begin() as session:
            session.add(
                models.SecurityAlert(
                    id=identifier,
                    workspace_id=self._runtime.workspace,
                    kind=kind,
                    subject=subject,
                    details=dict(details),
                )
            )
        return identifier

    async def list_alerts(
        self, *, unacknowledged_only: bool = False, limit: int = 50, offset: int = 0
    ) -> tuple[Sequence[Mapping[str, object]], int]:
        from sqlalchemy import func, select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415

        clauses = [models.SecurityAlert.workspace_id == self._runtime.workspace]
        if unacknowledged_only:
            clauses.append(models.SecurityAlert.acknowledged_at.is_(None))
        sessions = session_factory(self._runtime.require_engine())
        async with sessions() as session:
            total = (
                await session.execute(select(func.count(models.SecurityAlert.id)).where(*clauses))
            ).scalar_one()
            rows = (
                (
                    await session.execute(
                        select(models.SecurityAlert)
                        .where(*clauses)
                        .order_by(models.SecurityAlert.created_at.desc(), models.SecurityAlert.id)
                        .limit(max(limit, 0))
                        .offset(max(offset, 0))
                    )
                )
                .scalars()
                .all()
            )
        return [_alert_row(row) for row in rows], int(total)

    async def acknowledge_alert(self, alert_id: str, *, by: str) -> Mapping[str, object] | None:
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415
        from manicule.storage.types import utcnow  # noqa: PLC0415

        sessions = session_factory(self._runtime.require_engine())
        async with sessions.begin() as session:
            row = (
                (
                    await session.execute(
                        select(models.SecurityAlert).where(
                            models.SecurityAlert.id == alert_id,
                            models.SecurityAlert.workspace_id == self._runtime.workspace,
                        )
                    )
                )
                .scalars()
                .first()
            )
            if row is None:
                return None
            row.acknowledged_at = utcnow()
            row.acknowledged_by = by
            return _alert_row(row)


class _Maintenance:
    """Whole-installation operations, over one runtime's engine and data directory."""

    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime

    async def schema_revision(self) -> str | None:
        from manicule.storage.migrator import current  # noqa: PLC0415

        return await current(self._runtime.require_engine())

    async def backup(
        self, target: Path, *, allow_insecure_target: bool = False
    ) -> Mapping[str, object]:
        from manicule.storage.backup import create_backup  # noqa: PLC0415

        settings = self._runtime.settings
        return await create_backup(
            self._runtime.require_engine(),
            settings.data_dir,
            target,
            allow_insecure_target=allow_insecure_target,
        )

    async def restore(self, source: Path, *, force: bool = False) -> Mapping[str, object]:
        from manicule.storage.backup import restore_backup  # noqa: PLC0415

        settings = self._runtime.settings
        # Disposed first, deliberately. Copying a database file out from under an open pool
        # leaves connections pointing at an inode that no longer exists, and the next query
        # reads the *old* file with no error raised.
        await self._runtime.aclose()
        return restore_backup(source, settings.data_dir, force=force)

    async def reset_index(self) -> ResetOutcome:
        """Delete derived chunks and vectors while retaining source manifests and documents.

        Relational visibility is retired first and every unfinished lease/checkpoint is fenced.
        Physical rows are then removed through their durable tombstones, and whatever the
        configured backend keeps around them is discarded by the route that backend offers. The
        owned cleanup is joined through caller cancellation, so return or cancellation both leave
        the reset at a durable terminal or retryable boundary.
        """

        async with self._runtime.derived_mutation_guard("reset"):
            lifecycle = self._source_lifecycle(await self._runtime.documents())
            return await self._reset_derived_joined(lifecycle)

    async def vector_index_state(self) -> AnnIndexState | None:
        from manicule.core.protocols import AnnIndexMaintenance  # noqa: PLC0415

        vectors = await self._runtime.vectors()
        if not isinstance(vectors, AnnIndexMaintenance):
            return None
        return await vectors.ann_index_state(threshold=self._ann_index_threshold)

    async def build_vector_index(
        self, *, force: bool = False, dry_run: bool = False
    ) -> AnnIndexBuild | None:
        """Build through the plain vector handle rather than the prepared one.

        ``prepared_vectors`` calls ``ensure_ready``, which constructs the embedder to read its
        fingerprint. An index build needs the vectors that already exist and the dimension the
        directory records — loading a model runtime to rebuild an index over vectors it did not
        produce would make this the one maintenance operation that cannot run on a machine
        whose embedder is unavailable, which is a machine that still deserves a working index.
        """
        from manicule.core.protocols import AnnIndexMaintenance  # noqa: PLC0415

        vectors = await self._runtime.vectors()
        if not isinstance(vectors, AnnIndexMaintenance):
            return None
        return await vectors.build_ann_index(
            threshold=self._ann_index_threshold, force=force, dry_run=dry_run
        )

    @property
    def _ann_index_threshold(self) -> int:
        return self._runtime.settings.storage.ann_index_threshold

    async def vector_checksum_coverage(
        self, *, recompute: bool = False
    ) -> VectorChecksumCoverage | None:
        """Report coverage through the plain vector handle, for the same reason a build does.

        ``prepared_vectors`` constructs the embedder to read its fingerprint. Numerical
        integrity is a property of bytes already on disk, so needing a model runtime to report
        on it would make this the one diagnostic unavailable on a machine whose embedder is
        broken — which is exactly the machine somebody is diagnosing.
        """
        from manicule.core.protocols import VectorIntegrityMaintenance  # noqa: PLC0415

        vectors = await self._runtime.vectors()
        if not isinstance(vectors, VectorIntegrityMaintenance):
            return None
        return await vectors.checksum_coverage(recompute=recompute)

    async def backfill_vector_checksums(
        self, *, limit: int, dry_run: bool = False
    ) -> VectorChecksumBackfill | None:
        """Run one bounded backfill pass through the plain vector handle.

        No embedder here either, and that is load-bearing rather than incidental: a backfill
        that could reach a model would be a backfill somebody could accidentally turn into a
        re-embed of the corpus.
        """
        from manicule.core.protocols import VectorIntegrityMaintenance  # noqa: PLC0415

        vectors = await self._runtime.vectors()
        if not isinstance(vectors, VectorIntegrityMaintenance):
            return None
        return await vectors.backfill_checksums(limit=limit, dry_run=dry_run)

    async def migrate_vectors(
        self, *, report: Callable[[str], None] | None = None, dry_run: bool = True
    ) -> VectorMigration:
        """Carry the live generation's vectors from the embedded directory into the destination.

        The one operation in this class that deliberately holds two backends at once, and the
        only place ``lancedb`` is imported on a process configured for something else. That
        import is inside the method rather than at module scope for the reason
        ``tests/test_import_boundary.py`` exists: LanceDB's extension is compiled around AVX2,
        so on a host without it an import taken to *ask a question* is a ``SIGILL`` rather than
        a slow start. Here it is not a question — the directory is about to be read — and an
        installation reaching this line has a Lance directory it wants moved.

        Which backends can *receive* a corpus is asked of the store through
        :class:`~manicule.core.protocols.AdoptingVectorStore` rather than by naming them, so a
        backend added later becomes migratable by implementing the capability rather than by
        being added to a list here. Only the source is named, because only the source has a
        location this runtime knows how to find.

        Refused before a row is read, each naming what the operator has to do:

        *The configured store is the one being read from, or cannot adopt rows.* Migrating
        requires the installation already be pointed at the backend it is moving to, which is
        also what puts ``Settings.policy_problems()`` between a local-only corpus and a network
        store before any text leaves the machine (``docs/storage.md`` §6.7).

        *A rebuild or a durable re-embed is in flight.* An unpublished generation is still being
        written, so what a copy captures is a moment rather than a generation — and its rows
        carry replay lineage in four ``source_*`` columns a destination is under no obligation
        to have a home for (``docs/storage.md`` §6.4), so moving them can drop the provenance a
        resumed replay reads. Finish or abandon it first and both go away.

        *No embedded index to move.* A directory that was never built, or was reset.

        *The destination already holds rows.* Refused in the engine, which is where the count
        comes from.
        """
        from manicule.core.protocols import AdoptingVectorStore  # noqa: PLC0415
        from manicule.storage.config import VECTOR_STORE_NAME  # noqa: PLC0415

        settings = self._runtime.settings
        configured = settings.storage.vector_db
        if configured == VECTOR_STORE_NAME:
            msg = (
                f"storage.vector_db is {configured!r}, which is the store this reads *from*, so "
                f"a migration would copy the embedded index onto itself. Point this "
                f"installation at the backend you are moving to first and leave the vectors "
                f"directory where it is; this reads it in place."
            )
            raise ConfigError(msg)
        target = await self._runtime.vectors()
        if not isinstance(target, AdoptingVectorStore):
            msg = (
                f"the vector store configured as {configured!r} cannot adopt rows another "
                f"backend already holds, so vectors can only reach it by being embedded again. "
                f"Re-index into it instead — `manicule index` writes to whichever store is "
                f"configured — or move to a backend that implements adoption."
            )
            raise ConfigError(msg)
        if dry_run:
            # Unguarded, because a plan writes nothing and is meant to be runnable while a sync
            # is in flight. What it reports can go stale behind it, which is what a plan is: a
            # reading taken at a moment, not a promise about the next one.
            return await self._migration(target, report, dry_run=True)
        # **The guard is taken before the preflight reads anything, not around the copy.** Both
        # of the reads that decide whether this may proceed — whether a generation is in flight,
        # and which one `index_state.vector_table` names — are only worth what they are worth
        # while nothing else can move them, and the guard is what stops another task in this
        # process moving them. Taking it later leaves two windows: a re-embed started after the
        # in-flight check runs beside a migration that was told there was none, and a generation
        # published after the pointer is read leaves this holding the superseded source — where
        # `_retarget_index_state` would then overwrite the newly published pointer with the old
        # space. The data directory's writer lock does not close either, because it excludes
        # other *processes* and this is two tasks inside one served one.
        async with self._runtime.derived_mutation_guard("vector_migration"):
            return await self._migration(target, report, dry_run=False)

    async def _migration(
        self,
        target: AdoptingVectorStore,
        report: Callable[[str], None] | None,
        *,
        dry_run: bool,
    ) -> VectorMigration:
        """Preflight, open the source, and copy — all of it under whatever the caller holds."""
        await self._refuse_migration_in_flight()
        source, generation, directory = await self._embedded_source()
        try:
            await self._require_recorded_fingerprint(source)
            return await self._migrate_from(
                source, target, generation, directory, report, dry_run=dry_run
            )
        finally:
            await source.teardown()

    async def _require_recorded_fingerprint(self, source: InspectableVectorStore) -> None:
        """Refuse unless the directory's own fingerprint is the one SQLite recorded for it.

        The physical metadata says what the vectors *are*; ``index_state.embed_fingerprint``
        says what every later ingest will expect them to be. They agree on any installation
        nothing has been done to by hand, and the case where they do not is the one this
        refuses: a vectors directory swapped in from elsewhere, or restored from a backup taken
        against a different model. Copying then moves model A's vectors into the destination
        while the relational authority goes on naming model B, and the disagreement is
        discovered by the next ingest being refused against a corpus that has already moved.

        A workspace with no index-state row at all has never recorded a fingerprint, so there
        is nothing to disagree with and nothing to refuse.
        """
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.core.embedding import EmbedFingerprint  # noqa: PLC0415
        from manicule.storage import models  # noqa: PLC0415

        physical = await source.fingerprint()
        if physical is None:  # pragma: no cover - `open_existing` established it
            return
        async with self._runtime.require_engine().connect() as connection:
            row = (
                await connection.execute(
                    select(
                        models.IndexState.workspace_id, models.IndexState.embed_fingerprint
                    ).where(models.IndexState.workspace_id == self._runtime.workspace)
                )
            ).one_or_none()
        if row is None:
            # No row at all, which is not the same as a row recording no fingerprint — and the
            # two were indistinguishable here until this told them apart. A migration that
            # proceeded would copy the whole corpus and then have nothing to retarget: the
            # `UPDATE` would match zero rows, the destination would be left with no
            # `vector_table` pointer, and `doctor` would report a migrated corpus as being in
            # no vector table at all. Refused here, before the expensive half.
            msg = (
                f"this workspace holds vectors at {self._runtime.workspace!r} and has no "
                f"index-state row to record where they live. A migration has to move that "
                f"pointer when it finishes and there is nothing to move, so it would copy the "
                f"corpus and leave the destination unnamed. Run `manicule index` to restore "
                f"the workspace's index state first, or `manicule doctor` to see what else is "
                f"missing."
            )
            raise VectorMigrationError(msg)
        recorded = row.embed_fingerprint
        if not recorded:
            return
        EmbedFingerprint.model_validate_json(recorded).require_match(physical)

    async def _migrate_from(
        self,
        source: InspectableVectorStore,
        target: AdoptingVectorStore,
        generation: str,
        directory: Path,
        report: Callable[[str], None] | None,
        *,
        dry_run: bool,
    ) -> VectorMigration:
        """Run the copy under the source generation's pin, so cleanup cannot delete it."""
        from manicule.storage.vector_migration import migrate_vectors  # noqa: PLC0415
        from manicule.storage.vector_paths import generation_pin  # noqa: PLC0415

        async with generation_pin(directory):
            outcome = await migrate_vectors(
                source, target, generation=generation, report=report, dry_run=dry_run
            )
        if not outcome.dry_run:
            try:
                await self._retarget_index_state(source)
            except (ManiculeError, OSError) as exc:
                # The vectors are already in the destination and the pointer is not. Saying so
                # is the whole of what this adds: the copy is the expensive half and an operator
                # told only "migration failed" would reasonably re-run it, meet the
                # populated-destination refusal, and have no way to tell which of the two halves
                # had happened.
                msg = (
                    f"{outcome.copied} vector(s) reached {outcome.storage_name}, and then the "
                    f"index-state pointer could not be moved off {outcome.generation!r}: "
                    f"{type(exc).__name__}: {exc}. The copy is done; do not repeat it. Resolve "
                    f"whatever refused the write and re-run, which will refuse the populated "
                    f"destination — clear it with `manicule reset-index` first if you do."
                )
                raise VectorMigrationError(msg) from exc
        return outcome

    async def _retarget_index_state(self, source: InspectableVectorStore) -> None:
        """Point ``index_state.vector_table`` at a space the destination can resolve.

        A ``reembed-…`` pointer names a *directory* under the embedded store's root, and the
        destination has no such thing — it holds one space per fingerprint and no generations
        at all. Left alone the pointer survives the move and goes on naming a directory the
        configured backend has never heard of, which is the state
        :meth:`_reset_embedded_storage` already refuses with "the corpus was moved between
        backends with a rebuild still pending".

        It is not merely cosmetic. ``manicule doctor`` reads this column to say which space a
        corpus is served from, the backup manifest records it, and the next ingest would
        silently correct it — so between the migration and that ingest every one of those
        reports the wrong thing with no indication that it is wrong.

        The published root needs no update: ``legacy`` already resolves to ``chunks__<fp8>``,
        which is what the destination calls its space too.
        """
        from sqlalchemy import update  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.vector_schema import space_name  # noqa: PLC0415

        fingerprint = await source.fingerprint()
        if fingerprint is None:  # pragma: no cover - the copy established it
            return
        space = space_name(fingerprint)
        async with self._runtime.require_engine().begin() as connection:
            result = await connection.execute(
                update(models.IndexState)
                .where(models.IndexState.workspace_id == self._runtime.workspace)
                .values(vector_table=space)
            )
        if result.rowcount != 1:
            # Checked rather than assumed, because an `UPDATE` matching nothing is not an error
            # to SQL and this is the last step of an operation that has already moved a corpus.
            # The preflight refuses the reachable cause; reaching it here means the row went
            # away underneath a guarded migration, which is worth saying out loud rather than
            # reporting as a completed move.
            msg = (
                f"the vectors were copied and the index-state pointer was not moved: the "
                f"update matched {result.rowcount} row(s) for workspace "
                f"{self._runtime.workspace!r} rather than one. The destination holds the "
                f"corpus; the relational authority still names the source."
            )
            raise VectorMigrationError(msg)

    async def _embedded_source(self) -> tuple[LanceVectorStore, str, Path]:
        """Open the live embedded generation read-only, and say which one it is."""
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.vector_paths import (  # noqa: PLC0415
            generation_directory,
            published_generation_key,
        )
        from manicule.storage.vectors import LanceVectorStore  # noqa: PLC0415

        root = await self._runtime.vector_directory()
        async with self._runtime.require_engine().connect() as connection:
            pointer = (
                await connection.execute(
                    select(models.IndexState.vector_table).where(
                        models.IndexState.workspace_id == self._runtime.workspace
                    )
                )
            ).scalar_one_or_none()
        generation = published_generation_key(pointer)
        directory = generation_directory(root, generation)
        if not await asyncio.to_thread(directory.exists):
            msg = (
                f"there is no embedded vector index at {directory} to migrate. Either this "
                f"workspace has never been indexed, or its derived index was reset — in both "
                f"cases there are no vectors to carry and `manicule index` builds them "
                f"directly into the configured store."
            )
            raise ConfigError(msg)
        # Opened rather than merely constructed, and `open_existing` rather than `ensure_ready`:
        # preparing would create an empty table beside a directory that was supposed to already
        # hold the corpus, so a migration run against the wrong path would report having
        # faithfully moved nothing instead of saying the path was wrong.
        store = LanceVectorStore(directory)
        try:
            await store.open_existing()
        except BaseException:
            # `open_existing` holds the connection before it validates what is behind it, so a
            # directory with no fingerprint metadata, a missing table or a contradictory record
            # raises with the handle already open. This runs before the caller's `finally`, so
            # without this the refusal leaks a LanceDB connection — and an unclosed one becomes
            # a `ResourceWarning` attributed to whatever is running when the collector next
            # fires, which under `filterwarnings = ["error"]` fails an unrelated test.
            await store.teardown()
            raise
        return store, generation, directory

    async def _refuse_migration_in_flight(self) -> None:
        """Refuse while an unpublished generation still expects its lineage columns."""
        from sqlalchemy import func, select  # noqa: PLC0415

        from manicule.core.rebuild import RebuildState  # noqa: PLC0415
        from manicule.ingest.reembed import ReembedState  # noqa: PLC0415
        from manicule.storage import models  # noqa: PLC0415

        workspace = self._runtime.workspace
        settled_rebuilds = (RebuildState.PUBLISHED, RebuildState.FAILED, RebuildState.CANCELED)
        settled_reembeds = (
            ReembedState.PUBLISHED,
            ReembedState.SUPERSEDED,
            ReembedState.FAILED,
        )
        async with self._runtime.require_engine().connect() as connection:
            rebuilds = (
                await connection.execute(
                    select(func.count())
                    .select_from(models.DerivedGeneration)
                    .where(
                        models.DerivedGeneration.workspace_id == workspace,
                        models.DerivedGeneration.state.not_in(settled_rebuilds),
                    )
                )
            ).scalar_one()
            reembeds = (
                await connection.execute(
                    select(func.count())
                    .select_from(models.ReembedRunRecord)
                    .where(
                        models.ReembedRunRecord.workspace_id == workspace,
                        models.ReembedRunRecord.state.not_in(
                            [state.value for state in settled_reembeds]
                        ),
                    )
                )
            ).scalar_one()
        if not rebuilds and not reembeds:
            return
        pending = ", ".join(
            part
            for part in (
                f"{rebuilds} rebuild(s)" if rebuilds else "",
                f"{reembeds} re-embed(s)" if reembeds else "",
            )
            if part
        )
        msg = (
            f"this workspace has {pending} still in flight, so nothing was copied. An "
            f"unpublished generation's vectors carry replay lineage in columns a Qdrant "
            f"payload has no field for, and moving them now would drop the provenance a "
            f"resumed replay reads without anything noticing. Finish it, or abandon it, and "
            f"run this again."
        )
        raise VectorMigrationError(msg)

    async def plan_reset_derived(self) -> LifecyclePlan:
        return await self._source_lifecycle(await self._runtime.documents()).plan_reset_derived()

    async def reset_derived(self) -> LifecycleOutcome:
        from manicule.core.source_lifecycle import (  # noqa: PLC0415
            LifecycleOperation,
            LifecycleOutcome,
        )

        lifecycle = self._source_lifecycle(await self._runtime.documents())
        async with self._runtime.derived_mutation_guard("reset"):
            outcome = await self._reset_derived_joined(lifecycle)
        return LifecycleOutcome(
            operation=LifecycleOperation.RESET_DERIVED,
            removed_items=outcome.chunks,
            snapshot_items=outcome.snapshots_retained,
            documents_retired=outcome.documents,
            chunks_removed=outcome.chunks,
            memberships_removed=outcome.memberships,
            vector_rows_removed=outcome.vector_rows,
            publications_removed=outcome.publications,
            generations_terminalized=outcome.generations_terminalized,
            vector_store_removed=outcome.vector_store_removed,
            fingerprints_cleared=outcome.fingerprints_cleared,
            runtime_cache_invalidated=outcome.runtime_cache_invalidated,
        )

    async def plan_derived_generation_cleanup(self) -> LifecyclePlan:
        return await self._source_lifecycle(
            await self._runtime.documents()
        ).plan_derived_generation_cleanup()

    async def cleanup_derived_generations(self) -> LifecycleOutcome:
        async with self._runtime.derived_mutation_guard("generation_cleanup"):
            return await self._cleanup_derived_generations_guarded()

    async def _cleanup_derived_generations_guarded(
        self, *, retire_publications: bool = True
    ) -> LifecycleOutcome:
        """Retire what obsolete generations left behind, physically and then relationally.

        The capability is required at the row that needs it rather than before the walk, and
        the distinction is not pedantic: an installation that has never run an offline rebuild
        has no obsolete generation at all, so a check made up front refused the operation — and
        every derived reset that calls it — over work that did not exist. Same shape as the bind
        policy that used to refuse commands which never bind (#375).

        ``retire_publications`` is false on the one path where the rows are about to go anyway:
        a reset on a backend whose whole storage is being discarded. Deleting each publication
        first would be requests made to a collection that is about to stop existing, and would
        put a capability requirement in front of a reset that does not need one.
        """
        from manicule.core.protocols import PublicationBoundVectorStore  # noqa: PLC0415

        lifecycle = self._source_lifecycle(await self._runtime.documents())
        vectors = await self._runtime.vectors()
        removed = 0
        released = 0
        async for page in lifecycle.obsolete_generation_publications():
            for generation in page:
                publication_ids = {
                    publication_id
                    for publication_id in (
                        generation.vector_publication_id,
                        generation.replay_target_publication_id,
                    )
                    if publication_id is not None
                }
                if publication_ids and retire_publications:
                    if not isinstance(vectors, PublicationBoundVectorStore):
                        raise ManiculeError(self._unbound_publication_refusal())
                    for publication_id in publication_ids:
                        await vectors.delete_bound_publication(
                            generation.expected_vector_table,
                            publication_id,
                        )
                count, bytes_ = await lifecycle.cleanup_obsolete_generation(
                    generation.generation_id
                )
                removed += count
                released += bytes_
        from manicule.core.source_lifecycle import (  # noqa: PLC0415
            LifecycleOperation,
            LifecycleOutcome,
        )

        return LifecycleOutcome(
            operation=LifecycleOperation.CLEANUP_DERIVED_GENERATIONS,
            removed_items=removed,
            released_bytes=released,
        )

    def _unbound_publication_refusal(self) -> str:
        """Why a named publication cannot be retired here, and what an operator can do instead."""
        return (
            f"retiring the vector publications an obsolete generation left behind needs a "
            f"backend that can delete a publication by name, and storage.vector_db is "
            f"{self._runtime.settings.storage.vector_db!r}, which groups no rows it can name. "
            f"Generations are written by an offline rebuild, which this backend refuses, so "
            f"reaching this means the corpus was moved between backends with a rebuild still "
            f"pending. Reset the derived index instead: a backend that can discard its own "
            f"storage takes these rows with it, and one that cannot leaves this ledger "
            f"standing rather than deleting the record of rows it could not remove."
        )

    def _reset_row_deletion(
        self, vectors: VectorStore, bound: PublicationBoundVectorStore | None
    ) -> Callable[[str | None, Sequence[str]], Awaitable[int]]:
        """How this backend deletes a tombstoned row, resolved before anything is retired.

        Up front rather than at the first page, deliberately. Retiring relational visibility and
        *then* discovering there is no way to remove the rows it named would leave an emptied
        catalog in front of a full vector store, which is worse than either the reset that was
        asked for or the refusal that could have been given instead.

        The bound handle names the generation it believes it is deleting from and answers with
        the rows it actually removed. Every other backend is asked through the narrow surface a
        vector sweep uses — deletion by physical row id, which reports nothing — so what it
        contributes is the number of rows it was asked to retire. Worth stating rather than
        hiding: a row the store had already lost is counted by one and not by the other, which
        makes ``vector_rows_removed`` an accounting figure and never a census.
        """
        from manicule.ingest.sweeps import VectorSweepTarget  # noqa: PLC0415

        if bound is not None:
            return bound.delete_bound_chunks
        if not isinstance(vectors, VectorSweepTarget):
            raise ManiculeError(
                f"a derived reset has to delete this workspace's vector rows, and the store "
                f"configured as {self._runtime.settings.storage.vector_db!r} offers no deletion "
                f"by row id. Every backend manicule ships does; one that does not cannot have "
                f"its derived index reset at all, and should implement delete_chunks."
            )
        sweep = vectors

        async def swept(vector_table: str | None, vector_ids: Sequence[str]) -> int:
            """The generation is not named, because a store with one row per chunk has none."""
            del vector_table
            await sweep.delete_chunks(list(vector_ids))
            return len(vector_ids)

        return swept

    async def _reset_embedded_storage(
        self,
        vectors: PublicationBoundVectorStore,
        lifecycle: SqliteDocStore,
        directory: Path,
        prepared: ResetPreparation,
    ) -> tuple[bool, int]:
        """Remove what the built-in backend keeps on disk, once exact row cleanup has settled.

        Reached only once ``storage.vector_db`` has been shown to name the embedded backend,
        which is what licenses the two things here that no protocol describes: a shadow
        generation tree laid out by :class:`~manicule.storage.reembed.LanceShadowGenerations`,
        and a directory this runtime owns rather than storage a store owns. The imports sit
        inside that branch for the same reason — on a CPU without AVX2, importing LanceDB to
        find out it is not configured is ``SIGILL`` (``tests/test_import_boundary.py``).

        The shared upgrade-era root is the one directory a reset may not remove: other
        workspaces still index into it, so their rows would go with this one's. Returns whether
        physical storage was removed, and the unowned upgrade-era tombstones that removal made
        it safe to forget.
        """
        from manicule.storage.reembed import (  # noqa: PLC0415
            LanceShadowGenerations,
            SqliteReembedStore,
        )
        from manicule.storage.vectors import reset_vector_directory  # noqa: PLC0415

        authority = SqliteReembedStore(self._runtime.require_engine(), self._runtime.workspace)
        shadows = LanceShadowGenerations(directory, authority)
        for run_id in await lifecycle.reset_reembed_run_ids():
            await shadows.cleanup_terminal(run_id)
        legacy_root = prepared.vector_namespace == "legacy"
        if legacy_root and await lifecycle.other_legacy_vector_consumers():
            return False, 0
        await vectors.teardown()
        removed = await reset_vector_directory(directory, legacy_root=legacy_root)
        unowned = await lifecycle.clear_unowned_legacy_tombstones() if legacy_root else 0
        return removed, unowned

    @staticmethod
    def _resettable_vectors(vectors: VectorStore) -> ResettableVectorStore | None:
        """The handle, when this backend can be asked to drop what surrounds its rows.

        Resolved once and consulted for two decisions, which is why it is one function:
        whether the obsolete-generation cleanup may leave a publication to the discard, and
        whether the discard happens at all. Answering those two differently is exactly how a
        ledger row naming a publication that survives comes to be deleted.
        """
        from manicule.core.protocols import ResettableVectorStore  # noqa: PLC0415

        return vectors if isinstance(vectors, ResettableVectorStore) else None

    async def _discard_vector_storage(self, vectors: ResettableVectorStore | None) -> bool:
        """Ask a backend that is not the embedded one to drop what this workspace holds.

        The rows themselves are already gone — the tombstone sweep above is backend-agnostic.
        What this reaches is everything a tombstone cannot name, and on a server backend the
        recorded fingerprint is the part that matters: left standing, it refuses the next ingest
        under a different model against an index the reset has emptied.

        A store offering no such capability is not refused. Its rows have been deleted and the
        reset reports ``vector_store_removed`` false, which is the truth rather than a silence.
        """
        if vectors is None:
            return False
        return await vectors.reset_storage()

    async def _reset_derived_joined(self, lifecycle: SqliteDocStore) -> ResetOutcome:
        """Commit visibility first, then join owned physical cleanup through cancellation."""
        import asyncio  # noqa: PLC0415 - only this lifecycle boundary owns a task

        async def settle():  # noqa: ANN202
            from manicule.app.ports import ResetOutcome  # noqa: PLC0415
            from manicule.storage.vector_paths import generation_pin  # noqa: PLC0415

            directory = await self._runtime.vector_directory()
            async with generation_pin(directory, exclusive=True):
                bound = await _publication_bound_vectors(self._runtime)
                vectors = await self._runtime.vectors()
                resettable = self._resettable_vectors(vectors)
                retire = self._reset_row_deletion(vectors, bound)
                prepared = await lifecycle.prepare_reset_derived()
                vector_rows = 0
                while tombstones := await lifecycle.reset_vector_tombstones():
                    grouped: dict[str | None, list[str]] = {}
                    for tombstone in tombstones:
                        grouped.setdefault(tombstone.vector_table, []).append(tombstone.vector_id)
                    for vector_table, vector_ids in grouped.items():
                        vector_rows += await retire(vector_table, vector_ids)
                        await lifecycle.clear_tombstones(vector_ids)
                # When a backend can neither retire a publication by name nor be asked to
                # discard the storage it lives in, the generation's ledger row is the last
                # thing that knows those rows exist, so it stays. A reset removes what it
                # can and reports what it removed; deleting the record of what it could not
                # remove is the one thing it must not do.
                publications = 0
                if bound is not None or resettable is not None:
                    publications = (
                        await self._cleanup_derived_generations_guarded(
                            retire_publications=bound is not None
                        )
                    ).removed_items
                await lifecycle.retire_reset_pointer()
                if bound is not None:
                    physical_removed, unowned = await self._reset_embedded_storage(
                        bound, lifecycle, directory, prepared
                    )
                    vector_rows += unowned
                else:
                    physical_removed = await self._discard_vector_storage(resettable)
                fingerprints = await lifecycle.finish_reset_identity()
                await self._runtime.invalidate_derived_runtime()
                return ResetOutcome(
                    documents=prepared.documents,
                    chunks=prepared.chunks,
                    memberships=prepared.memberships,
                    vector_rows=vector_rows,
                    publications=publications,
                    generations_terminalized=prepared.generations_terminalized,
                    snapshots_retained=prepared.snapshots,
                    vector_store_removed=physical_removed,
                    fingerprints_cleared=fingerprints,
                    runtime_cache_invalidated=True,
                )

        work = asyncio.create_task(settle(), name="lifecycle:reset-derived")
        interrupted = False
        while True:
            try:
                result = await asyncio.shield(work)
            except asyncio.CancelledError:
                if work.cancelled():
                    raise
                interrupted = True
                current = asyncio.current_task()
                if current is not None:
                    current.uncancel()
            else:
                if interrupted:
                    raise asyncio.CancelledError
                return result

    async def plan_source_history_release(self, cutoff: datetime) -> LifecyclePlan:
        return await self._source_lifecycle(
            await self._runtime.documents()
        ).plan_source_history_release(cutoff)

    async def release_source_history(self, cutoff: datetime) -> LifecycleOutcome:
        return await self._source_lifecycle(await self._runtime.documents()).release_source_history(
            cutoff
        )

    async def plan_snapshot_deletion(self, run_id: str) -> LifecyclePlan:
        return await self._source_lifecycle(await self._runtime.documents()).plan_snapshot_deletion(
            run_id
        )

    async def delete_snapshot(self, run_id: str, *, confirmation: str) -> LifecycleOutcome:
        return await self._source_lifecycle(await self._runtime.documents()).delete_snapshot(
            run_id, confirmation=confirmation
        )

    @staticmethod
    def _source_lifecycle(store: DocumentSurface) -> SqliteDocStore:
        from manicule.storage.docstore import SqliteDocStore  # noqa: PLC0415

        if not isinstance(store, SqliteDocStore):
            raise ManiculeError(
                "source lifecycle operations require the built-in workspace-scoped SQLite store"
            )
        return store

    async def export_corpus(
        self, target: Path, *, allow_insecure_target: bool = False
    ) -> tuple[int, int]:
        """Write retained bytes and metadata, and nothing derived from them."""
        from manicule.core.retrieval import Filter  # noqa: PLC0415

        store = await self._runtime.documents()
        blobs = await self._runtime.blobs()
        await asyncio.to_thread(
            _prepare_archive_dir, target, allow_insecure_target=allow_insecure_target
        )
        selector = Filter(workspace_ids=frozenset({self._runtime.workspace}))
        sensitive = await store.marked_sensitive_sources() | self._runtime.sensitive_instances()
        entries: list[ArchiveEntry] = []
        written = 0
        offset = 0
        while True:
            page = await store.list_documents(selector, limit=200, offset=offset)
            if not page:
                break
            offset += len(page)
            for document in page:
                if document.original_ref is None:
                    continue
                data = await blobs.get(document.original_ref)
                if data is None:
                    continue
                blob_path = target / "blobs" / document.original_ref
                await asyncio.to_thread(_write_private, blob_path, data)
                written += len(data)
                entries.append(
                    ArchiveEntry(
                        source=document.source,
                        source_id=document.source_id,
                        uri=document.uri,
                        title=document.title,
                        media_type=document.media_type,
                        version_token=document.version_token,
                        blob=f"blobs/{document.original_ref}",
                        sensitive=document.source in sensitive,
                    )
                )
        manifest = ArchiveManifest(
            version=ARCHIVE_VERSION,
            workspace=self._runtime.workspace,
            documents=tuple(entries),
        )
        await asyncio.to_thread(
            _write_private,
            target / ARCHIVE_MANIFEST,
            manifest.model_dump_json(indent=2).encode("utf-8"),
        )
        return len(entries), written

    async def workspaces(self) -> Sequence[tuple[str, str, str]]:
        from sqlalchemy import select  # noqa: PLC0415

        from manicule.storage import models  # noqa: PLC0415
        from manicule.storage.engine import session_factory  # noqa: PLC0415

        await self._runtime.documents()
        sessions = session_factory(self._runtime.require_engine())
        async with sessions() as session:
            rows = (
                await session.execute(
                    select(models.Workspace.id, models.Workspace.name, models.Workspace.mode)
                )
            ).all()
        return [(str(row[0]), str(row[1]), str(row[2])) for row in rows]


def _key_summary(
    row: object,
    *,
    role: str | None = None,
    user_email: str | None = None,
    user_name: str | None = None,
) -> ApiKeySummary:
    """One key's record, without anything that could be used as one.

    Args:
        role: Overrides the stored ``role`` column. :meth:`_Keys.verify` passes the *effective*
            role — capped by the owner's current membership — while every other caller lets the
            key's own stored role stand: the record a listing shows is what was granted, not
            what one particular caller's membership currently permits.
    """
    expires = getattr(row, "expires_at", None)
    allowed_ips: object = getattr(row, "allowed_ips", None)
    allowed_ips_tuple: tuple[str, ...] = (
        tuple(str(entry) for entry in cast("list[object]", allowed_ips))
        if isinstance(allowed_ips, list)
        else ()
    )
    return ApiKeySummary(
        id=str(getattr(row, "id", "")),
        name=str(getattr(row, "name", "")),
        prefix=str(getattr(row, "key_prefix", "")),
        role=role if role is not None else str(getattr(row, "role", "")),
        workspace=str(getattr(row, "workspace_id", "")),
        created_at=_isoformat(getattr(row, "created_at", None)),
        expires_at=_isoformat(expires) or None,
        revoked=getattr(row, "revoked_at", None) is not None,
        user_id=getattr(row, "user_id", None),
        user_email=user_email,
        user_name=user_name,
        allowed_ips=allowed_ips_tuple,
        rate_limit=getattr(row, "rate_limit", None),
    )


def _digest(secret: str) -> str:
    """The SHA-256 of a presented secret, which is the only form of one the database holds."""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def _user_summary(user: object, membership: object, *, sessions: int | None = None) -> UserSummary:
    """One person as a member of one workspace, read off the two rows that say so."""
    return UserSummary(
        id=str(getattr(user, "id", "")),
        provider=str(getattr(user, "provider", "")),
        email=str(getattr(user, "email", None) or ""),
        name=str(getattr(user, "name", None) or ""),
        role=str(getattr(membership, "role", "")),
        workspace=str(getattr(membership, "workspace_id", "")),
        disabled=getattr(membership, "disabled_at", None) is not None,
        created_at=_isoformat(getattr(membership, "created_at", None)),
        last_login_at=_isoformat(getattr(user, "last_login_at", None)),
        has_password=getattr(user, "password_hash", None) is not None,
        sessions=sessions,
    )


def _alert_row(row: object) -> Mapping[str, object]:
    """One alert row as a plain mapping, the shape :class:`Telemetry` rows already use."""
    details: object = getattr(row, "details", None)
    details_dict: dict[str, object] = (
        cast("dict[str, object]", details) if isinstance(details, dict) else {}
    )
    return {
        "id": getattr(row, "id", ""),
        "kind": getattr(row, "kind", ""),
        "subject": getattr(row, "subject", ""),
        "details": details_dict,
        "created_at": _isoformat(getattr(row, "created_at", None)),
        "acknowledged_at": _isoformat(getattr(row, "acknowledged_at", None)) or None,
        "acknowledged_by": getattr(row, "acknowledged_by", None),
    }


def _isoformat(value: object) -> str:
    return value.isoformat() if isinstance(value, datetime) else ""


def _length(value: object) -> int:
    """How many entries a JSON column holds, tolerating one that holds something else.

    The column is typed ``JsonValue``, so a row written before this table was used — or by
    hand — can legitimately hold a scalar. ``len`` on that is a ``TypeError`` from inside a
    listing, which is a worse outcome than reporting zero for a row that recorded no chunks.
    """
    return len(cast("list[object]", value)) if isinstance(value, list) else 0


def _prepare_archive_dir(target: Path, *, allow_insecure_target: bool = False) -> None:
    """Create the archive directory and its blob shard. Blocking, so it runs off the loop.

    The mode is the same question ``backup`` answers, so it is answered by the same function
    rather than by a second one that would drift: an archive is every retained source byte
    this workspace holds, and this one is written *to be carried somewhere*.
    """
    from manicule.storage.engine import secure_output_dir  # noqa: PLC0415 - a storage extra

    secure_output_dir(target, operation="export", allow_insecure=allow_insecure_target)
    (target / "blobs").mkdir(mode=0o700, exist_ok=True)


def _write_private(path: Path, data: bytes) -> None:
    """Write ``data``, readable by nobody but the owner, at no point wider.

    ``Path.write_bytes`` creates at the process ``umask``, which is commonly ``0644``. Inside
    an archive directory that is ``0700`` nobody else can reach the file — but an archive
    exists to be carried, and a file copied out of that directory takes its own mode with it,
    not the directory's. The same reasoning put the backup snapshot at ``0600``.

    The mode is passed to :func:`os.open` *and* applied to the descriptor, because the first
    is honored only when the call creates the file — the trap this whole family of bugs is
    made of — and a re-export over yesterday's archive would otherwise keep yesterday's mode.
    Doing it through the descriptor means there is no window in which the path exists at a
    wider mode, which matters when ``--allow-insecure-target`` made the directory reachable.
    """
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        if os.name == "posix":
            os.fchmod(handle.fileno(), 0o600)
        handle.write(data)


def _read_blob(path: Path) -> bytes | None:
    """One archived blob, or ``None`` when the archive does not contain it.

    ``None`` rather than an exception: an archive missing one document's bytes is a partial
    archive to report on, not a reason to abandon the other nine hundred.
    """
    if not path.is_file():
        return None
    return path.read_bytes()


def _open_archive(path: Path) -> tuple[Path, ArchiveManifest]:
    """Locate an archive's manifest — a directory, or the manifest itself — and read it."""
    manifest_path = path / ARCHIVE_MANIFEST if path.is_dir() else path
    return manifest_path, _read_archive(manifest_path)


def _read_archive(manifest_path: Path) -> ArchiveManifest:
    """Read an export manifest, refusing one this build cannot read.

    A newer archive is refused by version rather than parsed optimistically. Importing a
    layout this build does not understand would silently drop whatever it did not recognize,
    and a partial corpus that reports a clean import is the failure worth preventing.

    Raises:
        PolicyError: The file is not a manifest, or declares a version this build does not
            read.
    """
    if not manifest_path.is_file():
        msg = f"{manifest_path} is not an export manifest"
        raise PolicyError(msg)
    try:
        manifest = ArchiveManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        msg = f"{manifest_path} is not an export manifest this build can read: {exc}"
        raise PolicyError(msg) from exc
    if manifest.version != ARCHIVE_VERSION:
        msg = (
            f"{manifest_path} declares archive version {manifest.version}, and this build "
            f"reads version {ARCHIVE_VERSION}. Import it with the manicule that wrote it."
        )
        raise PolicyError(msg)
    return manifest


_STATE_NAMES: Mapping[HealthState, CheckState] = {
    HealthState.OK: "ok",
    HealthState.DEGRADED: "degraded",
    HealthState.FAILING: "failing",
}
"""A component's health, in the vocabulary the surfaces report.

Two names for three states rather than one shared enum, because the surfaces also report
``unknown`` — a check that could not run — and no component ever says that about itself.
"""


def _state_name(state: HealthState) -> CheckState:
    return _STATE_NAMES[state]


__all__ = [
    "ARCHIVE_MANIFEST",
    "ARCHIVE_VERSION",
    "ArchiveEntry",
    "ArchiveManifest",
    "AssemblyError",
    "Runtime",
]
