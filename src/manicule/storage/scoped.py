"""The workspace boundary, in one place, for every relational surface that carries it.

:class:`SqliteDocStore` implements six protocols — documents and chunks, collections, tags,
versions, the trash, chunk relations — and every one of them is scoped to a single workspace
in exactly the same way: **the handle carries the workspace and no method takes one.** A query
cannot forget a parameter it was never given.

That shared state and the guards that use it live here rather than in the module that happens
to have needed them first. The alternative is five copies of a tenancy check, and a boundary
enforced in five places is a boundary enforced in whichever of them somebody remembered.
"""

from __future__ import annotations

import threading
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import CompoundSelect, Delete, Insert, Select, Table, Update, event, select, text
from sqlalchemy.sql.expression import UnaryExpression
from sqlalchemy.sql.operators import custom_op

from manicule.core.errors import ManiculeError, UnknownEntityError
from manicule.storage import models
from manicule.storage.engine import session_factory

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy import ColumnElement, Connection, Engine
    from sqlalchemy.engine.interfaces import ExecutionContext
    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
    from sqlalchemy.orm import InstrumentedAttribute
    from sqlalchemy.pool import ConnectionPoolEntry

    from manicule.core.retrieval import Filter

DEFAULT_WORKSPACE = "default"
"""Personal mode has one workspace and never says so out loud.

The workspace is bound to the store handle rather than passed per call, so a query cannot
forget it. Team mode supplies a real id; personal mode gets this one, and the isolation
predicate is identical either way — which means the path that enforces tenancy is exercised
by every test rather than only by the team-mode ones.
"""


class CrossWorkspaceCollisionError(ManiculeError):
    """A document id was offered to a workspace that does not own it.

    **This should be unreachable.** :func:`manicule.core.ids.document_id` takes the workspace
    as the first component of its digest, so two tenants indexing the same upstream source
    derive different ids by construction. What remains is a caller that built an id some other
    way, or a workspace mismatch between the handle and the document it was handed.

    Kept as a guard rather than deleted, because the failure it catches is silent: an id
    computed without the workspace lands on another tenant's row, overwriting content its
    author cannot read while its own document appears to vanish. An assertion that cannot fire
    costs one comparison per write; the same bug without it costs a tenant's data.
    """


NON_CORPUS_TABLES: frozenset[str] = frozenset(
    {
        models.QueryLog.__tablename__,
        models.AuditLog.__tablename__,
        models.SecurityAlert.__tablename__,
        models.Conversation.__tablename__,
        models.Message.__tablename__,
        models.User.__tablename__,
        models.WorkspaceMember.__tablename__,
        models.AuthSession.__tablename__,
        models.ApiKey.__tablename__,
        models.ReaderGroup.__tablename__,
        models.ReaderGroupMember.__tablename__,
        models.VectorReuseLedger.__tablename__,
    }
)
"""Tables no query reads, whose writes therefore cannot change what a query returns.

A record of who asked what, and of who is allowed to ask: the query log, the audit trail and
its alerts, conversations and their turns, and the people, memberships, sessions and keys that
identify a caller — reader groups and who is in them among them. Who is in a group decides
which reader set a caller holds, and the reader set is part of every query's filter and so of
every cache key: a membership change reaches the cache through the key, not this counter. A
*grant* is the other kind of write, because it changes what one reader set may read, so
``source_reader_grants`` is not here and counts. And one operator's tally: the count of
vectors a workspace copied from another instead of embedding (``docs/storage.md`` §6.2.6),
written beside an ingest whose own corpus writes already count. Most of them are written
*because* somebody searched, asked or signed in, which is exactly why a commit to one of them
must not move the generation counter — the search that wrote it would invalidate its own cached
ranking, and the next identical search would miss.

**An exemption list, not a list of tables that count.** A table missing from here — including
one added next year — counts, and the cost is a cold cache. A list of tables that count would
fail the other way: the table nobody added would serve rankings computed over a corpus that no
longer exists. The test suite holds three facts about this set that it depends on: no trigger
fires on any of these tables, a foreign-key action that starts here lands only here, and the
retrieval path reads none of them.
"""

_WROTE = "manicule.storage.scoped.wrote"
"""The per-transaction mark, in the pooled connection's ``info``, that a statement counted."""

_LANDING = "manicule.storage.scoped.landing"
"""The mark that a counted commit has been announced and has not yet been seen to land."""


class _CommitCounter:
    """Counts committed transactions on an engine that wrote anything a query could read.

    The invalidation signal behind the L1 query cache (``docs/retrieval.md`` §10.3), and it
    counts *commits* rather than calls to the write methods someone remembered to instrument.
    That is the same reasoning that puts FTS5 synchronization in triggers rather than in
    application code, and the same reasoning that puts the tenancy guards in this module: a
    per-method bump covers only the write paths its author enumerated, and the one nobody
    enumerated is the one that serves a stale ranking.

    **Each statement is classified as it is sent, and the commit decides.** A transaction that
    sent even one statement :func:`_cannot_change_a_ranking` cannot vouch for bumps the counter
    when it commits; one that sent only reads and writes to :data:`NON_CORPUS_TABLES` does not.
    The mark is set *before* the statement runs, so a statement that fails part-way has already
    counted, and it is cleared on commit and on rollback, so a transaction that was rolled back
    does not bump. A mark that outlives its transaction some other way can only make the next
    commit on that connection bump when it need not have.

    Over-counting is the safe direction and is accepted. A commit that could not have changed a
    result — a watermark, a connector's run metadata, a raw ``text()`` insert into the query
    log — still bumps the counter and costs at most a cold cache. Under-counting would serve a
    ranking computed over a corpus that no longer exists.

    **A counted commit moves the counter twice: when it is announced, and once it has landed.**
    SQLAlchemy's ``commit`` event fires *before* the database commits, so a counter moved only
    there leaves a window in which a concurrent search reads the new value and the old rows, and
    caches a ranking of a corpus that is about to stop existing — under the key every later
    search will use, for as long as the cache keeps it. The second move happens when the
    connection is next seen after the commit returned: its next ``begin``, or its return to the
    pool. A ranking computed inside the window is keyed to the value in between, and that value
    is gone by the time anybody could be served it.

    One per engine, shared by every handle on it (:meth:`on`), so a statement is classified once
    however many workspaces' stores are open — and so two handles never race to consume the
    same transaction's mark.
    """

    def __init__(self) -> None:
        self._value = 0

    @classmethod
    def on(cls, engine: AsyncEngine) -> _CommitCounter:
        """The counter for ``engine``, listening from the first time anyone asks."""
        target = engine.sync_engine
        with _COUNTERS_LOCK:
            counter = _COUNTERS.get(target)
            if counter is None:
                counter = cls()
                event.listen(target, "before_cursor_execute", counter._executing, named=True)
                event.listen(target, "commit", counter._committed)
                event.listen(target, "rollback", counter._rolled_back)
                event.listen(target, "begin", counter._began)
                event.listen(target, "checkin", counter._checked_in)
                _COUNTERS[target] = counter
            return counter

    @staticmethod
    def _executing(conn: Connection, context: ExecutionContext | None, **_: object) -> None:
        if not _cannot_change_a_ranking(context):
            conn.info[_WROTE] = True

    def _committed(self, connection: Connection) -> None:
        info = _info(connection)
        if info is not None and info.pop(_WROTE, False):
            self._value += 1
            info[_LANDING] = True

    def _landed(self, info: dict[Any, Any]) -> None:
        """The commit announced on this connection has returned; move the counter again."""
        if info.pop(_LANDING, False):
            self._value += 1

    def _began(self, connection: Connection) -> None:
        info = _info(connection)
        if info is not None:
            self._landed(info)

    def _checked_in(self, _dbapi_connection: object, record: ConnectionPoolEntry) -> None:
        self._landed(record.info)

    @staticmethod
    def _rolled_back(connection: Connection) -> None:
        info = _info(connection)
        if info is not None:
            info.pop(_WROTE, None)

    @property
    def value(self) -> int:
        return self._value


def _info(connection: Connection) -> dict[Any, Any] | None:
    """The pooled connection's ``info``, or ``None`` for one that has been invalidated.

    An invalidated connection — a statement canceled under it, its driver gone — raises when
    asked for ``info``, and these listeners run inside SQLAlchemy's own commit and rollback. A
    listener that asked anyway would turn the ordinary unwinding of a canceled request into a
    ``PendingRollbackError`` raised from inside the rollback. Skipping it can only leave a mark
    behind, and a mark left behind costs one extra bump — the safe direction.
    """
    if connection.invalidated:
        return None
    return connection.info


_COUNTERS: weakref.WeakKeyDictionary[Engine, _CommitCounter] = weakref.WeakKeyDictionary()
_COUNTERS_LOCK = threading.Lock()


def _cannot_change_a_ranking(context: ExecutionContext | None) -> bool:
    """Whether a statement is one of the two kinds that provably cannot move a ranking.

    Only a statement SQLAlchemy built can be vouched for, because only then is its shape known
    rather than read out of a string: a ``SELECT`` or a set operation over them, which writes
    nothing; or an ``INSERT``, ``UPDATE`` or ``DELETE`` whose target is one of
    :data:`NON_CORPUS_TABLES`. Everything else counts — ``text()``, driver-level SQL, DDL,
    savepoints — whatever table it names, because a string that looks like an insert into the
    query log is not a proof that it is one, and a wrong guess here is the dangerous direction.
    """
    compiled = context.compiled if context is not None else None
    statement = compiled.statement if compiled is not None else None
    if isinstance(statement, Select | CompoundSelect):
        return True
    if isinstance(statement, Insert | Update | Delete):
        target = statement.table
        return (
            isinstance(target, Table) and target.schema is None and target.name in NON_CORPUS_TABLES
        )
    return False


def after_lookup[T](column: InstrumentedAttribute[T]) -> UnaryExpression[T]:
    """Keep a secondary condition from displacing a primary-key lookup in SQLite.

    Unary plus leaves the value intact but disqualifies the column as a seek key.
    Only use it for like-typed comparisons, since the expression loses affinity.
    """
    return UnaryExpression(
        column.__clause_element__(), operator=custom_op[T]("+"), type_=column.type
    )


class WorkspaceScoped:
    """Shared construction and tenancy guards for the SQLite store's several surfaces.

    Not a protocol and not part of any public contract — it is the piece of implementation the
    protocol implementations have in common. Each mixin inherits it, so the concrete store has
    one ``__init__``, one session factory and one workspace however many protocols it satisfies.
    """

    def __init__(
        self,
        engine: AsyncEngine,
        *,
        workspace_id: str = DEFAULT_WORKSPACE,
        sessions: async_sessionmaker[AsyncSession] | None = None,
        data_dir: Path | None = None,
        max_journal_records: int = 1_000_000,
        max_journal_metadata_bytes: int = 1024 * 1024 * 1024,
        max_acquired_blob_backlog_bytes: int = 20 * 1024 * 1024 * 1024,
        min_disk_headroom_bytes: int = 2 * 1024 * 1024 * 1024,
    ) -> None:
        self._engine = engine
        self._workspace_id = workspace_id
        self._sessions = sessions or session_factory(engine)
        self._generation = _CommitCounter.on(engine)
        self._max_journal_records = max_journal_records
        self._max_journal_metadata_bytes = max_journal_metadata_bytes
        self._max_acquired_blob_backlog_bytes = max_acquired_blob_backlog_bytes
        database = engine.url.database
        if data_dir is not None:
            self._storage_root = data_dir
        elif database is None or database in {"", ":memory:"}:
            self._storage_root = None
        else:
            self._storage_root = Path(database).parent
        self._min_disk_headroom_bytes = min_disk_headroom_bytes

    @property
    def workspace_id(self) -> str:
        return self._workspace_id

    @property
    def engine(self) -> AsyncEngine:
        """The engine this handle reads and writes through.

        Public because a process's composition root needs it and building a second one would
        be worse: two engines on the same file are two connection pools, two sets of pragmas
        and — for the migration that has to run before any query — two opinions about whether
        it already has. Migrations, backups and the sibling stores on this database all take
        the engine from whoever opened it.
        """
        return self._engine

    @property
    def sessions(self) -> async_sessionmaker[AsyncSession]:
        """The shared session factory for storage-owned cross-table migrations."""
        return self._sessions

    @property
    def generation(self) -> int:
        """Bumped by every committed transaction on this store's engine that could move a ranking.

        Satisfies :class:`~manicule.core.retrieval.SupportsGeneration`, which is what lets the
        retrieval layer cache a ranking and know when to stop trusting it. It counts commits on
        the *engine*, so a write through any other handle on the same database — another
        workspace's store, an ingest run, a repair verb, a collection being renamed — moves this
        one too. That is deliberate: this counter's job is to be impossible to bypass, not to be
        minimal. The one thing it leaves out is a commit that wrote only to
        :data:`NON_CORPUS_TABLES` — a search's own query-log row, an answer's turn — because a
        counter moved by the record of a search is a cache the next identical search misses.

        Here rather than on the document store for the same reason everything else in this class
        is: six protocols share one handle, and several of them write. A counter attached to one
        surface would miss the commits of the other five.
        """
        return self._generation.value

    async def ensure_workspace(self) -> None:
        """Create this store's workspace row if it is absent. Idempotent."""
        async with self._sessions.begin() as session:
            existing = await session.scalar(
                select(models.Workspace.id).where(models.Workspace.id == self._workspace_id)
            )
            if existing is None:
                # Name only columns that have existed since the workspace table was introduced.
                # Migration contract tests deliberately exercise this helper at older revisions;
                # newer fence columns take their server defaults after the schema reaches head.
                await session.execute(
                    text(
                        "INSERT INTO workspaces(id, name, mode, settings, created_at) "
                        "VALUES (:workspace_id, :name, 'personal', '{}', datetime('now'))"
                    ),
                    {"workspace_id": self._workspace_id, "name": self._workspace_id},
                )

    # --- tenancy guards ---------------------------------------------------------------------

    def _live_document_conditions(self, scope: Filter | None) -> list[ColumnElement[bool]]:
        """One document predicate for listing, dense prefiltering and glossary lookup."""
        conditions: list[ColumnElement[bool]] = [
            models.Document.workspace_id == self._workspace_id,
            models.Document.deleted_at.is_(None),
        ]
        if scope is None:
            return conditions
        if scope.sources:
            source = models.Document.source
            column = after_lookup(source) if scope.document_ids else source
            conditions.append(column.in_(scope.sources))
        if scope.document_ids:
            conditions.append(models.Document.id.in_(scope.document_ids))
        if scope.media_types:
            conditions.append(models.Document.media_type.in_(scope.media_types))
        if scope.updated_after is not None:
            conditions.append(models.Document.updated_at > scope.updated_after)
        if scope.updated_before is not None:
            conditions.append(models.Document.updated_at < scope.updated_before)
        if scope.readers is not None:
            # ReadersMixin itself depends on WorkspaceScoped.
            from manicule.storage.readers import readable  # noqa: PLC0415

            conditions.append(readable(scope.readers))
        return conditions

    def _require_honorable(
        self,
        filter: Filter | None,  # noqa: A002
        honored: frozenset[str],
        operation: str,
    ) -> None:
        """Refuse a filter this query cannot apply in full.

        Two refusals, and the order matters only in that both must happen before the
        statement is built.

        **A workspace this handle does not serve.** A subset check, because
        :attr:`~manicule.core.retrieval.Filter.workspace_ids` is set-valued: cross-workspace
        search is N scoped handles fanned out and merged (``docs/retrieval.md`` §3.2), so this
        handle only ever sees its own workspace. A filter naming another one is a caller who
        believes they are querying somewhere else, and answering the question they did not ask
        is the shape a cross-tenant leak takes.

        **A field this query has no column for.** Silently dropping it returns rows the filter
        was written to exclude — a listing or a search that still looks like it worked. The
        same rule as :func:`~manicule.storage.vectors.predicate_for`, applied here so that
        "a store honors the whole filter or refuses" holds for both halves of storage.

        Raises:
            CrossWorkspaceCollisionError: The filter names another workspace.
            ValueError: The filter sets a field this query cannot apply.
        """
        if filter is None:
            return

        outside = sorted(filter.workspace_ids - {self._workspace_id})
        if outside:
            named = ", ".join(repr(name) for name in outside)
            msg = (
                f"filter names workspace(s) {named} but this store serves "
                f"{self._workspace_id!r}. Cross-workspace search is one store per workspace, "
                f"merged — open a store for each."
            )
            raise CrossWorkspaceCollisionError(msg)

        unhonored = sorted(filter.restricting_fields - honored)
        if unhonored:
            msg = (
                f"this store cannot {operation} by {', '.join(unhonored)}. Resolve those "
                f"fields into document_ids first; applying the rest and ignoring them would "
                f"return rows the filter was written to exclude."
            )
            raise ValueError(msg)

    # --- row lookups ------------------------------------------------------------------------

    async def _live_document(
        self, session: AsyncSession, document_id: str
    ) -> models.Document | None:
        row = await session.get(models.Document, document_id)
        if row is None or row.workspace_id != self._workspace_id or row.deleted_at is not None:
            return None
        return row

    async def _any_document(
        self, session: AsyncSession, document_id: str
    ) -> models.Document | None:
        """A document in this workspace whether or not it is in the trash.

        The trash surface and the version history both have to see deleted rows — that is what
        they are for — so they cannot go through :meth:`_live_document`, which exists to keep
        a soft-deleted document out of everything else.
        """
        row = await session.get(models.Document, document_id)
        if row is None or row.workspace_id != self._workspace_id:
            return None
        return row

    async def _require_live_documents(
        self, session: AsyncSession, document_ids: Sequence[str]
    ) -> list[str]:
        """The ids, having checked every one of them is a live document in this workspace.

        **All or nothing.** A membership write that skipped the ids it could not see would
        report "added forty" having added thirty-nine, and the one it dropped is the one that
        mattered — a typo, or a document id from another tenant. Refusing the batch is the only
        outcome a caller can act on.

        Raises:
            UnknownEntityError: Naming the ids this handle cannot see, without saying which of
                them exist elsewhere.
        """
        wanted = list(dict.fromkeys(document_ids))
        if not wanted:
            return []
        found = set(
            (
                await session.execute(
                    select(models.Document.id).where(
                        models.Document.id.in_(wanted),
                        models.Document.workspace_id == self._workspace_id,
                        models.Document.deleted_at.is_(None),
                    )
                )
            )
            .scalars()
            .all()
        )
        missing = [document_id for document_id in wanted if document_id not in found]
        if missing:
            named = ", ".join(repr(document_id) for document_id in missing)
            msg = (
                f"no live document {named} in workspace {self._workspace_id!r}. Nothing was "
                f"written: a partially applied membership change reports a success it did not "
                f"have."
            )
            raise UnknownEntityError(msg)
        return wanted


__all__ = [
    "DEFAULT_WORKSPACE",
    "NON_CORPUS_TABLES",
    "CrossWorkspaceCollisionError",
    "WorkspaceScoped",
    "after_lookup",
]
