# Storage & data model

Design for the metadata store, the vector store, the lexical index and the retained
source bytes. Ticket [#2](https://github.com/mgd43b/manicule/issues/2).

The store choice is settled in `PLAN.md` §2 and `docs/contracts.md` §4 — **SQLite plus
LanceDB, and therefore FTS5 for BM25**. That reasoning is not repeated here. This document
starts one level below it: given those three stores, what the schema is, which store owns
what, and what happens when they disagree.

> **Prior art.** OpenDocuments is referenced in clearly-marked callouts like this one where
> the comparison carries design information. Everything outside these callouts stands on
> its own.

---

## 1. The whole design in four sentences

**SQLite is authoritative. The vector index and FTS5 are derived indexes. The blob store is
immutable. Nothing is ever deleted from a derived store synchronously.**

The vector index is LanceDB by default and Qdrant when `storage.vector_db` says so (§6.7).
Which one it is changes where the derived side *lives* and nothing about its standing: both
are rebuildable from `chunks.embed_text`, and every invariant below is stated about the
derived store rather than about an engine.

Every decision below follows from those four. They matter because two stores with no shared
transaction *will* diverge on a crash, and there are only two possible recovery stories:
reconcile two peers, or rebuild the derived side. Reconciling peers requires a tie-breaker
that does not exist. Rebuilding does not. So one store is declared the truth and the others
are declared disposable, and the design spends its effort making "rebuild the derived side"
cheap rather than making divergence impossible.

### The blast-radius ladder

Every repair path lands on one of four rungs. The storage layer's whole job is to keep
failures on the lowest rung that is correct.

| Rung | Rebuild | Cost | Needs |
|---|---|---|---|
| 1 | FTS5 index | seconds | `chunks` table |
| 2 | Vectors | minutes–hours | `chunks.embed_text` |
| 3 | Chunks | minutes | retained original bytes |
| 4 | Documents | hours, rate-limited, **may fail** | the upstream source |

Rung 4 is the only one that can fail for reasons outside the machine: the page was deleted,
the token expired, the API is down, the content changed. It is also the only rung whose
result is not reproducible. Retained original bytes (§7) exist to make rung 4 unreachable
for anything except genuinely new content — which is what `original_ref` in
`docs/contracts.md` §2 is for.

---

## 2. Layout on disk

```
<data_dir>/
  manicule.lock            exclusive; one instance per directory
  backup.lock              advisory; a backup holds it exclusively, a pass that removes data shared
  manicule.db              SQLite — the authority
  manicule.db-wal
  manicule.db-shm
  vectors/                 LanceDB — derived; absent under storage.vector_db = "qdrant"
    workspaces/<sha256>/   opaque, stable workspace namespace
      chunks__<fp8>.lance/ vector table, name carries the fingerprint hash
      _manicule_meta.lance/ one row: the workspace fingerprint
      generations/         workspace-owned replacement generations
  blobs/                   immutable, content-addressed
    sha256/ab/cd/abcd…     retained original bytes
```

`manicule.lock` is held for the process lifetime of whichever process is writing. The recovery
sweep, the tombstone sweep and the blob GC all assume a single writer, and WAL permits several —
so the assumption is enforced rather than hoped for ([`ingest.md`](ingest.md) §6.5). Read-only
commands take nothing and run beside a writer; [`ingest.md`](ingest.md) §8.6 is the
classification, and §8.5 is the guarantee about concurrent writers that does not depend on any
of it. The file is a note carrying the holder's process id — deleting it releases nothing, and
§6.5 says why.

`backup.lock` is a second, separate `flock`, and it is the one that matters while a server is
up. `manicule.lock` is held exclusively for a writer's whole life, so it cannot also be what a
backup waits on. `backup.lock` is taken **exclusively by `create_backup` for the length of the
snapshot** and **shared, without waiting, by each pass that removes data** — the scheduled vector
sweep (which purges soft-deleted documents and then collects unreferenced blobs) and any other
pass that takes `Runtime.maintenance_window()`. It is a file in the data directory and not a
lock in memory because `backup` runs in the command line's own process and the sweep in the
server's. §9.1 is the procedure it serves.

`<data_dir>` resolution and precedence belong to config
([#1](https://github.com/mgd43b/manicule/issues/1)). The only requirement storage places on
it: **all three live under one root**, because a backup is a snapshot of that root and a
restore is a replacement of it. Splitting the vector store onto a different volume is a
supported deployment, but it makes the backup procedure in §9 the operator's problem rather
than manicule's, and `doctor` says so.

`storage.vector_db = "qdrant"` is the same split taken to its limit: the vector index is not on
a volume at all, and `vectors/` is never created. The authority and the retained bytes still
live under this root and are still what a backup is protecting; §6.7 and §9.4 say what changes
for the leg that does not.

---

## 3. SQLite: conventions before tables

These apply to every table and are not repeated per-column.

### 3.1 Connection setup

```python
@event.listens_for(engine.sync_engine, "connect")
def _configure(dbapi_conn, _):
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA journal_mode = WAL")
    cur.execute("PRAGMA foreign_keys = ON")
    cur.execute("PRAGMA busy_timeout = 5000")
    cur.execute("PRAGMA synchronous = NORMAL")
    cur.execute("PRAGMA wal_autocheckpoint = 1000")
    cur.execute("PRAGMA mmap_size = 268435456")
    cur.execute("PRAGMA temp_store = MEMORY")
    cur.close()
```

The last two are read throughput and change no result. The pool holds up to fifteen
connections and each has its own 2 MB page cache, so every connection read hot index and FTS
pages through the VFS again. A 256 MB memory map is shared through the operating system's page
cache, so it helps every connection without multiplying memory by the pool size the way a larger
`cache_size` would; `temp_store` keeps sorts and `DISTINCT` in memory rather than spilling to
temp files. A memory map is unsafe on network storage, and so is WAL, which this database
already requires.

**`foreign_keys` is per-connection and defaults to OFF.** This is the single most common way
a SQLite schema full of `REFERENCES` clauses turns out to enforce nothing: the pragma is set
once at startup, the pool opens a second connection under load, and every write on that
connection skips referential integrity silently. Setting it in a `connect` event listener is
the only placement that covers every connection the pool will ever open. A test asserts
`PRAGMA foreign_keys` returns `1` on a freshly-checked-out connection.

`busy_timeout` matters because `aiosqlite` runs each connection on its own thread, so
"async SQLAlchemy" does not serialize writers for you. Without it, concurrent ingest and a
web request produce `SQLITE_BUSY` immediately rather than after a wait. WAL permits many
readers with one writer; manicule keeps a single write path and lets readers run concurrently.

**Opening a connection is one step, and a canceled caller cannot split it.** Opening one is
several awaits: `aiosqlite` starting a thread that creates the `sqlite3` handle, then every
`connect` listener — the one above, and SQLAlchemy's own, which register SQL functions and, on
an engine's first connection, inspect the database. A cancellation that landed in any of them
stranded the connection. Canceled inside `aiosqlite`, the connection stopped its thread without
closing the handle that thread had just opened; canceled inside a listener, SQLAlchemy dropped
a pool entry it had not finished building, with the connection in it. Either way nothing held
it, so neither the session nor the engine's disposal could close it, and it surfaced later as a
`ResourceWarning` from the garbage collector. Callers are canceled as a matter of course — a
reader who goes away, a request past its deadline, an answer that ends before its citation
checks (`generation.md` §3.7) — so this was a leaked handle per canceled request, from any read.

So `create_engine` builds the pool that SQLAlchemy would choose for a file database, with one
difference: a new entry is built — the driver's connect and every `connect` listener — in a task
and greenlet of its own. A caller canceled meanwhile waits for it to finish opening, closes it,
and then raises the cancellation; to the pool this is a connection attempt that raised, so its
accounting is untouched. The wait is the time the open was taking anyway. The other way a
connection opens is an entry already in the pool reopening: a statement canceled mid-flight
makes SQLAlchemy close its connection and return the entry empty, and the entry reconnects on
its next checkout. A listener interrupted there is already SQLAlchemy's to close, because the
entry holds the connection by then, but a handle `aiosqlite` never handed over is not; a
`do_connect` listener opens the driver connection the same way for that path too. Once a
connection is in the pool, cancellation is safe: SQLAlchemy invalidates and closes a
connection whose statement was canceled.

Blob filenames are content addresses, while compression is a property of their stored
representation. Concurrent writers publish with an atomic no-clobber hard link and then read the
winning representation before recording its descriptor. This remains coherent across processes:
every contender fsyncs the destination directory before its SQLite write, and all contenders
derive the same compression and stored-size fields from the one immutable file.
Shard creation follows the same rule even when another process wins `mkdir`: the losing process
still syncs the parent, certifying a peer's new name before relying on it. Temporary blob and
acquisition files are created exclusively with mode `0600`, before any source bytes or metadata
are written; privacy never depends on a later `chmod` surviving a crash.

**Minimum SQLite 3.35**, checked at startup and reported by `doctor`, along with a probe that
actually creates a temporary FTS5 table. Python's `sqlite3` links against whatever the
platform provides, and a build without FTS5 fails at the first query rather than at install.

### 3.2 Identifiers

- **Entity IDs are `uuid4` in canonical dashed form, stored as `TEXT`.** Opaque, safe in a
  URL, no coordination.
- **`chunks.id` is content-derived**, from `manicule.core.ids.chunk_id` — a length-prefixed
  blake2b digest over `document_id`, `position` and `text`.

  A chunk's identity is its content-in-context, so **editing one paragraph of a document
  leaves every other chunk's id unchanged** — their vectors survive the re-parse and only the
  edited chunk is re-embedded. It also makes a stale citation *dangle* rather than silently
  re-point: if the text a citation named no longer exists, its id no longer exists either.
  That is the rule `docs/contracts.md` §1 states for anchors — a location is correct, or it
  is absent.

  **`position` is part of the digest, and the trade that makes is worth stating.** An earlier
  draft of this document derived the id from content alone and disambiguated byte-identical
  chunks with a `:n` suffix. The shipped scheme is simpler and has no suffix, because
  position already separates duplicates — but it moves the churn rather than removing it:

  | | id includes `position` (shipped) | content-only with a `:n` suffix (rejected) |
  |---|---|---|
  | Edit one paragraph in place | only that chunk changes id | only that chunk changes id |
  | **Insert** a paragraph | every later chunk changes id | unaffected |
  | Delete one of several byte-identical chunks | unaffected | the survivors renumber |

  So an insertion re-embeds the tail of the document. That is the cost, it is real, and it is
  paid on a re-parse rather than on a query. It was accepted because the failure runs in the
  conservative direction in both schemes — a needless re-embed and a dangling citation, never
  a citation silently re-pointed at different text — and because a positional digest has no
  enumeration step, so there is no case where an id depends on how many *other* chunks
  happen to share its content.

  > **Prior art.** OpenDocuments builds chunk IDs as `${documentId}_chunk_${i}` and then
  > parses them back out with `/^(.+)_chunk_(\d+)$/` to find neighbors, and deletes FTS rows
  > with `LIKE 'docid_chunk_%'`. Position is load-bearing inside the identifier, so
  > re-chunking a document silently re-points every stored citation at different text, and
  > any document ID containing `_chunk_` breaks the parse.

- **`chunks` additionally has `seq INTEGER PRIMARY KEY`** — a rowid alias, required as the
  `content_rowid` for external-content FTS5 (§6.1). `chunks.id` carries a `UNIQUE` constraint.

### 3.3 Timestamps

**One writer, one format.** All timestamps are set in Python as timezone-aware UTC through a
`TypeDecorator`; **no column has a `server_default` of `datetime('now')`.**

```python
class UtcDateTime(TypeDecorator[datetime]):
    impl, cache_ok = DateTime, True

    def process_bind_param(self, value, dialect):
        if value is None: return None
        if value.tzinfo is None:
            raise ValueError("naive datetime rejected; pass an aware UTC value")
        return value.astimezone(UTC).replace(tzinfo=None)

    def process_result_value(self, value, dialect):
        return None if value is None else value.replace(tzinfo=UTC)
```

SQLite has no date type; a timestamp is text, and text sorts lexicographically. Two writers
means two formats in one column, and `ORDER BY created_at DESC` then returns an order that
is neither chronological nor stable.

> **Prior art.** OpenDocuments declares `created_at TEXT DEFAULT (datetime('now'))`, which
> yields `2026-08-10 12:00:00`, and *also* inserts `new Date().toISOString()`, which yields
> `2026-08-10T12:00:00.123Z`. Both land in the same column. Space is `0x20` and `T` is
> `0x54`, so every SQL-defaulted row sorts before every application-written row regardless
> of when either happened.

### 3.4 Typed columns

| Kind | Type | Note |
|---|---|---|
| JSON payloads | `JSON` | Validated by a Pydantic model wherever the shape is known |
| Booleans | `Boolean` | Not `INTEGER DEFAULT 0` |
| Closed value sets | `Enum(..., native_enum=False)` | Renders `VARCHAR` + `CHECK` |
| Timestamps | `UtcDateTime` | §3.3 |

Closed sets get a real `CHECK` constraint, not just a Python enum. A document whose `status`
is misspelled is invisible to retrieval — the join in §6.2 filters on `status = 'indexed'` —
and it fails silently, forever, for one document. A `CHECK` turns that into an error at the
write that caused it.

The cost is honest: SQLite cannot alter a constraint, so adding a status value means an
Alembic batch migration that rebuilds the table. `documents` is a per-document table, not a
per-chunk one, so the rebuild is affordable and the value set changes rarely.

**`STRICT` tables, rejected.** They would catch the same class of error more broadly, but
`STRICT` admits only `INT`/`INTEGER`/`REAL`/`TEXT`/`BLOB`/`ANY` as column types, which
collides with every `JSON`, `BOOLEAN` and `DATETIME` type name SQLAlchemy renders. Adopting
it means declaring every column as `TEXT` or `INTEGER` and moving all conversion into
`TypeDecorator`s. Revisit if the ORM grows a dialect flag for it.

### 3.5 Join tables are `WITHOUT ROWID`

`document_tags`, `collection_documents`, `chunk_relations`, `workspace_members` are pure
composite-key association tables with no rowid consumer. `WITHOUT ROWID` stores them in the
primary-key B-tree directly instead of maintaining a separate index over a rowid nothing
reads.

`chunks` is emphatically **not** `WITHOUT ROWID` — it needs its rowid for FTS5.

---

## 4. The tables

The authoritative SQLAlchemy model has **50 relational tables**. The 37 outside the durable
re-embedding snapshot set are `acquisition_records`, `acquisition_runs`, `api_keys`, `audit_logs`,
`auth_sessions`, `blob_backlog_members`, `blob_backlog_totals`, `blobs`, `acquisition_markers`, `chunk_relations`, `chunks`,
`collection_documents`, `collections`, `connectors`, `conversations`, `document_tags`,
`document_versions`, `documents`, `glossary_aliases`, `glossary_entries`, `index_state`,
`messages`, `plugins`, `query_logs`, `reader_group_members`, `reader_groups`,
`reconciliation_candidates`,
`reconciliation_inventory_items`, `reconciliation_runs`, `security_alerts`,
`source_dependencies`, `source_reader_grants`, `tags`, `users`, `vector_tombstones`,
`workspace_members` and
`workspaces`. Seven more make a re-embedding run
durable without changing live reads until publication: `corpus_revision`,
`reembed_corpus_snapshots`, `reembed_snapshot_documents`, `reembed_snapshot_chunks`,
`reembed_runs`, `reembed_shadow_generations` and `reembed_publication_receipts`.
Three more stage an offline relational rebuild beside the live corpus: `derived_generations`,
`derived_generation_snapshots` and `derived_generation_items`. The association binds one shadow
generation to every promoted connector scope in deterministic order, so a workspace rechunk is
resumable while publication remains one atomic corpus transition.
Two content-addressed acquisition ledgers keep exact global backlog admission constant-time:
`acquisition_blob_backlog` stores unfinished-record refcounts by hash, and
`acquisition_backlog_capacity` stores their deduplicated byte total. A third pair, `blob_backlog_totals`
and `blob_backlog_members`, holds the exact size of the retained blobs nothing has published yet,
and which blobs it counts, which blob admission reads (§7).
Three more carry team mode ([#13](https://github.com/mgd43b/manicule/issues/13)): `users`,
`auth_sessions` and `security_alerts` (§4.8). One more, `vector_reuse_ledger`, is the operator's
count of vectors each workspace copied from another instead of embedding them (§6.2.6).
`alembic_version` and the FTS5 virtual/shadow tables also exist and are managed, not modeled or
included in the 50.

### 4.1 The pre-#187 additions

These thirteen supporting tables sit outside durable re-embedding. Each has a job the earlier
proposal could not do.

| Table | Why it must exist |
|---|---|
| `chunks` | Chunks carry an `Anchor`, and anchors are the type `docs/contracts.md` §1 calls the most important in the system and locks once ingest runs. Storing them only inside a columnar vector store's JSON blob puts the system's most valuable data in its most disposable store. A real table also gives `chunk_relations` something to point a foreign key at, and gives rung 2 of the ladder somewhere to read `embed_text` from. |
| `blobs` | Content-addressed retained source bytes with media type, size and compression, plus a target for `documents.original_ref` to reference. §7. |
| `index_state` | One row per workspace recording its fingerprints, vector namespace and live derived-index name. §6.3. |
| `vector_tombstones` | Workspace- and physical-binding-qualified chunk IDs deleted from SQLite whose vectors have not yet been swept from the vector store. §8.2. |
| `acquisition_runs` | Durable connector-run lifecycle, base and candidate watermarks, generation-fenced lease, completion markers, predecessor/successor fence lineage, typed inventory recovery, and bounded acquired/reused/reconciled-deletion counters. It separates discovering source coverage from publishing derived content. |
| `acquisition_records` | One idempotent source identity per run, with the validated fetched envelope, acquisition/indexing state and retained-blob reference. Acquired and indexing states require the blob; the acquired transition also stores the fetched URI, media type, encoding, metadata, byte length and content hash atomically. Unchanged remains a distinct terminal provenance state. A discovery record is acknowledged only after this row commits. |
| `acquisition_markers` | Indexed inventory of filesystem recovery markers. It blocks history cleanup until marker ownership is reconciled and contributes blob hashes to GC without a directory-wide scan. |
| `reconciliation_runs` | Durable full-inventory lifecycle and scope binding for explicit deletion reconciliation, separate from ordinary incremental acquisition. |
| `reconciliation_inventory_items` | Bounded, deduplicated source identities for one completed reconciliation inventory. |
| `reconciliation_candidates` | Revision-fenced deletion proposals whose later confirmation cannot act on a document observed since proposal. |
| `source_dependencies` | Reverse include edges keyed by workspace, connector, parent document and target source id. The target intentionally has no document foreign key, so an edge survives its target's soft deletion until the parent successfully republishes without it. The target index makes direct and transitive parent invalidation bounded and deterministic. |
| `glossary_entries` | Definitions detected in document chunks, with their display form, expansion, location and confidence. The document/chunk foreign keys keep citations authoritative. |
| `glossary_aliases` | Normalized alternate lookup keys for glossary entries. A composite key prevents duplicate aliases and cascading deletion keeps them tied to their definition. |

> **Prior art.** OpenDocuments has no `chunks` table. Chunk text lives in LanceDB *and*
> again in `chunks_fts` — two copies, neither authoritative — and everything else about a
> chunk lives in a `metadata_json` string column inside LanceDB. The consequences are
> visible in its own code: a BM25 hit has to round-trip through the vector store
> (`vectorDb.getByIds`) just to hydrate metadata the lexical leg never needed;
> `chunk_relations` has no foreign keys because there is no table to point at, so orphan
> cleanup is a `LIKE` over string-formatted IDs; and `document_versions.snapshot_chunk_ids`
> is a JSON array of IDs that nothing can validate.

**The alternative, recorded.** An earlier proposal put chunk metadata in LanceDB, as the prior
art does. It is fewer moving parts and one less place for ingest to write. Rejected because it
puts anchors — locked, irreplaceable, and the product — in the store designed to be thrown away
and rebuilt, and because it makes the lexical leg depend on the vector store for data the vector
store has no reason to hold.

### 4.1.1 The seven durable re-embedding tables

| Table | Durable responsibility |
|---|---|
| `corpus_revision` | Monotonic installation-wide corpus revision used to bind a snapshot and publication CAS to the exact authoritative corpus. |
| `reembed_corpus_snapshots` | Immutable snapshot header, live publication identity and complete document/chunk inventory digests. |
| `reembed_snapshot_documents` | Durable document rows in a snapshot, keyset-readable without connector or parser calls. |
| `reembed_snapshot_chunks` | Durable chunk rows and their physical vector/publication identity, keyset-readable for bounded rebuilds. |
| `reembed_runs` | Workspace-owned plan, resumable checkpoint, fenced lease and aggregate-safe progress. |
| `reembed_shadow_generations` | Named non-live generation identity, lifecycle and validation seal. |
| `reembed_publication_receipts` | Atomic, idempotent publication winner so a crash after the live-pointer CAS cannot reverse the outcome. |

### 4.2 `documents`

```python
class Document(Base):
    __tablename__ = "documents"

    id:            Mapped[str]  = mapped_column(Text, primary_key=True)
    workspace_id:  Mapped[str]  = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    connector_id:  Mapped[str]  = mapped_column(ForeignKey("connectors.id", ondelete="RESTRICT"))

    source:        Mapped[str]  = mapped_column(Text)          # "team-handbook" — the instance
    source_id:     Mapped[str]  = mapped_column(Text)          # connector-stable identity
    uri:           Mapped[str]  = mapped_column(Text)          # citable location; mutable
    title:         Mapped[str]  = mapped_column(Text)
    media_type:    Mapped[str | None]
    size_bytes:    Mapped[int | None]

    content_hash:  Mapped[str | None]                          # sha256 of fetched bytes
    version_token: Mapped[str | None]                          # opaque, connector-defined
    original_ref:  Mapped[str | None] = mapped_column(ForeignKey("blobs.hash", ondelete="RESTRICT"))
    original_omitted_reason: Mapped[str | None]

    container_id:  Mapped[str | None] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    container_depth: Mapped[int] = mapped_column(default=0)

    status:        Mapped[DocumentStatus]
    error_message: Mapped[str | None]
    parser:        Mapped[str | None]
    parse_duration_ms: Mapped[int | None]

    parse_fp:      Mapped[str | None]                          # canonical, §6.4
    chunk_fp:      Mapped[str | None]                          # short hash, §6.4
    embed_fp:      Mapped[str | None]
    glossary_fp:   Mapped[str | None]                          # canonical, §6.4
    relation_fp:   Mapped[str | None]                          # canonical, §6.4

    metadata_:     Mapped[dict] = mapped_column("metadata", JSON, default=dict)
    created_at:    Mapped[datetime]
    updated_at:    Mapped[datetime]
    indexed_at:    Mapped[datetime | None]
    deleted_at:    Mapped[datetime | None]
```

**Identity is `(workspace_id, source, source_id)`, and the workspace is part of the id
itself.** `manicule.core.ids.document_id` takes all three, so two workspaces indexing the same
upstream source derive different ids rather than colliding on one row. This has to be settled
before anything is indexed: `chunk_id` derives from `document_id`, so changing the scheme later
re-derives every chunk id, which invalidates every vector and forces a full re-embed — the
same "settle it before you index" class as vector dimensionality and chunk size.

The cost is real and small. The same source synced into two workspaces produces two documents,
two chunk sets and two sets of vectors, which is what isolation *means*. It does not duplicate
the corpus: retained bytes are content-addressed (§7), so both workspaces reference one blob.
The partial unique index below is then a second line of defense rather than the mechanism.

**`source` is the configured instance, not the connector type.** `[connectors.team-handbook]`
stores `source = "team-handbook"`; the `confluence-snapshot` implementation it names is not
recorded here at all, because two sources are entitled to share one. The column was called
`source_type` once (§13) and the rename to `source` did not revisit what it holds, which is how
the two came to be one thing. They cannot be: `source_id` for a mirrored wiki page is the page
id, so two instances mirroring two deployments both hold a page `1001`, and a `source` naming
the implementation makes those one row on the index below — the second sync overwriting the
first with nothing raised. It is the workspace argument to `document_id` one level down, and it
fails the same way.

**`source_id` is the other half of it.** Document identity must be whatever the
connector can *promise* is stable, and a URI is not that. A URI is display data — the string
a citation points at, chosen for a human to read — and nothing obliges a source to keep it
fixed. Identity has to be the handle the source itself uses.

Every connector already has one, and it is visible in how each one is addressed rather than
in how it is displayed. `docs/connectors/confluence.md` fetches by page ID
(`GET /wiki/api/v2/pages/{id}`, §4) and tracks change by `version.number` per page ID (§2);
its citation template (§8) is `…/pages/{pageId}/{slug}`, where the ID and the trailing
human-readable component are separate fields — the API is keyed on one of them. For the local
filesystem connector (`PLAN.md` §6) the case needs no citation at all: a file that is moved or
renamed is the same file, and watch mode will report exactly that.

Keying identity on the URI instead means any source that re-mints a URI for an unchanged
document creates a second row, while the first keeps serving stale content forever, invisible
to reconciliation because the connector never reports it again. Keying on `source_id` costs
nothing and cannot fail that way. `uri` remains, because a citation needs somewhere to point.

> **Not established here.** An earlier draft claimed the `{slug}` component of a Confluence
> URL is title-derived and changes on rename. Nothing in `docs/connectors/confluence.md`
> supports that, and it is not verified against Atlassian's documentation, so it has been
> removed rather than softened. The design deliberately does not depend on it: if slugs turn
> out to be perfectly stable, keying on `source_id` is still correct for every other source,
> and still free.

```python
Index("uq_documents_identity", "workspace_id", "connector_id", "source_id",
      unique=True, sqlite_where=text("deleted_at IS NULL"))
```

A **partial** unique index, because a soft-deleted document must not block re-ingesting the
same source.

> **Prior art.** The equivalent index is `(workspace_id, source_path)` and is not unique.
> Two live rows for the same source are representable, and the lookup takes the first row
> returned — so a duplicate ingest silently splits a document in two and half the citations
> point at the stale half.

**`connector_id` is `NOT NULL`.** Everything arrives through a connector, including the
local filesystem and web upload, which are connectors in `PLAN.md` §6. That removes a
nullable foreign key whose null state means "this document can never be reconciled again",
and it gives connector sync state exactly one home. Deleting a connector is a soft delete;
hard deletion is `RESTRICT` and requires its documents be dealt with first.

**`container_id` is a self-referential cascade**, for archive members. An archive member is
its own `Document` with a `zip:<container>!/<inner/path>` URI, and deleting the container
must delete its members. That is a foreign key, so it is a column — it cannot be a key
inside `metadata`, and `chunk_relations` is the wrong table because this relates documents,
not chunks. `container_depth` records what the expansion decided; the bound on it is enforced
during expansion (`parsing.md` §9.2) and **deliberately not as a `CHECK`**. A `CHECK` cannot be
added to `documents` on SQLite without a batch rebuild, and a batch rebuild of this table fires
every `ON DELETE CASCADE` pointing at it and empties chunks, versions, tags, collection
membership and glossary entries while reporting success. A constraint bought at that price is
not worth what it guards, and the guard it duplicates already runs.

The foreign key itself has the same origin and one visible consequence. SQLite cannot ALTER a
constraint onto an existing table, so it is declared inline in `ADD COLUMN`, which the engine
does accept — `PRAGMA foreign_key_list` reports it with `ON DELETE CASCADE` and enforces it. What
that costs is the constraint's *name* on reflection, because SQLAlchemy recovers foreign-key
names by parsing the table-constraint spelling out of the stored DDL and a column-level
`REFERENCES` has none. So this one constraint is excluded from the schema comparison
(`manicule.storage.autogen.UNREFLECTABLE_FOREIGN_KEYS`) and the cascade is held honest by a test
that deletes a container and looks for its members instead.

**Re-deriving a container's members is a reconcile, not a delete-then-insert.**
`docs/parsing.md` re-derives every member when a container's bytes change, on the grounds
that matching old members to new ones is guesswork. That is right at the parse stage and
does *not* have to reach storage as a wholesale replacement — because the inner path is a
stable key. A member's `source_id` is its `zip:…!/inner/path` string, so storage reconciles
the derived set against the stored one exactly as `Connector.reconcile` does for a source:
members present in both are **upserted by `source_id`**, members no longer present are
soft-deleted. No content matching and no heuristics.

This matters because delete-then-insert would mint new `documents.id` values for every
member, discarding their `document_versions` history and dangling every citation into the
archive — including members whose bytes did not change. Under reconcile, an unchanged
member keeps its ID, keeps its history, and its unchanged `content_hash` lets ingest skip
re-parsing and re-embedding it entirely.

**`status`** is a `CHECK`-constrained enum owned by
[#1](https://github.com/mgd43b/manicule/issues/1). Storage requires only that it includes
the terminal no-content states — `no_extractable_text`, `failed`,
`unsupported_media_type`, `container` — because **a document with zero chunks is a normal,
valid, round-trippable row**, not an error. This is a second reason there is no
`chunk_count` column: `0` cannot distinguish "not indexed yet" from "nothing to index", and
`status` can.

**No `chunk_count`.** It is derivable with an index, and as a stored counter it is a
divergence source that is load-bearing exactly when it is wrong — the natural use is
"delete chunks above the previous count", which leaks stale rows the moment the counter
drifts. Stale-chunk deletion is `DELETE FROM chunks WHERE document_id = ? AND id NOT IN (…)`,
which needs no counter and is correct even after a crash.

Indexes: `(workspace_id, status)`, `(workspace_id, uri)`,
`(workspace_id, source)` (`ix_documents_workspace_id_source`, which answers whether a source still
has a row in any state, soft-deleted and purged included; `uq_documents_identity` is partial on
`deleted_at IS NULL` and cannot), `(content_hash)`,
`(workspace_id, deleted_at) WHERE deleted_at IS NOT NULL` (the trash view; live-row queries
fold `deleted_at IS NULL` into the partial indexes above), `(connector_id)`,
`(container_id)`, `(parse_fp)`, `(chunk_fp)`, `(embed_fp)`, `(glossary_fp)`, `(relation_fp)`, and
`(original_ref)` (`ix_documents_original_ref`, probed by the triggers that keep the unpublished-blob
total of §7, and by the garbage-collection query; `document_versions` has the same index).

### 4.2.1 Authoritative source metadata, and why it is not a column

A locally mirrored page may be stored as `123456.html`. Generic filesystem ingestion then cites
the filename and a `file://` URI — accurate about a file nobody else has, and silent about the
document. `manicule.core.provenance` closes that: a connector, or a sidecar manifest beside the
file, may supply the document's own title, canonical URI, immutable source identity, version,
created and modified times, content type and place in its source's hierarchy, alongside where the
local snapshot sits and when it was taken.

**Four connectors write one.** The sidecar and enriched-export paths read it from a manifest or
from the exported markup; the offline Confluence snapshot reads it from a page manifest; the live
Confluence connector reads it from the API responses that carried the body
([`connectors/confluence.md`](connectors/confluence.md) §2.2). A network fetch supplies only the
publication half — there is no local snapshot to describe, so `snapshot` is absent and
`retrieved_at` with it, which is the honest record rather than an incomplete one.

**A record whose fields came from more than one place is the failure this whole model exists to
prevent**, and it is worth stating as a rule rather than leaving to each connector: every field
is read from a source response or left empty. Filling `modified_at` from a filesystem timestamp,
an ingest clock or `indexed_at` produces a claim that reads as the publisher's and is not, and no
surface downstream can tell the difference.

**Both identities are kept and neither is representable as the other.** That is enforced by the
shape rather than by convention: `SourceMetadata` has nowhere to put a local path and
`LocalSnapshot` has nowhere to put a canonical URI, on the same principle as
`SharedCitationLabel` in §11 of [`surfaces.md`](surfaces.md) — a *different shape*, not the same
shape with fields blanked, because a field that does not exist cannot be filled in by a caller who
forgot which one they were holding.

**Where a citation reads it from is `documents.uri` and `documents.title`.** When a record
supplies them, the pipeline writes the canonical values into those two columns. Every citation
surface already reads them, so one write makes the command line, the MCP tool, the HTTP payload,
the browser page and the slot label the model itself is shown all correct at once — including a
surface added later that nobody remembers to teach. The local identity is not lost: `source_id` is
still the artifact the connector fetched by, `content_hash` still digests those bytes, and the
snapshot's location is in the record.

**The record itself lives in `documents.metadata`, under `source_provenance`. It is not a column,
and §6.4 is the reason.** What earns a column there is being *queried* — `parse_fp` has one
because change detection and `select_documents` have to ask about it per document. Nothing queries
this. It is read at citation time from a row that has already been loaded, so nine mostly-absent
columns would buy nothing that the JSON column does not already provide, and `metadata` is where
the existing per-document connector facts (`ancestors`, `parser_used`, `last_ingest_error`)
already live. It is read back through `Document.provenance`, which is the
`Chunk.lang` shape and has its reason: one copy of the fact, so the accessor and the stored value
cannot come to disagree.

**It is validated on every read, not only on write.** The record originates in a file inside the
corpus and then sits in a database, so "it was checked on the way in" is not a property of the
value being read now — a hand-edited row, a restored backup or a future bug in the write path all
produce bytes that never passed the check. An unusable record reads as *absent*, which degrades
that document's citation to its filename: exactly where it would have been with no manifest, and
one malformed row cannot break every listing that touches it.

**No citation metadata is copied onto a chunk.** A chunk resolves its citation through `document_id`, so for a
document of two hundred chunks that is one copy of the canonical title rather than two hundred.
What is genuinely chunk-level is already on the chunk: `heading_path` is where the *passage* sits
inside the document, and the record's `section_path` is where the *document* sits in its source.
The chunker joins the two into the breadcrumb an embedder reads and stores neither on the chunk
row.

**Three timestamps, three names, never folded together.** The record's `modified_at` is when the
document was edited at its source; its `retrieved_at` is when this copy was taken; `indexed_at` is
when manicule indexed it. They routinely differ by months, and collapsing any two produces a
corpus that looks freshly revised because somebody re-ran an import. `indexed_at` is read onto
`Document` but never written from it — `apply_document` stamps the column, on the same rule as
`parse_fp`.

**No migration.** Every one of these facts lands in a column or a JSON value that already exists.

### 4.3 `chunks`

```python
class Chunk(Base):
    __tablename__ = "chunks"

    seq:          Mapped[int] = mapped_column(Integer, primary_key=True)   # rowid alias
    id:           Mapped[str] = mapped_column(Text, unique=True)
    vector_id:    Mapped[str]                       # publication + id; cascade tombstone key
    document_id:  Mapped[str] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))

    text:         Mapped[str]                     # cited and shown
    embed_text:   Mapped[str]                     # exactly what the embedder saw
    heading_text: Mapped[str]                     # " > "-joined heading_path, indexed by FTS
    heading_path: Mapped[list[str]] = mapped_column(JSON)

    kind:         Mapped[BlockKind]               # prose|heading|table|code|list|panel|media
    lang:         Mapped[str | None]
    position:     Mapped[int]
    token_count:  Mapped[int]

    anchor:       Mapped[dict] = mapped_column(JSON)   # tagged union, contracts.md §1
    metadata_:    Mapped[dict] = mapped_column("metadata", JSON, default=dict)
    created_at:   Mapped[datetime]
```

**`embed_text` is stored, not recomputed.** It is derivable from the document's breadcrumb,
`heading_path` and `text` today, and that is exactly the problem: the derivation rule is code,
code changes, and a changed rule silently produces different vectors from the same chunks. The
fingerprint guard in §6.3 is only meaningful if the embedder's actual input is recoverable.
Storing it also puts rung 2 of the ladder entirely inside SQLite.

**`vector_id` makes cleanup a database invariant.** It is the exact physical Lance key for this
chunk's active publication. The delete trigger can therefore tombstone the right vector whether
the chunk is replaced directly or deleted by a document, container-member or workspace cascade;
it never has to reproduce the application hash in SQL. Migrated rows receive their legacy
logical `id`, which was also their physical vector key.

**`heading_text` alongside `heading_path` is a deliberate small redundancy.** FTS5 indexes a
string, and joining a JSON array of arbitrary length is not expressible in a SQLite generated
column. `heading_path` stays because `HeadingAnchor.path` is a list and a heading may itself
contain the separator. Both are written from one place, `rows.chunk_values`, which every path
that stores a chunk goes through, so they cannot drift.

**`anchor` is JSON holding the tagged union.** It is the one JSON column whose shape is
locked (`docs/contracts.md` §1), so it is validated by a Pydantic discriminated union on
both read and write, and a round-trip test on every parser is already an obligation.

Indexes: `(document_id, position)` unique, `(kind)`.

### 4.4 `chunk_relations`

Now that chunks are a table, both columns become real foreign keys with `ON DELETE CASCADE`,
and the `LIKE`-based orphan cleanup disappears entirely.

```python
source_chunk_id / target_chunk_id  → chunks.id, CASCADE
relation_type                       TEXT
PrimaryKeyConstraint(source, target, relation_type)
CheckConstraint("source_chunk_id <> target_chunk_id")
Index("ix_chunk_relations_target", "target_chunk_id")
```

The index on `target_chunk_id` is not redundant with the primary key. Lookups are
`WHERE source = ? OR target = ?`, and a composite key leading with `source` cannot serve the
second half of that predicate.

`relation_type` is plain `TEXT` with no `CHECK`, and the vocabulary is closed in
`manicule.core.organization.ChunkRelationType` instead: `parent`, `sibling`, `links_to` and
`mentions`. That is the right side of the trade §3.4 describes — a misspelled relation type
produces an edge no query asks for, which is visible, inert and reversible, while a database
constraint would make a plugin-defined relation a schema migration.

The last two arrive with the wikilink middleware and are two claims rather than one spelling of
the same claim: `links_to` is an author declaring a relationship — a link that is the content of
its line — and `mentions` is a reference inside a sentence. Ranking a corpus by one and by the
other gives different answers, and that difference is unrecoverable once the two are one type.

### 4.5 `blobs`

```python
hash: Mapped[str] = mapped_column(Text, primary_key=True)   # sha256 hex of original bytes
algo / media_type / size_bytes / stored_bytes / compression / created_at
```

`size_bytes` is the original; `stored_bytes` is what is on disk after compression. Both,
because "how much source am I holding" and "how much disk is this costing" are different
questions and `doctor` reports both.

### 4.6 `index_state`

One row per workspace, enforced by the primary key.

```python
workspace_id:      Mapped[str] = mapped_column(primary_key=True)
vector_namespace:  Mapped[str]                # "workspace" or upgraded "legacy"
vector_table:      Mapped[str]                # e.g. "chunks__7f3a91c2"
embed_fingerprint: Mapped[str] = mapped_column(Text)   # canonical bytes, verbatim
chunk_fingerprint: Mapped[str] = mapped_column(Text)
fts_tokenizer:     Mapped[str]                # "porter unicode61 remove_diacritics 2"
created_at / updated_at
```

**`vector_table` is a pointer, not a constant.** This is what makes the re-embed path in
§6.5 crash-safe: a new table is built alongside the old one and the pointer is moved in a
single SQLite transaction.

**The fingerprints are `Text` holding canonical bytes, not `JSON` holding a dict.** §6.3
compares them for byte equality, and a `JSON` column cannot support that: SQLAlchemy's default
serializer does not sort keys, so the stored bytes depend on the insertion order of the dict
that was passed in. Verified — the same fingerprint built in two field orders produces two
different stored values, which would either false-mismatch or silently rely on
re-canonicalizing at every read. Storing the canonical bytes makes the comparison literal.
SQLite's `json_extract` still works on that text, so `doctor`'s field-by-field diff loses
nothing.

**The canonical form, pinned.** One function produces fingerprint bytes and nothing else may:

```python
def canonical(fp: Mapping[str, object]) -> bytes:
    return json.dumps(fp, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")

fp8 = hashlib.sha256(canonical(fp)).hexdigest()[:8]   # the §6.5 table-name suffix
```

`sort_keys` makes it order-independent; `separators` pins whitespace rather than describing it;
`ensure_ascii` keeps the output pure ASCII so encoding and Unicode normalization never enter a
comparison; `allow_nan=False` rejects the two values that are not JSON.

**Fingerprint values are `str | int | bool | None`, or nested containers of those — never
floats**, enforced at construction. A float's text form depends on how it was computed:
`0.1 + 0.2` serializes as `0.30000000000000004` and `0.3` as `0.3`, so the same intended
setting arriving by two routes yields two different table names and a spurious refusal.
Anything fractional is carried as a string.

### 4.7 The other fourteen, and what changed

| Table | Kept as-is | Changed, and why |
|---|---|---|
| `workspaces` | `id`, `name UNIQUE`, `mode`, `settings JSON` | `mode` gets a `CHECK` (`personal`/`team`) |
| `workspace_members` | composite PK, `role` | **`api_key` column removed.** It held a raw, unhashed key — precisely what `api_keys.key_hash` exists to avoid. `api_keys` is the only key store. `role` gets a `CHECK` (`admin`/`member`/`viewer`). Team mode makes `user_id` a foreign key to `users` and adds `disabled_at`: a disabled membership is kept, not deleted, so the audit trail still names somebody and re-enabling restores the role (§4.8) |
| `connectors` | `type`, `config JSON`, `sync_interval_seconds`, `last_synced_at`, `status`, `error_message`, `deleted_at` | `config` validated by the connector's Pydantic schema, not stored blind. `UNIQUE (workspace_id, name) WHERE deleted_at IS NULL`. `watermark JSON` added — `Connector.discover` takes a watermark (`contracts.md` §3) and it has to persist somewhere; `last_synced_at` is a timestamp, and a watermark is not always a timestamp. `metadata JSON` added, matching `documents` — last-run counters live here ([`ingest.md`](ingest.md) §13.1), overwritten per run rather than accumulated, which is the right retention policy for a diagnostic. `sensitive_synced_at` added (nullable) — when a connector of a *sensitive* registered type first began syncing this source, set before the first document is written and never cleared. It is a column rather than a key in `metadata` because a refusal to serve unauthenticated rests on it and `metadata` is rewritten every run; it is not backfilled, and `NULL` means "never synced by a sensitive connector" (`surfaces.md` §6) |
| `tags` | `UNIQUE(workspace_id, name)`, `color` | `workspace_id NOT NULL` |
| `document_tags` | composite PK, both cascades | `WITHOUT ROWID` |
| `collections` | `auto_rules JSON` | `UNIQUE (workspace_id, name)`; `workspace_id NOT NULL` |
| `collection_documents` | composite PK, both cascades | `WITHOUT ROWID` |
| `document_versions` | `version`, `content_hash`, `changes`, `snapshot_chunk_ids JSON` | `UNIQUE (document_id, version)` — a non-unique index permits two rows claiming version 3. `original_ref` added so a prior version's bytes survive independently of the current one |
| `conversations` | `share_token UNIQUE`, `shared`, soft delete | `shared` becomes `Boolean`; `share_token` from `secrets.token_urlsafe` |
| `messages` | `role`, `content`, `sources JSON`, `confidence_score`, `response_time_ms` | `role` gets a `CHECK`. **`sources` embeds `Anchor`s**, so it inherits the ⚠️ lock from `contracts.md` §1 — a stored conversation's citations must keep resolving. Index `(conversation_id, created_at)` |
| `query_logs` | everything | `workspace_id` keeps `ON DELETE CASCADE`. Query text is user content scoped to a workspace; retaining it past workspace deletion is a data-retention problem, not a feature. [#15](https://github.com/mgd43b/manicule/issues/15) exports what it needs rather than treating live rows as an archive |
| `audit_logs` | everything, **including no foreign key** | Deliberate and now documented: `workspace_id` and `user_id` are plain `TEXT`. An audit log that cascades away when the thing it audits is deleted is not an audit log. Index `(workspace_id, created_at)` added alongside `(event_type, created_at)` |
| `api_keys` | `key_hash UNIQUE`, `key_prefix`, `expires_at`, `last_used_at`, `revoked_at` | `idx_api_keys_hash` **dropped** — `UNIQUE` already creates that index, so it was a second copy of the same B-tree maintained on every write. **`scopes` removed** — nothing ever read it, and an unread column is coverage that cannot fail. **Added:** `user_id` (nullable FK `users`, `ON DELETE CASCADE`; `NULL` means minted on behalf of the installation by an administrator or the local operator), `allowed_ips JSON` (CIDR ranges the key may be presented from; empty means anywhere — checked in `_Keys.verify`, not in SQL, because SQLite has no CIDR containment operator), and `rate_limit` (requests per minute, `CHECK (rate_limit IS NULL OR rate_limit > 0)`, replacing `security.rate_limit.per_minute` for this key alone — enforced by `manicule.app.throttle`, `docs/surfaces.md` §9.10). An owned key's effective role is `min(key.role, owner's current WorkspaceMember.role)`, read with a `LEFT JOIN` in the same statement as every other `verify` predicate rather than a branch after it |
| `plugins` | `name` PK, `type`, `version`, `config JSON`, `status` | **`permissions` column removed**, per `contracts.md` §5. And this table becomes the actual plugin registry rather than a JSON file beside the database, so plugin state is inside the same transactional and backup boundary as everything else |

> **Prior art.** The `plugins` table is created by `001_initial.sql` and never read or
> written; the real registry is `installed-plugins.json` on disk. It is in the backup file
> list, so a restore can leave the registry and the database describing different worlds.

### 4.8 People, sessions and security alerts

Three tables for team mode, all added by one revision (`e41b9c07d2a5`) and all arriving empty:
none can be derived from anything already stored.

| Table | What it is | Why it is shaped this way |
|---|---|---|
| `users` | A person, as an identity provider vouched for them: `provider`, `subject`, the verified `email`, `name`, `last_login_at` | **Installation-wide.** One person in two workspaces is one row here and two in `workspace_members`, because a role is a relationship between a person and a workspace. `UNIQUE (provider, subject)` — identified by the provider's stable account id and never by address, which can change, be recycled or be unverified. `email` holds only an address the provider verified, cleared when a later sign-in stops reporting it so |
| `auth_sessions` | A signed-in browser: `token_hash UNIQUE`, `user_id`, `workspace_id`, `expires_at`, `revoked_at` | **Server-side, so revocable one at a time.** A cookie that carried the identity could only be revoked by rotating the key that signs every cookie. Only the SHA-256 of the token is stored, as for `api_keys`, so a copy of the database is not a copy of anybody's session. Resolved in one statement joining the membership, so a disabled person or a changed role is what the next request sees ([`surfaces.md` §9.2.1](surfaces.md#921-signing-in-and-the-browser-session)) |
| `security_alerts` | A pattern of use worth a person's attention: `kind` checked against `brute_force`, `key_abuse` and `export_volume`, `subject`, `details JSON`, `acknowledged_at`, `acknowledged_by` | **No foreign keys**, for `audit_logs`' reason: an alert about a key or an address must outlive the row it names. Written by `ApplicationService.record_security_alert` whether or not `security.audit.enabled` is set ([`surfaces.md`](surfaces.md) §9.11), indexed on `(workspace_id, created_at)` |

A later revision (`c9a4e7d21b30`, after `b6d1f3a7c408`) adds local people and key sessions
without a new table: `users.provider` now also allows `'local'` (a person an administrator
created, `subject` their lower-case handle, no email), and `auth_sessions` gains a nullable
`key_id`, a foreign key to `api_keys.id` `ON DELETE CASCADE`. A session a key started names that
key, so it ends when the key does and is held to the key's role and `allowed_ips`; one an OAuth
sign-in started has a null `key_id`.

The next revision (`d2f5b8e31a64`, after `c9a4e7d21b30`) gives a local person a password, again
without a new table, so the 46 in §4 does not move: `users` gains a nullable `password_hash TEXT`,
the last column. It holds `scrypt$n$r$p$salt$hash` (`manicule.app.passwords`), a string that names
its own cost so the cost can be raised without a migration. It is `NULL` for every person that
existed before the revision, for everyone an identity provider vouches for, and for any local
person who has not been given one. It sits on `users` rather than on a membership because a person
is installation-wide and so is the password that proves they are the same one. Only the query
that checks a password reads it; no result carries it, and a person is reported with a
`has_password` flag. The downgrade drops the column, and with it every password. Setting a
password revokes that person's `auth_sessions` rows in the same transaction.

Every read and write of a membership or a session carries the workspace as a predicate; a person
is read without one, because a person is the same person everywhere.

#### Reader groups and source grants

Three more tables, added by `e7a3c9d14b52` (after `d2f5b8e31a64`) and arriving empty, let an
administrator restrict a source of a workspace to some of its readers
([`deployment.md` §1.2](deployment.md#12-who-can-read-what-is-indexed)). Nothing is added to
`documents`: a grant is evaluated when a query runs, through a correlated subquery on
`documents.source`, so neither a column nor a rebuild of that table is needed, and a revocation
takes effect on the next query rather than the next sync.

| Table | What it is | Why it is shaped this way |
|---|---|---|
| `reader_groups` | A named set of people in one workspace: `id`, `workspace_id`, `name`, `UNIQUE (workspace_id, name)` | A reader set names a group by `id` (`group:<id>`), never by name, so a search spanning workspaces can hold several workspaces' groups in one set without two `editors` colliding |
| `reader_group_members` | `(group_id, user_id)`, `WITHOUT ROWID`, cascading from both | Removing a member, a person or a group narrows what somebody reads — the safe direction for a cascade |
| `source_reader_grants` | `(workspace_id, source, group_id)`, `WITHOUT ROWID` | **The group's foreign key has no `ON DELETE` action.** A cascade would delete a source's last grant with its group and open the source to everyone; the store refuses to delete a group still granted a source, and the constraint refuses a statement that tried. It is checked at the end of the statement, so deleting a workspace still takes its groups and grants together |

A document's **reader gates** are read with it: `list_documents`, `get_document` and
`collection_documents` attach them (`Document.access`), and a document produced by any other read
carries `None`, which every restricted caller is refused — "not read" is never "unrestricted".
`reader_groups` and `reader_group_members` are in `NON_CORPUS_TABLES`: who is in a group decides
which reader set a caller holds, and the reader set is part of the cache key. A grant is not: it
changes what one reader set may read, so writing one moves the generation counter
([`retrieval.md`](retrieval.md) §10.3).

The same revision adds a nullable `context_documents JSON` to `messages`, by a plain
`ADD COLUMN`: the ids of every document whose passages an answer was built from, cited or not,
written with the answer. A stored answer is shown to a restricted reader only when they may read
all of them; `NULL`, on every row written before the revision, is never shown to one.

The next revision (`e7a3c5f19d42`, after `e7a3c9d14b52`) adds `vector_reuse_ledger`, bringing
the modeled total to the 50 in §4. It has one row per receiving workspace, keyed by
`workspace_id` (a foreign key to `workspaces.id` `ON DELETE CASCADE`), with a non-negative
`vectors` count and `updated_at`. The workspace that lent the vectors is deliberately not a
column (§6.2.6). No existing row is touched. The downgrade drops the table, and with it the
count. It is on the retrieval cache's exemption list (`NON_CORPUS_TABLES`), because no query
reads it.

---

## 5. Alembic

```
alembic.ini
src/manicule/storage/migrations/
    env.py
    script.py.mako
    versions/20260810_0001_initial.py
```

> **Prior art.** OpenDocuments hand-rolls a runner that lists `*.sql`, sorts by filename,
> and executes anything not in a `schema_migrations` table. There is no downgrade path, no
> autogenerate, no branch handling, and every schema change since the initial file is an
> `ALTER TABLE … ADD COLUMN` — which is the only `ALTER` SQLite has historically supported,
> so the tooling shape and the schema evolution constrained each other. The initial schema
> is also replayed on every fresh install, meaning three of the eight files exist only to
> add columns that could simply be in the first one.

manicule starts from a clean slate, so `0001_initial` contains the final shape — the
`revoked_at`, `allowed_ips` and `version_token` columns are simply columns, not migrations.

Four things `env.py` must do:

**1. Async engine.**

```python
async def run_migrations_online() -> None:
    engine = async_engine_from_config(config.get_section(config.config_ini_section),
                                      poolclass=pool.NullPool)
    async with engine.connect() as conn:
        await conn.run_sync(do_run_migrations)
```

**2. `render_as_batch=True`.** SQLite cannot drop a column or alter a constraint. Batch mode
does create-copy-swap under the hood. Without it, the first migration that needs to change a
`CHECK` fails and the only remedy is hand-written DDL.

**3. A `MetaData` naming convention.** Batch mode has to *name* the constraint it is dropping,
and SQLite auto-generates anonymous names. This is the most common way an Alembic-on-SQLite
project discovers, months in, that it cannot migrate:

```python
NAMING = {
  "ix": "ix_%(table_name)s_%(column_0_N_name)s",
  "uq": "uq_%(table_name)s_%(column_0_N_name)s",
  "ck": "ck_%(table_name)s_%(constraint_name)s",
  "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
  "pk": "pk_%(table_name)s",
}
```

**4. An `include_name` filter excluding the FTS5 tables.** Autogenerate does not model virtual
tables or triggers, so it sees `chunks_fts` and its shadow tables (`chunks_fts_data`,
`_idx`, `_content`, `_docsize`, `_config`) as tables that exist in the database and not in the
models — and helpfully emits `op.drop_table` for all of them. Exclude anything matching
`chunks_fts%`, and write the FTS5 and trigger DDL by hand with `op.execute`.

**Downgrades are required and tested.** For every revision: on a scratch database,
`upgrade head` → `downgrade -1` → `upgrade head`, asserting the schema is identical at both
`head`s. A downgrade that has never run is not a downgrade path.

**`alembic check` runs in CI** to catch a model edited without a migration. The repo has no
CI yet — [#1](https://github.com/mgd43b/manicule/issues/1) is building it — so this is filed
rather than wired up.

`source_dependencies` is an additive migration with a `WITHOUT ROWID` composite key and an
indexed `(workspace_id, source, target_source_id)` reverse lookup. Its downgrade drops the index
and table; the normal head → downgrade → head equivalence test covers the lifecycle.

---

## 6. The derived indexes

### 6.1 FTS5 — the lexical leg

```sql
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    text,
    heading_text,
    content='chunks',
    content_rowid='seq',
    tokenize='porter unicode61 remove_diacritics 2'
);
```

**External content.** FTS5 stores only the inverted index and reads the original text from
`chunks` when it needs it. One copy of the corpus text, in the authoritative store, and a
whole class of "the two copies disagree" bugs that cannot occur.

**Kept in sync by triggers, not by the application.**

```sql
CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, text, heading_text)
    VALUES (new.seq, new.text, new.heading_text);
END;
CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text, heading_text)
    VALUES ('delete', old.seq, old.text, old.heading_text);
END;
CREATE TRIGGER chunks_au AFTER UPDATE OF text, heading_text ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text, heading_text)
    VALUES ('delete', old.seq, old.text, old.heading_text);
  INSERT INTO chunks_fts(rowid, text, heading_text)
    VALUES (new.seq, new.text, new.heading_text);
END;
```

A trigger runs inside the same transaction as the row change and cannot be bypassed by a
migration, a `doctor` repair, or a hand-written fix. Application-level synchronization covers
only the write paths someone remembered.

**One dependency, verified rather than assumed.** Hard-deleting a document reaches `chunks`
through `ON DELETE CASCADE`, and for the triggers to clean up, a *cascaded* delete must fire
the child table's `AFTER DELETE` trigger. It does — checked directly on SQLite 3.51, at two
cascade levels (`documents` → `documents` via `container_id` → `chunks`), with and without
`PRAGMA recursive_triggers`, which turns out not to govern this case. It is not worth relying
on from memory: the `COUNT(chunks)` versus FTS row-count check and the FTS `integrity-check`
in §10 exist partly to catch an environment where it does not hold, and a unit test asserts it
directly.

> **Prior art.** `chunks_fts` there is a standalone table holding a second copy of every
> chunk's text, populated from the ingest path with a hand-written compensating-delete in a
> `catch` block. Every other write path — and there are several — skips it.

**Two columns, weighted.** BM25 scoring uses `bm25(chunks_fts, 1.0, 0.4)`. Note the sign: FTS5's
`bm25()` returns a **negative** number, and a better match is *more* negative, so the ordering
is `ORDER BY bm25(chunks_fts, 1.0, 0.4)` **ascending**. Anything that treats it as a similarity
— or takes its absolute value — inverts the ranking or flattens it, and the result still looks
like a plausible ranked list. The value fed to RRF is a rank, not a score, which sidesteps the
question entirely; where a score is genuinely needed, negate it. Note also that `bm25()`'s first
argument must be the FTS table's real name — it is parsed as a column reference, so a query that
aliases `chunks_fts` fails with `no such column`. The heading path has to be searchable:
"Configuration" is unfindable without knowing what it configures. But it repeats on every chunk
of a section, so indexing it at full weight both floods term frequencies and depresses the IDF
of the very terms that identify the page. It is the headings alone, not the breadcrumb in
`embed_text`, which also carries the source's hierarchy and the document's title; `retrieval.md`
§5.4 (round 5) measured adding those and found no qualifier. Separate columns let it contribute
without dominating; a single concatenated column cannot.

**Query it as one joined statement, never as MATCH-then-hydrate.** This is the canonical
lexical query and the shape is load-bearing:

```sql
SELECT c.id AS chunk_id, bm25(chunks_fts, 1.0, 0.4) AS rank_score
FROM chunks_fts
JOIN chunks    c ON c.seq = chunks_fts.rowid
JOIN documents d ON d.id  = c.document_id
WHERE chunks_fts MATCH :match
  AND d.deleted_at IS NULL
  AND d.status = 'indexed'
  AND d.workspace_id = :workspace_id
  -- and, when asked: source, document ids, media type, chunk kind and language,
  -- updated_at bounds, and the reader predicate
ORDER BY bm25(chunks_fts, 1.0, 0.4)
LIMIT :limit
```

The `LIMIT` has to be applied *after* the joins and filters, not before. Running `MATCH … LIMIT k`
first and filtering the results afterwards silently returns fewer than `k` live rows —
because deletion is deferred (§8.2), the chunks of soft-deleted documents are still in the
index and still compete for those `k` slots, as are chunks belonging to other workspaces,
which `chunks_fts` cannot distinguish because the workspace lives on `documents`.

Measured on a fixture with three matching live chunks in the target workspace, five in a
soft-deleted document and five in another workspace: **`MATCH`-then-hydrate with `k = 5`
returned zero live in-workspace results; the joined statement returned all three.** Not a
marginal loss of recall — a total one, silently, with a well-formed empty result set.

**The joined form is not free, and which of three equivalent statements runs is chosen per
search.** `ORDER BY bm25(...)` is an expression, so SQLite scores and sorts every match
(`USE TEMP B-TREE FOR ORDER BY`) before `LIMIT`. `fts.py` therefore holds three statements that
return the same rows and scores, and `choose_lexical_plan` picks by facts that cost nothing to
know (measured: `retrieval.md` §4.1):

| Statement | What differs | Chosen for |
|---|---|---|
| `SEARCH_SQL` (direct) | the statement above | one word; two or more with a narrow filter (source, media type, kind, language, time), a listed scope too big to walk, or a workspace holding under half of the installation; more than six words |
| `SEARCH_SQL_RANKED` | `ORDER BY chunks_fts.rank`, weights set per statement by `chunks_fts.rank MATCH 'bm25(1.0, 0.4)'`, no sort | two to six words with no narrowing, no document list, and a workspace holding at least half of the installation's live documents (a reader set does not narrow) |
| `SEARCH_SQL_DOCUMENT_FIRST` | `CROSS JOIN` from `documents`, tie-broken on `c.seq` | a listed scope of at most 64 documents holding at most 32 chunks, counted by a bounded indexed probe |

The probe is a hint to choose a statement and never a restriction: every statement carries every
predicate before `LIMIT`. Equal scores have no specified order in any of the three. Separately,
the MATCH-driven statements check `+c.document_id IN (...)` before fetching the document,
and `+d.source IN (...)` on the joined row. Unary plus keeps the source or id list from
displacing the primary-key lookup. For a multiword direct search with at most 1,024 listed
documents and 4,096 scoped chunks, the covering chunk index supplies the eligible rowids
inside the ranking statement. Testing `+chunks_fts.rowid` against that set skips even the
chunk lookup for out-of-scope matches. The probe stops one past the budget. The ranking
statement always reads the complete scope and uses the same weights and tokenizer.

A collection search reads rule matches and explicit members separately with `UNION ALL`.
The manual branch excludes overlaps before the combined limit, so a duplicate cannot
crowd out a member or mask an over-limit collection. Both branches check workspace and
liveness. A source rule can use the existing workspace/source index on every request.

**Tokenizer: `porter unicode61 remove_diacritics 2`.**

> **Prior art, and the evidence for this choice.** OpenDocuments ships `tokenize='unicode61'`
> — surface forms only. An unmerged experiment on a feature branch (`009_fts5_porter_stemming.sql`,
> **not part of its shipped schema**) records the measured consequence: `"authenticate"`
> scored zero hits against a chunk containing `"authentication"`, and likewise
> `rotate`/`rotates`, `debug`/`debugging`, `fail`/`failed`. Because the lexical leg feeds one
> half of an RRF merge, those were candidates *removed from retrieval*, not merely reordered.
> The same branch carries `010_add_chunk_sparse.sql`, a learned-sparse inverted index — also
> unmerged, and out of scope here: it is a retrieval feature and `PLAN.md` §8 gates those on
> a measured improvement.

`remove_diacritics 2` rather than `1`; option `1` fails to strip diacritics that are encoded
as separate codepoints and is retained only for backward compatibility. The full tokenizer
string above was checked against a live FTS5 build: it parses, and `authenticate` matches a
chunk containing `authentication`.

**No `tokenchars`.** A technical corpus is full of `snake_case`, `X-Forwarded-For` and `3.12`,
and adding `_`/`-`/`.` as token characters keeps those whole — at the cost of `foo_bar` no
longer matching a query for `bar`. Splitting favors recall, and code identifiers are served
by the dense leg and by tree-sitter symbols (`PLAN.md` §5) rather than by BM25. Recorded so
the trade is visible if lexical code search turns out to matter.

**The tokenizer is fixed at table creation.** Changing it is a rebuild, so it is recorded in
`index_state.fts_tokenizer`, not hardcoded — the same discipline as the embedding fingerprint,
for the same reason. This also makes the English-only limitation of Porter a configuration
decision rather than a silent assumption: on a non-English corpus, `unicode61` alone is the
better choice and the operator can make it.

Rebuilding is rung 1 of the ladder: `INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')`.
Nothing is re-fetched, re-parsed or re-embedded.

### 6.2 LanceDB behind `VectorStore` — the embedded default

The Lance table holds the minimum needed to find a chunk and to filter before finding it:

| Column | Type | Purpose |
|---|---|---|
| `id` | `string` | physical key derived from publication + logical chunk id |
| `chunk_id` | `string` | `chunks.id`; the hydration join key |
| `publication_id` | `string` | vector generation, matched to the document during hydration |
| `vector` | `fixed_size_list<float32, D>` | `D` from the fingerprint, never a literal |
| `document_id` | `string` | pushdown filter, and delete-by-document |
| `kind` | `string` | pushdown filter |
| `lang` | `string` | pushdown filter |
| `position` | `int64` | pushdown filter |
| `chunk_json` | `string` | the chunk itself — see below |
| `embed_identity` | `string` | what this vector is an embedding *of* — see below |

**`embed_identity` is what makes a re-parse cost less than a re-embed.** It is a digest over
the exact string handed to the model, the **document** it belongs to, the embed fingerprint,
and any middleware declaring `mutates_embedded_text` (`core/embedding.py`). It lives here, in
the row with the vector it describes, rather than in SQLite — a `chunks` column asserting that a vector exists in another
store is precisely the claim that must never be taken on trust, and a row that carries its own
identity cannot outlive the vector it is about.

**The document is in the digest for the reason `workspace_id` is in `document_id` (§3.2).** A
stored vector is found by looking its identity up in this table, and this table has no
`workspace_id` column — deliberately, see below. A lookup keyed on the embedding input alone
would therefore be the one vector read that no filter scopes, and it would stay that way in
silence, because a query matching too much looks exactly like a query matching correctly. A
document id is derived from its workspace, so folding it in makes a cross-tenant match
impossible to express rather than merely unlikely to be written. The cost is reuse *between*
two documents, which is worth almost nothing: `embed_text` carries the document's own title in
its breadcrumb, so two documents rarely produce the same embedding input at all.

#### The reuse invariant

A stored vector may be reused **if and only if all three hold**:

1. **The same complete embedding fingerprint** — `EmbedFingerprint.canonical()`, which is
   manicule's own definition of vector-space compatibility. The fields are
   `EmbedFingerprint.IDENTITY_FIELDS` and are named here as it names them: `model_id`,
   `revision`, `dimension`, `pooling`, `normalized`, `prefix_scheme`, `tokenizer_id`,
   `weights_identity`.
   `weights_identity` is the exact artifact identity, shared across runtimes only by an
   explicitly pinned parity-qualified built-in pair. `prefix_scheme` is the asymmetric
   query/document prefix applied on both sides of retrieval, which changes the vector for the
   same text and is therefore not reusable across a change to it
   ([`embeddings.md`](embeddings.md) §9.1). Deferring to that tuple
   rather than describing it is deliberate — a prose list is a second definition, and the one
   that goes stale is always the prose.
2. **The same embedding input, for that document** — the exact post-middleware `embed_text`,
   every code point of it, under the document that owns it. Never Unicode-normalized, and never
   the chunk id, the display text, the content hash or the parse fingerprint.
3. **A readable stored vector actually exists for that identity** — established by reading the
   row, not by believing what it says about itself. A vector containing `NaN` or infinity is
   not readable, whatever its shape or identity metadata says.

**Clause 3 is manicule's own and is the one to keep.** Two specifications have now been written
for this problem by different authors, and *both* state only the first two. A row whose recorded
identity says "current" while its vector is missing, unreadable, of the wrong dimension, or
contains a non-finite component
satisfies both documents and is refused here — because a claim that a vector exists is not a
vector existing, which is the shape of defect this repository keeps finding. The
identity recorded in a row is also cross-checked against one derived from the `chunk_json`
beside it; a row that says two different things about what it embedded is rebuilt rather than
believed.

Anything weaker than all three preserves a stale vector under current chunk text, silently, for
as long as the index lives.

The same three clauses decide whether a vector *another workspace* holds can stand in for a
forward pass. §6.2.6 is how that question is asked without changing clause 2.

**Why a digest is safe to compare, and what it assumes.** `embed_identity` is a SHA-256 over a
canonical JSON array of five values — a version tag, the document id, the fingerprint's
canonical form, the sorted middleware declarations, and the exact `embed_text`. The array is
what makes the encoding injective: no run of one field can be read as the start of the next, so
two different inputs cannot serialize to one string. `ensure_ascii` escapes every code point,
which also means a lone surrogate — which a parser can produce and a `str` can hold — encodes
rather than raising. **The text is never Unicode-normalized**: NFC and NFD of one word tokenize
differently and embed differently, so they are two inputs, and a digest that merged them would
reuse a vector for text the model never saw.

What is assumed is second-preimage resistance of SHA-256 — that no attacker-chosen text
produces another text's digest. That is not a load-bearing assumption here in the way it would
be for a signature: the corpus is the operator's own, an identity is scoped to one document, and
the row is cross-checked against the chunk stored beside it before its vector is reused. A
collision would have to survive that check as well. Assumed rather than argued away, and stated
so the next reader knows which it is.

**Migration is one `add_columns` and no re-embedding.** An existing table gains the identity,
logical-chunk and publication columns in `ensure_ready`. Before that migration runs,
`stored_vectors` detects the old schema and uses `id` as the logical chunk id, so startup's
reuse preflight does not depend on the lifecycle call it precedes. Existing rows use their former
`id` as `chunk_id`, receive the `legacy` publication, and read as *identity not recorded*. Such a row is
reconstructed rather than distrusted: `upsert` wrote its `chunk_json`
from the same object, in the same call, as the vector beside it, so `chunk_json.embed_text` is
the exact prior embedding input rather than a guess at one. An existing corpus therefore keeps
every vector it has, the reconstruction is reported as `embedding.vectors_backfilled`
([`ingest.md`](ingest.md) §10.1), and the first write of each row records its identity for good.
Backup, restore and export are unaffected: the column travels with the table like every other.

**Downgrade is fail-closed once a generated publication exists.** Removing the SQLite
`publication_id` pointer while leaving a multi-generation Lance table would make an older
binary unable to distinguish active rows from staged or retired ones. The downgrade therefore
refuses when any document or chunk uses a non-legacy physical id, or when vector tombstones are
still pending. Alembic cannot safely project Lance inside its SQLite transaction, so it does not
pretend this is automatic. The safe remediation is to rebuild the corpus into a clean data
directory with the target release. For a deliberately empty in-place downgrade, hard-purge all
documents, run the vector sweep to completion, verify the corpus and tombstone counts are zero,
then retry the downgrade. Keep the original directory as the rollback path until the rebuilt
index passes retrieval checks.

**Publications use the existing tombstone collector.** Physical ids for a new publication are
tombstoned before its vectors are staged. The atomic relational flip clears those tombstones and
tombstones the retired publication instead. A crash therefore leaves either staged or retired
rows named for the sweep, which deletes by physical id from a list rather than anti-joining a
live table. Correctness never depends on collection having happened: hydration rejects every
publication except the document's active one.

**`chunk_json` is a departure from the original design, forced by the protocol.** An earlier
draft of this section said the Lance row holds no text: a search would return `(id, distance)`
and SQLite would hydrate. That is not implementable against the merged contract.
`VectorStore.search` returns `Candidate`, which carries a whole `Chunk`, and
`assert_vector_store_is_dimension_agnostic` in `manicule.testing` exercises a store with no
relational database behind it and requires the returned chunks to carry their text. A vector
store that cannot answer on its own does not satisfy the protocol.

So the chunk travels with the vector, as one canonical JSON column rather than a spread of
typed columns — `Chunk.model_dump_json` and its inverse round-trip whatever the type has
*now*, whereas a hand-written column mapping is a second place to remember when the type
gains a field, and the field nobody remembers is the one that goes missing in silence.

**The hydrating join still exists and is still the enforcement point** (§8) — it is simply
downstream of the vector store rather than inside it. Retrieval joins candidates to
`documents`, so a vector whose chunk row is gone, or whose document is soft-deleted or not yet
`indexed`, is invisible whatever Lance returns:

```sql
SELECT c.*, d.uri, d.title
FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE c.id IN (…) AND d.deleted_at IS NULL AND d.status = 'indexed'
```

The application also requires the candidate vector's `publication_id` to equal
`documents.publication_id` before returning the hydrated chunk. That comparison is the
cross-store commit pointer: staged and retired generations fail it even when their logical
chunk id still exists.

Nothing needs to be deleted from the vector store for a result to stop being served — the
publication comparison is what retires a generation, on either backend. The cost of
`chunk_json` is a second copy of the corpus text, and the honest accounting is that the
protocol bought self-sufficiency with duplication. Under §6.7 that copy also leaves the
machine, which is why a remote vector store is an egress path for document text rather than
for embeddings alone.

**No `workspace_id` column.** Workspace lives on `documents`, and the join above applies it.
Promoting it into Lance would make it a value that can disagree with SQLite.

**Vectors are L2-normalized and the metric is cosine**, so `score = 1 - _distance` is an
actual cosine similarity in `[-1, 1]`. `PLAN.md` §8 has confidence scoring, and a confidence
derived from an arbitrary monotone transform of an L2 distance is a number with no meaning
outside its own ranking.

**No ANN index below a threshold.** Exhaustive search over a few tens of thousands of vectors
is fast and *exact*; an IVF_PQ index built too early costs recall for latency nobody is
waiting on. Build one when the row count crosses `storage.ann_index_threshold` (default
100 000), with `num_partitions ≈ sqrt(n)`. Note the interaction with §6.6: once an ANN index
exists, a pushed-down predicate is applied against partitions rather than the full set, so
filter selectivity starts affecting recall as well as speed.

The rest of this section is that sentence's lifecycle, written out because the version that
stopped at "build one when" described a transition nothing executed
([#261](https://github.com/mgd43b/manicule/issues/261)): a corpus could grow past the
documented point while continuing to scan every vector, and no surface said so.
`manicule.core.ann` is the rule as code and the only place it is written down.

#### 6.2.1 Five states, and what each one claims

| State | What is true | What to do |
|---|---|---|
| `exhaustive` | Below the threshold. Every result is an exact nearest neighbor | Nothing. This is the design working |
| `pending` | At or past the threshold, no index. Still exact, now linear | `manicule build-vector-index --yes` |
| `ready` | An index covers the corpus within the refresh bound | Nothing |
| `stale` | The rows the index does not cover would themselves cross the threshold | `manicule build-vector-index --yes` |
| `disabled` | `storage.ann_index_threshold` is `0`. Exhaustive permanently, by choice | Nothing |

`exhaustive` and `pending` are the same *behavior* and opposite *findings*, which is why they
are two states rather than one "unindexed". So are `exhaustive` and `disabled`: one is a
corpus that is small, the other an operator who decided. A status surface that collapsed
either pair would report a corpus as healthy while it scanned a million vectors per query, or
report a deliberate choice as a threshold not yet reached.

**A threshold below 256 is refused at startup.** An 8-bit product quantizer has one centroid
per code, so it cannot train on fewer than 256 vectors and LanceDB declines the build. A
threshold of 50 is therefore not "index early" — it is a permanent `pending` that no build can
clear, and catching it in configuration validation makes it a typo instead of a status line
nobody can act on.

#### 6.2.2 Where the state is kept: nowhere

Nothing records that a build is due. The state is a pure function of three things that already
exist — the configured threshold, the committed row count, and whatever LanceDB says about the
indexes on the vector column — so it is computed at the moment it is asked and there is no
second copy to go stale.

That is what makes the schedule durable without a queue. A publication that crosses the
threshold does not write a work item that a crash could lose; it moves the row count, and the
row count is the schedule. Restart the process, and the build is still due for the same reason
it was due before.

The same choice covers the two facts LanceDB does not record. It reports an index's type, its
metric and its indexed/unindexed row counts, and nothing about how many partitions it was
trained with or which build produced it — so those travel in the index's **name**,
`manicule_ivfpq_g<generation>_p<partitions>`. This is §6.5's reasoning applied one level down:
a derived artifact that carries its own identity cannot disagree with a record of what it
should be, because there is no record. An index on the vector column under any other name is
somebody's deliberate act; it is reported with those two fields empty rather than guessed at,
and the maintenance boundary refuses to replace it.

#### 6.2.3 The build never costs the search path

Two properties, and both come from LanceDB rather than from care taken here:

* **Uncovered rows are still searched.** Fragments the index does not cover are scanned flat
  and merged into the ranked result, so a vector published one second after a build is
  findable immediately. Coverage is therefore *latency owed*, never *results missing* — which
  is the premise the whole refresh policy rests on. Were it false, staleness would be a
  correctness bug and could not be left to a schedule at all.
* **The new index is created before the old one is dropped.** A build that fails leaves the
  previous index in place and serving. A build that succeeds and dies before the drop leaves
  two indexes — disk spent twice, one wasted pass, repaired by running it again. Of those two
  failures the cheap one is the one that survives, which is §8.2's ordering argument for the
  sweep applied here.

**The refresh policy is the same comparison as the first build**, applied to the rows the index
does not cover: an uncovered tail large enough to have crossed the threshold on its own is a
tail large enough to be paying for. One dial rather than two that interact. A refresh is one
build at the current row count, taking the `sqrt(n)` that implies and incrementing the build
generation, so two status reads at identical coverage can still be told apart.

#### 6.2.4 Why publication does not build

The build is an operator's action, reached through `manicule build-vector-index` and reported
by `manicule index` with no path. It is deliberately *not* scheduled by the publication that
threshold: an IVF_PQ build over a six-figure corpus is minutes of CPU, and the boundary that
would otherwise own it is a document commit with a person waiting on it. The publication makes
the build **due**; it does not perform it.

The MCP and HTTP surfaces expose the dry run only, on the rule the lifecycle boundaries already
follow (`docs/surfaces.md` §6.1): an assistant may report that a build is wanted and may not
start one.

**There is deliberately no `building` state**, and that follows from the same decision. A build
runs in the foreground of the command that asked for it, so "building" is a command that has not
returned yet — a fact about a process, which the state table in §6.2.1 does not describe and
could not describe honestly. A durable `building` row would have to be written before the build
and cleared after it, and a crash in between leaves a marker that outlives the work: exactly the
"is somebody deriving this right now, or did a worker die beside it?" ambiguity `docs/ingest.md`
needs a lease to resolve for rebuilds. Nothing here is worth that machinery, because there is
nothing to resume. A build that dies has changed nothing, and the state it left behind is the
state it started in — still `pending`, still `stale`, still due for the same reason.

#### 6.2.5 Numerical integrity: the corruption every other check waves through

Every guard described above compares a row against **metadata**. §6.2 checks the recorded
embedding-input identity against the chunk stored beside it; §6.3 checks the fingerprint; the
publication fence checks the dimension, the finiteness of every component, and that the row
belongs to the generation being published.

Now change one finite component of a stored vector into another finite component — a bit flip
in a page cache, a partial write, a storage layer that rewrote a block. Every one of those
checks still passes. The row is the right chunk's, under the right model, of the right length,
in the right generation, and every number in it is perfectly rankable. Nothing in the row
disagrees with anything else in it, so the damaged vector is reused, ranked and cited for as
long as the corpus lives.

Re-running the model would catch it. That costs a forward pass per row, which is the price this
whole subsystem exists to avoid paying, so it cannot be the routine check. What is affordable
is a hash: `tests/benchmarks/vector_checksum.py` measures roughly **18,000 rows per second**
at `D = 1024` on an M-series laptop for creation and for verification alike — about 76 MB/s of
persisted vector — against a real embedder's tens to low hundreds of texts per second. Two
orders of magnitude is what makes one of these a thing you can do on every read and the other a
thing you do once.

##### The contract

`manicule.core.embedding.vector_checksum` is the only implementation, shared by every backend
and every write, reuse, read, copy, rebuild and publication-validation path. It is versioned as
`VECTOR_CHECKSUM_VERSION`, currently `"1"`, and that version is stored in its own column beside
every digest — so changing the rule is a migration somebody executes rather than a silent
reinterpretation of everything already written. A row recording a version this build does not
implement is refused, not recomputed under the current rule.

Version `1` hashes, with SHA-256:

| Part | Value | Why |
|---|---|---|
| domain | `manicule/vector-checksum/1\x1f` | A digest is meaningless outside the domain it was taken for. The terminator cannot begin a length field, so one version's separator is not a prefix of another's |
| dimension | 8 bytes, big-endian, unsigned | Fixed-width and first, so no two shapes share a preimage. Without it the empty vector collides with anything |
| components | IEEE-754 `binary32`, big-endian, index order | `binary32` because that *is* the persisted dtype — the column is `fixed_size_list<float32, d>`, so hashing `float64` would hash a representation that does not exist on disk. Big-endian because the preimage is a defined serialization rather than a memory image, so the digest is identical on a little-endian and a big-endian host |

`-0.0` is hashed as `+0.0`: the two are numerically equal, rank identically, and differ in a
sign bit that an Arrow round trip or a copy is entitled to drop. Hashing them apart would make a
*representation* change report as numerical corruption, which is the false positive that teaches
an operator to ignore the check. Non-finite components are refused rather than hashed, so a
checksum can never certify a vector that cannot participate in cosine distance.

**The preimage contains no fingerprint and no vector identity, deliberately.** Provenance is
already checked separately and mandatorily; a digest that mixed the two would report one failure
for two unrelated causes, and would make the same bytes checksum differently in two publications
so that a copy could not be verified without rehashing it under a new scope. Numerical integrity
is about the numbers.

**The checksum is taken after canonicalization, never before.** `canonical_stored_vector` is
what a write actually persists — normalized, rounded to float32 — and hashing the caller's
argument instead would produce a digest that no readback could ever match, turning the entire
corpus corrupt on the first search after a deploy. `assert_vector_store_records_vector_checksums`
in `manicule.testing` holds every backend, including plugin ones, to that; it is the check a
plausible one-line-shorter implementation fails.

##### What it establishes, and the two things it does not

A match means **the numbers on disk are the numbers that were written**. That is the whole
claim, and the two exclusions are as important as the claim:

- **It is not semantic correctness.** Nothing here says the model produced the right vector for
  the text. Only re-embedding says that.
- **It is not tamper resistance.** The digest is unkeyed and stored beside what it describes, so
  anything able to rewrite the vector can rewrite the checksum. Defending against that needs a
  keyed or externally anchored design, and it is out of scope rather than quietly implied.

Four kinds of integrity get confused with each other, and an operator has to be able to tell
them apart:

| Kind | Answered by | Cost |
|---|---|---|
| Numerical — are the stored numbers what was written | the checksum | a hash per row |
| Provenance — is this vector this chunk's, under this model | embedding-input identity + fingerprint (§6.2, §6.3) | a comparison per row |
| Semantic — did the model produce the right vector | re-embedding, and nothing else | a forward pass per row |
| Adversarial — could somebody have changed it undetectably | nothing here | out of scope |

##### Where it is enforced

- Every row written records `vector_checksum` and `vector_checksum_version`.
- `classify_stored_vector` recomputes and refuses a mismatch, after the dimension and finiteness
  checks and before the row is called readable. A refused row is `CORRUPT`, and `VectorIntegrity`
  names *which* check failed: `mismatched`, `malformed`, `unknown_version`, `wrong_dimension`,
  `non_finite`, `unreadable`, `missing`.
- Search drops a mismatched row rather than ranking it, so a query can return fewer than `k`
  candidates over a damaged directory. That is the honest outcome; the alternative is filling the
  gap with rows that ranked *behind* the ones being refused.
- Shadow-generation inspection verifies every checksum during the pass it was already making
  over those rows, and the seal refuses a generation whose verified count is short.
- The publication fence requires a checksum. The same row that reads as `unverified` to ordinary
  reuse reads as `missing` here, because "we have not checked it yet" is not a thing to publish.

##### Compatibility: what happens to a directory written before this existed

**Legacy rows stay readable and are reported as unverified.** The columns are added by the same
`add_columns` migration that added `embed_identity` (§6.5) — no row rewritten, no vector read, no
forward pass — and every existing row then holds an empty checksum.

The alternative was to treat an absent checksum as corruption, and it is worth saying why that
is wrong. It would declare a working corpus damaged on the strength of a column that had just
been added, and the operator's only recovery would be the corpus-wide re-embed this subsystem
exists to avoid. So the policy is *unverified until backfilled*, and the reporting is built so
that "unverified" can never be mistaken for "verified":

- `status` and `doctor` report `recorded` and `unverified` as separate counts, and `doctor`
  reads `degraded` while any remain.
- A checksum-required publication refuses an unverified row outright, so a new generation is
  never reported as covered when its coverage is incomplete.
- `VectorChecksumCoverage.recomputed` says whether the digests were *recomputed* or the rows
  carrying one were merely *counted*, because both get called "coverage" and only one of them is
  affordable on a status page.

**Counting is exact, and exact is not free on a network store.** The counting mode reads no
vector, and it is still a handful of filtered counts over every point's payload. The embedded
store makes three `count_rows` calls over two small string columns: every row, the rows recording
neither half of the pair, and the rows recording exactly one. The Qdrant store makes three
requests, the same three: every point, the points recording neither half, and the points
recording exactly one half — a checksum without its version, or a version without its checksum.
A count whose filter the server cannot plan from an index reads every point's payload to answer,
and on a healthy corpus it reads all of them to return zero. The count is what costs, not the
answer: it follows the corpus and the size of its payloads, and the indexes in §6.7 are there so
that it need not be a scan. The one-half count stays a single filter with a negation in each arm,
because with the version indexed the server plans it through the index, and the obvious
alternative — two simple filters whose counts are added — was measured and was slower on both
Qdrant versions this project pins.
`tests/benchmarks/qdrant_checksum_coverage.py` keeps that alternative as an arm, so the comparison
can be taken again on another server version or corpus; nothing here states a figure, because a
figure depends on the corpus and the payloads. Four things hold regardless:

- **The definition does not move.** "Records nothing" is Qdrant's reading of a payload field:
  missing, `null` and `[]` are empty, and the empty string — or an array containing it — is
  matched separately. Anything else counts as recorded, including `[null]`, `[[]]`, `{}`, numbers
  and booleans; the test suite pins every shape, as point *sets*, against an oracle written from
  those semantics. A half-written pair is the exclusive or of the two fields recording nothing.
- **The counts are three moments, not one.** A collection another process can write to changes
  between two requests, so `recorded` and `failed` are held to between zero and the number of
  rows. A write can make a figure a little stale and can never make coverage impossible, and a
  half-written point that is there when the counts run is always reported as failed.
- **Nothing is cached.** A shared collection can be written by a process this one cannot observe,
  so there is no moment at which a remembered count is known to be current, and a count that was
  not fresh must not read as an integrity result. Every call asks the server.
- **The cheap surfaces stay cheap.** The readiness probe makes one constant query against the
  document store and never asks for coverage; `doctor` runs it under a per-check time bound and
  reports `unknown`, not `ok`, when it does not finish. A collection that exists and holds nothing
  is answered with one request.

`manicule vector-checksum --yes` runs the backfill: one bounded page per pass, hashing vectors
already on disk, contacting nothing and re-embedding nothing. It is resumable and idempotent by
construction rather than by bookkeeping — the page is selected by "records **neither** half of
the pair", so a row a pass finished is not a row the next pass can see. There is no cursor to
persist and none to lose; an interruption costs at most the page in flight, and a pass after the
last one reads nothing.

Two kinds of row are deliberately outside every page it selects, and for the same reason:

- **A vector that cannot be hashed at all** — non-finite, or unreadable. Left exactly as it was
  and counted, because a checksum over an already-damaged vector would certify the damage.
- **A row carrying one half of the pair.** That is *malformed*, not unrecorded: its two halves
  were not written together, and nothing can be compared against it. A checksum-only predicate
  would sweep it into the page, and a freshly computed digest over whatever the vector is now
  would replace a row announcing a contradiction with one that verifies forever. Half a record is
  evidence; overwriting it is the one thing a backfill must not do. Counting the *pair* is what
  keeps it out — and because half a record is malformed by looking at the two columns alone, the
  cheap counting mode reports it rather than leaving it to a scan nobody may run. It is reported
  as `failed`, with `{"malformed": n}` as the failure split, and the count of it shares nothing
  with the backfill's selection: a point recording neither half is the backfill's and is not
  counted as half written, and a point recording one half is counted as failed and is never in the
  backfill's page.

**A backfill fixes the numbers as they are, not as they were.** Hashing a row that was corrupted
*before* the backfill records a digest over the corrupted bytes, and that row then verifies
forever. This is not fixable from inside — nothing on disk records what the vector used to be —
and it is why the coverage report distinguishes "carries a checksum" from "was verified", and why
the answer to *suspected* past corruption is a rebuild from retained source bytes rather than a
backfill. A rebuild is the only operation that can establish integrity retroactively, and §7 is
what makes it available without a re-crawl.

#### 6.2.6 Reuse across workspaces

A document's identity carries its workspace (`document_id(workspace, source, source_id)`), and
so does every chunk id derived from it, which is the tenancy rule and is not relaxed here. The
same source synced into two workspaces is two documents, two sets of chunks and two sets of
vector rows; no row is shared between them, and every read is still scoped by the store handle
and re-checked by `require_owned`. What is shared is the *work*: when a workspace is about to
embed a chunk that another workspace on this installation already holds a readable vector for,
under the same fingerprint and the same embedding input, it copies that vector into its own row
instead of calling the model. This is always on. There is no setting.

**The match is the reuse invariant above, asked in the other workspace's terms.** The stored
identity folds in the document id (clause 2), so no identity one workspace computes for its own
chunk can equal one another workspace stored, and a lookup keyed on it could never cross by
accident. The lender (`manicule.ingest.shared_vectors.SharedVectors`) does not loosen that. For
each other workspace *W* it re-addresses the chunk to the document the same `(source,
source_id)` is in *W*, `document_id(W, source, source_id)`, and asks *W*'s own store
`stored_vectors` about it. *W*'s store then applies the same rule it applies to itself
(`classify_stored_vector`): its recorded identity must be the identity of this exact
`embed_text` under that document, the row's two halves must agree, and the vector must be of
the right dimension, finite, and match its recorded checksum. The lender takes a vector only
from a verdict of `readable`, and only from a store whose recorded fingerprint `matches` the
borrowing workspace's embedder (clause 1). It checks that clause itself rather than trusting
whoever chose the donors, because a store classifies its rows against *its own* fingerprint, so
a store built by another model would find every one of them readable. No store gains a method:
the lender needs only `stored_vectors` and `fingerprint`. A backend can lend when the runtime can
open another workspace's handle on it, which means the embedded backend's published directory or
any store implementing `MultiWorkspaceVectorStore`, as Qdrant does. A plugin store that
implements neither is never a donor, and its workspaces embed exactly as before.

What follows from keying on the document in the other workspace's terms:

- **The connector instance must have the same name in both workspaces**, because the name is the
  `source` half of the document id. Two instances that read the same pages under different
  names are two sources and lend each other nothing. That is the narrow case on purpose. It is
  the case a shared source produces, and it needs no new column, payload index or backfill on
  either backend. A row written before identities were recorded is not found by identity, so it
  is not lent until its own workspace rewrites it.
- **The same text in an unrelated document is not matched.** A chunk's `embed_text` carries its
  document's title in the breadcrumb, so two different documents almost never share one anyway.

**Where it runs.** `embed_or_reuse` consults the lender after this workspace's own store, for
only the chunks that store could not supply. It does so only when reuse is on, so `reindex
--re-embed` never borrows, and only after `require_within_context` has run over every chunk,
including the tokenizer's own count where the embedder has one. A chunk the model would refuse is
refused whether or not another workspace holds a vector for it. The connector sync and the
re-parse sweeps go through the pipeline and borrow. `reindex --repair` and the offline rebuild
call `embed_or_reuse` without a lender and do not. Before any vector store is read, the runtime
keeps only the workspaces that hold a live document under the re-addressed id, which costs one
primary-key read of `documents` for all of them together. An unrelated corpus therefore costs no
read of another workspace's vectors. On the embedded backend the runtime opens
each other workspace's published LanceDB generation read-only, as a spanning search does
(`retrieval.md` §3.2), and prepares it with this installation's embed-text middleware
declaration so the identities it derives are the ones that workspace recorded. On Qdrant it uses
`open_workspace`, which shares the client and never prepares a collection. A workspace with no
index, one built by another model, or one whose handle cannot be opened is skipped, never
refused, and so is a workspace whose lookup fails for any reason. A failure is logged at
warning on the operator's log and never becomes the borrowing document's status. The model is
still there. The ledger counts a document's copied vectors only once that document commits
successfully. A failed update of an already-indexed document, which leaves the previous revision
served, adds nothing. The count is cumulative: it tallies forward passes that were not made, so a
later reset of the workspace's index does not reduce it.

**The copy is written as a fresh vector.** The borrowing workspace stores the vector through its
own `upsert`, under its own chunk id, publication and identity, and computes its own checksum
over what it persists. A stored vector is already canonical float32 at unit length, so
`canonical_stored_vector` leaves it unchanged. The borrowed row therefore holds the donor's
stored values exactly, and its checksum verifies under `checksum_coverage(recompute=True)` like
any other row (`tests/app/test_shared_vectors_runtime.py`, and the real-server test in
`tests/test_storage_qdrant.py`). Nothing else of the donor's row crosses: not its chunk, not
its text, not its id.

**Callers scoped to a workspace are not told.** The borrowed chunks are reported as embedded, in
the same partition (`first_seen`, `input_changed`, `repaired`), and `forward_calls` is the number
of batches they would have taken. A sweep report, a sync report or an MCP or HTTP payload reads
the same whether or not another workspace held the text
(`test_what_a_borrowing_workspace_reports_is_what_it_would_report_alone`). The number of vectors
copied is written only to `vector_reuse_ledger`, one row per *receiving* workspace. The lending
workspace is deliberately not recorded. `manicule index --stats` shows it as
`vectors_from_other_workspaces` to the operator at this machine and to nobody else. A network
caller, an administrator included, receives `null`.

**What cannot be hidden, and is accepted.** With reuse always on, a document whose every vector
was borrowed indexes faster than one whose vectors were embedded, and anyone who can time a sync
of their own workspace can observe the difference. A workspace member who adds a document and
times its ingest can therefore learn whether some other workspace on the installation already
holds the same document under the same source name. This is a deliberate trade-off: the
alternative was a per-installation or per-pair opt-in, and the owner chose always-on. Two
smaller signals of the same kind already existed before this: the embedder's in-memory cache is
shared by every workspace in a process, so `cache_hits` can rise for text another workspace
embedded in the same process, and since borrowed chunks never reach that cache it can also read
lower than it would have. An installation whose workspaces must not learn anything about one
another's contents through timing should run them as separate installations with separate data
directories.

### 6.3 Fingerprints, and the refusal

`docs/contracts.md` §4: *the vector table is created at first ingest, and ingest must refuse
to start if the fingerprint does not match what the index was built with.*

**Dimensional equality is not vector-space equality.** This is the whole reason the check
keys on model identity:

- `bge-large-en-v1.5` and `e5-large-v2` are both 1024-dimensional. Swapping one for the
  other passes any dimension check, and every stored vector becomes noise relative to every
  new query. Retrieval degrades toward random with no error raised anywhere.
- The same weights with CLS pooling versus mean pooling diverge to **0.69 cosine at a
  450-token chunk** (`PLAN.md` §7) — identical dimension, incompatible space, and pooling is a
  parameter manicule itself chooses. The divergence is a length-dependent curve rather than a
  constant, and it widens with chunk length, so at the 512-token budget
  ([`parsing.md`](parsing.md) §1) the two poolings are at their furthest apart.
- **And that divergence is architecture-dependent, which is the sharper point.** The same
  comparison stays at 0.87–0.96 on BERT while reaching 0.69 on ModernBERT. A fingerprint that
  omitted `pooling` would pass every test on a BERT checkpoint and corrupt the space on a
  ModernBERT one. A field that only matters on some architectures is exactly the field someone
  leaves out.
- E5 and BGE expect an instruction prefix on queries (`"query: "`, `"Represent this
  sentence…"`). Same weights, same pooling, different prefix convention, different space in
  practice.

> **Prior art.** `ensureCollection(name, dimensions)` compares `existingDimensions !== dimensions`
> and nothing else. All three cases above pass it.

**What is compared.** `EmbedFingerprint.identity()` — the declared subset of fields that
decide comparability — in the canonical form pinned in §4.6, compared for byte equality. Not
field-by-field, so a field added to that subset later cannot be silently ignored by a
comparison that predates it. As shipped in `manicule.core.embedding`, identity is `model_id`,
`revision`, `dimension`, `pooling`, `normalized`, `prefix_scheme`, `tokenizer_id` and
`weights_identity`.

`prefix_scheme` is the most recent addition and the one that moves without anything else
moving: the same weights, the same revision, the same tokenizer, with `search_document:` now
in front of every chunk. Like `weights_identity` it is popped at its default, and for a reason
worth stating because the opposite looks more rigorous: `none` prepends nothing, so its vectors
are byte-identical to those an index already holds, and recording it would rename every vector
table in existence to charge a re-embed that recomputes the same numbers. Adopting a scheme
does change the vectors, does change the canonical form, and does cost one
`reindex --re-embed` — which is the whole of what this field is for.

**Three fields are recorded but deliberately excluded.** `max_sequence_length` is out because including it would force a full re-embed
whenever the limit *rises*, which changes nothing about the stored vectors; what matters is
whether any text was truncated, and `require_within_context` checks that against the actual
batch — in particular on the re-embed path, which reads stored `embed_text` without re-chunking
and so never runs the chunker's own budget refusal.

`backend` and `weights_ref` are diagnostic provenance. Compatibility is enforced instead by
`weights_identity`: exact built-in commits share it only when the ONNX/MLX pair is explicitly
allowlisted and covered by parity tests. Every arbitrary hub commit and local digest is
backend-specific. A changed artifact therefore refuses reuse and requires `reindex --re-embed`;
an artifact whose immutable identity cannot be established is refused before loading.

**`architecture` is not currently an identity field, and there is an argument that it should
be.** `mlx-embeddings` binds `last_hidden_state` to the *pooled* vector on some architectures
and not others, so architecture determines which tensor the extraction path reads — upstream
of pooling rather than beside it. Two checkpoints agreeing on model id, revision, dtype,
pooling and dimension could still land in different spaces. It is left to
[#3](https://github.com/mgd43b/manicule/issues/3), which owns the type and the measurement;
recorded here because storage is what would fail to notice.

**`architecture` is in that list for a concrete reason**, and it is a second instance of why
the comparison is by bytes. `mlx-embeddings` binds `last_hidden_state` to the *pooled* vector
only on some architectures and not others, so architecture determines which tensor the
extraction path even reads — upstream of pooling rather than beside it. Two checkpoints
agreeing on model id, revision, dtype, pooling and dimension can still land in different
spaces. Byte equality catches the field nobody anticipated; a hand-written comparison catches
only the fields its author thought of.

A `ChunkFingerprint` — chunker, version, `max_tokens`, `overlap_tokens`, `tokenizer_id` and a
per-language tree-sitter grammar map ([`parsing.md`](parsing.md) §1.7) — sits beside it in the same row, on the same terms. Changing it
means re-chunk *and* re-embed, so it is a strictly larger invalidation than the embedding
fingerprint and gets the same refusal.

One refusal here is about the running configuration alone and reads nothing: a
`ChunkFingerprint` whose `tokenizer_id` says the boundaries were measured with a stand-in
vocabulary rather than the embedder's own is refused outright, before any comparison
([`parsing.md`](parsing.md) §1.2). It cannot be made admissible by anything the comparisons
below would discover, so it is settled first.

There is no `parse_fingerprint` column in this row, and §6.4 is where that decision is
recorded. Parsing has no corpus-wide identity to compare — one document has one parser — so
it is per-document lineage or nothing.

**Where it is persisted — three places, all compared.**

| Location | Says |
|---|---|
| Config | what the operator has asked for **now** |
| `index_state` (SQLite) | what ingest last committed to |
| `_manicule_meta` (a one-row Lance table in the workspace vector directory) | what these vector files were actually built with |

Three, because two cannot detect the interesting failure: swapping the `vectors/` directory
for another instance's, or restoring half a backup. Writing the fingerprint into the vector
directory is also what makes that directory self-describing, which is the difference between
an open storage format and a restorable one.

A one-row Lance table rather than Arrow schema metadata, because it is readable through the
same API as everything else and does not depend on schema-metadata round-tripping.

**The refusal is total, not ingest-only.** If the fingerprints disagree, the store refuses to
open for **retrieval as well as ingest**. Querying an old index with a new model is the
silent-degradation case in its purest form: it returns plausible, ranked, entirely
meaningless results. Only the repair paths — `doctor`, `reindex`, `backup` — may open a
mismatched store, and they open it knowing.

**What the operator sees.** Not "dimension mismatch". A field-by-field diff of the two
fingerprints, and two exits:

```
Embedding fingerprint mismatch — refusing to open the index.

  field           index was built with        config now asks for
  model           BAAI/bge-large-en-v1.5      intfloat/e5-large-v2
  revision        d4fa1d2                     8f2e0b1
  pooling         cls                         mean
  dim             1024                        1024                  (unchanged)

The stored vectors were produced by a different model and cannot be compared
with vectors from this one. Equal dimensionality does not mean a shared space.

Either:
  restore the previous configuration —
      embedding.model    = BAAI/bge-large-en-v1.5
      embedding.revision = d4fa1d2
      embedding.pooling  = cls
  or re-embed the existing corpus —
      manicule reindex --re-embed        (412 908 chunks, ~22 min, no re-fetch)
```

The second line of that estimate is the point: `--re-embed` reads `chunks.embed_text` and
touches neither the network nor a parser. Rung 2, not rung 4.

### 6.4 Per-document lineage

`index_state` records what one workspace was built with. `documents.chunk_fp` and
`documents.embed_fp` record, per document, the short hash of the fingerprints *that document*
was last built with.

This is what makes invalidation set-valued rather than total. A tree-sitter grammar upgrade
changes code parse trees and therefore code chunk boundaries — and nothing else. With
per-document lineage that is a query:

```sql
SELECT id FROM documents
WHERE chunk_fp <> :current AND media_type IN (:code_types)
```

Without it, the only expressible repair is "everything". The workspace refusal in §6.3 still
stands — one workspace vector table cannot hold two spaces — but after adopting a new fingerprint, the
repair is targeted instead of total.

**`documents.parse_fp` is the third, and the only one with no row in `index_state`.** It
carries the canonical `ParseFingerprint` ([`parsing.md`](parsing.md) §3.0) of the parser run
that produced this document's stored text and anchors — its registered name, the version of
manicule's own extraction rules for it, and the version of every library whose behavior
decides the output. The asymmetry with the other two is not an omission:

- Chunking and embedding are one process applied to a whole corpus, so "what this index was
  built with" is a single value and a mismatch can refuse the run. Parsing is one parser
  applied to one document, so there is no single value to compare — a `pypdfium2` bump makes
  the PDFs stale and says nothing whatever about the Markdown.
- A corpus-wide parse fingerprint would have to be either the set of parsers that have run,
  which grows during a run and would refuse a corpus at the moment it gained its first PDF, or
  the set of parsers installed, which would refuse a Markdown corpus over a PDF library.

So the comparison lives where the fact does. Two consumers read it:

```sql
-- everything a library bump changed the text of, plus everything with no recorded lineage
SELECT id FROM documents WHERE parse_fp IS NULL OR parse_fp NOT IN (:current_fingerprints)
```

`manicule document reindex --stale` runs over exactly that set — rung 3, retained bytes, no
network — and
ingest's change detection asks the same question per document, so a stale one stops counting
as unchanged and is re-parsed on the next sync. **`NULL` is not backfilled.** Every row
predating the column keeps it, and reads as "no evidence this text is current", because
writing today's library versions into rows extracted months ago would assert something nobody
knows. The price is one re-parse of the corpus; the alternative is a lineage column that lies
from the day it ships.

**`documents.glossary_fp` is the fourth, and it is per-document for the opposite reason to
`parse_fp`.** There *is* one detector where there are as many parsers as media types, so a
corpus-wide value would be expressible — but the repair it enables reads stored chunks one
document at a time, so the comparison has to name documents rather than refuse a run. Refusing
every run against a corpus whose detector has moved would make a detector fix unshippable,
because the fix is what makes the corpus stale.

It carries the canonical `GlossaryFingerprint` ([`ingest.md`](ingest.md) §10.2): the detection
strategy's name, a digest over the sources that decide what a definition is, and the configured
middleware chain. One consumer reads it:

```sql
-- everything a detector change moved, plus everything nothing has read definitions out of
SELECT id FROM documents WHERE glossary_fp IS NULL OR glossary_fp <> :installed
```

The `IS NULL` half is load-bearing rather than defensive: SQL's three-valued logic makes
`glossary_fp <> :installed` *unknown* for a `NULL`, so the plain inequality silently excludes
every row predating the column — which is the whole population the first release has to repair.

**Ingest's change detection does not read it, and that is deliberate.** A detector change must
not make a document look like it needs re-parsing: that is rung 3 work charged for a change to a
regular expression, and it is the coupling `parse_fp`'s own design exists to avoid. So
`glossary_fp` is on the row and not on the domain `Document`, which is what makes consulting it
from change detection impossible rather than merely discouraged.

**It is queryable without reading a definition**, which is what makes `doctor` affordable: "how
much of this corpus disagrees with the installed detector" is a count over an indexed text
column, and a check that read the vocabulary to decide whether the vocabulary is current would
cost the thing it is asking about.

**`NULL` is not backfilled**, for the reason it is not backfilled one column along, and with a
cheaper remedy: the repair reads chunks rather than retained bytes, so the price of admitting
ignorance is a text pass rather than a re-parse and a re-embed.

**`documents.relation_fp` is the fifth, and it reads exactly as `glossary_fp` does one stage
further on.** It carries the canonical `RelationFingerprint`: the extraction strategy's name, a
digest over the rules that decide which `chunk_relations` edges a document contributes, and the
configured middleware chain. Extraction is a plugin's — `[[wikilink]]` is a memory idiom rather
than a markdown one — so an installation with no relation middleware configured records the
`disabled` fingerprint rather than nothing at all, and installing one therefore selects the whole
corpus:

```sql
-- everything a different extractor derived edges from, plus everything nothing has scanned
SELECT id FROM documents WHERE relation_fp IS NULL OR relation_fp <> :installed
```

The `IS NULL` half matters more here than one column along, not less: until something has scanned
a document its relation lineage is `NULL`, so on a first enable that half *is* the corpus, and a
plain inequality would select nothing and report a backfill as finished before it started.

**It is a column rather than a property of the edges**, and the reason is the state with no edges
in it. A document that contains no links records the fingerprint and writes no rows; stored beside
the rows, "the current extractor found nothing here" and "nobody has looked" would be one state —
and since most of a corpus is link-free, every repair would re-select almost all of it and end with
exactly as much outstanding as it started with.

**It is written after publication and only on success.** Extraction runs in `after_store`, over a
document already committed, so there is no publish transaction left to carry it;
`manicule.ingest.pipeline.IngestPipeline._observe` writes it through `set_lineage` on the path
where every hook returned. An extractor that raises leaves the column as it was, so the document
stays selected — where stamping regardless would claim an extractor had run over a document it
failed on.

**`parse_fp` cannot express a re-route, and this is the limit of it rather than a defect in
it.** The query above compares each document against the current fingerprint *of the parser it
records having used*. When a source starts declaring a different media type — because manicule
introduced a profiled one, as it did for Confluence storage format — a different parser would
now read those bytes, but the stored `parse_fp` still names the old parser and the old parser
has not changed. The comparison therefore succeeds and reports the document current. Nothing
else notices either: the bytes are identical, so the content hash agrees, and the source record
has not moved.

There is no number to bump that would fix it. A version states that one parser's output has
changed; here the parser's *identity* changed, and the entry for the new parser is not the one
those documents are compared against. So the axis lives in change detection rather than in
lineage: `Change.ROUTING` compares the media type the source declares now against the one the
document was stored under, at both levels — including level 1, which skips without fetching and
is therefore where a well-behaved connector's corpus would otherwise go stale for ever.
Introducing a media type is exactly the operation that needs it.

### 6.5 Creating and replacing the vector table

**First ingest** creates a private `vectors/workspaces/<sha256>/` namespace, then
`chunks__<fp8>` where `<fp8>` is the first eight hex characters of the canonical fingerprint
hash. It writes `_manicule_meta` in that directory and sets the workspace's
`index_state.vector_table` in the same SQLite transaction that records the fingerprint.

**`reindex --re-embed`** never mutates the live table:

1. Create `chunks__<newfp8>` alongside the existing one.
2. Embed from `chunks.embed_text` into it, in batches, resumable.
3. In one SQLite transaction: update the workspace's `index_state.vector_table`,
   `index_state.embed_fingerprint`, and every `documents.embed_fp`.
4. Drop the old table.

Crash at any point before step 3 leaves the old table live and pointed at; the partial new
table is garbage collected by name. Crash after step 3 leaves an orphan table, swept the same
way. This is the reason `vector_table` is a pointer in §4.6 rather than a constant in the
code — an in-place rebuild has a window in which the index is neither the old thing nor the
new one.

> **Prior art.** The equivalent operation renames the `vectors/` directory aside, resets every
> document to `pending`, clears the FTS table, and instructs the operator to re-sync every
> connector and re-run indexing — a full re-crawl, rung 4, because there is no stored chunk
> text to re-embed from and no retained bytes to re-parse from.

### 6.6 `Filter` — settled elsewhere, and what storage owes it

**This section proposed a shape and declined to close the question.
[`retrieval.md`](retrieval.md) §3 closes it, and the settled shape is what
[#36](https://github.com/mgd43b/manicule/issues/36) built.** What this section proposed and
what shipped differ in three places worth naming, because a superseded proposal that still
reads as current is how a design document becomes a liability:

- **`connector_ids` is `sources`.** The name follows the merged column vocabulary —
  `documents.source`, `DocStore.find_document(source, source_id)` — because a filter field
  that does not match the column it filters is a field people get wrong.
- **Set-valued fields default to an empty set, not `None`.** Two spellings of "no
  restriction" on the type that carries a security boundary is one too many.
- **`workspace_ids` does not push down to a Lance predicate.** It pushes down to *neither*
  store. That is the correction that matters and §4.2 of `retrieval.md` owns it: promoting a
  workspace column into the vector table would create a value that can disagree with SQLite,
  for the same reason §6.2 keeps `deleted_at` and `status` out of it. The scope is applied by
  the hydrating join instead, and `manicule.storage.vectors.EXEMPT_FILTER_FIELDS` names the
  omission with its reason rather than leaving it to look like an oversight.

Unchanged, and still storage's own: **`workspace_ids` is required and is not optional.**
Workspace isolation is a security boundary enforced on every query (`PLAN.md` §14), and a
boundary you can forget to pass is not a boundary. It is a set rather than a single value
because `PLAN.md` §16 has admin cross-workspace search, which is otherwise the exact pressure
that turns a required field back into an optional one. `filter=None` in the protocol therefore
means "no *additional* constraint" — the workspace scope arrives with the store handle, and
`SqliteDocStore` refuses a filter reaching past the workspace its handle serves.

The split between a pushed-down `IN` list and an over-fetch-and-post-filter plan is settled as
a decision procedure rather than as a constant in [`retrieval.md`](retrieval.md) §3.3, with
`prefilter_id_limit` starting at 1000 and every query recording the two inputs that will set
it from measurement.

**One correctness trap regardless of which regime wins.** Over-fetching `k' > k` and
post-filtering does *not* guarantee `k` survivors. The implementation must either expand and
retry, or report the result set as truncated. It must never quietly return fewer than `k` and
let the caller assume the corpus had no more.

### 6.7 Qdrant behind `VectorStore` — the networked alternative

`storage.vector_db = "qdrant"` puts the derived vector index on a server instead of in a
directory. The reason to want that is not performance: it is that an embedded index is owned by
one filesystem, so several processes cannot share one, and a container with no persistent volume
cannot keep one. The reason to be careful about it is that everything §6.2 gets from a local
directory — atomic replacement, a backup that is a directory copy, a corpus that never reaches a
socket — has to be re-established, re-scoped, or given up explicitly. This section is which.

**The row is the same row.** A Lance column and a Qdrant payload field carry the same names,
written from the same object by the same rules: `id`, `chunk_id`, `publication_id`,
`document_id`, `kind`, `lang`, `position`, `chunk_json`, `embed_identity`, `vector_checksum`,
`vector_checksum_version`. Those names, the `Filter` fields a store may answer, and the
read-side integrity verdict live in `manicule.storage.vector_schema`, which imports no database
— so an installation configured for Qdrant does not need LanceDB and PyArrow on disk to know
what a row is called, and the two backends cannot drift into answering one question two ways.
`manicule.storage.vector_paths` holds the rest of what is true without an engine: which
directory a workspace's vectors live in, and the cross-process pin that keeps a generation
there.

**The rule reaches past the row's field names, and it did not always.** A path belonging to
neither backend — opening the store, reporting index state, computing a vector directory,
refusing a re-embed — asks what a store *can do* through a protocol in
`manicule.core.protocols`, never by importing a backend's classes to `isinstance` against
them. `manicule.app.runtime` used to do the latter, and the cost was not an unnecessary
import: LanceDB's extension module is compiled around AVX2, so on a host without it every
Qdrant process took `SIGILL` on its way to being told that it had not configured LanceDB.
`tests/test_import_boundary.py` now drives a Qdrant-configured runtime through those paths and
fails if `lancedb` reaches `sys.modules` at all.

**A collection name carries both scopes, because Qdrant has one flat namespace.** Where the
embedded store gets a workspace's isolation from a directory and a fingerprint's from a table
inside it, here both are in the name: `<prefix>_<workspace digest>_chunks__<fp8>`. Two
workspaces therefore cannot meet, and neither can two installations pointed at one server —
which matters more here than on local disk, because a shared server is the configuration this
backend exists for. The fingerprint itself is one point per workspace in a `<prefix>_meta`
collection, holding the serialized fingerprint and the canonical form beside it; a point whose
two halves disagree is refused rather than resolved, exactly as §6.3 refuses a contradictory
`_manicule_meta`.

**A point id is a UUIDv5 over the physical row id.** Qdrant accepts an unsigned integer or a
UUID and nothing else, and a physical row id is neither in general — for the legacy publication
it is the chunk id verbatim, which is arbitrary text. The derivation is total and deterministic,
so the same row written twice lands on the same point and a retry is an overwrite rather than a
duplicate; the row id is kept in the payload as well, because the derivation does not invert.

**A readback is narrowed to float32 before it is believed, and no further.** §6.2.5 defines the
checksum over the `binary32` values that were persisted. Qdrant stores exactly those, but the
REST transport serializes a stored `float32` as JSON decimal text, and parsing that text yields
a `float64` a few parts in 10⁹ away — enough for every recomputed digest to disagree and for a
healthy corpus to read as entirely corrupt. Narrowing undoes precisely that rounding. It is
deliberately *not* canonicalization, which would also re-normalize and so would quietly repair a
stored vector that had genuinely drifted off unit length — the one thing the checksum exists to
notice. Over gRPC the narrowing is an identity operation, and that is the point: what the store
answers does not depend on which transport an operator configured.

**Filter push-down is the same on both backends, deliberately not wider.** `document_ids`,
`kinds` and `langs` push down; `workspace_ids` is exempt and enforced by the hydrating join
(`retrieval.md` §4.2); everything else is refused. Qdrant could filter a payload on anything
written into it, and a Qdrant-only exception would be easy — and would make dense retrieval
return different rows depending on which store an installation configured, which is the outcome
`retrieval.md` §3.3 exists to prevent. The indexed payload fields are created when the
collection is, and re-declared on every `ensure_ready`: an index is invisible to correctness, so
a half-created one is a corpus that silently gets slower rather than a failure anybody sees.

**The rule is that every field a filter names has an index** — a search restriction, a lookup or
a count — and the test suite holds the list to it from both sides: it drives every operation that
sends a filter and compares the fields those filters name with the fields indexed. The list is
`document_id`, `kind` and `lang` (search), `chunk_id` and `embed_identity` (the reuse lookup),
and `vector_checksum` and `vector_checksum_version` (§6.2.5's count and backfill). All are
`keyword`. The version is a keyword index although it holds a small number, because the value is
the string `"1"` and "records nothing" is asked as a string equality beside an emptiness test: a
string match cannot be answered by an integer index, so one would exist and the count would still
read every payload. Declaring a keyword index over a field that already carries one of another
type — an operator's integer index, say — replaces it.

Local mode creates none of them: the in-process engine ignores payload indexes and warns when asked
for one, so the store never asks, and everything above about an index is observable only against a
server. Two consequences of the loop being the repair. A collection made before an entry joined the
list gains it on the first prepare after the upgrade, with no migration step and no rebuild of the
corpus; Qdrant builds the index online, and `tests/benchmarks/qdrant_checksum_coverage.py` samples
search latency while it does. And that prepare *waits* for the build, deliberately — an index that failed to build must fail the prepare rather than leave a
collection that is quietly slower — so on a very large collection the one request can outlast
`storage.qdrant.timeout_s`. That is reported as a `TimeoutError` naming the setting, not as the
client's empty-messaged transport error; nothing is recorded as prepared, so the next attempt
declares the same indexes again and is safe to repeat, and raising the timeout for that one start
is the remedy if it keeps happening.

**A collection's shape is configuration, and it is applied to the collection that exists.** Seven
settings under `storage.qdrant` choose what a chunk collection costs to hold and to search.
`quantization` is `none` or `scalar` — an int8 copy of every vector, searched in place of the
originals — and `quantization_always_ram` says whether that copy stays in RAM when the originals do
not. `on_disk_vectors` and `on_disk_payload` put the `float32` vectors, and the payload that
carries `chunk_json` and so a second copy of the corpus text, on disk rather than in RAM. `hnsw_m`
and `hnsw_ef_construct` are the graph's shape, and `indexing_threshold_kb` is how many kilobytes of
vectors a segment holds before Qdrant builds a graph for it at all: below that the segment is
searched exactly, and `0` never builds one. Every default is the value Qdrant gives a collection
nobody tuned, which is the collection every installation made before these were settings, so on a
server running its stock configuration an upgrade changes nothing; a server whose own configuration
chose other defaults has its existing collections brought to these values, because the collection
is now described by manicule's configuration rather than the server's. HNSW, quantization and
vector placement are written into the vector's own parameters rather than onto the collection,
because a vector's value takes precedence on the server and a collection-level one somebody set by
hand then cannot leave a change accepted and not in force; payload placement and the indexing
threshold exist only at collection level. The `<prefix>_meta` collection, one point per workspace,
is not shaped.

**None of them is eligibility.** No value changes which rows a filter admits; each moves recall,
memory or throughput. Recall is not nothing — a sparser graph or a quantized copy can let an
approximate search miss a near neighbor, so a dial can change which admitted chunks reach the top
of a ranking — but no dial changes which chunks are candidates at all. That is why they widen
nothing `retrieval.md` §3.3 holds level across the two backends, why they have no embedded-store
counterpart — for the reason `storage.ann_index_threshold` has no Qdrant one — and why neither a
collection's name nor a pipeline's identity carries them. Two shapes of one corpus hold the same
rows under the same name, so changing a dial neither orphans a collection nor re-embeds a row.

**The shape is reconciled on every prepare, not only at creation**, as the payload indexes are. A
setting read only when a collection is created does nothing to the collection every installation
already has: turning quantization on would show in `manicule config show` and in no memory graph,
indefinitely. So `ensure_ready` — run when a process first needs its vector store and again by what
writes to it, ingest, a rebuild and `migrate-vectors` among them, but never per query — reads the
collection back after creating or finding it, and compares each dial *in force* with the configured
shape: the vector's value where it has one, the collection's where it does not, and Qdrant's newer
`memory` placement where a server reports that in place of the flags it replaced. Compared as
written instead, an untuned collection would differ from its own defaults and be rewritten at every
prepare. What differs goes to the server as one `update_collection` carrying only those dials, so
an untuned collection on a stock server is never written to and a server is never asked to
re-optimize for a change that is not one. A change that lands logs one line, `reshaped Qdrant
collection`, naming each dial's old and new value. The same path prepares a migration's destination
(§6.8) and the collection the next ingest recreates after `reset-index`, so each is born in the
configured shape. The payload indexes ride the same loop, which is how a collection made before
the version index existed has it after the first prepare of the release that added one.

**What differs is written where the server will act on it.** Turning quantization off clears it
from the collection as well as from the vector, because a vector with none of its own falls back to
the collection's. A placement change is written in whichever vocabulary the component reported.
Where a vector or the payload reports Qdrant's newer `memory` field it is moved with `memory` —
`cold` for on disk, `cached` for not — and otherwise with the `on_disk` or `on_disk_payload` flag,
because neither vocabulary is safe to write blind: on v1.19.1 `memory` overrides the flag it
replaces, so a flag written to a component that reports `memory` is accepted and does nothing, and
v1.17.0 accepts `memory` and drops it. Quantization needs no such care, since a change to it
replaces the whole scalar configuration, `always_ram` included.

**A change the server accepted and did not apply is refused, not logged.** The collection is read
once more after the update, and any dial still not in force raises `VectorStoreStateError` naming
each setting beside the value the collection has; a Qdrant too old to know a field is the likely
cause, because it takes the request and ignores the field. A setting that reads as in force and is
not is the failure the reconcile exists to close, and a log line nobody reads is that failure by a
longer route. CI runs the server suite against `qdrant/qdrant` v1.19.1 and v1.17.0, one on each side
of the `memory` change.

**The collection is checked before it is shaped, and in-process mode stops there.** A collection
bearing this store's name was made by this store unless somebody made it by hand — on a dashboard,
from a script, by restoring another installation's snapshot. So one this store cannot write or
verify is refused with `VectorStoreStateError` on every prepare: named vectors, a size other than
the embedder's dimension, a distance other than cosine, multivectors, or a datatype other than
`float32`. Each is
a mismatch nothing else refuses. The wrong size fails every write with a server error that names no
cause, another distance ranks with scores nothing here was calibrated against, and another datatype
is the next paragraph. The refusal names `manicule reset-index`, which discards this workspace's
collections for the next ingest to recreate, or a `storage.qdrant.collection_prefix` of this
installation's own. `qdrant-client`'s in-process mode, a test convenience no installation serves
from, runs that check and nothing after it: it drops the collection-level half of a shape at
creation and ignores `update_collection` without saying so, so it is asked for no reconcile, just
as it is asked for no payload indexes.

**The datatype is deliberately not a setting.** §6.2.5's checksum is taken over the `binary32`
values a point stores, and a `float16` or `uint8` collection hands back other numbers — measured on
a v1.19.1 server. Every row would recompute as `mismatched`, read `CORRUPT` and drop out of search
while every request succeeded, and nothing repairs that from inside: `vector-checksum --yes`
selects only rows that record no checksum, and `migrate-vectors` copies each row's checksum
verbatim from its source (§6.8), so a migrated row would arrive already corrupt. Qdrant fixes a datatype at creation besides —
`VectorParamsDiff` has no field for it, and a raw `PATCH` carrying one is accepted and ignored — so
the setting could only ever have been the creation-only kind the paragraphs above refuse to be.
Scalar quantization is the memory saving that keeps the checksummed originals: the int8 copy is
what the graph searches, and the `float32` vectors are what a readback returns and what every
score is taken against.

**Search asks for rescoring, because Qdrant's default would score against the copy.** Qdrant does
not rescore a scalar-quantized search unless asked — on v1.17.0 and v1.19.1 a query identical to a
stored vector scores 0.9994 against the int8 copy and 1.0 against the original — and a score taken
against the copy is a score against bytes no checksum covers, which is exactly what `search`
refuses to rank on elsewhere (a point whose vector fails its checksum is dropped rather than
ranked). So every ranked search sends `rescore = true`: the copy picks the candidates, and the
`float32` originals score and order them. Oversampling stays at Qdrant's default, so which
candidates the copy picks is the recall quantization trades. On a collection without quantization
the parameter asks for nothing, which is why it is sent regardless of the configured shape.

**What this backend does not have, said plainly.**

- **No ANN lifecycle.** Qdrant builds and maintains its own HNSW index on its own schedule, so
  there is no build for an operator to trigger and no partition count to choose. What an
  installation does choose — the graph's shape, the segment size at which one is built, and
  whether a quantized copy is searched — is the collection shape above: a property of the
  collection that the server acts on, not a lifecycle manicule runs. The store does not
  implement `AnnIndexMaintenance` at all rather than reporting an IVF-PQ lifecycle for an index
  manicule neither built nor can replace; `storage.ann_index_threshold` is read only by the
  embedded store, and is not `storage.qdrant.indexing_threshold_kb` under another name — one
  counts vectors in a corpus, the other kilobytes of vectors in a segment. Every surface reports
  no index state rather than an empty one (§6.2.2 is the reason that distinction is kept).
- **No shadow generations, and therefore no durable re-embedding.** §6.5's replacement is a
  directory swap behind a SQLite pointer, and `manicule.app.runtime` refuses a durable re-embed
  by name on any backend that does not implement it — by asking whether `storage.vector_db` is
  the embedded backend *and* whether the handle satisfies `PublicationBoundVectorStore`, rather
  than by naming the class that does. Both halves, because neither is sufficient: the protocol
  alone would admit a third-party store that happens to offer a publication surface, and what
  the refusal guards is not the question but the orchestration behind it, which builds shadow
  generations over a Lance directory outright. The configured name alone would trust a name
  over what a plugin actually registered under it. Refusing is the whole of the design here: a
  half-built generation mechanism on a second engine is how two stores come to disagree about
  which generation is live. §6.9 is what it would take to lift this, and why it is a design
  decision rather than an implementation task.
- **No atomic insert-if-absent.** §6.4 keys a physical row by publication plus chunk so that
  staging a replacement cannot overwrite the generation retrieval is serving, and the embedded
  store gets that from one `merge_insert` commit. Qdrant offers neither a conditional insert nor
  a compare-and-set, so the same rule is kept by a read followed by a write — which covers the
  case it is actually for, one worker replaying its own checkpoint, and does not close a window
  between two concurrent writers of one publication. What that window can cost is bounded by
  what two such writers can disagree about: the id is derived from the publication and the
  chunk, the payload from the chunk, and the vector is a pure function of the chunk's embedding
  input under a fingerprint both writers had to match to get here.

**A derived reset is not on that list, and for one release it was.** `reset-index` refused on
every backend but the embedded one, which made the operation an installation reaches for when a
derived index has to be rebuilt the operation this backend could not run: renaming files changes
`source_id` and orphans their documents, a partial sync leaves the index disagreeing with the
corpus, and the answer to both was scaling the deployment to zero and dropping collections
through Qdrant's HTTP API from outside the cluster (#377). Deleting the rows needs no capability
at all — the reset sweeps the tombstones §6.4 wrote and deletes by physical row id, which every
store does. What no tombstone names is the storage around them: here the collection, the payload
indexes created with it, and the meta record naming the model this workspace's vectors came
from. That record is the part that matters, because it outlives the rows and refuses the *next*
ingest under a different embedder. `ResettableVectorStore.reset_storage` is the reach for it,
and this store implements it — every collection whose name carries this workspace's digest, plus
this workspace's point in the shared meta collection, which is shared and therefore keeps its
other rows. Matched by name rather than resolved through the record, because a workspace that
has held two embedding spaces has two collections and the record names one of them — and matched
on the *whole* name rather than its opening, because `collection_prefix` is free text and two
installations sharing a server can choose prefixes where one contains the other. `foo` here and
`foo_<that workspace's digest>` there puts every collection the second installation owns behind
the first one's ownership prefix, so a reset matching on an opening would delete a stranger's
corpus; requiring the fingerprint-space segment as well means a name counts as ours only when
the digest is immediately followed by what the naming rule puts there. The cost of ignoring the
advice in §6.5 stays what that section says it is. A backend implementing neither this
capability nor the publication surface still has its rows deleted, and the reset reports
`vector_store_removed` false rather than implying it did more.

**The corpus leaves this machine, and configuration says so before it does.** The chunk travels
with the vector (§6.2), so a vector store on another host is an egress path for document *text*
rather than merely for embeddings — and it is one the model-endpoint classification in
`generation.md` §7 cannot see, because that records model endpoints and a database is not one.
`Settings.policy_problems()` therefore refuses `vector_db = "qdrant"` at a non-loopback endpoint
when `security.data_policy.cloud_allowed` is false, and refuses it outright when any
`local_only` source is configured — because `local_only` rests on search staying local, and
indexing into a remote store sends those documents' text off this machine before any question is
asked.

### 6.8 Moving a corpus between backends

An installation that has been running on the embedded index and now wants it on a server has a
problem §9.4 states and does not solve: SQLite keeps `chunks.embed_text`, exactly what the
embedder saw, and keeps no vectors at all. So pointing `storage.vector_db` at an empty store
makes every chunk read `ABSENT` on the reuse path (§6.2) and the next ingest is a full forward
pass of the embedder over the corpus. The two postures §9.4 offers — treat the index as
disposable, or restore a snapshot the destination took for itself — are both answers to "the
vectors are not here". Neither is an answer to "the vectors are right here, in a directory, and
I want them over there".

`manicule migrate-vectors` is that third answer, and it is cheap for the reason this whole
section is short: **the row is already the same row.** A Lance column and a Qdrant payload
field carry the same names under the same rules, written down once in
`manicule.storage.vector_schema` (§6.7). A migration is therefore a read in one shape and a
write in the same shape, and the only arithmetic between them is the point id, which is derived
from the physical row id rather than stored.

**The copy names no backend, and what ships is narrower than that.** The engine asks the source
for `InspectableVectorStore` and the destination for `AdoptingVectorStore`, both in
`manicule.core.protocols`, so neither is named in it — the same rule §6.7 states about asking a
capability of the object rather than of the module that would implement it. **A backend added
later is a *destination* by implementing `AdoptingVectorStore` and nothing else.** Becoming a
*source* takes more than the capability, because finding the generation to read is not a
capability: `manicule.app.runtime` resolves a workspace's vector directory, a published
generation pointer and a filesystem pin, all of which are the embedded store's. So what the
command does today is LanceDB to whichever adopting destination is configured, and the
generality is real on exactly one side of it. The two halves are separate protocols because the backends are not symmetric: the
embedded store is the one installations start on and therefore read *from*, a networked store
is the one they move *to*, and one combined protocol would make every backend claim both in
order to offer either.

**Adoption carries the row; it does not rebuild it.** `upsert` takes a chunk and a vector fresh
from an embedder and derives the checksum and the embedding identity on the way past, which is
right there and wrong here. A checksum recomputed over a vector that arrived from another store
describes whatever arrived — so a row whose numbers had already drifted would be written with a
fresh digest certifying the drift, and §6.2.5's whole mechanism would report the corpus as
healthy forever. The identity is carried for a second-order version of the same reason: it is
derived from the configured `embed_text` middleware, so recomputing it on an installation whose
middleware had moved since the rows were written would make every reuse lookup miss, and the
corpus would be re-embedded by the operation performed to avoid re-embedding it.
`assert_vector_store_adopts_rows_verbatim` is the conformance suite, and `tests/fakes.py`
carries the two plausible wrong implementations it catches.

**No embedder is built.** The fingerprint comes from what the source recorded beside its
vectors, cross-checked against `index_state.embed_fingerprint`. Asking the configured embedder
would make moving an index impossible on a machine whose model runtime is broken or whose
weights are absent — which is a machine that still deserves a working index and is
disproportionately the machine somebody is migrating off. Same argument as §6.2.5's coverage
read.

**Every refusal here exists because the alternative is a plausible-looking success.**

A real migration takes the exclusive side of the derived-index barrier **before** the preflight reads anything,
rather than around the copy. Both reads that decide whether it may proceed — whether a
generation is in flight, and which one `index_state.vector_table` names — are worth what they
are worth only while nothing else can move them. Guarding the copy alone leaves a re-embed free
to start after the in-flight check, and a generation free to publish after the pointer is read:
the migration then holds the superseded source and its retarget overwrites the newly published
pointer with the old space. §8's writer lock closes neither, because it excludes other
*processes* and both of these are tasks inside one served one. A plan takes no barrier, because it
writes nothing and is meant to be runnable while a sync is in flight.

- *The configured store is the one being read from, or cannot adopt rows.* Migrating requires
  the installation already point at its destination, which is also what puts
  `Settings.policy_problems()` in front of the copy: a corpus configured `local_only` is refused
  before a chunk of text leaves the machine (§6.7).
- *The source records no fingerprint, or one that disagrees with `index_state.embed_fingerprint`.*
  The physical metadata says what the vectors are; the recorded one says what every later
  ingest will expect them to be. A directory swapped in from elsewhere makes them differ,
  and copying then moves one model's vectors under another model's name.
- *The copy ends short.* The destination is counted at the end rather than the writes
  being trusted, because those answer different questions.
- *A rebuild or durable re-embed is in flight.* An unpublished generation is still being
  written, so a copy captures a moment rather than a generation — and its rows carry replay
  lineage in four `source_*` columns a destination is under no obligation to have a home for
  (§6.4), so moving them can drop the provenance a resumed replay reads.
- *No embedded index to move.* Reporting "copied 0" for a workspace that never indexed implies
  it moved something.
- *The destination already holds rows.* Merging would mix this corpus with rows whose
  provenance nothing here can establish — another installation sharing a prefix, or what an
  interrupted migration left behind. `reset-index` clears it deliberately.
- *A source row's recorded checksum no longer describes its vector.* This one stops the copy
  outright. Carried across, the damage arrives somewhere the original is no longer there to be
  compared against; skipped, the destination is quietly short of the corpus and nothing
  downstream asks a vector store whether it is complete.

The verification happens as rows are read rather than in a pass of its own, and the cost of that
is worth naming: a corrupt row is found after earlier rows have been written, so the refusal
leaves a partially populated destination. The alternative is a second full read of every vector
before the first one moves, which doubles the work on every healthy corpus to improve the
diagnostics on a damaged one — and the partial destination is cleared by the reset the next
attempt requires anyway.

**A plan creates nothing.** `storage_name` is arithmetic and the counts read what the
destination already recorded, so `migrate-vectors` without `--yes` leaves an installation that
decided not to migrate exactly as it found it, rather than leaving an empty collection on a
shared server carrying this installation's workspace digest.

**What it establishes, and the two things it does not.** It establishes that every row the
source held reached the destination with its numbers unchanged and its recorded checksum still
describing them. That is a claim about a *backend*, not about arithmetic in the abstract, and it
is checked against a real server for the reason §6.7 gives about the readback: a store whose
distance is cosine may re-normalize on write, and whether that moves a stored `float32` depends
on the implementation. `qdrant/qdrant` does not move it — measured at 0 of 500 random unit
vectors — while `qdrant-client`'s in-process mode, which is a Python reimplementation and not
the thing an installation runs, moves roughly one in eleven by a single ulp. So the fidelity
assertion belongs to the server suite, and a backend added later owes the same evidence rather
than the same assumption. It does not establish that the *source* held everything the corpus expects —
which is why the report prints `expected_rows` from `chunks.vector_id` beside `source_rows`
rather than folding them into one verdict, since a faithful copy of an already-short index is a
different situation and a different repair. And it does not establish that the destination will
keep them: backup is still §9.4's problem, and the vectors' durability becomes the
destination's own.

**One relational repair, performed by the migration because it is the migration that creates the
need.** `index_state.vector_table` holds either `chunks__<fp8>` or a `reembed-…` generation
pointer, and a pointer names a *directory* under the embedded root. The destination has no
generations, so left alone the pointer survives the move and goes on naming something the
configured backend has never heard of — the state `reset-index` already refuses with "the
corpus was moved between backends with a rebuild still pending". A completed migration
therefore retargets it to the space name. The next ingest would correct it anyway; between the
two, `doctor` and the backup manifest would report the wrong thing with nothing indicating that
they were wrong.

### 6.9 What durable re-embedding on a networked backend would take

§6.7 refuses it, and that refusal is honest rather than permanent. This is what lifting it
costs, written down because the expensive part is a decision rather than an implementation.

**The orchestration is already backend-neutral.** `manicule.ingest.reembed` — the state machine
— is written entirely against four protocols and names no engine. The Lance-specific half is
`LanceShadowGenerations` in `manicule.storage.reembed`, and it reaches past the vector-store
protocol in eleven places: six are filesystem operations with no vector-store analog, and four
are `LanceVectorStore` methods that are on no protocol at all — `open_existing`,
`upsert_snapshot`, `inspection_pages` and `storage_revision`. `PublicationBoundVectorStore` is
therefore a necessary and nowhere near sufficient condition: implementing its eight methods on a
second backend satisfies the capability check and leaves the thing that actually executes a
re-embed untouched.

**The blocker is a correctness property, not a missing method.** `storage_revision` returns
Lance's monotonic table commit version, and the seal protocol is built on it: it fences before
inspection, again after it, and again between inspection and seal, it is a field of the sealed
inspection, and it is a seal precondition. What it buys is that the bytes sealed are the bytes
inspected with nothing written in between, established without re-reading the corpus. Qdrant
exposes no such counter — `collection_info` reports a point count, and a count is not a version,
because a delete and an insert of equal cardinality are invisible to it. The SQLite lease
catches a *cooperative* writer and is genuinely strong; `storage_revision` exists precisely
because the lease is a SQLite fact and the rows are not, so it catches a writer that never took
the lease. On a shared server — the configuration this backend exists for — that is the
realistic case rather than the hypothetical one.

**The proposed route is an alias swap, and it reshapes the contract rather than porting it.**
Build the new generation into a differently-named collection, never mutate it after seal, and
flip `update_collection_aliases` — which is atomic server-side, and which the in-process mode
the suite runs on implements for real and resolves reads through, so the path is testable
without a server. The seal then rests on immutability-after-write plus an atomic pointer flip
instead of on an observed version.

**The open decision, stated plainly: this weakens what `ShadowInspection.storage_revision`
means.** It stops being one measurement and becomes a backend-specific claim, which is exactly
the drift `manicule.storage.vector_schema` exists to prevent. That is a trade worth making or
refusing deliberately, and it is the reason this section proposes rather than schedules.

Three smaller problems, all real and none of them the blocker:

- The fingerprint record is one point per workspace at a fixed id, and its payload names a
  single collection. A shadow build has two, so the record needs a second pointer or the design
  has to keep the pointer only in `index_state`.
- `ensure_ready` refuses a fingerprint that does not match the recorded one, which is exactly
  the situation a re-embed to a new model creates. It would refuse the shadow before the first
  point.
- `owns_collection` matches `chunks__<fp8>` with `fullmatch`, so a decorated shadow name would
  be *leaked* by `reset_storage` rather than deleted. Widening it is what that function's own
  docstring warns costs a stranger's corpus, so it has to move in lockstep with the naming rule.

What transfers for free is more than it looks: `index_state.vector_table` is already a `Text`
column that the publish compare-and-swap treats as an opaque token, so the fencing half of
`manicule.storage.reembed` — which is pure SQLAlchemy — needs no change at all.

---

## 7. Retained original bytes

`docs/contracts.md` §2: *`original_ref` points at the retained source bytes, so re-parsing
never means re-fetching.* That is rung 3 of the ladder, and it is the only thing standing
between a parser bug fix and a full re-crawl.

**Content-addressed, immutable, sharded.**

```
<data_dir>/blobs/sha256/ab/cd/abcd1234…      (+ .zst when compressed)
```

`original_ref` stores the bare hash and is a foreign key to `blobs.hash`; the `Document`
domain object presents it as `blob:sha256:<hex>` so nothing downstream depends on a
filesystem path and the data directory can move.

**Why content-addressed.** The same PDF attached to forty Confluence pages is stored once.
Immutability means the directory is safe to copy at any moment, incrementally, with any tool.
And verification is free: a blob whose bytes do not hash to its own name is corrupt, and
`doctor` can say so without a reference copy.

**Write ordering: content first, reference second.** Write to a temporary file in the target
directory, fsync, rename into place, insert the `blobs` row, and only then write the
`documents.original_ref` that points at it. A reference therefore always resolves. Deletion
runs the ordering in reverse.

**Admission is constant-time, and exact.** `BlobStore` refuses a new blob when the retained
bytes no document or version references yet, plus the new blob, would pass
`ingest.max_acquired_blob_backlog_bytes`. During a first sync nothing is published, so that sum
is every blob the run has retained. It is the row of `blob_backlog_totals`, kept by triggers on
`blobs`, `documents` and `document_versions` in the transaction that changes them: a blob enters
the total when its row appears unreferenced or loses its last reference, and leaves it when its
row is deleted, goes `gc_pending`, or gains a reference. `blob_backlog_members` records which
blobs are in and what each added, so entering and leaving are idempotent: a document and its
version that share a blob are deleted by one cascade, and each deletion finds the blob
unreferenced. A scan of `blobs` against the two
reference tables per admitted blob made a 200,000-message first sync spend about 0.8 CPU-seconds
per message at the end, under the writer lock ([#492](https://github.com/mgd43b/manicule/issues/492)).
The total is a fast path, not the only path. It is read only when no unpublished row has a
`stored_bytes` that is not an integer and no sum has passed what SQLite stores as an integer
(`inexact`, which is never cleared: taking the overflow back off would leave an integer that has
lost its precision). Otherwise admission scans, which is exact and linear in the backlog, and a
corrupt size still refuses the write. The triggers live on `documents`, so a migration that rebuilt that table would drop
them; `tests/test_storage_blob_backlog.py` fails if any is missing at head.

**Compression** with zstd for text-ish media types, recorded per blob. `size_bytes` and
`stored_bytes` are both kept because they answer different questions.

**Not everything is retained.** Above `max_original_bytes` (default 256 MiB) the bytes are
dropped, `original_ref` is `NULL`, and `original_omitted_reason` says why. A 4 GB video
attachment should not silently double the data directory. This is the same rule as `Unlocated`
in `docs/contracts.md` §1: absent with a stated reason, visible in diagnostics, never a
silent partial success.

**Garbage collection is mark-and-sweep, never refcounts.** A refcount is a number that has to
survive every crash in every path that touches it, and when it is wrong it is wrong silently
in both directions. The sweep is a query:

```sql
SELECT hash FROM blobs WHERE hash NOT IN (
    SELECT original_ref FROM documents           WHERE original_ref IS NOT NULL
    UNION
    SELECT original_ref FROM document_versions   WHERE original_ref IS NOT NULL
    UNION
    SELECT blob_ref     FROM acquisition_records WHERE blob_ref IS NOT NULL
    UNION
    SELECT blob_ref     FROM acquisition_markers WHERE blob_ref IS NOT NULL
)
```

These four are all the roots, and **none is conditioned on a document's status**. A soft-deleted
document is a root, and so is one `reset_derived` left `deleted` with its bytes (a rebuild reads
them), so a status predicate here would destroy bytes a rebuild needs. A deleted document stops
being a root by having its reference *cleared* — which is what the purge does (§8.2) — and not
by being filtered.

For each candidate: delete the row in a transaction, **then** unlink the file. Crashing
between the two leaks a file, which a directory scan against `blobs` reclaims on the next
pass. The reverse order would leave a row pointing at nothing, which is a broken reference
rather than wasted disk. Every ordering decision in this document resolves the same way:
prefer the failure that costs space over the failure that costs correctness.

**Retention.** The live document's bytes are kept for as long as the document is live, and
while it is in the trash. When the sweep purges it after `ingest.soft_delete_grace_s` (§8.2) the
purge clears `original_ref` on the document and on every one of its versions, in the same
transaction as the status flip, and records on the document that the bytes were released rather
than never kept. That applies to every soft-deleted document past the grace period, whatever
deleted it — a reconciliation, a `document delete`, a collection's `orphans` move — and only to
purges from then on: a document an older sweep flipped to `deleted` before it released bytes still
holds its reference, the sweep never selects a `deleted` document again, and it keeps its bytes
until it is hard-deleted.

**When the file is actually gone.** Clearing the references is necessary and not sufficient:
a durable sync also journals what it acquired, and `acquisition_records.blob_ref` and
`acquisition_markers.blob_ref` are roots of their own. The journal's cleanup
(`cleanup_acquisition_history`) starts pruning a run's rows once the run has been settled for
30 days. Each durable sync prunes up to 500 journal records. A separate job on
`ingest.sweep_interval_s` drains expired history in transactions of up to 500 records,
releasing the writer between pages. Vector and soft-delete maintenance have their own task.
The first page retires a partially pruned manifest from reuse and rebuild. The file is deleted
by the first scheduled blob
collection after **both** have let go: the document's reference, released at the purge (the grace
period after the delete), and the journal's, which lapses once cleanup reaches the document's
last journal record. Both retention periods run concurrently. For a document the source deleted,
the last run that listed it came just
before the deletion was noticed, so with the defaults the file goes about a grace period after
the deletion, plus the wait for the next sync and the next sweep. A document deleted while the
source still lists it is different: every run that lists it records a new reference to the same
bytes, and the file stays for as long as that continues. An installation that stops syncing keeps
the journal, and with it those bytes.

**What else holds a journal run, and so its bytes, past the 30 days.** The cleanup only removes a
run that has no unfinished records (a record still `discovered`, `acquiring`, `acquired`,
`indexing` or `retry` keeps it), no acquisition marker, no unfinished replacement run naming it as
its predecessor, and no derived generation or generation snapshot naming it. The last is the one
that surprises: a rebuild's snapshot run, and the bytes it retained, stay until that generation is
cleaned up or the snapshot is deleted on purpose (`lifecycle_cleanup_generations`,
`lifecycle_delete_snapshot`). So the lifetime stated above is the floor for a document in a plain
installation, and an installation that rebuilds keeps more.

Prior versions' bytes are kept for a bounded window — 30 days,
`manicule.storage.history.DEFAULT_VERSION_BYTES_RETENTION_S` — because a chatty wiki otherwise
grows the blob store without bound. This is a real policy decision that no existing document
made.

**How that window is enforced, and what it does not delete.** A `document_versions` row appears
in the mark-and-sweep query above, so **recording a version pins its bytes** for as long as
`original_ref` is set. `VersionStore.release_expired_versions(cutoff)` is what lets go: it
clears `original_ref` on versions superseded before the cutoff and leaves the row, because the
history is a permanent record and costs almost nothing while the bytes are the whole cost. The
release is written onto the row rather than left to be inferred — "never retained" and
"retained and since reclaimed" are different facts and a bare `NULL` is both, which is the same
reason `documents.original_omitted_reason` exists.

It is a constant rather than a configuration setting, and that is the honest position rather
than the tidy one: the release is an operator's action (`lifecycle_release_history`; the
scheduler only plans it), and a setting nothing reads is a promise nothing keeps.

**Blob collection is scheduled.** `collect_garbage` runs as the last step of every unblocked
vector-sweep pass (§8.2), on `ingest.sweep_interval_s`, and by hand through `manicule
sweep-vectors`. It is not tied to a purge having happened, because references lapse through paths
the sweep does not see — the journal cleanup above, a history release. The scheduled call skips
unreferenced blobs younger than a day: a blob is written before the document that references it
commits, and a collection racing that window would delete bytes a publication is about to point
at. It holds the backup lock shared (§9.1), so a backup in progress makes it decline.

### 7.1 What the data directory now contains

Stated here rather than tracked elsewhere, on the same principle as the permission-awareness
warning in `docs/connectors/confluence.md` §9: this is a consequence of a design decision, and
it should ship with the design rather than be discovered by whoever finds the directory.

**Before retention, `<data_dir>` held derived artifacts** — extracted text, vectors, metadata.
Recovering the source documents from it would have been lossy and partial.

**With retention it holds the corpus itself.** Every PDF, every attachment, every page body,
byte-identical to what the connector fetched. And because the source's own restrictions do not
travel with it — content is fetched as the sync user, per `docs/connectors/confluence.md` §9 —
the directory accumulates everything that user can see, now in original form. Reader groups
(§4.8) restrict what a search returns; they do not change what is on disk. Two consequences follow, and
both are storage's to handle:

**Permissions are part of the layout.** `<data_dir>` and everything under it is created
`0700`/`0600`, owned by the running user. `doctor` fails — not warns — if the directory is
group- or world-readable, and names the offending path. A default that depends on the
operator's `umask` is not a default.

**`manicule backup` refuses a group- or world-readable target** unless
`--allow-insecure-target` is passed, and creates its own output `0700` with the snapshot
database and the manifest `0600`. §9 makes backup a routine, exercised operation, which makes
an unprotected backup the most likely way a copy of the corpus ends up somewhere it should not
be. A procedure that is safe only when performed carefully is not safe.

The mode is **asked for and then checked**, and the difference is the whole of
[#60](https://github.com/mgd43b/manicule/issues/60). `mkdir(mode=0o700, exist_ok=True)` applies
`mode` only when it creates the directory, so this paragraph previously described a refusal
that existed nowhere and a mode that a pre-existing target — an operator's `~/backups`, a
mounted volume, the second run into the same place — never received. `create_backup` now
`stat`s the target after creating it and refuses on any group or other bit, naming the path and
the mode as `doctor` does. Checking afterwards also covers what creation alone cannot: a
default POSIX ACL can hand back a directory wider than the one requested.

**One check, not one per command.** The rule lives in
`manicule.storage.engine.secure_output_dir` and both `backup` and `export` call it, because
`export` writes the same bytes to the same kind of directory and had none of this — it asked
for no mode at all ([#68](https://github.com/mgd43b/manicule/issues/68)). Two copies of a
security check are two checks that eventually differ, and the one that differs is the one
nobody reads. It raises `InsecureTargetError`, which describes the *destination* rather than
the operation carrying the bytes, so a caller has one thing to catch for both.

**What is genuinely not storage's to decide** stays with the security surface
([#19](https://github.com/mgd43b/manicule/issues/19)): encryption at rest and its key
management, whether retention is opt-out per connector, and the deployment-guide wording. The
disclosure itself is discharged here. Team mode ([#13](https://github.com/mgd43b/manicule/issues/13))
changed who may *reach* the data directory's contents through the surfaces, not how the
directory is protected on disk.

---

## 8. Two stores, one crash

### 8.1 The invariants

| | |
|---|---|
| **I1** | Every servable chunk has a row in `chunks`. Retrieval hydrates through the inner join in §6.2, so this is enforced by construction, not by convention. |
| **I2** | The vector store may be a **superset** of active `chunks`, whichever backend holds it. Each vector row names a publication, and hydration admits it only when that value equals `documents.publication_id`; staged and retired vectors are therefore inert and sweepable. |
| **I3** | One SQLite transaction replaces the document, chunks, glossary rows and all four lineage values and flips `documents.publication_id`. That flip is the commit point: readers see the complete old publication or the complete new one. |
| **I4** | FTS5 cannot diverge from `chunks` at all, because the triggers in §6.1 run inside the same transaction as the row change. Its only failure mode is corruption, which `integrity-check` detects and `rebuild` fixes for free. |

### 8.2 Ingest write order, and every crash window

1. Derive a content-addressed publication id from the document, chunks, vectors and stage
   fingerprints. Vector values are normalized and rounded to the exact float32 representation
   a vector store persists before hashing — `canonical_stored_vector`, which both backends write
   through — so a reused vector's read/write round trip keeps the same id.
2. Write vector tombstones for that publication's physical row ids, then stage every vector.
   The logical chunk id remains stable; the physical id includes the publication, so changed
   `embed_text` cannot overwrite the vector the active revision still uses. Non-legacy rows are
   insert-only: because the publication id hashes the normalized vector values too, a stale
   generation completing an external Lance write after takeover cannot replace a successor's
   row. It can only leave an inert, tombstoned row that no relational pointer selects.
3. In one SQLite transaction, replace the document, chunks, glossary and lineage; set
   `documents.publication_id`; retire the old publication's vector ids; and clear the new
   publication's tombstones. For durable connector attempts, the transaction's first statement
   is a conditional write validating the exact workspace/run/owner/generation and unexpired,
   unsettled, non-superseded lease. It holds SQLite's writer lock through the complete flip, so
   takeover and publication are ordered rather than separated by an awaited guard.

- **Crash before or during 2** — SQLite still points to the old publication, so its document,
  chunks, glossary, lineage and vectors remain wholly servable. Any staged rows are rejected by
  hydration and remain named by tombstones for the ordinary vector sweep.
- **Crash before 3** — the same. Having every new vector is necessary but not sufficient to
  publish; no relational state moved.
- **Crash during 3** — SQLite transaction, so readers see all of the old publication or all of
  the new one. There is no interval with new chunks and old lineage, or vice versa.
- **Crash after 3** — the new publication is complete. Retired vectors may still exist, but
  their publication no longer matches the document and the tombstone sweep reclaims them.

Every non-failed zero-chunk conclusion uses step 3 too: parser-empty, container, unsupported,
middleware-skipped and chunker-empty. It stages no vectors, but it still performs the same
compare-and-swap and atomic relational flip; an empty result is not an escape hatch around the
publication boundary.

**Deletion is deferred, always.** Soft-deleting a document sets `deleted_at` and touches
nothing else: chunks stay, vectors stay, FTS rows stay, and all of them become invisible at
the join. Restore is clearing the timestamp — no re-embed, no re-parse, no re-fetch. Hard
deletion cascades to `chunks`, whose `AFTER DELETE` trigger records each row's stored physical
`vector_id`. That includes container-member and workspace cascades. A pre-existing legacy logical
tombstone is never cleared while publications turn over, because it may still name an old row
awaiting its first sweep. The sweep removes every named row from the vector store later.

**Soft delete is idempotent and does not restart the clock.** A second delete of an
already-deleted document leaves the original `deleted_at` alone. This is not politeness: §11.2
of [`ingest.md`](ingest.md) has reconciliation soft-deleting on *every* pass over a source that
no longer has the document, so "deleted repeatedly" is the ordinary case rather than an abuse.
Refreshing the timestamp would make the grace period never expire, the sweep never reclaim
anything, and the vector-table dilution this whole trade exists to bound grow without limit —
with every individual operation looking correct.

**Deferred deletion is not free, and the cost lands on retrieval.** "Invisible at the join"
is true of the *result*, but the rows are still in the derived indexes and still compete for
top-`k` slots before the join runs. A document soft-deleted an hour ago can crowd live
content out of a result set entirely. The two legs pay for this differently:

- **The lexical leg does not pay.** FTS5 and `documents` are in the same database, so the
  filter and the `LIMIT` go in one statement and `k` means `k` live rows (§6.1).
- **The vector leg does pay**, and cannot be fixed the same way: `deleted_at` and `status`
  live in SQLite, not in the Lance table, so the ANN search selects its top-`k` before
  anything can filter on them. It must over-fetch and expand-retry — the trap already named
  in §6.6, now with a guaranteed cause rather than a hypothetical one.

Promoting `deleted_at` into the Lance table would fix that and is rejected: it makes every
soft delete a write to the vector store, which is exactly the coupling deferred deletion
exists to remove, and it re-introduces a value that can disagree with SQLite.

**So the sweep also collects soft-deleted documents, after a grace period.** Within
`soft_delete_grace` (default 30 days) restore is free. After it, the sweep purges the document:
its chunks and vectors go, and **so do its retained bytes** — `original_ref` is cleared on the
document and on each of its versions, and `original_omitted_reason` is set to say the bytes were
released after the grace period rather than never kept. Restore then costs a re-sync from the
source, rung 4, which can fail; there is nothing left to re-parse (§11.6). This is a real trade
rather than a free lunch: unbounded free restore would mean unbounded dilution of every vector
search, and a deleted document that pinned its raw bytes forever would make "deleted" mean "no
longer searchable" and nothing more. `doctor` reports the soft-deleted fraction of the vector
table so the over-fetch factor can be set against a measured number.

**The purge is one transaction** (`purge_document`): it re-checks that the document is still in the
trash, deletes its chunks (the trigger below writes their vector tombstones in the same
transaction), sets `status = 'deleted'` and releases the references. One transaction because the
sweep selects on `status != 'deleted'`; a crash between a status flip and a release would never be
retried and would pin the bytes forever. The re-check is the `UPDATE`'s own predicate, so a restore
that lands after the sweep selected the document wins — nothing is changed — and so does a restore
followed by a second delete, which restarts the clock. The vectors are deleted after the commit;
a crash in between leaves them to the tombstones. The release does not apply to documents
`reset_derived` leaves `deleted`: the selection skips them, and their bytes are what a rebuild reads.

```sql
CREATE TRIGGER chunks_ad_tomb AFTER DELETE ON chunks BEGIN
  INSERT OR IGNORE INTO vector_tombstones(chunk_id, deleted_at)
    VALUES (old.vector_id, datetime('now'));
END;
```

This is the one place a SQL-side timestamp is acceptable, because nothing orders or compares
`vector_tombstones` against another table's timestamps — the sweep reads the whole table. It
is called out so the §3.3 rule reads as absolute where it matters.

> **Prior art.** Soft delete there sets `deleted_at` in SQLite and *hard*-deletes the vectors,
> with a comment noting LanceDB has no soft delete. Restoring a document therefore means
> re-embedding it. Making the join the filter means the vector store never needs to know that
> a document was deleted.

**Why a tombstone table rather than an anti-join sweep.** Sweeping by comparing all Lance IDs
against `chunks` races with concurrent ingest: an ID written after the scan began looks like
an orphan, and the sweep deletes a live vector. A tombstone list only ever names things that
*were* deleted, so it cannot. It is also cheap — the sweep reads a small table instead of the
whole index.

The runner lives in `manicule.ingest.sweeps` and is scheduled rather than triggered by
deletion. Its ordering is this document's ordering: the vectors go first and the tombstones are
cleared second, so a crash between them costs one wasted pass rather than a live vector with
nothing left to record that it should go. For a purged document the order is the other way
round — the transaction deletes the chunks and so writes the tombstones, then the vectors are
removed — which is equally safe, because the tombstones exist before anything is removed.

**What schedules it.** A served process runs one bounded pass every
`ingest.sweep_interval_s` (default one hour), retiring `ingest.sweep_batch` tombstones,
purging documents past `ingest.soft_delete_grace_s` and then collecting unreferenced blobs (§7).
It reports the count of each — never an id or a hash. The first pass is one interval after
startup, not at startup: restarting the server is something an operator does deliberately and
often, and a restart that immediately began deleting would make it an event rather than a
no-op. `manicule sweep-vectors` runs the same pass by hand, for draining a backlog now rather
than at the next interval.

Until that loop existed the trigger wrote tombstones and nothing read them
([#261](https://github.com/mgd43b/manicule/issues/261) found the same shape of gap one section
up). A chunk that was deleted or re-chunked left its vector in the table permanently, competing
for top-`k` slots ahead of the join that hides it, and a soft-deleted document's grace period
never expired because nothing was watching for it to. Three settings described the cadence of a
loop that did not exist.

**What it yields to, stated exactly.** The pass takes the exclusive side of the derived-index
barrier (`docs/ingest.md` §8.4), which serializes it against a reset, a rebuild and a re-embed
publication — the operations that move the publication pointer underneath it — and, because that
side waits for every source lease to drain and keeps new ones out, against a running sync in the
same process as well: it begins once the syncs running when it asked have finished, and no sync
starts until it is done. The tombstone design would make a concurrent sync safe — the list only
ever names ids that were already deleted, so a vector written after the pass began cannot be in
it — so that exclusion is the cost of sharing the barrier and not something the sweep needs; it
is why a long sync delays a pass rather than racing it. **A hot backup is excluded by the backup lock** (§2, §9.1). The pass holds
`backup.lock` shared from before its first removal to after the blob collection, and a backup holds
it exclusively, so neither starts inside the other: a backup waits for a running pass, up to a
bound, and then refuses; a pass that finds a backup running declines with a reason and runs at its
next interval. The scheduler counts that as `blocked`, not as a failure.

### 8.3 Recovery

`manicule reindex --repair` is the general recovery path and it never leaves rung 2:

| Symptom | Repair |
|---|---|
| FTS corrupt or out of date | `INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')` |
| Chunks with no vector | Embed those chunk IDs |
| Vectors with no chunk | Sweep (tombstones, then a bounded reconciliation pass) |
| Document `indexed` with zero chunks and a non-terminal status | Re-parse from `original_ref` |
| `original_ref` dangling | Re-fetch that document only — the one rung-4 case |

---

## 9. Backup and restore

[#14](https://github.com/mgd43b/manicule/issues/14) notes that an open storage format is not
a restore procedure. This is the storage half of that.

### 9.1 The consistency problem, named

Two stores, no shared transaction, and copying the vector directory takes long enough that
SQLite moves underneath it. Naively there is no instant at which both are captured.

**Ordering alone gets most of the way.** Because SQLite is authoritative and the vector store
may be a superset (I2), the safe skew is **the vector store ahead of SQLite**, never behind:
extra vectors are inert, missing vectors mean a document marked `indexed` that silently returns
nothing. So snapshot **SQLite first, the vector store second** — the opposite of the intuition
that you capture the big slow thing first.

**Ordering alone is not sufficient**, because a delete landing between the two snapshots
removes vectors that the already-captured SQLite still references, reproducing exactly the
failure the ordering was meant to avoid. That is why §8.2 makes deletion deferred: between
sweeps the vector store only grows.

**So the procedure is:**

1. Take the backup lock (`create_backup` does; `backup.lock`, §2). It blocks the vector sweep
   and the blob GC, and the step of a reconciliation that soft-deletes (and a confirmed
   proposal's apply) — the passes that remove data — and anything else that takes
   `Runtime.maintenance_window()`, and nothing else. Ingest and queries continue. If a pass is
   running the backup waits for it (60 seconds by default) and then refuses, saying a maintenance
   pass holds the lock; the wait never blocks the event loop. A backup that is canceled while it
   copies keeps the lock until the copying thread has stopped, because canceling the await does
   not stop the thread.
   The operator-run lifecycle operations that also remove data (`reset-index`, `reset-derived`,
   `cleanup-derived-generations`, `release-source-history`, `snapshot-delete`) do not take the
   lock; do not run one while a backup is copying.
2. Snapshot SQLite with the online backup API (`sqlite3.Connection.backup()`) or
   `VACUUM INTO`. Both produce one consistent file from a live WAL database.
3. Record `table.version` for the Lance table. Lance is versioned; this pins the instant.
4. Copy the Lance table directory and the blob directory. Both are append-only under the lock.
5. Write the manifest.
6. Release the lock.

On restore, `checkout` the recorded Lance version, discarding anything written after step 2.
The pair is then consistent as of one instant, with writes never having stopped.

**What `create_backup` does of that, exactly.** Steps 1, 2, 4, 5 and 6, in that order, with the
lock a real `flock` as described in step 1. It does **not** perform step 3 or the checkout on
restore: no Lance version is recorded in the manifest and `restore_backup` copies the vector
directory back as it was captured. The safe skew is therefore the one the ordering argument
above gives — the vector copy can only be ahead of the SQLite snapshot, and rows it holds that
the snapshot does not are tombstone-sweep and reconciliation work (§8.3) — rather than one
instant restored exactly.

> **Prior art, and the trap to avoid.** The existing procedure copies `opendocuments.db`,
> `.db-wal` and `.db-shm` with `copyFileSync`. A file-by-file copy of a live WAL database is
> not a snapshot — the three files are captured at three different instants and a checkpoint
> between them produces an unopenable result. It is guarded by refusing to run when a PID
> file indicates a live server, which does not cover a second CLI process holding the
> database, and it makes backup an offline operation. `sqlite3.Connection.backup()` is in the
> standard library and is correct against a live database, so there is no reason to copy the
> files.
>
> Two parts of that implementation are worth carrying over as-is, and are: a manifest with a
> per-file sha256 inventory, and a validator that rejects symlinks, absolute paths, path
> traversal, and any file present on disk but absent from the inventory. That validation is
> careful work.

### 9.2 The manifest

Everything the existing manifest carries — format, version, timestamp, per-file size and
sha256 — plus what it must:

```json
{
  "format": "manicule-backup", "version": 1,
  "created_at": "2026-08-10T14:22:31.104Z",
  "manicule_version": "0.3.1",
  "alembic_revision": "9c1f0a7d2b44",
  "embed_fingerprint": { … },
  "chunk_fingerprint": { … },
  "fts_tokenizer": "porter unicode61 remove_diacritics 2",
  "vector_table": "chunks__7f3a91c2",
  "lance_version": 5182,
  "counts": { "documents": 14203, "chunks": 412908, "blobs": 9871 },
  "files": [ { "path": "manicule.db", "size": 184287232, "sha256": "…" } ]
}
```

Restore refuses when:

- `alembic_revision` is unknown to this build — the backup is from a newer version, and
  running old code against a newer schema corrupts it quietly.
- `embed_fingerprint` disagrees with the configured embedder, unless `--adopt-fingerprint` is
  passed, which also rewrites the configuration. Without this, restore is a back door that
  reintroduces the §6.3 mismatch through a path that never asked.
- Any inventoried file fails its hash, or any file on disk is missing from the inventory.
- Any `documents.original_ref` names a blob absent from the snapshot.

`counts` is not decoration. After restore, they are re-counted and compared; a restore that
succeeds while producing a different number of chunks has not succeeded.

### 9.3 Exercised, not documented

The acceptance test for [#2](https://github.com/mgd43b/manicule/issues/2) and the storage half
of [#14](https://github.com/mgd43b/manicule/issues/14):

1. Ingest a fixture corpus covering at least one multi-chunk document, one archive, one
   binary attachment, and one document in a terminal no-content status.
2. Run a fixed query; record the top-`k` chunk IDs **and scores**.
3. Back up. Destroy the data directory. Restore.
4. Re-run the query; assert **identical** IDs and identical scores. Not "similar" — the
   vectors are bytes and the ranking is deterministic.
5. Assert `alembic current` matches the manifest revision.
6. Assert every `original_ref` resolves and every blob's bytes hash to its own name.
7. Assert `PRAGMA integrity_check`, `PRAGMA foreign_key_check`, and the FTS5
   `integrity-check` all pass.

Plus two variants, because they are the cases the procedure exists for:

- **Hot backup with a concurrent writer** — ingest running throughout step 3; the restored
  instance must satisfy I1 and I2 and must not serve a document whose vectors are missing.
- **Restore into a differently-configured instance** — asserts a refusal with the §6.3
  message, not a successful restore into a silently broken index.

### 9.4 When the vector index is not in the directory

Everything above — the skew argument, the ordering, the recorded Lance version, the manifest's
`vector_table` and `lance_version` — is a procedure for copying two stores that share a
filesystem. Under `storage.vector_db = "qdrant"` the vector leg is not on that filesystem, and
pretending otherwise is the failure worth naming: a backup that appeared to include the index
and did not would be discovered at the one moment nobody can afford to discover it.

**What `backup` captures is the authority and the retained bytes, and it says so.** SQLite,
`blobs/`, the manifest. Not the collection. The consistency problem §9.1 solves does not arise,
because there is no second local store to skew against — but the *other* half of §9.1's
reasoning still holds and is now the whole story: the index is derived, and the safe direction
of skew is the derived side being a superset of the authority.

**Restore therefore costs a re-embed, unless Qdrant was backed up too.** Two honest postures,
and an installation should pick one deliberately rather than discover which it has. Note what
neither of them is: *moving* an index that already exists is a third thing and is §6.8's, and
the distinction matters because the two situations look alike and cost differently. A migration
copies vectors that are in a directory right now; a restore from a `manicule backup` has no
vectors to copy, because that archive never captured them. Restoring a Qdrant snapshot taken
on Qdrant's own schedule *does* bring vectors back — that is the second posture above — and it
is still not this: it returns an index to where it already was rather than moving one between
backends.

- **Treat the collection as disposable.** Restore the data directory, re-ingest, and let the
  reuse path (§6.2) rebuild vectors from `chunks.embed_text`. This is correct, needs nothing
  from Qdrant, and costs a full pass of the embedder over the corpus.
- **Back the collection up with Qdrant's own tooling**, on Qdrant's own schedule. A snapshot
  taken independently of the SQLite backup is skewed against it in an unknown direction, so
  the restored pair must be reconciled the way §8.3 reconciles any crash: the authority wins,
  and vectors it does not account for are tombstoned rather than trusted. A restored collection
  comes back in the shape it had when the snapshot was taken, and the next `ensure_ready` brings
  it to this installation's `storage.qdrant` — or refuses it, when its vectors are not ones this
  store can write (§6.7).

**The acceptance test in §9.3 does not exercise this backend**, and that is a statement about
what it proves rather than a gap to paper over: step 3 destroys the data directory, which
leaves a remote collection entirely untouched, so a run under `vector_db = "qdrant"` would pass
while testing nothing about disaster recovery for the leg that is not local.

---

## 10. `doctor` — the storage checks

Each of these corresponds to a failure mode named above, and each has a repair that names its
rung on the ladder.

| Check | Detects |
|---|---|
| `sqlite_version()` ≥ 3.35, FTS5 probe | A platform SQLite too old or built without FTS5 |
| `PRAGMA foreign_keys` on a fresh connection | The §3.1 trap |
| `PRAGMA integrity_check`, `foreign_key_check` | Database corruption, orphaned references |
| `INSERT INTO chunks_fts(chunks_fts, rank) VALUES('integrity-check', 1)` | FTS index corruption **and** disagreement with `chunks` — see below |
| Soft-deleted fraction of the vector table | Dilution of vector top-`k` (§8.2); calibrates the over-fetch factor |
| Chunks with no vector | Interrupted ingest — rung 2 |
| Vectors with no chunk | Unswept tombstones or an interrupted delete |
| Fingerprint agreement across config / `index_state` / `_manicule_meta` | A swapped or half-restored vector directory |
| Vector-checksum coverage — rows carrying one, counted, never recomputed (§6.2.5) | An unfinished backfill after an upgrade (**degraded**), or a refused record (**failing**): a point carrying only half of its checksum record — found by counting — or numbers that no longer match their checksum — found only by a recomputation. The detail names the cause that was found. Counted rather than recomputed because `doctor` is what somebody runs when a machine is already misbehaving, and bounded by the per-check time limit, so a count that does not finish is **unknown**, never **ok**; `manicule vector-checksum --verify` is the scan |
| `alembic current` vs `head` | An un-migrated database |
| Dangling `original_ref` | The one rung-4 case |
| Blobs on disk absent from `blobs` | A leaked GC sweep — reports reclaimable bytes |
| `<data_dir>` mode is `0700` and files `0600` | A corpus readable by other local users (§7.1) — **fails**, does not warn |
| `size_bytes` vs `stored_bytes` totals, by media type | What retention is actually costing |

**The `1` argument on the FTS integrity check is the whole check.** Two obvious ways to
verify the lexical index against `chunks` do not work, and both were in an earlier draft of
this table:

- **`COUNT(*)` on each table can never disagree.** `chunks_fts` is an external-content table,
  so `SELECT count(*) FROM chunks_fts` reads through to `chunks`. The two counts are the same
  number by construction, whatever the index contains.
- **A bare `integrity-check` passes on a completely empty index.** Without an argument it
  verifies only that the index is internally consistent — an empty index is perfectly
  consistent with itself.

Checked directly: with the triggers dropped and two rows inserted, both counts report `2`,
`MATCH` returns nothing, and a bare `integrity-check` passes. Only
`INSERT INTO chunks_fts(chunks_fts, rank) VALUES('integrity-check', 1)` compares the index
against the content table, and it raises `database disk image is malformed` on that fixture.
A silently empty lexical index halves hybrid retrieval while every health check reports green,
so this is the difference between a diagnostic and a decoration.

---

## 11. Organization on top of the corpus

Six of the 35 modeled tables exist to let a person impose structure on a corpus rather than to
index one: `collections`, `collection_documents`, `tags`, `document_tags`, `document_versions`
and `chunk_relations`. They shipped with the schema and are filled by
[#10](https://github.com/mgd43b/manicule/issues/10). The operations arrive as five protocols
of their own — `CollectionStore`, `TagStore`, `VersionStore`, `TrashStore`,
`ChunkRelationStore` — implemented by one class, for the reasons `docs/contracts.md` §3 gives.

### 11.1 Two properties every one of them has

**A grouping never widens a workspace.** None of these tables has a `workspace_id`. They reach
documents and chunks by id, and a document reaches its workspace through `documents`. So
tenancy is enforced by the code that writes them or it is not enforced at all — and the failure
is silent in both directions: a foreign document in a collection is a cross-tenant search
result with an entirely ordinary explanation, and a `chunk_relations` edge across the boundary
makes a lookup from one tenant's chunk hand back another tenant's chunk id.

Membership writes are therefore **all or nothing**. A batch naming an id this handle cannot see
is refused whole, rather than applied to the ids it recognized. "Added thirty-nine of forty" is
a success report about a failure, and the dropped id — a typo, or another tenant's — is the one
that mattered.

**A grouping never deletes what it grouped.** Deleting a collection takes its memberships;
deleting a tag takes its applications; neither touches a document. That is a property of where
each foreign key points, and one pointed a table further would take a corpus with it while the
schema still looked plausible, so it is asserted in the conformance suites rather than reviewed.

### 11.2 Collections: membership is evaluated, never materialized

A collection has manual members and, optionally, an `auto_rules` rule. Membership is the union,
computed at read time, so "everything from the runbooks space" keeps meaning that as the corpus
grows. Materializing the rule's answer would make the collection a snapshot with a name that
promises otherwise, and nothing would report that it had gone stale.

**The rule carries no workspace, and cannot.** It is stored and re-executed later by whichever
handle reads the collection; if it could name a workspace, a saved query would be able to widen
its own scope past the handle running it. The evaluating store supplies the scope, always. The
rule is also refused if it restricts nothing — an empty rule selects the whole workspace, and
"no rule" already has a spelling.

The rule is public collection metadata, so its set-valued selectors serialize in sorted order.
Operators can supply it at collection creation and can show, replace, or clear it through the
CLI, HTTP API, control socket, and writable MCP surface. These operations only write the stored
rule JSON. They do not enumerate the corpus, materialize membership rows, contact a source, or
reach parsing, chunking, embedding, and vector publication. Clearing the rule removes only its
evaluated half; manually added membership survives.

There is **one** expression of a rule, `rule_clause`, used by all four readers: listing a
collection, reporting which collections hold a document, resolving a filter, and counting the
documents no collection holds. A second, Python-side reading for the "does this one document
match" case is how the same rule starts giving two answers.

#### The complement: documents no collection holds

`count_uncollected` is that fourth reader, and it exists because the question has an answer the
other three cannot produce. Summing what the collections hold and subtracting reports nothing
wrong when there are **no collections at all** — the sum of an empty list is zero and so is the
shortfall it implies — and that is precisely the state a doc store rebuilt or restored without
its collections is in. So the complement is asked directly: live documents matching neither a
membership row nor any collection's rule, negated once over a disjunction built from the same
`_membership_clause` the listings use.

The disjunction is built as `or_(false(), …)` rather than a bare splat, because the empty case
*is* the finding. SQL renders an empty `AND` as true and an empty `OR` as false, and only the
second is correct here: with no collections, nothing holds anything, so every document is
uncollected. Getting it backwards would report a corpus belonging to nothing as fully
organized.

It is a count rather than a listing, and the split is deliberate. The operation that *lists*
these documents is `collection orphans`, which asks `collections_for` once per document —
affordable for a cleanup somebody typed, and not for `doctor`, which is run to read a sentence.
`doctor`'s `collection-membership` check and `connector_sync`'s `uncollected` field both read
this count ([`surfaces.md`](surfaces.md) §5); an optional `source` narrows it to one connector's
corpus, which is what makes the second of those a fact about the run's own source rather than
about whatever else shares the workspace.

The selectors are `sources`, `uri_prefixes`, `media_types`, `tag_ids` and the two `updated_*`
bounds. Fields conjoin; values within one set-valued field disjoin.

#### `uri_prefixes`: a directory is a collection

A rule matches `uri_prefixes` against `documents.uri`, so "the collection is the directory" is
sayable in the one place membership is decided. It exists because `authoring.collections`
already held that a collection name is also the directory beneath the root its documents land
in, and only `document_create` acted on it — by writing a membership row per document. A file
arriving by `connector sync`, or by any route that was not that operation, joined nothing, and
the corpus reported it by returning fewer results to a collection-scoped search.

**The address, not the identity.** `source_id` is what a source promises is stable; `uri` is
where the document sits, and a rule about location belongs on the location. Two consequences
follow, both wanted. A document that moves between directories changes collection, at read time
and without re-indexing — which is what a directory-shaped collection should do, and what
materializing membership would get wrong. And a document whose sidecar manifest declares a
canonical address is selected by *that* address rather than by the copy's path, so a mirror is
selected by the space it mirrors. §4.2's argument that identity must not be the URI is
untouched: this decides membership, which is metadata, and moving a file still keeps its id,
its chunks, its versions and its tags.

**Normalized on the way in**, by `core.organization.directory_prefix`. An absolute path becomes
the `file:` URI the connector recorded, because a bare path never meets a row and a hand-written
`file://` string gets the percent-encoding wrong on the first directory with a space in it. And
every prefix ends in `/`, so `…/journals` cannot also select `…/journals-old` — a boundary that
is not in the text is not in the comparison, and that failure widens silently. Anything that is
neither an absolute path nor a URI with a scheme is refused rather than stored as a prefix that
matches nothing.

**Compared, not matched.** The clause is `uri >= prefix AND uri < ceiling`, never `LIKE`.
SQLite folds ASCII case in `LIKE` by default, so a pattern would make `Journals/` and
`journals/` one directory on a filesystem where they are two. The range also uses
`ix_documents_workspace_id_uri`, which `LIKE` cannot here: that optimization needs the index
collation to agree with `case_sensitive_like`, which is off. A prefix containing `%` or `_`
needs no escaping, because a comparison has no wildcards.

A prefix is never opened. It is normalized lexically — `normpath`, never `Path.resolve` —
stored as text, and bound as a parameter, so there is no traversal surface: a rule selects
among rows already indexed, and selecting is not reading.

### 11.3 Resolving `collection_ids` and `tag_ids` — and the inversion it avoids

Neither store honors those two `Filter` fields; both refuse them, because neither the lexical
statement nor the vector predicate has a join to reach them. `resolve_filter` is the step that
turns them into `document_ids` first, and it returns `Filter | None`.

**`None` means "no document can match", and that option is the whole point.** A filter's
set-valued fields default to empty and an empty field restricts *nothing* — so resolving an
empty collection into `document_ids = frozenset()` would not lose the restriction, it would
**invert** it: the narrowest request anybody can make, answered with the entire workspace,
ranked and plausible. Same family as the `MATCH`-then-hydrate result in §6.1: a well-formed
answer to a question nobody asked.

**And the other end refuses rather than truncates.** Past `MAX_RESOLVED_DOCUMENTS` (10 000) the
resolution raises instead of returning the first N ids, because a truncated id set is a filter
that *looks* complete while excluding documents that are in the collection — the same silent
wrongness arriving from the opposite direction. It could not degrade gracefully in any case: a
resolved set reaches the lexical statement as one bind parameter per id, against a
`SQLITE_MAX_VARIABLE_NUMBER` of 32 766 on a modern build and 999 on an older one, so a large
`IN` list does not get slower, it fails, somewhere that reads as a bug in search. The regime
that serves a collection that size is [`retrieval.md`](retrieval.md) §3.3's other plan —
over-fetch and post-filter, decided per query against `prefilter_id_limit`, which starts two
orders of magnitude below this ceiling.

### 11.4 Tag and collection names

Normalized to NFKC with whitespace collapsed. Without NFKC, `café` typed on two keyboards is
two rows — a precomposed `é` against `e` plus a combining acute — identical on screen and
splitting every filter that uses the label.

**Case is preserved, so uniqueness is case-sensitive.** A decision, and it rests on the failure
being *visible*: `Runbook` and `runbook` appear next to each other in the tag list, where a
person notices. Compare what the schema's `CHECK` constraints exist for — a misspelled
`documents.status` makes a document unservable for ever with nothing rendered anywhere. Case
folding is also not free: `str.casefold` maps `İ` to two codepoints and `ẞ` to `ss`, so a label
would come back spelled differently from how it was typed, and a label is display text.

**The unique constraint is the authority, and the two surfaces lose the race differently.** A
check-then-insert can be beaten, so both paths catch the constraint violation rather than
letting an `IntegrityError` naming an index reach a caller. `create_collection` re-raises it as
the same refusal an ordinary duplicate gets — a collection is a set somebody is building, and
silently handing back another one under that name merges two people's work. `ensure_tag`
returns the tag the winner created, because the loser has still got exactly what it asked for:
a tag with that name. A collection is a set; a tag is a word.

### 11.5 Versions, and what a stale citation resolves to

**A `document_versions` row is a state the document has *left*.** It is written inside
`upsert_document`'s transaction, when and only when `content_hash` changes — ingest writes a
document row far more often than a document changes, and a version per write would fill the
history with rows recording nothing, each pinning a blob. `version` counts supersessions, so
the state a document holds now is one past the highest row and has no row of its own.

That asymmetry is deliberate. Recording the *incoming* state would write a row whose
`original_ref` is filled in a moment later by `set_original` — a history whose most recent
entry is the one that might still be wrong. The outgoing state is complete when it is recorded.

**A citation into a superseded version resolves to nothing, and says which kind of nothing.**
`chunks.id` is content-derived (§3.2), so a chunk that survived a re-parse unchanged kept its
id and its vector, and one whose text or position moved did not — the old id *dangles*. That is
the property §3.2 chose the scheme for, and versioning is what makes it explicable rather than
merely true. `resolve_citation(document_id, chunk_id)` returns one of four states:

| State | Means |
|---|---|
| `present` | The chunk is stored and its document is not in the trash |
| `superseded` | The document was re-ingested and no longer contains that text |
| `deleted` | The document is in the trash, or its content was purged after the grace period |
| `unknown` | No such document here, so there is no history to explain the chunk |

Nothing returns the passage that replaced it. That would be a citation quoting text the source
never had at that location — `docs/contracts.md` §1's forbidden case, arriving through the one
path built to explain why a citation stopped working. Three of the four states are absences,
and they have different remedies, which is why they are different answers rather than a `None`.

### 11.6 The trash, and the two ways back

`TrashStore` is soft delete, restore, and a listing that says how long each document has left
before the sweep is entitled to purge it. It is designed **around** the sweep rather than
against it: the only state the two share is `deleted_at`, restore clears it, and
`soft_deleted_before` selects on it — so a restored document leaves the purge list by
construction rather than by a second flag somebody has to remember.

Restore has two outcomes and the caller has to be able to tell them apart:

| When | What restore does | What it costs |
|---|---|---|
| Inside `soft_delete_grace` | Clears `deleted_at` | Nothing. Chunks, vectors and FTS rows were never removed |
| After the sweep purged it | Clears `deleted_at`, sets `status = 'pending'`, and says the bytes were released | A re-sync from the source — rung 4, **may fail** |
| After the sweep, bytes never retained | The same, and says they were not retained | A forced re-sync — rung 4, **may fail** |
| Purged by a sweep older than the release | The same, and offers the re-parse | A re-parse from retained bytes — rung 3 |

The last row is the old behavior, kept for rows that still hold a reference: a purge now clears
`original_ref`, so rung 3 is gone for everything purged since (§8.2). The second and third rows
are told apart by `original_omitted_reason`, not by `NULL`.

`pending` is exactly what that state means everywhere else: nothing has claimed it, retrieval
does not serve it, and a repair pass selects it. A restore that reported plain success in the
second row would hand back a document with no chunks, invisible to every search, with nothing
to explain why — so `Restoration` carries `needs_reparse` and a reason naming which rung
applies. Where bytes remain, the repair is `manicule.ingest.reindex.reindex_document`, which
resolves one id through the store and re-parses it from `original_ref`; the id lookup skips the
trash, so **restore first, then reindex** — the other order finds nothing, and says that rather
than doing nothing. Where they do not, it reports the document as unrepairable and the repair is
a re-sync.

### 11.7 Chunk relations

Edges are written **once** and read from both ends. §4.4 keeps an index on `target_chunk_id`
precisely because lookups are `WHERE source = ? OR target = ?` and a composite primary key
leading with `source` cannot serve the second half — so a mirror row would double the table to
answer a question the schema already answers, and would create a pair that can drift. Direction
survives the round trip, because for a parent link the two directions mean opposite things and
a set of neighbors cannot recover which.

`relation_type` stays plain `TEXT` with no `CHECK`, and the vocabulary is closed in Python
instead. That is the right side of §3.4's trade rather than an exception to it: a misspelled
`documents.status` makes a document invisible to retrieval for ever and silently, which is what
justifies a constraint; a misspelled relation type produces an edge no query asks for —
visible, inert, reversible — while a database constraint would make a plugin-defined relation a
schema migration.

An edge whose far end is not visible to the reading handle is dropped rather than returned: a
soft-deleted document's chunk is still there by design, and relations are a context-expansion
mechanism, so a lookup that ignored the soft-delete predicate would put deleted content back
into an answer by the side door.

### 11.8 Migrations after the initial schema

The schema had 28 modeled tables before #187. Earlier revisions added lineage, publication
state, `acquisition_runs` and `acquisition_records` without synthesizing backlog for an existing
index. A following additive revision gives each acquired record its validated source envelope;
the body remains in content-addressed storage while the envelope preserves the fetched URI,
media type, encoding, metadata, byte length and hash needed to reconstruct `RawDocument`
offline. Its downgrade refuses while any run is unsettled or any record remains active/retryable.
It also refuses with an aggregate count while any acquired envelope remains, including settled
history: removing that column would silently discard the only complete recipe for reconstructing
the retained source bytes. Diagnostics contain counts only, never source ids, URIs or metadata.

Pre-snapshot publications that already own retained originals are migrated by a background
pass, not by opening the store. A serving writer starts the pass after it is already serving;
readiness, search and every other call do not wait for it, and one-shot writer commands (`sync`,
`reindex` and the rest) do not run it, so only a served process does. The pass scans one workspace
and connector in keyset pages, validates each blob against its content address, and writes the
result through the same immutable acquisition manifest API used by a live sync. Every step is
per page rather than per document: one set-based question asks which documents of the page an
authoritative promoted manifest already covers, one transaction journals the rest, one commits
their acquisition edges, and one set-based statement settles the run, so the cost is a few
writer transactions per hundred documents, not several per document. Blob reads happen outside
every write transaction. Each connector is
claimed under a 5 minute lease, and while a connector is being swept the pass holds that
connector's derived-source lease, so a sync of the same connector waits while all reads carry on.
The lease is held for the whole sweep because an unsettled migration run cannot coexist with a
live sync of its connector: creating a run supersedes the connector's other unsettled runs, so a
sync that slipped in between pages would fence the migration, and the migration would fence it.
The derived barrier has two source slots (the authoring source's and one shared by every other
source), so the price is that other non-authoring syncs, standalone writes and maintenance
queue behind the connector being swept until it finishes, which is the one thing about this pass
that is not invisible to a writer. Deterministic run and item identities make a crash, a restart or a
repeated pass resume without duplicate ownership. While another process holds a connector's
lease the pass is retried every minute, so a restart or a rollback inside the lease no longer
refuses to start. A connector whose sweep fails costs only itself: the pass goes on to the connectors
after it and retries the failed one, with the rest, five minutes later. Missing and corrupt files become typed omission counts; no connector is
resolved, no publication is changed, and every healthy manifest record is immediately an
independent blob-GC root.

Progress is read from the durable rows, so it is visible in `doctor` as the
`legacy-snapshot-migration` check, including from a separate reader process. It reports counts
only: the connectors still waiting (capped at one page, so "at least"), whether a live lease is
held, and how many documents the unfinished runs have recorded so far.

These manifests explicitly set `scope_inventory_complete = false`. Their membership is a fact
about locally published documents, not proof that the remote source was fully enumerated. They
are therefore always reported as partial, cannot commit a watermark, and cannot authorize
deletion reconciliation. A later ordinary durable enumeration may establish those stronger
facts; the migration never infers them from historical document rows.

Blob durability includes the directory entries, not only file contents. New shard parents are
created one level at a time and their parents are fsynced; after the temporary file is fsynced
and atomically renamed, the destination directory is fsynced before a blob row or acquisition
staging marker can certify it. A directory-fsync failure may leak a file but creates no database
reference, preserving the rule that storage failures cost space rather than correctness.
Once all work is settled, production retains the completed diagnostic journal for 30 days and
then discards it in bounded batches. Obsolete overlap is recorded with `superseded_at` and the
replacement run id after incrementing its lease fence. It can be cleaned after the same window
even when discovery, acquisition, retry or derivation state remains: its generation fence makes
that obsolete work permanently ineligible to resume. The cleanup query rejects live record
states only for settled, non-superseded history. Age alone can therefore never erase the
authoritative run's incomplete enumeration, retry, acquired, or indexing work, while a fenced
overlap cannot pin blob references forever. A source-inventory replacement is the exception while
its acquisition is unfinished: cleanup preserves the explicitly named predecessor so exact
retained-body evidence remains reusable. After replacement acquisition completes, its own record
references independently pin every adopted blob and the predecessor returns to ordinary bounded
history retention. Cascading record deletion merely releases
acquisition references. Publications and retained bytes remain governed by their own tables,
and blob mark-and-sweep includes marker references through the indexed
`acquisition_markers` table. A marker root commits before either physical blob or envelope is
published, and a sweep rechecks all roots atomically with candidate deletion. Reconciliation
and legacy-file admission are bounded pages with
batched database reads. History cleanup excludes runs still named by the inventory and is
deferred entirely until the bounded legacy scanner completes one pass, so association evidence
cannot disappear before its marker decision. Exact committed associations are redundant;
superseded pre-association markers are unrecoverable by definition and are removed;
authoritative pre-association markers remain. Markers whose explicit owning run disappeared are
removed; unmatched legacy markers receive a 30-day safe
harbor before expiring. This ordering prevents either crash window from pinning a blob forever
without turning cleanup into an implicit deletion of resumable backlog. `alembic check`
continues to enforce model/migration parity.

#187 then adds the seven durable re-embedding tables listed in §4.1.1, bringing the modeled total
to 35; the two offline derived-generation tables bring it to the authoritative 37 listed in §4.
A later additive acquisition migration persists source-inventory recovery state, supersession
lineage, reused-body counts and reconciled-deletion counts without adding a table. It marks only
completed, unpromoted runs with typed `source_deleted` retries as requiring re-enumeration and
preserves their candidate watermark and retained evidence. These migrations follow the complete
durable-acquisition and reconciliation chain, so an offline snapshot remains reconstructable
before any shadow vector generation is planned or published.

`e41b9c07d2a5` adds team mode's three tables (§4.8), bringing the modeled total to 44,
and rebuilds two: `workspace_members` gains its foreign key to `users` and `disabled_at`, and
`api_keys` loses `scopes` and gains a real reference in `user_id`. Neither rebuild carries data
it could not keep — no release ever wrote a membership, and every existing `api_keys.user_id` held
the workspace's own name as a placeholder, so it becomes `NULL`, which is what a key minted at the
command line now records.

`a5c2e8f19b64` adds `blob_backlog_totals` and `blob_backlog_members`, the triggers that keep it, and the two indexes they
probe (`documents.original_ref`, `document_versions.original_ref`), bringing the modeled total to
the 46 in §4. It computes the total from the blobs already stored, in Python, so a mailbox whose
sizes overflow SQLite's integers is marked `inexact` rather than failing the upgrade (§7).

---

## Appendix A: what this design decided that nothing else had

Flagged because these were calls made in the absence of a stated position, not derived from
one.

| Decision | Rationale in |
|---|---|
| The pre-#187 schema has 28 modeled tables; seven durable re-embedding and two offline derived-generation tables bring the authoritative total to 37 | §4.1 |
| `chunks.id` is content-derived; `position` is part of the digest, and the trade is stated | §3.2 |
| Identity is `(workspace_id, source, source_id)`; the workspace is part of the derived id, settled before any corpus exists | §4.2 |
| `documents.connector_id` is `NOT NULL`; filesystem and upload are connectors | §4.2 |
| `documents.container_id` self-referential cascade for archive members | §4.2 |
| `chunk_count` dropped | §4.2 |
| `workspace_members.api_key` dropped | §4.7 |
| `plugins` becomes the real registry; `permissions` column dropped | §4.7 |
| `connectors.watermark` added | §4.7 |
| `connectors.sensitive_synced_at` added: the durable mark behind the sensitive-source refusal | §4.7 |
| `audit_logs` deliberately has no foreign keys; `query_logs` deliberately cascades | §4.7 |
| People are installation-wide and keyed by provider account, never by address; memberships and sessions are per workspace | §4.8 |
| A browser session is a revocable row holding a token digest, not a signed identity | §4.8 |
| Column renames to match `docs/contracts.md` §2: `source_type`→`source`, `source_path`→`uri`, `file_type`→`media_type`, `source_version`→`version_token`, `parser_used`→`parser` | §4.2 |
| FTS5 is external-content over `chunks` and trigger-maintained | §6.1 |
| The vector row carries the chunk as `chunk_json`, because the protocol requires a self-sufficient store | §6.2 |
| The vector row carries its own `embed_identity`, so nothing outside it asserts that it is current | §6.2 |
| The ANN lifecycle is a function of the row count and the index's own metadata; nothing records that a build is due | §6.2.2 |
| An index carries its build generation and partition count in its name, because LanceDB records neither | §6.2.2 |
| A refresh is the first build's comparison applied to the rows the index does not cover | §6.2.3 |
| The build is an operator action; publication makes it due and does not perform it | §6.2.4 |
| The lexical query is one joined statement so `LIMIT` applies after filtering | §6.1 |
| The sweep collects soft-deleted documents after a grace period, trading free restore against vector top-`k` dilution, and releases their retained bytes in the same transaction | §8.2 |
| Two FTS columns with BM25 weights `1.0 / 0.4` | §6.1 |
| `porter unicode61 remove_diacritics 2`, no `tokenchars` | §6.1 |
| The refusal covers retrieval, not just ingest | §6.3 |
| Fingerprints persisted in three places and all three compared | §6.3 |
| Per-document `chunk_fp` / `embed_fp` lineage for partial invalidation | §6.4 |
| `index_state.vector_table` is a pointer; re-embed builds alongside and swaps | §6.5 |
| `Filter.workspace_ids` required and set-valued | §6.6 — the rest of `Filter` settled later in [`retrieval.md`](retrieval.md) §3 |
| Blob retention: the live document's bytes while it lives and while it is in the trash, released at the purge; prior versions 30 days; 256 MiB cap | §7 |
| `<data_dir>` is `0700`/`0600`; `doctor` fails on a looser mode; backup refuses a world-readable target | §7.1 |
| Deletion from derived stores is always deferred to a sweep | §8.2 |
| Soft delete is idempotent and never restarts the grace period | §8.2 |
| Organization is five protocols implemented by one class | §11 |
| Collection membership is evaluated at read time; a stored rule cannot name a workspace | §11.2 |
| Resolving an empty collection refuses the query rather than widening it to the workspace | §11.3 |
| A version row is the state a document *left*, written only when `content_hash` changes | §11.5 |
| A citation into a superseded version is an absence that names itself, never its replacement | §11.5 |
| Restore after the grace period returns `pending` and names the rung its repair lands on | §11.6 |
| `chunk_relations` rows are written once and read from both ends; no `CHECK` on `relation_type` | §11.7 |
| Prior versions release their bytes rather than deleting their history | §7 |
| Backup order is SQLite first, the vector store second, under a cross-process `flock` that the sweep and blob GC take shared | §9.1 |
| `STRICT` tables rejected for v1 | §3.4 |

## Appendix B: deliberately not here

- **Learned-sparse retrieval.** An inverted index for BGE-M3-style sparse vectors is a
  retrieval feature, and `PLAN.md` §8 gates those on a measured improvement from
  [#15](https://github.com/mgd43b/manicule/issues/15). It would be a table, and it can be
  added by a migration when it earns one.
- **Encryption at rest, and its key management.** §7.1 states what the data directory now
  contains and sets its permissions; encrypting it is a different problem with a key-handling
  design behind it, and belongs to [#19](https://github.com/mgd43b/manicule/issues/19).
- **Any store other than SQLite.** Settled in `PLAN.md` §2 and not reopened here.
- **The full `Filter` shape.** Open when this was written; settled since, in
  [`retrieval.md`](retrieval.md) §3 and built by
  [#36](https://github.com/mgd43b/manicule/issues/36). §6.6 records where the proposal here
  and the settled shape differ.
