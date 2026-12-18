"""Measure two glossary passes on synthetic data with the retrieval cache disabled.

Run with python -m tests.benchmarks.scoped_expansion. The SQLite store, glossary and
pipeline are real. Only the small foreground corpus has vectors, using the glossary
suite's in-memory cosine store and bag-of-words embedder. Bulk distractors exercise
the SQLite joins without charging the benchmark for a Python vector scan.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, override
from unittest.mock import patch

from sqlalchemy import event

from manicule.config.profiles import PROFILES
from manicule.core.organization import CollectionRule
from manicule.core.retrieval import Query, RetrievalProfile
from manicule.retrieval.cache import L1QueryCache
from manicule.retrieval.runner import PipelineRunner
from manicule.storage.docstore import SqliteDocStore
from manicule.storage.engine import create_engine
from manicule.storage.migrator import upgrade
from tests.evaluation.fakes import BagOfWordsEmbedder
from tests.glossary import corpus, system
from tests.storage_helpers import make_chunk, make_document

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine

    from manicule.core.content import Chunk
    from manicule.retrieval.retriever import Retriever
    from manicule.retrieval.runner import PipelineRun

# Substitution beyond the match word cap changes the dense input alone.
SAME = "service network " + " ".join(f"term{i}" for i in range(14)) + " NOW"
CHANGED = "What is NOW service?"


async def seed(store: SqliteDocStore) -> tuple[str, dict[str, Chunk]]:
    """Include an overlap, a manual-only member and four forbidden matches."""
    other = SqliteDocStore(store.engine, workspace_id="other")
    await other.ensure_workspace()
    _, glossary = await system.index(
        store, "terms", corpus.GLOSSARY_TITLE, [corpus.glossary_page()]
    )
    collection = await store.create_collection(
        "handbook", rule=CollectionRule(sources=frozenset({"fixture", "restricted"}))
    )
    group = await store.create_reader_group("staff")
    await store.grant_source("restricted", [group.id])
    chunks = {"definition": glossary[0]}
    for owner, source, name, words in (
        (store, "manual", "extra", "service NOW"),
        (store, "fixture", "expanded", "Workspace"),
        (store, "fixture", "deleted", "service NOW Workspace"),
        (store, "restricted", "private", "service NOW Workspace"),
        (other, "fixture", "foreign", "service NOW Workspace"),
        (store, "outside", "outside", "service NOW Workspace"),
    ):
        doc = make_document(source, name, workspace_id=owner.workspace_id)
        await owner.upsert_document(doc)
        chunk = make_chunk(doc, 0, words)
        await owner.replace_chunks(doc.id, [chunk])
        chunks[name] = chunk
    await store.add_to_collection(
        collection.id, [chunks[key].document_id for key in ("definition", "extra")]
    )
    await store.soft_delete_document(chunks["deleted"].document_id)
    return collection.id, chunks


async def bulk(engine: AsyncEngine) -> None:
    """50,000 documents, two chunks apiece. Every hundredth belongs to the rule."""
    async with engine.begin() as conn:
        await conn.exec_driver_sql("""
            WITH RECURSIVE numbers(n) AS (
                SELECT 1 UNION ALL SELECT n+1 FROM numbers WHERE n < 50000
            )
            INSERT INTO documents (id, workspace_id, source, source_id, uri, title, media_type,
                content_hash, status, metadata, created_at, updated_at)
            SELECT printf('%064x', n), CASE WHEN n%10=1 THEN 'other' ELSE 'default' END,
                CASE WHEN n%100=0 THEN 'fixture' ELSE 'bulk' END, n, 'file:///'||n, 'Bulk',
                'text/markdown', 'hash', 'indexed', '{}', current_timestamp, current_timestamp
            FROM numbers
        """)
        await conn.exec_driver_sql("""
            INSERT INTO chunks (id, document_id, text, embed_text, heading_text, heading_path,
                kind, position, token_count, anchor, metadata, created_at, vector_id)
            SELECT id||p, id, 'service network operations '||source_id, 'service network',
                'service', '["service"]', 'prose', p, 4,
                '{"kind":"unlocated","reason":"synthetic"}', '{}', current_timestamp, id||p
            FROM documents CROSS JOIN (SELECT 0 AS p UNION ALL SELECT 1)
            WHERE title='Bulk'
        """)


def request(collection_id: str, query: str) -> Query:
    """Search as a reader with no group grants."""
    return Query(
        text=query,
        profile=RetrievalProfile.FAST,
        filter=system.query_filter(
            collection_ids=frozenset({collection_id}), readers=frozenset[str]()
        ),
    )


class MeasuredStore(SqliteDocStore):
    """Time the whole membership call as well as the SQL inside it."""

    membership_ms = 0.0

    @override
    async def collection_document_ids(self, collection_id: str, *, limit: int) -> set[str]:
        started = perf_counter()
        ids = await super().collection_document_ids(collection_id, limit=limit)
        self.membership_ms = (perf_counter() - started) * 1000
        return ids


class Statements:
    """Time actual cursor executions, including aiosqlite's buffered fetch."""

    def __init__(self, engine: AsyncEngine) -> None:
        self.ranks: list[float] = []
        self.membership = self.started = 0.0
        event.listen(engine.sync_engine, "before_cursor_execute", self.before, named=True)
        event.listen(engine.sync_engine, "after_cursor_execute", self.after, named=True)

    def before(self, **_: object) -> None:
        self.started = perf_counter()

    def after(self, statement: str, **_: object) -> None:
        elapsed = (perf_counter() - self.started) * 1000
        if "chunks_fts MATCH" in statement:
            self.ranks.append(elapsed)
        if "collection_documents" in statement:
            self.membership = elapsed


async def measure(
    store: MeasuredStore, retriever: Retriever, query: Query, sql: Statements
) -> list[float]:
    """Read the runner's own pass timers even on releases that discard the second."""
    sql.ranks.clear()
    passes: list[float] = []
    run = PipelineRunner.run

    async def timed(runner: PipelineRunner, request: Query) -> PipelineRun:
        result = await run(runner, request)
        passes.append(result.wall_ms)
        return result

    with patch.object(PipelineRunner, "run", timed):
        started = perf_counter()
        result = await retriever.retrieve(query)
        wall = (perf_counter() - started) * 1000
    assert len(passes) == 2
    assert not result.trace.cached
    assert result.trace.glossary is not None
    assert result.trace.glossary.second_pass
    assert result.trace.glossary.promoted == 1
    assert len(sql.ranks) in (1, 2)
    return [
        store.membership_ms,
        sql.membership,
        len(sql.ranks),
        sql.ranks[0],
        sum(sql.ranks[1:]),
        *passes,
        wall,
    ]


async def writes(store: SqliteDocStore, glossary_id: str) -> None:
    """Time bounded writes with 100,000 unrelated pending cleanup records."""
    sample = (await store.glossary_entries(glossary_id))[0]
    entries = [
        sample.model_copy(update={"acronym": f"A{i}", "aliases": (f"ALIAS{i}",)})
        for i in range(500)
    ]
    async with store.engine.begin() as conn:
        await conn.exec_driver_sql("""
            INSERT INTO vector_tombstones(chunk_id, workspace_id, deleted_at)
            SELECT id, 'default', current_timestamp FROM chunks ORDER BY seq DESC LIMIT 100000
        """)
    runs: list[tuple[float, float, float]] = []
    for i in range(10):
        doc = make_document(source_id=f"publish{i}")
        chunks = [make_chunk(doc, j, "terms") for j in range(100)]
        started = perf_counter()
        await store.stage_vectors(doc.publication_id, chunks)
        staged = perf_counter()
        result = await store.publish_document(
            doc,
            chunks,
            expected=None,
            chunk_fp=None,
            embed_fp=None,
            parse_fp=None,
            glossary_entries=None,
            glossary_fp=None,
            original_omitted_reason=None,
        )
        published = perf_counter()
        assert result.committed
        await store.replace_glossary_entries(glossary_id, entries, fingerprint="synthetic")
        finished = perf_counter()
        runs.append((staged - started, published - staged, finished - published))
    print(  # noqa: T201
        "stage  publish  glossary",
        *(round(median(col) * 1000, 3) for col in zip(*runs[1:], strict=True)),
    )


async def main(directory: Path) -> None:
    engine = create_engine(directory)
    try:
        await upgrade(engine)
        store = MeasuredStore(engine)
        await store.ensure_workspace()
        collection, chunks = await seed(store)
        await bulk(engine)
        retriever = await system.retriever_over(
            store,
            BagOfWordsEmbedder(),
            list(chunks.values()),
            cache=L1QueryCache(entries=0),
            overrides=PROFILES[RetrievalProfile.FAST].model_dump(),
        )
        async with engine.connect() as conn:
            await conn.exec_driver_sql("PRAGMA query_only = ON")
        sql = Statements(engine)
        print("SQLite", sqlite3.sqlite_version, "median ms over 9 warm runs")  # noqa: T201
        print("case  members  SQL  ranks  FTS1  FTS2  pass1  pass2  total")  # noqa: T201
        for name, text in (("same", SAME), ("changed", CHANGED)):
            query = request(collection, text)
            await measure(store, retriever, query, sql)
            runs = [await measure(store, retriever, query, sql) for _ in range(9)]
            print(name, *(round(median(col), 3) for col in zip(*runs, strict=True)))  # noqa: T201
        async with engine.connect() as conn:
            await conn.exec_driver_sql("PRAGMA query_only = OFF")
        await writes(store, chunks["definition"].document_id)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        asyncio.run(main(Path(temp)))
