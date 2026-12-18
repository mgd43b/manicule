"""python -m tests.benchmarks.scoped_fts

First execution and immediate repeat on a fresh SQLite connection per arm and query.
The two arms share an unchanged file and OS page cache. Only the SQL join changes.
Use the fast pipeline with a warmed bag-of-words embedder and an empty vector store
so that every hit, including the expansion-only passage, has to come from SQLite.
Repeat with --candidate-first to reverse the order across independent builds.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import os
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING
from unittest.mock import patch

from manicule.config.profiles import PROFILES
from manicule.core.content import DocumentStatus
from manicule.core.retrieval import RetrievalProfile
from manicule.retrieval.cache import L1QueryCache
from manicule.storage import docstore
from manicule.storage.docstore import SqliteDocStore, lexical_predicates
from manicule.storage.engine import create_engine
from manicule.storage.fts import MAX_ROWID_DOCUMENTS, SEARCH_SQL, escape_match_query
from manicule.storage.migrator import upgrade
from manicule.storage.organization import resolve_filter
from tests.benchmarks.lexical_plans import equivalent
from tests.benchmarks.scoped_expansion import CHANGED, Statements, request, seed
from tests.evaluation.fakes import BagOfWordsEmbedder
from tests.glossary import system
from tests.storage_helpers import make_chunk, make_document

if TYPE_CHECKING:
    from manicule.core.retrieval import Candidate, Filter, Query
    from manicule.retrieval.retriever import Retriever

RARE = "permafrost"
BROAD = "routing latency timeout"
EMPTY = "missingquartz"
QUERIES = (RARE, BROAD, EMPTY, CHANGED)
STRONG = f"{RARE} {BROAD} NOW service network operations workspace " * 6
type Ranking = list[tuple[str, float]]


async def populate(
    store: SqliteDocStore, *, documents: int, stride: int
) -> tuple[str, dict[str, str]]:
    collection, chunks = await seed(store, distractor=STRONG)
    other = await store.create_collection("elsewhere")
    await store.add_to_collection(other.id, [chunks["outside"].document_id])
    for source, status in (
        ("fixture", DocumentStatus.PENDING),
        ("excluded", DocumentStatus.INDEXED),
    ):
        doc = make_document(source, "decoy", status=status)
        await store.upsert_document(doc)
        chunk = make_chunk(doc, 0, STRONG)
        await store.replace_chunks(doc.id, [chunk])
        await store.add_to_collection(collection, [doc.id])
        chunks[source] = chunk
    await system.index(store, "rare", "Geology", [RARE, f"ice over {RARE}"])
    # Interleave members with wide out-of-scope rows. Keep both stored copies of the text.
    padding = " routine maintenance instructions for the regional support team" * 14
    async with store.engine.begin() as conn:
        await conn.exec_driver_sql(
            """
            WITH RECURSIVE numbers(n) AS (
                SELECT 1 UNION ALL SELECT n+1 FROM numbers WHERE n < ?
            )
            INSERT INTO documents (id, workspace_id, source, source_id, uri, title, media_type,
                content_hash, status, metadata, created_at, updated_at)
            SELECT printf('%032x', n), 'default', CASE WHEN n%?=0 THEN 'fixture' ELSE 'bulk' END,
                n, 'file:///'||n, 'Bulk', 'text/markdown', 'hash', 'indexed', '{}',
                current_timestamp, current_timestamp FROM numbers
        """,
            (documents, stride),
        )
        await conn.exec_driver_sql(
            """
            WITH passages AS (
                SELECT id, p, CASE p
                    WHEN 0 THEN 'routing timeout service'
                    WHEN 1 THEN 'latency network operations'
                    WHEN 2 THEN 'routing latency service network'
                    ELSE 'routine maintenance' END || ' ' || source_id || ? AS body
                FROM documents CROSS JOIN (SELECT 0 AS p UNION ALL SELECT 1
                    UNION ALL SELECT 2 UNION ALL SELECT 3) WHERE title='Bulk'
            )
            INSERT INTO chunks (id, document_id, text, embed_text, heading_text, heading_path,
                kind, position, token_count, anchor, metadata, created_at, vector_id)
            SELECT id||p, id, body, body, 'timeout', '["timeout"]', 'prose', p, 116,
                '{"kind":"unlocated","reason":"synthetic"}', '{}', current_timestamp, id||p
            FROM passages
        """,
            (padding,),
        )
    return collection, {key: chunk.id for key, chunk in chunks.items()}


def read_bytes() -> int | None:
    """Physical bytes charged to this process, separate from SQLite page requests."""
    if sys.platform == "darwin":
        # sys/resource.h rusage_info_v2: UUID, 16 counters, disk bytes read and written.
        info = (ctypes.c_uint64 * 20)()
        if ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 2, ctypes.byref(info)) == 0:
            return info[18]
    elif sys.platform == "linux":
        try:
            for line in Path("/proc/self/io").read_text().splitlines():
                if line.startswith("read_bytes:"):
                    return int(line.split()[1])
        except OSError:
            return None
    return None


@dataclass
class Sample:
    words: list[str]
    ranks: list[Ranking]
    hits: Ranking
    fts_ms: list[float]
    total_ms: float
    reads: int | None


async def measure(
    store: SqliteDocStore, retriever: Retriever, query: Query, sql: Statements, *, baseline: bool
) -> Sample:
    search = store.search_lexical
    words: list[str] = []
    ranks: list[Ranking] = []

    async def record(text: str, k: int, scope: Filter) -> list[Candidate]:
        assert len(scope.document_ids) > MAX_ROWID_DOCUMENTS
        found = await search(text, k, scope)
        words.append(text)
        ranks.append([(hit.chunk_id, hit.scores["bm25"]) for hit in found])
        return found

    sql.ranks.clear()
    template = SEARCH_SQL if baseline else docstore.SEARCH_SQL_SCOPED
    with (
        patch.object(store, "search_lexical", record),
        patch.object(docstore, "SEARCH_SQL_SCOPED", template),
    ):
        before = read_bytes()
        start = perf_counter()
        result = await retriever.retrieve(query)
        total = (perf_counter() - start) * 1000
        after = read_bytes()
    assert not result.trace.cached
    assert len(sql.ranks) == len(ranks) == (2 if query.text == CHANGED else 1)
    reads = after - before if before is not None and after is not None else None
    return Sample(
        words,
        ranks,
        [(hit.chunk_id, hit.scores["bm25"]) for hit in result.candidates],
        list(sql.ranks),
        total,
        reads,
    )


async def rotation(
    store: SqliteDocStore, *, documents: int, stride: int, candidate_first: bool = False
) -> None:
    collection, ids = await populate(store, documents=documents, stride=stride)
    embedder = BagOfWordsEmbedder()
    await embedder.embed(["warmup"])
    retriever = await system.retriever_over(
        store,
        embedder,
        [],
        cache=L1QueryCache(entries=0),
        overrides=PROFILES[RetrievalProfile.FAST].model_dump(),
    )
    assert not retriever.cache_available
    sql = Statements(store.engine)
    print("SQLite", sqlite3.sqlite_version, "query arm run FTS1_ms FTS2_ms total_ms read_bytes")  # noqa: T201
    for i, words in enumerate(QUERIES):
        base = request(collection, words)
        query = base.model_copy(
            update={
                "filter": base.filter.model_copy(
                    update={"sources": frozenset({"manual", "fixture", "restricted", "outside"})}
                )
            }
        )
        samples: list[Sample] = []
        baseline_first = (i % 2 == 0) != candidate_first
        for baseline in (baseline_first, not baseline_first):
            await store.engine.dispose()
            async with store.engine.connect() as conn:
                await conn.exec_driver_sql("PRAGMA query_only = ON")
            for run in ("first", "repeat"):
                sample = await measure(store, retriever, query, sql, baseline=baseline)
                samples.append(sample)
                second = sample.fts_ms[1] if len(sample.fts_ms) == 2 else None
                print(  # noqa: T201
                    repr(words),
                    "baseline" if baseline else "candidate",
                    run,
                    round(sample.fts_ms[0], 3),
                    round(second, 3) if second is not None else "-",
                    round(sample.total_ms, 3),
                    sample.reads,
                    flush=True,
                )
        await check(store, query, samples, ids)


async def check(
    store: SqliteDocStore, query: Query, samples: list[Sample], ids: dict[str, str]
) -> None:
    """Run an uncut reference after the timings, so even boundary ties are checked."""
    scope = await resolve_filter(query.filter, collections=store, tags=store)
    assert scope is not None
    predicates = lexical_predicates(store.workspace_id, scope)
    forbidden = {
        ids[name] for name in ("deleted", "private", "outside", "foreign", "fixture", "excluded")
    }
    expected = {EMPTY: 0, RARE: 2}.get(query.text, query.limit)
    for i, words in enumerate(samples[0].words):
        params = dict(predicates.params, match=escape_match_query(words), limit=-1)
        async with store.sessions() as session:
            rows = await session.execute(predicates.statement(SEARCH_SQL), params)
            full = [(str(row.chunk_id), -float(row.rank_score)) for row in rows]
        assert len(full[: query.limit]) == expected
        assert forbidden.isdisjoint(chunk for chunk, _ in full)
        for sample in samples:
            assert sample.words == samples[0].words
            rank = sample.ranks[i]
            assert len({chunk for chunk, _ in rank}) == expected
            assert equivalent(full[: query.limit], rank, limit=query.limit, full=full)
    for sample in samples:
        hits = [chunk for chunk, _ in sample.hits]
        assert len(set(hits)) == len(hits) == expected
        assert forbidden.isdisjoint(hits)
        # Equal BM25 scores within a pass may exchange positions, including at the cut.
        assert [score for _, score in sample.hits] == [score for _, score in samples[0].hits]
        if query.text == CHANGED:
            first, second = [dict(rank) for rank in sample.ranks]
            assert ids["extra"] in first
            assert ids["expanded"] not in first
            assert ids["expanded"] in second
            assert ids["expanded"] in hits
            assert hits[0] == ids["definition"]


async def main(directory: Path, *, candidate_first: bool) -> None:
    engine = create_engine(directory)
    try:
        await upgrade(engine)
        store = SqliteDocStore(engine)
        await store.ensure_workspace()
        await rotation(store, documents=80_000, stride=50, candidate_first=candidate_first)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-first", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        asyncio.run(main(Path(temp), candidate_first=args.candidate_first))
