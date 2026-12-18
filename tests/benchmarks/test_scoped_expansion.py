"""Compare the two scoped passes against the 0.2.36 statements, without timing gates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from sqlalchemy import event, select, text

from manicule.core.retrieval import Candidate
from manicule.retrieval.expansion import GLOSSARY_SCORE_KEY
from manicule.storage import models
from manicule.storage.docstore import SqliteDocStore, lexical_predicates
from manicule.storage.engine import create_engine
from manicule.storage.fts import SCOPED_ROWIDS_SQL, SEARCH_SQL, escape_match_query
from manicule.storage.organization import resolve_filter
from tests.benchmarks.scoped_expansion import CHANGED, SAME, Statements, request, seed
from tests.evaluation.fakes import BagOfWordsEmbedder
from tests.glossary import system
from tests.storage_helpers import make_chunk, make_document

if TYPE_CHECKING:
    from pathlib import Path

    from manicule.core.retrieval import Filter


async def _original_ids(store: SqliteDocStore, collection: str) -> set[str]:
    """Use the original OR predicate, which still serves the orphan count."""
    async with store.sessions() as session:
        row = await session.get(models.Collection, collection)
        assert row is not None
        stmt = select(models.Document.id).where(
            models.Document.workspace_id == store.workspace_id,
            models.Document.deleted_at.is_(None),
            store._membership_clause(row),  # pyright: ignore[reportPrivateUsage] - baseline SQL
        )
        return set(await session.scalars(stmt))


async def _original_ranking(
    store: SqliteDocStore, words: str, k: int, scope: Filter
) -> list[Candidate]:
    """The released direct statement tests membership on the joined document."""
    predicates = lexical_predicates(store.workspace_id, scope)
    statement = predicates.text(SEARCH_SQL).replace("+c.document_id IN", "+d.id IN")
    params = dict(predicates.params, match=escape_match_query(words), limit=k)
    async with store.sessions() as session:
        rows = (await session.execute(text(statement), params)).all()
    loaded = await store.get_chunks([row.chunk_id for row in rows])
    return [
        Candidate(chunk=chunk, score=-row.rank_score, scores={"bm25": -row.rank_score})
        for chunk, row in zip(loaded, rows, strict=True)
    ]


@pytest.mark.parametrize(("query_text", "expected"), [(SAME, 1), (CHANGED, 2)])
async def test_two_pass_equivalence(
    store: SqliteDocStore, monkeypatch: pytest.MonkeyPatch, query_text: str, expected: int
) -> None:
    collection, chunks = await seed(store)
    # More than 32 chunks makes the released chooser run the direct statement.
    filler, _ = await system.index(store, "filler", "Filler", ["unrelated"] * 40)
    query = request(collection, query_text)
    members = await _original_ids(store, collection)
    assert await store.collection_document_ids(collection, limit=100) == members
    assert {d.id for d in await store.collection_documents(collection, readers=frozenset())} == {
        chunks[key].document_id for key in ("definition", "extra", "expanded")
    } | {filler.id}
    # Withhold the expansion-only hit from the vector store. Only the second MATCH can find it.
    vectors = [chunk for key, chunk in chunks.items() if key != "expanded"]
    retriever = await system.retriever_over(store, BagOfWordsEmbedder(), vectors)
    sql = Statements(store.engine)

    rankings: list[list[Candidate]] = []

    async def original(words: str, k: int, scope: Filter) -> list[Candidate]:
        ranked = await _original_ranking(store, words, k, scope)
        rankings.append(ranked)
        return ranked

    with monkeypatch.context() as patch:
        patch.setattr(store, "search_lexical", original)
        old_scope = query.filter.model_copy(
            update={"document_ids": frozenset(members), "collection_ids": frozenset()}
        )
        baseline = await retriever.retrieve(query.model_copy(update={"filter": old_scope}))
    assert len(sql.ranks) == 2
    sql.ranks.clear()
    search = store.search_lexical

    async def compare(words: str, k: int, scope: Filter) -> list[Candidate]:
        found = await search(words, k, scope)
        assert found == rankings.pop(0)
        return found

    with monkeypatch.context() as patch:
        patch.setattr(store, "search_lexical", compare)
        result = await retriever.retrieve(query)
    assert not rankings
    assert len(sql.ranks) == expected
    assert result.candidates == baseline.candidates
    assert result.context.passages == baseline.context.passages
    assert result.trace.glossary == baseline.trace.glossary
    assert result.trace.glossary is not None
    assert result.trace.glossary.promoted == 1
    assert result.candidates[0].chunk == chunks["definition"]
    assert GLOSSARY_SCORE_KEY in result.candidates[0].scores
    assert [s.name for s in result.trace.expanded_stages] == ["dense", "lexical", "rrf"]
    assert result.trace.glossary.expanded_query != query_text
    assert (
        escape_match_query(result.trace.glossary.expanded_query) == escape_match_query(query_text)
    ) == (expected == 1)
    hits = {candidate.chunk_id: candidate.scores for candidate in result.candidates}
    assert hits.keys() <= {chunks[key].id for key in ("definition", "extra", "expanded")}
    assert "bm25" in hits[chunks["extra"].id]
    if query_text == CHANGED:
        assert hits[chunks["expanded"].id]["lexical"] > 0
    else:
        assert chunks["expanded"].id not in hits

    # Nothing survives into another request. This member was never manually added.
    _, added = await system.index(store, "late", "Late", ["service network service NOW"])
    again = await retriever.retrieve(query)
    assert len(sql.ranks) == 2 * expected
    assert added[0].id in {candidate.chunk_id for candidate in again.candidates}


async def test_rowid_filter_only_builds_the_probed_scope(store: SqliteDocStore) -> None:
    _, chunks = await seed(store)
    selected = ("extra", "deleted", "foreign")
    ids = {name: chunks[name].document_id for name in selected}
    sql = SCOPED_ROWIDS_SQL.format(ids=", ".join(":" + name for name in selected))
    async with store.sessions() as session:
        seqs = await session.scalars(text(sql), {"workspace_id": store.workspace_id, **ids})
        expected = await session.scalar(
            select(models.Chunk.seq).where(models.Chunk.id == chunks["extra"].id)
        )
        assert list(seqs) == [expected]


async def test_empty_and_intersected_collections(store: SqliteDocStore) -> None:
    collection, chunks = await seed(store)
    scope = request(collection, CHANGED).filter
    wanted = frozenset(chunks[name].document_id for name in ("extra", "outside"))
    only = scope.model_copy(update={"document_ids": wanted})
    resolved = await resolve_filter(only, collections=store, tags=store)
    assert resolved is not None
    assert resolved.document_ids == {chunks["extra"].document_id}
    empty = await store.create_collection("empty")
    retriever = await system.retriever_over(store, BagOfWordsEmbedder(), list(chunks.values()))
    sql = Statements(store.engine)
    for collection_id in (empty.id, "missing"):
        assert not (await retriever.retrieve(request(collection_id, CHANGED))).candidates
    assert not sql.ranks


@pytest.mark.parametrize("external", [False, True])
async def test_reuse_expires_on_write(
    store: SqliteDocStore, data_dir: Path, external: bool
) -> None:
    writer = SqliteDocStore(create_engine(data_dir)) if external else store
    doc = make_document()
    try:
        await store.upsert_document(doc)
        await store.replace_chunks(doc.id, [make_chunk(doc, 0, "search")])
        sql = Statements(store.engine)
        with store.reuse_lexical("search", "a search"):
            assert await store.search_lexical("search", 10)
            await writer.soft_delete_document(doc.id)
            assert not await store.search_lexical("a search", 10)
        assert len(sql.ranks) == 2
    finally:
        if external:
            await writer.engine.dispose()


async def test_reuse_requires_scope_and_depth(store: SqliteDocStore) -> None:
    _, chunks = await seed(store)
    sql = Statements(store.engine)
    with store.reuse_lexical("service", "a service"):
        assert len(await store.search_lexical("service", 1)) == 1
        assert len(await store.search_lexical("a service", 10)) > 1
        only = system.query_filter(sources=frozenset({"manual"}))
        hits = await store.search_lexical("a service", 10, only)
        assert [hit.chunk for hit in hits] == [chunks["extra"]]
    assert len(sql.ranks) == 3


async def test_targeted_reads_and_cleanup_use_their_keys(store: SqliteDocStore) -> None:
    """Check the executed plans, including large IN lists that change SQLite's choices."""
    collection, chunks = await seed(store)
    other = SqliteDocStore(store.engine, workspace_id="other")
    await store.stage_vectors("local", [chunks["extra"], chunks["definition"]])
    await other.stage_vectors("foreign", [chunks["foreign"]])
    foreign = await other.take_tombstones(1)
    first, keep = await store.take_tombstones(2)
    ids = [str(i) for i in range(100)] + [chunks["extra"].document_id]
    statements: list[tuple[str, tuple[object, ...]]] = []

    def capture(statement: str, parameters: tuple[object, ...], **_: object) -> None:
        statements.append((statement, parameters))

    event.listen(store.engine.sync_engine, "before_cursor_execute", capture, named=True)
    try:
        await store.collection_document_ids(collection, limit=100)
        await store.entries_for(["NOW", "NETOPS"], system.query_filter())
        assert await store.count_document_chunks([*ids, chunks["foreign"].document_id]) == 1
        await store.clear_tombstones([first, *foreign, *ids])
    finally:
        event.remove(store.engine.sync_engine, "before_cursor_execute", capture)

    assert await store.take_tombstones(5) == [keep]
    assert await other.take_tombstones(5) == foreign
    plans: list[str] = []
    async with store.engine.connect() as conn:
        for sql, values in statements:
            rows = await conn.exec_driver_sql("EXPLAIN QUERY PLAN " + sql, values)
            plans.extend(str(row[3]) for row in rows)
    for index in (
        "ix_documents_workspace_id_source",
        "ix_glossary_entries_acronym",
        "ix_glossary_aliases_key",
        "vector_tombstones USING PRIMARY KEY",
        "collection_documents USING PRIMARY KEY",
    ):
        assert any(index in plan for plan in plans), plans
    assert not any("ix_vector_tombstones_workspace_deleted" in plan for plan in plans)
