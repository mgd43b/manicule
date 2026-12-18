"""The full uncached query rotation, without timing thresholds."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import event

from manicule.storage.fts import escape_match_query
from tests.benchmarks.scoped_fts import BROAD, STRONG, rotation

if TYPE_CHECKING:
    from manicule.storage.docstore import SqliteDocStore


async def test_scoped_fts_rotation(store: SqliteDocStore) -> None:
    statements: list[tuple[str, tuple[object, ...]]] = []

    def capture(statement: str, parameters: tuple[object, ...], **_: object) -> None:
        if "chunks_fts MATCH" in statement and "ix_chunks_seq_document_id" in statement:
            statements.append((statement, parameters))

    event.listen(store.engine.sync_engine, "before_cursor_execute", capture, named=True)
    try:
        await rotation(store, documents=5500, stride=5)
    finally:
        event.remove(store.engine.sync_engine, "before_cursor_execute", capture)

    # Five candidate passes, each run twice. Check what actually reached SQLite.
    assert len(statements) == 10
    async with store.engine.connect() as conn:
        # A global top-k followed by filtering would discard six of the ten slots.
        raw = await conn.exec_driver_sql(
            """
            SELECT c.text FROM chunks_fts JOIN chunks c ON c.seq = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY bm25(chunks_fts, 1.0, 0.4)
            LIMIT 10
            """,
            (escape_match_query(BROAD),),
        )
        assert raw.scalars().all()[:6] == [STRONG] * 6
        for sql, params in statements:
            rows = await conn.exec_driver_sql("EXPLAIN QUERY PLAN " + sql, params)
            plan = [row[3] for row in rows]
            assert plan[0].startswith("SCAN chunks_fts"), plan
            assert "SEARCH c USING INDEX ix_chunks_seq_document_id" in plan[1], plan
            assert "seq=?" in plan[1], plan
