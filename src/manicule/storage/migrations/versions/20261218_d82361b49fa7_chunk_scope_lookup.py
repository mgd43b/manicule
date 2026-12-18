"""Check a matching FTS rowid's document without loading the chunk payload."""

from __future__ import annotations

from alembic import op

revision: str = "d82361b49fa7"
down_revision: str = "bc4d7a216e95"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.create_index("ix_chunks_seq_document_id", "chunks", ["seq", "document_id"])


def downgrade() -> None:
    op.drop_index("ix_chunks_seq_document_id", table_name="chunks")
