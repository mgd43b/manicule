"""Index replacement lookups and blob pins affected by journal housekeeping."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "bc4d7a216e95"
down_revision: str = "f4b1d8a27c63"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.create_index(
        "ix_acquisition_runs_supersedes_run_id",
        "acquisition_runs",
        ["supersedes_run_id"],
        sqlite_where=sa.text("supersedes_run_id IS NOT NULL"),
    )
    op.create_index(
        "ix_acquisition_records_run_state_blob",
        "acquisition_records",
        ["run_id", "state", "blob_ref"],
        sqlite_where=sa.text("blob_ref IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("ix_acquisition_records_run_state_blob", table_name="acquisition_records")
    op.drop_index("ix_acquisition_runs_supersedes_run_id", table_name="acquisition_runs")
