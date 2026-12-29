"""Bulk runs: rows answered by phones."""

import sqlalchemy as sa
from alembic import op

revision = "0015"
down_revision = "0014"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "bulk_runs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("org_id", sa.String(36), sa.ForeignKey("orgs.id"), nullable=False),
        sa.Column("model_id", sa.String(64), nullable=False),
        sa.Column("file_name", sa.String(120), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("rows_total", sa.Integer, nullable=False),
        sa.Column("rows_done", sa.Integer, nullable=False),
        sa.Column("price_paise", sa.Integer, nullable=False),
        sa.Column("gst_paise", sa.Integer, nullable=False),
        sa.Column("error", sa.String(300)),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("running_since", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("rows", sa.JSON, nullable=False),
        sa.Column("answers", sa.JSON),
    )
    op.create_index("ix_bulk_runs_org_id", "bulk_runs", ["org_id"])


def downgrade() -> None:
    op.drop_table("bulk_runs")
