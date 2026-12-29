"""What a bulk run's proof needs: the model it used, and when the proof was handed to the Coordinator."""

import sqlalchemy as sa
from alembic import op

revision = "0016"
down_revision = "0015"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("bulk_runs", sa.Column("model_sha256", sa.String(64)))
    op.add_column("bulk_runs", sa.Column("proof_sent_at", sa.DateTime(timezone=True)))


def downgrade() -> None:
    op.drop_column("bulk_runs", "proof_sent_at")
    op.drop_column("bulk_runs", "model_sha256")
