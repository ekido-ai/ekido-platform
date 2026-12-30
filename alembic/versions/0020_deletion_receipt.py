"""Store a SHA-256 receipt hash on deletion requests so deleted people can check status."""

import sqlalchemy as sa
from alembic import op

revision = "0020"
down_revision = "0019"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("deletion_requests", sa.Column("receipt_hash", sa.String(64), nullable=True))
    op.create_index("ix_deletion_requests_receipt_hash", "deletion_requests", ["receipt_hash"], unique=True)


def downgrade() -> None:
    op.drop_index("ix_deletion_requests_receipt_hash", table_name="deletion_requests")
    op.drop_column("deletion_requests", "receipt_hash")
