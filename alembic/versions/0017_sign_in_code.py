"""The six digits that sign in to the app instead of the email's link, and how often they were tried."""

import sqlalchemy as sa
from alembic import op

revision = "0017"
down_revision = "0016"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("login_tokens", sa.Column("code_hash", sa.String(64)))
    op.add_column("login_tokens", sa.Column("code_tries", sa.Integer(), nullable=False, server_default="0"))


def downgrade() -> None:
    op.drop_column("login_tokens", "code_tries")
    op.drop_column("login_tokens", "code_hash")
