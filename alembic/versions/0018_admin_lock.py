"""The admin area's passkeys, what is open, and the emergency switches."""

import sqlalchemy as sa
from alembic import op

revision = "0018"
down_revision = "0017"
branch_labels = None
depends_on = None


def moment(name: str, nullable: bool = False) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), nullable=nullable)


def upgrade() -> None:
    op.create_table(
        "admin_passkeys", sa.Column("id", sa.String(36), primary_key=True), moment("created_at"),
        sa.Column("user_id", sa.String(36), nullable=False, index=True), sa.Column("name", sa.String(60), nullable=False),
        sa.Column("credential_id", sa.String(1400), nullable=False, unique=True), sa.Column("public_key", sa.LargeBinary(), nullable=False),
        sa.Column("sign_count", sa.Integer(), nullable=False), moment("last_used_at", True), moment("removed_at", True))
    op.create_table(
        "admin_challenges", sa.Column("id", sa.String(36), primary_key=True), moment("created_at"),
        sa.Column("user_id", sa.String(36), nullable=False, index=True), sa.Column("session_hash", sa.String(64), nullable=False),
        sa.Column("purpose", sa.String(16), nullable=False), sa.Column("bound_to", sa.String(64), nullable=False),
        sa.Column("challenge", sa.String(128), nullable=False), moment("expires_at"), moment("used_at", True))
    op.create_table(
        "admin_opens", sa.Column("id", sa.String(36), primary_key=True), moment("created_at"),
        sa.Column("user_id", sa.String(36), nullable=False, index=True), sa.Column("session_hash", sa.String(64), nullable=False, index=True),
        sa.Column("passkey_id", sa.String(36), nullable=False), moment("seen_at"), moment("expires_at"), moment("closed_at", True))
    op.create_table(
        "admin_setup_codes", sa.Column("id", sa.String(36), primary_key=True), moment("created_at"),
        sa.Column("email", sa.String(320), nullable=False, index=True), sa.Column("code_hash", sa.String(64), nullable=False),
        sa.Column("tries", sa.Integer(), nullable=False), moment("expires_at"), moment("used_at", True))
    op.create_table("paused_parts", sa.Column("name", sa.String(32), primary_key=True), moment("since"))
    op.add_column("orgs", moment("paused_at", True))


def downgrade() -> None:
    op.drop_column("orgs", "paused_at")
    for table in ("paused_parts", "admin_setup_codes", "admin_opens", "admin_challenges", "admin_passkeys"):
        op.drop_table(table)
