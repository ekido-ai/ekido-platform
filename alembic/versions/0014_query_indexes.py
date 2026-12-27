"""Index frequent lookups and ordered pages."""

from alembic import op

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE INDEX ix_inference_usage_key_id_created_at ON inference_usage (key_id, created_at)")
    op.execute("CREATE INDEX ix_payment_orders_quote_id_org_id ON payment_orders (quote_id, org_id)")
    op.execute("CREATE INDEX ix_payment_orders_created_at ON payment_orders (created_at)")
    op.execute("CREATE INDEX ix_erasure_tasks_status_created_at_id ON erasure_tasks (status, created_at, id)")


def downgrade() -> None:
    op.execute("DROP INDEX ix_erasure_tasks_status_created_at_id")
    op.execute("DROP INDEX ix_payment_orders_created_at")
    op.execute("DROP INDEX ix_payment_orders_quote_id_org_id")
    op.execute("DROP INDEX ix_inference_usage_key_id_created_at")
