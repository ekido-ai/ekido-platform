"""Keep each dataset and generated file's wrapped identity beside it.

Revision ID: 0013
Revises: 0012
"""
from alembic import op
import sqlalchemy as sa

revision = '0013'
down_revision = '0012'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('datasets', sa.Column('wrapped_key', sa.LargeBinary(), nullable=True))
    op.add_column('distillations', sa.Column('generated_wrapped_key', sa.LargeBinary(), nullable=True))


def downgrade() -> None:
    connection = op.get_bind()
    if connection.dialect.name == 'postgresql':
        op.execute("LOCK TABLE datasets, distillations IN ACCESS EXCLUSIVE MODE")
    if connection.scalar(sa.text("SELECT EXISTS (SELECT 1 FROM datasets WHERE wrapped_key IS NOT NULL) "
                                 "OR EXISTS (SELECT 1 FROM distillations WHERE generated_wrapped_key IS NOT NULL)")):
        raise RuntimeError("Cannot drop wrapped keys while locked datasets or generated rows exist")
    with op.batch_alter_table('distillations') as batch:
        batch.drop_column('generated_wrapped_key')
    with op.batch_alter_table('datasets') as batch:
        batch.drop_column('wrapped_key')
