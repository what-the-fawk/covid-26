"""Store prediction metadata without retaining images."""

import sqlalchemy as sa
from alembic import op

revision = "0001_predictions"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("model_name", sa.String(128), nullable=False),
        sa.Column("label", sa.String(64), nullable=False),
        sa.Column("probabilities", sa.JSON(), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=False),
        sa.CheckConstraint("duration_ms >= 0", name="ck_predictions_duration_nonnegative"),
        sqlite_autoincrement=True,
    )
    op.create_index("ix_predictions_label_id", "predictions", ["label", "id"])


def downgrade() -> None:
    op.drop_table("predictions")
