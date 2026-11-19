"""array server defaults

Revision ID: 7f8077bdbc86
Revises: 5b3ecd6281cd
Create Date: 2026-11-19 20:10:58.154172
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "7f8077bdbc86"
down_revision: str | None = "5b3ecd6281cd"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


COLUMNS = [
    ("jobs", "skills"),
    ("jobs", "skill_categories"),
    ("jobs", "industries"),
    ("user_profiles", "target_roles"),
    ("user_profiles", "skills"),
    ("user_profiles", "locations"),
]


def upgrade() -> None:
    for table, col in COLUMNS:
        op.alter_column(table, col, server_default=sa.text("'{}'"))


def downgrade() -> None:
    for table, col in COLUMNS:
        op.alter_column(table, col, server_default=None)
