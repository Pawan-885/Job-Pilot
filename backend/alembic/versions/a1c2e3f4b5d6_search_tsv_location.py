"""search_tsv includes location

Revision ID: a1c2e3f4b5d6
Revises: 7f8077bdbc86
Create Date: 2026-11-19

Location was missing from the full-text document, so "data analyst jobs in Austin" could only
match on the title words. Generated columns can't be altered in place → drop and re-add
(Postgres recomputes it for every row).
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "a1c2e3f4b5d6"
down_revision: str | None = "7f8077bdbc86"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NEW_EXPR = "setweight(to_tsvector('english', coalesce(title, '')), 'A') || setweight(to_tsvector('english', coalesce(company, '')), 'B') || setweight(to_tsvector('english', coalesce(location_raw, '')), 'B') || setweight(to_tsvector('english', coalesce(jp_array_to_text(skills), '')), 'B') || setweight(to_tsvector('english', coalesce(left(description, 20000), '')), 'C')"
OLD_EXPR = NEW_EXPR.replace(
    "setweight(to_tsvector('english', coalesce(location_raw, '')), 'B') || ", ""
)


def _swap(expr: str) -> None:
    op.drop_index("ix_jobs_search_tsv", table_name="jobs")
    op.drop_column("jobs", "search_tsv")
    op.add_column(
        "jobs",
        sa.Column(
            "search_tsv", postgresql.TSVECTOR(), sa.Computed(expr, persisted=True), nullable=False
        ),
    )
    op.create_index("ix_jobs_search_tsv", "jobs", ["search_tsv"], postgresql_using="gin")


def upgrade() -> None:
    _swap(NEW_EXPR)


def downgrade() -> None:
    _swap(OLD_EXPR)
