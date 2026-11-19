"""Shared fixtures. DB tests run against a separate `jobpilot_test` database."""

from __future__ import annotations

import os

# Must happen before app settings are imported anywhere.
os.environ.setdefault(
    "DATABASE_URL", "postgresql+asyncpg://jobpilot:jobpilot@localhost:5433/jobpilot_test"
)
os.environ["ENV"] = "test"
os.environ.setdefault("JWT_SECRET", "test-secret")
os.environ["RATE_LIMIT_CHAT_PER_MINUTE"] = "1000"
os.environ["RATE_LIMIT_DEFAULT_PER_MINUTE"] = "10000"

from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from httpx import ASGITransport, AsyncClient
from sqlalchemy import create_engine, text

from app.core.config import get_settings

BACKEND = Path(__file__).resolve().parents[1]


def _db_reachable() -> bool:
    try:
        eng = create_engine(get_settings().sync_database_url)
        with eng.connect() as c:
            c.execute(text("SELECT 1"))
        eng.dispose()
        return True
    except Exception:
        return False


DB_AVAILABLE = _db_reachable()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if DB_AVAILABLE:
        return
    skip = pytest.mark.skip(reason="test database not reachable")
    for item in items:
        if "db" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def migrated_db() -> Iterator[None]:
    if not DB_AVAILABLE:
        pytest.skip("test database not reachable")
    cfg = Config(str(BACKEND / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND / "alembic"))
    command.upgrade(cfg, "head")
    yield


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    from app.api.main import create_app

    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
