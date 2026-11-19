from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.db
async def test_health_reports_db(migrated_db: None, client: AsyncClient) -> None:
    resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["db"] is True
    assert body["status"] == "ok"
    assert isinstance(body["jobs_active"], int)


def test_asyncpg_url_strips_sslmode() -> None:
    from app.db.session import _asyncpg_url_and_args

    url, args = _asyncpg_url_and_args("postgresql+asyncpg://u:p@h/db?sslmode=require")
    assert "sslmode" not in url
    assert "ssl" in args
