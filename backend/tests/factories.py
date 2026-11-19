"""Helpers to insert small, deterministic fixtures into the test DB."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

BASE_TIME = datetime(2024, 4, 20, tzinfo=UTC)


def fake_vec(seed_text: str, dim: int = 384) -> list[float]:
    """Deterministic unit vector from a string — stands in for the real embedder in tests."""
    seed = int(hashlib.md5(seed_text.encode()).hexdigest()[:8], 16)
    v = np.random.default_rng(seed).normal(size=dim)
    return [float(x) for x in v / np.linalg.norm(v)]


async def insert_job(session: AsyncSession, **over: Any) -> int:
    ext = (
        over.pop("external_id", None)
        or hashlib.md5(repr(sorted(over.items())).encode()).hexdigest()
    )
    row: dict[str, Any] = {
        "external_id": ext,
        "title": "Software Engineer",
        "company": "Acme",
        "description": "Build things.",
        "location_raw": "Austin, TX",
        "location_city": "Austin",
        "location_state": "TX",
        "location_country": "United States",
        "is_remote": False,
        "work_type": "FULL_TIME",
        "experience_level": "entry",
        "salary_min": None,
        "salary_max": None,
        "salary_currency": None,
        "skills": [],
        "posted_at": BASE_TIME,
        "expires_at": BASE_TIME + timedelta(days=30),
        "is_active": True,
        "content_hash": ext,
        "embedding": None,
    }
    row.update(over)
    if row["embedding"] is not None:
        row["embedding"] = "[" + ",".join(f"{x:.6f}" for x in row["embedding"]) + "]"
    cols = ", ".join(row)
    vals = ", ".join(f"CAST(:{k} AS vector)" if k == "embedding" else f":{k}" for k in row)
    res = await session.execute(
        text(f"INSERT INTO jobs ({cols}) VALUES ({vals}) RETURNING id"), row
    )
    return int(res.scalar_one())


async def truncate_all(session: AsyncSession) -> None:
    await session.execute(
        text(
            "TRUNCATE jobs, users, user_profiles, user_memory, conversations, messages, "
            "interactions, recommendations, auth_tokens RESTART IDENTITY CASCADE"
        )
    )
    await session.commit()
