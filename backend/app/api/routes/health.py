"""Liveness / readiness probes."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.session import get_session

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(session: Annotated[AsyncSession, Depends(get_session)]) -> dict[str, Any]:
    db_ok = True
    jobs_active: int | None = None
    try:
        jobs_active = (
            await session.execute(text("SELECT count(*) FROM jobs WHERE is_active"))
        ).scalar_one()
    except Exception:
        db_ok = False
    return {
        "status": "ok" if db_ok else "degraded",
        "db": db_ok,
        "jobs_active": jobs_active,
        "llm_configured": get_settings().llm_available,
    }
