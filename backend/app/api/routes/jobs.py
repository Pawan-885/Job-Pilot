"""Job details + save/dismiss from the UI (same interaction log the agent uses)."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import CurrentUser
from app.db.session import get_session
from app.memory.profile import ensure_user
from app.models.orm import Interaction

router = APIRouter(prefix="/jobs", tags=["jobs"])
Session = Annotated[AsyncSession, Depends(get_session)]


class JobOut(BaseModel):
    id: int
    title: str
    company: str | None
    location: str | None
    is_remote: bool
    experience_level: str | None
    salary_min: int | None
    salary_max: int | None
    salary_currency: str | None
    skills: list[str]
    industries: list[str]
    work_type: str | None
    url: str | None
    posted_at: str | None
    is_active: bool
    description: str


@router.get("/{job_id}", response_model=JobOut)
async def job_detail(job_id: int, session: Session) -> JobOut:
    r = (
        (
            await session.execute(
                text(
                    """SELECT id, title, company, location_raw, is_remote, experience_level,
                          salary_min, salary_max, salary_currency, skills, industries,
                          work_type, url, posted_at, is_active, description
                   FROM jobs WHERE id = :id"""
                ),
                {"id": job_id},
            )
        )
        .mappings()
        .first()
    )
    if r is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    return JobOut(
        **{k: r[k] for k in r if k not in ("location_raw", "posted_at", "skills", "industries")},
        location=r["location_raw"],
        skills=list(r["skills"] or []),
        industries=list(r["industries"] or []),
        posted_at=r["posted_at"].isoformat() if r["posted_at"] else None,
    )


class InteractionIn(BaseModel):
    type: Literal["clicked", "saved", "dismissed", "applied", "unsaved"]
    reason: str | None = Field(default=None, max_length=300)


@router.post("/{job_id}/interactions", status_code=201)
async def log_interaction(
    job_id: int, body: InteractionIn, user_id: CurrentUser, session: Session
) -> dict[str, str]:
    exists = (
        await session.execute(text("SELECT 1 FROM jobs WHERE id = :id"), {"id": job_id})
    ).first()
    if exists is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    await ensure_user(session, user_id)
    session.add(Interaction(user_id=user_id, job_id=job_id, type=body.type, reason=body.reason))
    await session.commit()
    return {"status": body.type}
