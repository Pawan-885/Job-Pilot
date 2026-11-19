"""The signed-in user's profile, memory, saved jobs and recommendations."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import CurrentUser
from app.db.session import get_session
from app.memory.profile import Profile, ProfileUpdate, get_profile, update_profile
from app.memory.store import MemoryFact, active_facts, add_fact, delete_fact
from app.ranking.recommender import recommend
from app.search.service import JobCard, SearchService
from app.tools.job_tools import JobSummary

router = APIRouter(prefix="/me", tags=["me"])
Session = Annotated[AsyncSession, Depends(get_session)]


class MemoryOut(BaseModel):
    profile: Profile
    facts: list[MemoryFact]


@router.get("/memory", response_model=MemoryOut)
async def get_memory(user_id: CurrentUser, session: Session) -> MemoryOut:
    return MemoryOut(
        profile=await get_profile(session, user_id), facts=await active_facts(session, user_id)
    )


@router.patch("/profile", response_model=Profile)
async def patch_profile(upd: ProfileUpdate, user_id: CurrentUser, session: Session) -> Profile:
    profile, _ = await update_profile(session, user_id, upd)
    return profile


class FactIn(BaseModel):
    fact: str = Field(min_length=3, max_length=300)


@router.post("/memory/facts", response_model=MemoryFact, status_code=201)
async def add_memory_fact(body: FactIn, user_id: CurrentUser, session: Session) -> MemoryFact:
    fact, _ = await add_fact(session, user_id, body.fact, "preference", 1.0)
    if fact is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "A very similar fact is already stored")
    return fact


@router.delete("/memory/facts/{fact_id}", status_code=204)
async def forget_fact(fact_id: int, user_id: CurrentUser, session: Session) -> None:
    if not await delete_fact(session, user_id, fact_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Fact not found")


class SavedJob(BaseModel):
    job: JobCard
    saved_at: str


@router.get("/saved", response_model=list[SavedJob])
async def saved_jobs(user_id: CurrentUser, session: Session) -> list[SavedJob]:
    rows = (
        await session.execute(
            text(
                """SELECT job_id, type, created_at FROM (
                     SELECT DISTINCT ON (job_id) job_id, type, created_at FROM interactions
                     WHERE user_id = :u AND type IN ('saved', 'dismissed', 'unsaved')
                     ORDER BY job_id, created_at DESC) latest
                   WHERE type = 'saved' ORDER BY created_at DESC LIMIT 200"""
            ),
            {"u": user_id},
        )
    ).all()
    cards = await SearchService(session).cards([r[0] for r in rows])
    return [SavedJob(job=cards[r[0]], saved_at=r[2].isoformat()) for r in rows if r[0] in cards]


class RecommendationOut(BaseModel):
    job: JobSummary
    score: float
    reasons: dict[str, Any]


class RecommendationsOut(BaseModel):
    items: list[RecommendationOut]
    note: str | None


@router.get("/recommendations", response_model=RecommendationsOut)
async def recommendations(
    user_id: CurrentUser, session: Session, k: int = 10
) -> RecommendationsOut:
    res = await recommend(session, user_id, k=max(1, min(k, 20)))
    return RecommendationsOut(
        items=[
            RecommendationOut(job=JobSummary.from_card(r.job), score=r.score, reasons=r.reasons)
            for r in res.items
        ],
        note=res.note,
    )
