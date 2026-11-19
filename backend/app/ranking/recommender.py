"""Personalised recommendations: profile → candidate retrieval → blended scoring → persist."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.memory.profile import Profile, get_profile
from app.models.orm import Recommendation
from app.ranking.scorer import NEUTRAL, Scored, score_job, sigmoid
from app.search.filters import SearchFilters
from app.search.service import JobCard, SearchService


@dataclass
class RecommendationSet:
    items: list[Scored]
    profile_desc: str
    note: str | None = None
    relaxed: list[str] = field(default_factory=list)


def profile_query(profile: Profile) -> str:
    roles = " or ".join(profile.target_roles[:3])
    skills = ", ".join(profile.skills[:6])
    if roles and skills:
        return f"{roles} using {skills}"
    return roles or skills


async def reference_time(session: AsyncSession) -> datetime:
    if get_settings().recency_reference == "now":
        return datetime.now(UTC)
    ts = (
        await session.execute(text("SELECT max(posted_at) FROM jobs WHERE is_active"))
    ).scalar_one_or_none()
    return ts or datetime.now(UTC)


async def feedback_sets(session: AsyncSession, user_id: uuid.UUID) -> tuple[set[int], set[int]]:
    rows = (
        await session.execute(
            text(
                """SELECT DISTINCT ON (job_id) job_id, type FROM interactions
                   WHERE user_id = :u AND type IN ('saved', 'dismissed', 'unsaved')
                   ORDER BY job_id, created_at DESC"""
            ),
            {"u": user_id},
        )
    ).all()
    saved = {r[0] for r in rows if r[1] == "saved"}
    dismissed = {r[0] for r in rows if r[1] == "dismissed"}
    return saved, dismissed


async def _embeddings(session: AsyncSession, ids: list[int]) -> dict[int, np.ndarray[Any, Any]]:
    if not ids:
        return {}
    rows = await session.execute(
        text("SELECT id, embedding FROM jobs WHERE id = ANY(:ids) AND embedding IS NOT NULL"),
        {"ids": ids},
    )
    out: dict[int, np.ndarray[Any, Any]] = {}
    for jid, emb in rows:
        vec = np.array(
            emb if not isinstance(emb, str) else [float(x) for x in emb.strip("[]").split(",")],
            dtype=np.float32,
        )
        out[jid] = vec
    return out


def _max_sim(cand: np.ndarray[Any, Any], refs: list[np.ndarray[Any, Any]]) -> float | None:
    if not refs:
        return None
    return float(max(np.dot(cand, r) for r in refs))  # vectors are L2-normalised


async def score_cards(
    session: AsyncSession,
    user_id: uuid.UUID,
    profile: Profile,
    cards: list[JobCard],
    relevance: dict[int, float],
) -> list[Scored]:
    s = get_settings()
    saved, dismissed = await feedback_sets(session, user_id)
    embs = await _embeddings(session, [c.id for c in cards] + list(saved | dismissed))
    saved_v = {i: embs[i] for i in saved if i in embs}
    dismissed_v = [embs[i] for i in dismissed if i in embs]
    ref = await reference_time(session)
    out = []
    for c in cards:
        e = embs.get(c.id)
        out.append(
            score_job(
                c,
                profile,
                s.ranking_weights,
                relevance.get(c.id, NEUTRAL),
                ref,
                s.recency_half_life_days,
                _max_sim(e, [v for i, v in saved_v.items() if i != c.id])
                if e is not None
                else None,
                _max_sim(e, dismissed_v) if e is not None else None,
            )
        )
    return out


async def score_jobs_for_user(
    session: AsyncSession, user_id: uuid.UUID, cards: list[JobCard]
) -> list[Scored]:
    profile = await get_profile(session, user_id)
    return await score_cards(session, user_id, profile, cards, {})


def _filter_ladder(profile: Profile, exclude: list[int]) -> list[tuple[str, SearchFilters]]:
    """Strictest → loosest. We stop at the first step that returns enough candidates and
    report what was relaxed, so the agent can be honest about it."""
    usd_min = profile.salary_min if (profile.salary_currency or "USD") == "USD" else None
    remote = {"remote": "remote_only", "onsite": "onsite_only"}.get(profile.remote_pref or "")
    if remote is None and profile.locations:
        remote = "include_remote"
    strict = SearchFilters(
        locations=profile.locations,
        remote=remote,
        salary_min=usd_min,
        exclude_job_ids=exclude,
    )
    no_loc = strict.model_copy(
        update={"locations": [], "remote": "remote_only" if profile.locations else remote}
    )
    nothing = SearchFilters(exclude_job_ids=exclude)
    return [("none", strict), ("location", no_loc), ("all filters", nothing)]


async def recommend(
    session: AsyncSession, user_id: uuid.UUID, k: int = 5, query: str | None = None
) -> RecommendationSet:
    s = get_settings()
    profile = await get_profile(session, user_id)
    q = query or profile_query(profile)
    if not q:
        return RecommendationSet(
            items=[],
            profile_desc=profile.describe(),
            note="Profile is empty: ask what roles/skills the user wants first.",
        )
    saved, dismissed = await feedback_sets(session, user_id)
    exclude = sorted(saved | dismissed)
    svc = SearchService(session)
    relaxed = "none"
    hits = []
    for step, f in _filter_ladder(profile, exclude):
        res = await svc.search(q, f, "hybrid_rerank", k=s.rerank_top_n)
        hits, relaxed = res.hits, step
        if len(hits) >= k:
            break
    relevance = {
        h.job.id: sigmoid(h.components["rerank_score"])  # type: ignore[arg-type]
        if h.components.get("rerank_score") is not None
        else NEUTRAL
        for h in hits
    }
    scored = await score_cards(session, user_id, profile, [h.job for h in hits], relevance)
    scored.sort(key=lambda x: -x.score)
    top = scored[:k]
    session.add_all(
        Recommendation(user_id=user_id, job_id=r.job.id, score=r.score, reasons=r.reasons)
        for r in top
    )
    await session.commit()
    note = None
    if relaxed != "none":
        note = f"Not enough matches with your filters; relaxed: {relaxed}."
        if relaxed == "location" and profile.locations:
            note += (
                f" No/too few jobs in {', '.join(profile.locations)} (the index has US "
                "postings only), showing remote roles instead."
            )
    return RecommendationSet(
        items=top, profile_desc=profile.describe(), note=note, relaxed=[relaxed]
    )
