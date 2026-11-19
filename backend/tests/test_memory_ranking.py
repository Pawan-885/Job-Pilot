"""Memory (extraction, superseding, recall) and personalised ranking."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text

from app.core.config import RankingWeights
from app.db.session import get_sessionmaker
from app.memory.extractor import Extraction, apply_extraction, parse_extraction, should_extract
from app.memory.profile import Profile, ProfileUpdate, get_profile, update_profile
from app.memory.store import active_facts, add_fact, delete_fact, recall
from app.ranking.recommender import recommend
from app.ranking.scorer import (
    experience_score,
    feedback_score,
    location_score,
    recency_score,
    salary_score,
    score_job,
    skills_score,
)
from app.search.service import JobCard
from app.tools.registry import ToolContext, execute_tool


def card(**over: object) -> JobCard:
    base: dict[str, object] = {
        "id": 1,
        "title": "Backend Engineer",
        "company": "Acme",
        "location": "Austin, TX",
        "location_city": "Austin",
        "location_state": "TX",
        "is_remote": False,
        "experience_level": "entry",
        "salary_min": None,
        "salary_max": None,
        "salary_currency": None,
        "skills": ["Python", "Django", "SQL"],
        "posted_at": datetime(2024, 4, 20, tzinfo=UTC),
        "work_type": "FULL_TIME",
    }
    base.update(over)
    return JobCard.model_validate(base)


# ---------- scorer ----------


def test_skills_jaccard_and_matches() -> None:
    score, matched = skills_score(["python", "React"], ["Python", "Django", "SQL"])
    assert score == pytest.approx(1 / 4)
    assert matched == ["Python"]
    assert skills_score([], ["Python"])[0] == 0.5  # no info → neutral


def test_location_rules() -> None:
    remote_lover = Profile(remote_pref="remote")
    assert location_score(remote_lover, card(is_remote=True))[0] == 1.0
    assert location_score(remote_lover, card())[0] == 0.0
    austin = Profile(locations=["Austin"])
    assert location_score(austin, card())[0] == 1.0
    assert location_score(Profile(locations=["Texas"]), card())[0] == 1.0  # state name
    assert location_score(Profile(locations=["Chicago"]), card())[0] == 0.0
    assert location_score(Profile(locations=["Chicago"]), card(is_remote=True))[0] == 0.8
    assert location_score(Profile(), card())[0] == 0.5


def test_experience_salary_recency_feedback() -> None:
    assert experience_score(0, "entry")[0] == 1.0
    assert experience_score(0, "associate")[0] == 0.5
    assert experience_score(0, "director")[0] == 0.0
    assert experience_score(None, "entry")[0] == 0.5
    assert salary_score(100_000, "USD", 110_000, 130_000)[0] == 1.0
    assert salary_score(100_000, "USD", 60_000, 80_000)[0] == 0.0
    assert salary_score(100_000, "USD", 80_000, 120_000)[0] == pytest.approx(0.5)
    assert salary_score(800_000, "INR", 60_000, 80_000)[0] == 0.5  # can't compare currencies
    ref = datetime(2024, 4, 20, tzinfo=UTC)
    assert recency_score(ref, ref, 14) == 1.0
    assert recency_score(ref - timedelta(days=14), ref, 14) == pytest.approx(0.5)
    assert feedback_score(None, None) == 0.5
    assert feedback_score(0.85, 0.70) > 0.8 and feedback_score(0.70, 0.85) < 0.2
    assert feedback_score(0.75, None) == pytest.approx(0.5)


def test_score_job_blends_and_explains() -> None:
    p = Profile(
        skills=["Python", "SQL"], locations=["Austin"], experience_years=0, salary_min=90_000
    )
    good = score_job(
        card(salary_min=95_000, salary_max=110_000),
        p,
        RankingWeights(),
        0.9,
        datetime(2024, 4, 20, tzinfo=UTC),
        14,
    )
    bad = score_job(
        card(
            id=2,
            location_state="CA",
            location_city="LA",
            location="LA, CA",
            experience_level="director",
            salary_min=50_000,
            salary_max=60_000,
            skills=["Sales"],
        ),
        p,
        RankingWeights(),
        0.9,
        datetime(2024, 4, 20, tzinfo=UTC),
        14,
    )
    assert good.score > bad.score
    assert good.reasons["matched_skills"] == ["Python", "SQL"]
    assert set(good.components) == {
        "relevance",
        "skills",
        "location",
        "experience",
        "salary",
        "recency",
        "feedback",
    }
    assert 0 <= bad.score <= 1


# ---------- extractor parsing ----------


def test_should_extract_prefilter() -> None:
    assert should_extract("I'm a fresher in Bengaluru, good at Python")
    assert should_extract("now I want remote only")
    assert not should_extract("show more")
    assert not should_extract("thanks!")


def test_parse_extraction_is_lenient() -> None:
    raw = """```json
    {"profile_update": {"skills": ["Python", "reactjs"], "remote_pref": "remote",
                        "experience_years": 0, "salary_min": 800000, "salary_currency": "INR",
                        "locations": []},
     "facts": [{"fact": "Wants backend roles", "category": "role", "confidence": 0.9},
               {"fact": "x", "category": "nonsense"}]}
    ```"""
    ext = parse_extraction(raw)
    assert ext.profile_update.remote_pref == "remote"
    assert ext.profile_update.locations is None  # empty list dropped, not "replace with []"
    assert len(ext.facts) == 1  # invalid fact dropped, batch kept
    assert parse_extraction("not json at all").facts == []


# ---------- DB-backed memory ----------


@pytest.mark.db
async def test_profile_add_vs_replace(seeded_jobs: dict[str, int]) -> None:
    uid = uuid.uuid4()
    async with get_sessionmaker()() as s:
        await update_profile(
            s, uid, ProfileUpdate(skills=["python", "reactjs"], locations=["Bengaluru"])
        )
        p, changed = await update_profile(s, uid, ProfileUpdate(skills=["Python", "SQL"]))
        assert p.skills == ["Python", "React", "SQL"]  # normalised + deduped
        p, changed = await update_profile(
            s, uid, ProfileUpdate(locations=["Remote"], remote_pref="remote", mode="replace")
        )
        assert p.locations == ["Remote"] and p.remote_pref == "remote"
        assert set(changed) == {"locations", "remote_pref"}


@pytest.mark.db
async def test_facts_dedupe_supersede_recall_delete(seeded_jobs: dict[str, int]) -> None:
    uid = uuid.uuid4()
    async with get_sessionmaker()() as s:
        f1, _ = await add_fact(s, uid, "Wants on-site work in Bengaluru", "location")
        assert f1 is not None
        dup, _ = await add_fact(s, uid, "Wants on-site work in Bengaluru", "location")
        assert dup is None  # identical → same (fake) embedding → deduplicated
        f2, sup = await add_fact(
            s, uid, "Now wants fully remote work", "remote", supersedes=[f1.id]
        )
        assert f2 is not None and sup == [f1.id]
        active = await active_facts(s, uid)
        assert [f.id for f in active] == [f2.id]
        # can't supersede someone else's fact
        other = uuid.uuid4()
        _, sup = await add_fact(s, other, "Likes startups", "preference", supersedes=[f2.id])
        assert sup == []
        assert (await recall(s, uid, "remote", k=3))[0].id == f2.id
        assert await delete_fact(s, uid, f2.id)
        left = (
            await s.execute(text("SELECT count(*) FROM user_memory WHERE user_id = :u"), {"u": uid})
        ).scalar_one()
        assert left == 0  # superseded history deleted with it


@pytest.mark.db
async def test_apply_extraction_supersedes_only_known_ids(seeded_jobs: dict[str, int]) -> None:
    uid = uuid.uuid4()
    async with get_sessionmaker()() as s:
        old, _ = await add_fact(s, uid, "Wants on-site jobs in Austin", "location")
        assert old is not None
        ext = Extraction.model_validate(
            {
                "profile_update": {"remote_pref": "remote", "mode": "replace"},
                "facts": [
                    {
                        "fact": "Changed mind: wants remote only",
                        "category": "remote",
                        "confidence": 0.95,
                        "supersedes": [old.id, 999999],
                    },
                    {"fact": "Maybe likes Go", "category": "skill", "confidence": 0.3},
                ],
            }
        )
        ch = await apply_extraction(s, uid, ext, {old.id}, None)
        assert ch.profile_changed == ["remote_pref"]
        assert ch.facts_superseded == [old.id]
        assert len(ch.facts_added) == 1  # low-confidence fact ignored
        assert (await get_profile(s, uid)).remote_pref == "remote"


# ---------- recommendations ----------


@pytest.mark.db
async def test_recommend_uses_profile_and_feedback(seeded_jobs: dict[str, int]) -> None:
    uid = uuid.uuid4()
    ctx = ToolContext(uid, None, get_sessionmaker())
    empty = await execute_tool(ctx, "recommend_jobs", {})
    assert empty["jobs"] == [] and "empty" in empty["note"]

    async with get_sessionmaker()() as s:
        await update_profile(
            s,
            uid,
            ProfileUpdate(
                target_roles=["Python developer"],
                skills=["Python", "FastAPI"],
                remote_pref="remote",
                experience_years=0,
            ),
        )
    res = await execute_tool(ctx, "recommend_jobs", {"k": 3})
    assert res["ok"]
    top = res["jobs"][0]
    assert top["id"] == seeded_jobs["py_remote"]  # remote + skill match beat on-site Austin
    assert top["reasons"]["matched_skills"] == ["Python", "FastAPI"]
    assert all(j["remote"] for j in res["jobs"])  # remote-only preference is a hard filter

    await execute_tool(ctx, "dismiss_job", {"job_id": seeded_jobs["py_remote"], "reason": "meh"})
    res2 = await execute_tool(ctx, "recommend_jobs", {"k": 3})
    assert seeded_jobs["py_remote"] not in [j["id"] for j in res2["jobs"]]
    async with get_sessionmaker()() as s:
        n = (
            await s.execute(
                text("SELECT count(*) FROM recommendations WHERE user_id = :u"), {"u": uid}
            )
        ).scalar_one()
    assert n >= 2


@pytest.mark.db
async def test_recommend_relaxes_unavailable_location(seeded_jobs: dict[str, int]) -> None:
    uid = uuid.uuid4()
    async with get_sessionmaker()() as s:
        await update_profile(
            s, uid, ProfileUpdate(target_roles=["Python developer"], locations=["Bengaluru"])
        )
        res = await recommend(s, uid, k=2)
    assert res.items, "should fall back instead of returning nothing"
    assert res.note and "Bengaluru" in res.note and "US postings" in res.note
