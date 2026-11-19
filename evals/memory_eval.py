"""Memory eval: does something learned in session 1 change the results in session 2?

    uv run python -m evals.memory_eval                # gold extractions (no LLM needed)
    uv run python -m evals.memory_eval --extractor llm  # real extractor on the session-1 message

For each scenario we create two fresh users who make the *same* session-2 request
(`recommend_jobs` with the same focus query):
  * control   — no session 1
  * treatment — session 1 happened: the user's message went through memory extraction (gold or
                LLM) and/or they saved/dismissed jobs
Then a scenario-specific check scores the top-5 for both. A scenario "passes" when treatment
meets the target and beats control. Users are deleted afterwards.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import text

from app.db.session import dispose_engine, get_sessionmaker
from app.memory.extractor import Extraction, apply_extraction, run_extraction
from app.memory.store import active_facts
from app.ranking.recommender import recommend
from app.ranking.scorer import Scored

RESULTS = Path(__file__).parent / "results"
TOPK = 5


def frac(items: list[Scored], pred: Callable[[Scored], bool]) -> float:
    return sum(pred(i) for i in items) / len(items) if items else 0.0


@dataclass
class Scenario:
    name: str
    session1: list[str]  # user messages in session 1 (run in order)
    gold: list[dict[str, Any]]  # gold extraction per message
    session2_query: str | None
    metric: str
    check: Callable[[list[Scored]], float]
    target: float
    feedback: dict[str, str] = field(default_factory=dict)  # query → "saved"/"dismissed"
    # "none": control user has no session 1. "stale": control only had the FIRST session-1
    # message — used for contradictions, where the question is whether the newer fact wins.
    control_mode: str = "none"


def _is_remote(i: Scored) -> bool:
    return i.job.is_remote


def _is_data_role_share(items: list[Scored]) -> float:
    return frac(
        items, lambda i: bool(re.search(r"\b(data|analyst|analytics|bi)\b", i.job.title, re.I))
    )


SCENARIOS: list[Scenario] = [
    Scenario(
        "remote preference",
        ["I'm a backend developer and I only want fully remote jobs."],
        [
            {
                "profile_update": {"target_roles": ["Backend Developer"], "remote_pref": "remote"},
                "facts": [
                    {
                        "fact": "Only wants fully remote jobs",
                        "category": "remote",
                        "confidence": 0.95,
                    }
                ],
            }
        ],
        "software engineer",
        "share of top-5 that are remote",
        lambda items: frac(items, _is_remote),
        1.0,
    ),
    Scenario(
        "home city",
        ["I live in Chicago and can't relocate."],
        [
            {
                "profile_update": {"locations": ["Chicago"], "remote_pref": "onsite"},
                "facts": [
                    {
                        "fact": "Lives in Chicago, can't relocate",
                        "category": "location",
                        "confidence": 0.95,
                    }
                ],
            }
        ],
        "accountant",
        "share of top-5 in Chicago / IL",
        lambda items: frac(
            items,
            lambda i: i.job.location_state == "IL" or "chicago" in (i.job.location or "").lower(),
        ),
        0.8,
    ),
    Scenario(
        "salary floor",
        ["I won't take anything under $120k a year."],
        [
            {
                "profile_update": {"salary_min": 120000, "salary_currency": "USD"},
                "facts": [
                    {"fact": "Minimum salary $120k/year", "category": "salary", "confidence": 0.95}
                ],
            }
        ],
        "software engineer",
        "share of top-5 with a disclosed salary ≥ $120k (none below)",
        lambda items: (
            0.0
            if any(i.job.salary_max is not None and i.job.salary_max < 120000 for i in items)
            else frac(items, lambda i: (i.job.salary_min or 0) >= 120000)
        ),
        0.4,
    ),
    Scenario(
        "experience level",
        ["I'm a fresher, just graduated, 0 years of experience."],
        [
            {
                "profile_update": {"experience_years": 0},
                "facts": [
                    {
                        "fact": "Recent graduate with no work experience",
                        "category": "experience",
                        "confidence": 0.9,
                    }
                ],
            }
        ],
        "data analyst",
        "share of top-5 at internship/entry/associate level",
        lambda items: frac(
            items, lambda i: i.job.experience_level in ("internship", "entry", "associate")
        ),
        0.8,
    ),
    Scenario(
        "skills",
        ["I know Python, SQL, Tableau and Excel really well."],
        [{"profile_update": {"skills": ["Python", "SQL", "Tableau", "Excel"]}, "facts": []}],
        "analyst",
        "mean # of {Python, SQL, Tableau, Excel} listed per top-5 job",
        lambda items: (
            sum(len({"Python", "SQL", "Tableau", "Excel"} & set(i.job.skills)) for i in items)
            / max(1, len(items))
        ),
        2.0,
    ),
    Scenario(
        "contradiction (on-site Austin → remote)",
        ["I want on-site jobs in Austin.", "Actually I changed my mind, I want remote only now."],
        [
            {
                "profile_update": {"locations": ["Austin"], "remote_pref": "onsite"},
                "facts": [
                    {
                        "fact": "Wants on-site jobs in Austin",
                        "category": "location",
                        "confidence": 0.9,
                    }
                ],
            },
            {
                "profile_update": {"remote_pref": "remote", "locations": [], "mode": "replace"},
                "facts": [
                    {
                        "fact": "Wants remote jobs only (changed from on-site Austin)",
                        "category": "remote",
                        "confidence": 0.95,
                        "supersedes": ["$PREV"],
                    }
                ],
            },
        ],
        "software developer",
        "share of top-5 remote (control = stale on-site-Austin memory)",
        lambda items: frac(items, _is_remote),
        1.0,
        control_mode="stale",
    ),
    Scenario(
        "feedback (saved analytics, dismissed sales)",
        [],
        [],
        "entry level jobs",
        "share of top-5 that are data/analytics roles (explicit broad query)",
        _is_data_role_share,
        0.4,
        feedback={"data analyst": "saved", "sales representative": "dismissed"},
    ),
    Scenario(
        "feedback, no query ('recommend me something')",
        [],
        [],
        None,
        "share of top-5 that are data/analytics roles",
        _is_data_role_share,
        0.6,
        feedback={"data analyst": "saved", "sales representative": "dismissed"},
    ),
]


async def _apply_session1(
    uid: uuid.UUID, sc: Scenario, extractor: str, upto: int | None = None
) -> dict[str, Any]:
    sm = get_sessionmaker()
    info: dict[str, Any] = {"facts_superseded": 0}
    prev_ids: list[int] = []
    for msg, gold in list(zip(sc.session1, sc.gold, strict=True))[:upto]:
        if extractor == "llm":
            from app.agent.llm import get_llm

            ch = await run_extraction(sm, get_llm(), uid, msg)
        else:
            g = json.loads(json.dumps(gold).replace('"$PREV"', ",".join(map(str, prev_ids)) or "0"))
            async with sm() as s:
                active = {f.id for f in await active_facts(s, uid)}
                ch = await apply_extraction(s, uid, Extraction.model_validate(g), active, None)
        prev_ids = [f.id for f in ch.facts_added]
        info["facts_superseded"] += len(ch.facts_superseded)
    if sc.feedback:
        from app.search.service import SearchService

        async with sm() as s:
            for q, kind in sc.feedback.items():
                res = await SearchService(s).search(q, mode="hybrid", k=3)
                for h in res.hits:
                    await s.execute(
                        text(
                            "INSERT INTO users (id, email) VALUES (:u, :e) ON CONFLICT DO NOTHING"
                        ),
                        {"u": uid, "e": f"{uid}@eval.local"},
                    )
                    await s.execute(
                        text(
                            "INSERT INTO interactions (user_id, job_id, type) VALUES (:u, :j, :t)"
                        ),
                        {"u": uid, "j": h.job.id, "t": kind},
                    )
            await s.commit()
    return info


async def _session2(uid: uuid.UUID, query: str | None) -> list[Scored]:
    async with get_sessionmaker()() as s:
        return (await recommend(s, uid, k=TOPK, query=query)).items


async def _cleanup(uids: list[uuid.UUID]) -> None:
    async with get_sessionmaker()() as s:
        await s.execute(text("DELETE FROM users WHERE id = ANY(:ids)"), {"ids": uids})
        await s.commit()


async def run(extractor: str) -> list[dict[str, Any]]:
    rows = []
    for sc in SCENARIOS:
        control, treat = uuid.uuid4(), uuid.uuid4()
        t0 = time.perf_counter()
        try:
            info = await _apply_session1(treat, sc, extractor)
            if sc.control_mode == "stale":
                await _apply_session1(control, sc, extractor, upto=1)
            c_items = await _session2(control, sc.session2_query)
            t_items = await _session2(treat, sc.session2_query)
        finally:
            await _cleanup([control, treat])
        c, t = sc.check(c_items), sc.check(t_items)
        rows.append(
            {
                "scenario": sc.name,
                "metric": sc.metric,
                "control": round(c, 3),
                "with_memory": round(t, 3),
                "target": sc.target,
                "passed": t >= sc.target and t > c,
                "superseded": info["facts_superseded"],
                "seconds": round(time.perf_counter() - t0, 1),
            }
        )
        print(rows[-1])
    return rows


def to_markdown(rows: list[dict[str, Any]], extractor: str) -> str:
    passed = sum(r["passed"] for r in rows)
    lines = [
        "# Memory eval",
        "",
        f"- Extractor: `{extractor}` · session-2 request: `recommend_jobs(k={TOPK})` · "
        f"run {time.strftime('%Y-%m-%d %H:%M')}",
        f"- **{passed}/{len(rows)} scenarios pass** (treatment ≥ target and better than control)",
        "",
        "| Scenario | Metric | Control | With memory | Target | Pass |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['scenario']} | {r['metric']} | {r['control']:.2f} | {r['with_memory']:.2f} | "
            f"{r['target']} | {'✅' if r['passed'] else '❌'} |"
        )
    lines += [
        "",
        "Control = same session-2 request from a user with no session 1 (for the contradiction "
        "scenario: a user whose memory still holds the *old* preference).",
        "",
        "Gold mode isolates *memory → ranking* (does a stored fact change session 2?). "
        "`--extractor llm` additionally tests that the extractor produces those facts from "
        "raw text.",
        "",
    ]
    return "\n".join(lines)


async def amain(argv: list[str] | None = None) -> list[dict[str, Any]]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", choices=["gold", "llm"], default="gold")
    a = ap.parse_args(argv)
    rows = await run(a.extractor)
    RESULTS.mkdir(exist_ok=True)
    name = "memory" if a.extractor == "gold" else "memory_llm"
    (RESULTS / f"{name}.md").write_text(to_markdown(rows, a.extractor))
    (RESULTS / f"{name}.json").write_text(json.dumps(rows, indent=2))
    print(to_markdown(rows, a.extractor))
    await dispose_engine()
    return rows


if __name__ == "__main__":
    asyncio.run(amain())
