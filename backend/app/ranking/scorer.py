"""Pure scoring functions for personalised ranking. Each returns a value in [0, 1].

final = Σ weight_c · component_c   (weights in config: Settings.ranking_weights)

0.5 means "no information" (e.g. salary not disclosed) so missing data neither helps nor hurts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.core.config import RankingWeights
from app.core.taxonomy import EXPERIENCE_ORDER, STATE_CODES, US_STATES
from app.memory.profile import Profile
from app.search.service import JobCard

NEUTRAL = 0.5


def sigmoid(x: float, temperature: float = 1.0) -> float:
    x = x / temperature
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def skills_score(user: list[str], job: list[str]) -> tuple[float, list[str]]:
    """Jaccard similarity of skill sets, plus the matched skills for the explanation."""
    u = {s.lower() for s in user}
    j = {s.lower() for s in job}
    if not u or not j:
        return NEUTRAL if not u else 0.0, []
    inter = u & j
    matched = [s for s in job if s.lower() in inter]
    return len(inter) / len(u | j), matched


def _loc_matches(pref: str, card: JobCard) -> bool:
    p = pref.strip().lower()
    state = p.upper() if p.upper() in STATE_CODES else US_STATES.get(p)
    if state:
        return card.location_state == state
    hay = f"{card.location_city or ''} {card.location or ''}".lower()
    return bool(p) and p in hay


def location_score(profile: Profile, card: JobCard) -> tuple[float, str]:
    pref = profile.remote_pref
    if card.is_remote and pref in ("remote", "hybrid", "any"):
        return 1.0, "remote, as you prefer" if pref == "remote" else "remote-friendly"
    if pref == "remote" and not card.is_remote:
        return 0.0, "on-site, but you prefer remote"
    if pref == "onsite" and card.is_remote:
        return 0.3, "remote, but you prefer on-site"
    if not profile.locations:
        return NEUTRAL, "no location preference set"
    for loc in profile.locations:
        if _loc_matches(loc, card):
            return 1.0, f"in {loc}"
    if card.is_remote:
        return 0.8, "remote (outside your preferred locations)"
    return 0.0, f"not in {', '.join(profile.locations)}"


def expected_levels(years: float) -> list[str]:
    if years < 1:
        return ["internship", "entry"]
    if years < 3:
        return ["entry", "associate"]
    if years < 7:
        return ["associate", "mid_senior"]
    if years < 12:
        return ["mid_senior", "director"]
    return ["director", "executive"]


def experience_score(years: float | None, level: str | None) -> tuple[float, str]:
    if years is None or level is None or level not in EXPERIENCE_ORDER:
        return NEUTRAL, "experience level unknown"
    exp = expected_levels(years)
    if level in exp:
        return 1.0, f"{level.replace('_', '-')} level fits {years:g} yrs experience"
    idx = EXPERIENCE_ORDER.index(level)
    dist = min(abs(idx - EXPERIENCE_ORDER.index(e)) for e in exp)
    if dist == 1:
        return 0.5, f"{level.replace('_', '-')} level is a stretch for {years:g} yrs"
    return 0.0, f"{level.replace('_', '-')} level doesn't fit {years:g} yrs"


def salary_score(
    user_min: int | None, user_currency: str | None, lo: int | None, hi: int | None
) -> tuple[float, str]:
    if user_min is None:
        return NEUTRAL, "no salary target set"
    if (user_currency or "USD") != "USD":
        return NEUTRAL, f"can't compare {user_currency} target with USD postings"
    if lo is None and hi is None:
        return NEUTRAL, "salary not disclosed"
    lo = lo if lo is not None else hi
    hi = hi if hi is not None else lo
    assert lo is not None and hi is not None
    if lo >= user_min:
        return 1.0, f"pays ≥ your ${user_min:,} minimum"
    if hi < user_min:
        return 0.0, f"pays below your ${user_min:,} minimum"
    return (hi - user_min) / max(1, hi - lo), f"range straddles your ${user_min:,} minimum"


def recency_score(posted: datetime | None, reference: datetime, half_life_days: float) -> float:
    if posted is None:
        return NEUTRAL
    age_days = max(0.0, (reference - posted).total_seconds() / 86400)
    return float(0.5 ** (age_days / half_life_days))


def feedback_score(
    sim_saved: float | None, sim_dismissed: float | None, scale: float = 5.0
) -> float:
    """0.5 + ½·scale·(max cos-sim to saved − max cos-sim to dismissed), clipped to [0, 1].

    With only saved (or only dismissed) jobs, the missing side is the neutral midpoint of
    typical similarities (0.75) rather than 0, which would make *every* job look "similar to
    saved"."""
    if sim_saved is None and sim_dismissed is None:
        return NEUTRAL
    s = sim_saved if sim_saved is not None else 0.75
    d = sim_dismissed if sim_dismissed is not None else 0.75
    return max(0.0, min(1.0, 0.5 + 0.5 * scale * (s - d)))


@dataclass
class Scored:
    job: JobCard
    score: float
    components: dict[str, float]
    reasons: dict[str, Any] = field(default_factory=dict)


def score_job(
    card: JobCard,
    profile: Profile,
    weights: RankingWeights,
    relevance: float,
    reference_time: datetime,
    half_life_days: float,
    sim_saved: float | None = None,
    sim_dismissed: float | None = None,
    feedback_scale: float = 5.0,
) -> Scored:
    sk, matched = skills_score(profile.skills, card.skills)
    loc, loc_why = location_score(profile, card)
    ex, ex_why = experience_score(profile.experience_years, card.experience_level)
    sal, sal_why = salary_score(
        profile.salary_min, profile.salary_currency, card.salary_min, card.salary_max
    )
    rec = recency_score(card.posted_at, reference_time, half_life_days)
    fb = feedback_score(sim_saved, sim_dismissed, feedback_scale)
    comps = {
        "relevance": round(relevance, 4),
        "skills": round(sk, 4),
        "location": round(loc, 4),
        "experience": round(ex, 4),
        "salary": round(sal, 4),
        "recency": round(rec, 4),
        "feedback": round(fb, 4),
    }
    w = weights.model_dump()
    total = sum(w[k] * v for k, v in comps.items()) / sum(w.values())
    reasons: dict[str, Any] = {
        "components": comps,
        "weights": w,
        "matched_skills": matched,
        "missing_skills": [s for s in card.skills[:8] if s not in matched][:5],
        "location": loc_why,
        "experience": ex_why,
        "salary": sal_why,
    }
    if fb > 0.55:
        reasons["feedback"] = "similar to jobs you saved"
    elif fb < 0.45:
        reasons["feedback"] = "similar to jobs you dismissed"
    return Scored(job=card, score=round(total, 4), components=comps, reasons=reasons)
