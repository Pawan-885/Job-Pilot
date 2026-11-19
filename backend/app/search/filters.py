"""Structured search filters → parameterised SQL WHERE fragments (never string-interpolated)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.core.skills import normalize_skill
from app.core.taxonomy import EXPERIENCE_ORDER, STATE_CODES, US_STATES

ExperienceLevel = Literal["internship", "entry", "associate", "mid_senior", "director", "executive"]


class SearchFilters(BaseModel):
    """All optional. Semantics are documented per field because the agent reads this schema."""

    locations: list[str] = Field(
        default_factory=list,
        description="Cities or US states (e.g. 'Austin', 'TX', 'California'). Any match passes.",
        max_length=10,
    )
    remote: Literal["remote_only", "include_remote", "onsite_only"] | None = Field(
        default=None,
        description=(
            "remote_only: only remote jobs. include_remote: location matches OR remote. "
            "onsite_only: exclude remote."
        ),
    )
    experience_levels: list[ExperienceLevel] = Field(default_factory=list, max_length=6)
    salary_min: int | None = Field(
        default=None,
        ge=0,
        le=2_000_000,
        description="Yearly USD. Jobs with a known max salary below this are excluded; "
        "jobs without salary info are kept (71% of postings have none).",
    )
    require_salary: bool = False
    posted_within_days: int | None = Field(default=None, ge=1, le=365)
    skills: list[str] = Field(
        default_factory=list, description="Job must list at least one of these.", max_length=20
    )
    company: str | None = Field(default=None, max_length=200)
    exclude_job_ids: list[int] = Field(default_factory=list, max_length=500)

    @field_validator("locations", "skills")
    @classmethod
    def _strip(cls, v: list[str]) -> list[str]:
        return [s.strip()[:100] for s in v if s and s.strip()]


def _state_code(loc: str) -> str | None:
    if loc.upper() in STATE_CODES:
        return loc.upper()
    return US_STATES.get(loc.lower())


def build_where(f: SearchFilters, alias: str = "j") -> tuple[str, dict[str, Any]]:
    """Return (sql_fragment, params). Always includes `is_active`."""
    a = alias
    clauses = [f"{a}.is_active"]
    params: dict[str, Any] = {}

    loc_clauses: list[str] = []
    for i, loc in enumerate(f.locations):
        state = _state_code(loc)
        if state:
            params[f"loc_state_{i}"] = state
            loc_clauses.append(f"{a}.location_state = :loc_state_{i}")
        else:
            params[f"loc_{i}"] = f"%{loc}%"
            loc_clauses.append(
                f"({a}.location_city ILIKE :loc_{i} OR {a}.location_raw ILIKE :loc_{i})"
            )
    loc_sql = " OR ".join(loc_clauses)

    if f.remote == "remote_only":
        # Location is deliberately NOT a hard filter for remote-only searches: "remote, ideally
        # near Austin" — the ranker rewards the location match instead.
        clauses.append(f"{a}.is_remote")
    elif f.remote == "include_remote":
        if loc_sql:
            clauses.append(f"({loc_sql} OR {a}.is_remote)")
    else:
        if f.remote == "onsite_only":
            clauses.append(f"NOT {a}.is_remote")
        if loc_sql:
            clauses.append(f"({loc_sql})")

    if f.experience_levels:
        params["levels"] = [lvl for lvl in EXPERIENCE_ORDER if lvl in f.experience_levels]
        clauses.append(f"{a}.experience_level = ANY(:levels)")
    if f.salary_min is not None:
        params["salary_min"] = f.salary_min
        if f.require_salary:
            clauses.append(f"{a}.salary_max >= :salary_min")
        else:
            clauses.append(f"({a}.salary_max IS NULL OR {a}.salary_max >= :salary_min)")
    elif f.require_salary:
        clauses.append(f"{a}.salary_max IS NOT NULL")
    if f.posted_within_days:
        # Relative to the newest posting (see DESIGN.md: the dataset is a 2024 snapshot).
        params["days"] = f.posted_within_days
        clauses.append(
            f"{a}.posted_at >= (SELECT max(posted_at) FROM jobs WHERE is_active) "
            "- make_interval(days => :days)"
        )
    if f.skills:
        params["skills"] = [normalize_skill(s) for s in f.skills]
        clauses.append(f"{a}.skills && CAST(:skills AS varchar[])")
    if f.company:
        params["company"] = f"%{f.company}%"
        clauses.append(f"{a}.company ILIKE :company")
    if f.exclude_job_ids:
        params["exclude_ids"] = f.exclude_job_ids
        clauses.append(f"NOT ({a}.id = ANY(:exclude_ids))")
    return " AND ".join(clauses), params
