"""Pure normalisation functions for raw LinkedIn postings (unit-tested in backend/tests)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from app.core.skills import extract_skills
from app.core.taxonomy import EXPERIENCE_MAP, STATE_CODES, US_STATES

# Metro-area names → canonical city (and state) so "Greater Houston" matches "Houston".
METRO_ALIASES: dict[str, tuple[str, str | None]] = {
    "new york city metropolitan area": ("New York", "NY"),
    "san francisco bay area": ("San Francisco", "CA"),
    "dallas-fort worth metroplex": ("Dallas", "TX"),
    "washington dc-baltimore area": ("Washington", "DC"),
    "miami-fort lauderdale area": ("Miami", "FL"),
    "greater seattle area": ("Seattle", "WA"),
    "greater chicago area": ("Chicago", "IL"),
}

PAY_PERIOD_TO_YEAR: dict[str, float] = {
    "YEARLY": 1,
    "MONTHLY": 12,
    "BIWEEKLY": 26,
    "WEEKLY": 52,
    "HOURLY": 2080,  # 40 h x 52 weeks
}


_SENIOR_RE = re.compile(r"\b(senior|sr\.?|lead|principal|staff|head of|manager)\b", re.I)
_JUNIOR_RE = re.compile(r"\b(junior|jr\.?|entry[- ]level|graduate|new grad|trainee)\b", re.I)
_INTERN_RE = re.compile(r"\bintern(ship)?\b", re.I)
_REMOTE_RE = re.compile(r"\b(remote|work from home|wfh)\b", re.I)
_WS_RE = re.compile(r"[ \t\r\f\v]+")


@dataclass
class Location:
    city: str | None = None
    state: str | None = None
    country: str | None = None


def parse_location(raw: str | None) -> Location:
    """Normalise LinkedIn's free-text location.

    Handles "Chicago, IL", "Los Angeles, California, United States", "Greater Houston",
    "Nashville Metropolitan Area", "United States", "Texas, United States".
    """
    if not raw or not isinstance(raw, str):
        return Location()
    text = raw.strip()
    low = text.lower()
    if low in METRO_ALIASES:
        city, state = METRO_ALIASES[low]
        return Location(city, state, "United States")
    if low in {"united states", "us", "usa"}:
        return Location(country="United States")
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) == 1:
        name = re.sub(r"^greater\s+", "", parts[0], flags=re.I)
        name = re.sub(r"\s+(metropolitan|metro)?\s*area$", "", name, flags=re.I).strip()
        if name.lower() in US_STATES:
            return Location(state=US_STATES[name.lower()], country="United States")
        return Location(city=name or None, country="United States")
    country = "United States"
    if parts[-1].lower() in {"united states", "us", "usa"}:
        parts = parts[:-1]
    elif parts[-1].upper() not in STATE_CODES and parts[-1].lower() not in US_STATES:
        country = parts[-1]
        parts = parts[:-1]
    if not parts:
        return Location(country=country)
    last = parts[-1]
    state = last.upper() if last.upper() in STATE_CODES else US_STATES.get(last.lower())
    if state and len(parts) == 1:
        return Location(state=state, country=country)
    city = parts[0] if state else ", ".join(parts)
    return Location(city=city, state=state, country=country)


def _num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def normalize_salary(
    min_salary: Any, max_salary: Any, med_salary: Any, pay_period: Any
) -> tuple[int | None, int | None]:
    """Return (min, max) as yearly amounts. Drops implausible values (< 10k or > 2M per year)."""
    period = str(pay_period).upper() if isinstance(pay_period, str) else None
    mult = PAY_PERIOD_TO_YEAR.get(period or "")
    if mult is None:
        return None, None
    lo, hi, med = _num(min_salary), _num(max_salary), _num(med_salary)
    if lo is None and hi is None and med is not None:
        lo = hi = med
    if lo is None and hi is not None:
        lo = hi
    if hi is None and lo is not None:
        hi = lo
    if lo is None or hi is None:
        return None, None
    lo, hi = lo * mult, hi * mult
    if lo > hi:
        lo, hi = hi, lo
    if lo < 10_000 or hi > 2_000_000:
        return None, None
    return round(lo), round(hi)


def normalize_experience(raw: Any, title: str) -> str | None:
    if isinstance(raw, str) and raw.strip().lower() in EXPERIENCE_MAP:
        return EXPERIENCE_MAP[raw.strip().lower()]
    # Fall back to title heuristics for the ~24% of rows with no level.
    if _INTERN_RE.search(title):
        return "internship"
    if _JUNIOR_RE.search(title):
        return "entry"
    if _SENIOR_RE.search(title):
        return "mid_senior"
    return None


def is_remote(remote_allowed: Any, title: str, location: str | None) -> bool:
    if _num(remote_allowed) == 1.0:
        return True
    return bool(_REMOTE_RE.search(title) or (location and _REMOTE_RE.search(location)))


def ms_to_dt(value: Any) -> datetime | None:
    v = _num(value)
    if v is None:
        return None
    return datetime.fromtimestamp(v / 1000, tz=UTC)


def clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text: str = _WS_RE.sub(" ", value)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


@dataclass
class CleanJob:
    external_id: str
    title: str
    company: str | None
    description: str
    location_raw: str | None
    location_city: str | None
    location_state: str | None
    location_country: str | None
    is_remote: bool
    work_type: str | None
    experience_level: str | None
    salary_min: int | None
    salary_max: int | None
    salary_currency: str | None
    skills: list[str] = field(default_factory=list)
    skill_categories: list[str] = field(default_factory=list)
    industries: list[str] = field(default_factory=list)
    url: str | None = None
    posted_at: datetime | None = None
    expires_at: datetime | None = None
    content_hash: str = ""

    def to_row(self) -> dict[str, Any]:
        return asdict(self)


HASH_FIELDS = (
    "title", "company", "description", "location_raw", "is_remote", "work_type",
    "experience_level", "salary_min", "salary_max", "skills", "expires_at",
)  # fmt: skip


def content_hash(job: CleanJob) -> str:
    """SHA-256 over the fields that matter for search/display. Unchanged hash ⇒ no re-embed."""
    payload = {k: getattr(job, k) for k in HASH_FIELDS}
    payload["expires_at"] = job.expires_at.isoformat() if job.expires_at else None
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def dedupe_key(title: str, company: str | None, location: str | None, description: str) -> str:
    """Same title+company+location+description start ⇒ same posting re-listed."""
    norm = "|".join(
        re.sub(r"\W+", " ", (x or "").lower()).strip()
        for x in (title, company, location, description[:500])
    )
    return hashlib.sha1(norm.encode()).hexdigest()


def clean_record(
    rec: dict[str, Any],
    skill_categories: list[str] | None = None,
    industries: list[str] | None = None,
) -> CleanJob | None:
    """Turn one raw postings.csv row into a CleanJob, or None if it's unusable."""
    title = clean_text(rec.get("title"))
    description = clean_text(rec.get("description"))
    if not title or len(description) < 100:
        return None
    location_raw = clean_text(rec.get("location")) or None
    loc = parse_location(location_raw)
    smin, smax = normalize_salary(
        rec.get("min_salary"), rec.get("max_salary"), rec.get("med_salary"), rec.get("pay_period")
    )
    currency = rec.get("currency") if isinstance(rec.get("currency"), str) else None
    skills_desc = clean_text(rec.get("skills_desc"))
    job = CleanJob(
        external_id=str(rec["job_id"]),
        title=title[:300],
        company=clean_text(rec.get("company_name"))[:300] or None,
        description=description[:20000],
        location_raw=location_raw,
        location_city=loc.city,
        location_state=loc.state,
        location_country=loc.country,
        is_remote=is_remote(rec.get("remote_allowed"), title, location_raw),
        work_type=rec.get("work_type") if isinstance(rec.get("work_type"), str) else None,
        experience_level=normalize_experience(rec.get("formatted_experience_level"), title),
        salary_min=smin,
        salary_max=smax,
        salary_currency=(currency or "USD") if smin is not None else None,
        skills=extract_skills(f"{title}\n{skills_desc}\n{description}"),
        skill_categories=sorted(set(skill_categories or [])),
        industries=sorted(set(industries or [])),
        url=rec.get("job_posting_url") if isinstance(rec.get("job_posting_url"), str) else None,
        posted_at=ms_to_dt(rec.get("listed_time")) or ms_to_dt(rec.get("original_listed_time")),
        expires_at=ms_to_dt(rec.get("expiry")),
    )
    job.content_hash = content_hash(job)
    return job


def embedding_text(
    title: str,
    company: str | None,
    location: str | None,
    experience_level: str | None,
    skills: list[str] | None,
    description: str,
    max_chars: int = 1500,
) -> str:
    """Text fed to the embedding model. Structured fields first so they survive truncation."""
    parts = [title]
    if company:
        parts.append(f"at {company}")
    if location:
        parts.append(f"in {location}")
    head = " ".join(parts)
    meta = []
    if experience_level:
        meta.append(f"Level: {experience_level.replace('_', ' ')}")
    if skills:
        meta.append("Skills: " + ", ".join(skills[:20]))
    return f"{head}. {'. '.join(meta)}\n{description[:max_chars]}"
