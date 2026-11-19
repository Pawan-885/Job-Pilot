"""Small SYNTHETIC job index for CI smoke evals (the real dataset isn't redistributed).

Generated combinatorially from role templates × cities × levels, then embedded with the real
model so search/agent code paths are exercised end to end. Never loaded into the dev/prod index.
"""

from __future__ import annotations

import hashlib
import itertools
import random
from datetime import UTC, datetime, timedelta

from ingestion.clean import CleanJob, content_hash

ROLES = [
    (
        "Backend Engineer",
        ["Python", "Django", "PostgreSQL", "AWS"],
        "Build REST APIs and services.",
    ),
    ("Frontend Developer", ["React", "TypeScript", "CSS", "HTML"], "Build responsive web UIs."),
    (
        "Data Analyst",
        ["SQL", "Excel", "Tableau", "Python"],
        "Turn data into dashboards and insights.",
    ),
    ("Data Engineer", ["Spark", "Airflow", "SQL", "Python"], "Own batch and streaming pipelines."),
    (
        "Registered Nurse",
        ["Nursing", "Patient Care", "EHR"],
        "Provide patient care on a busy unit.",
    ),
    ("Sales Representative", ["Sales", "CRM", "Communication"], "Grow accounts and close deals."),
    (
        "Product Manager",
        ["Product Management", "Agile", "SQL"],
        "Own the roadmap with engineering.",
    ),
    ("Marketing Coordinator", ["Marketing", "SEO", "Social Media"], "Run campaigns and content."),
]
CITIES = [("Austin", "TX"), ("Chicago", "IL"), ("Seattle", "WA"), ("Denver", "CO"), (None, None)]
LEVELS = [("entry", 60_000), ("mid_senior", 130_000)]


def fixture_jobs(seed: int = 1) -> list[CleanJob]:
    rng = random.Random(seed)
    base = datetime(2024, 4, 20, tzinfo=UTC)
    jobs = []
    for (title, skills, blurb), (city, state), (level, pay) in itertools.product(
        ROLES, CITIES, LEVELS
    ):
        remote = city is None
        prefix = "Senior " if level == "mid_senior" else "Junior "
        full = f"{prefix}{title}"
        ext = "fx-" + hashlib.md5(f"{full}{city}".encode()).hexdigest()[:12]
        salary = pay + rng.randint(-10, 10) * 1000 if rng.random() < 0.6 else None
        j = CleanJob(
            external_id=ext,
            title=full,
            company=f"Fixture Co {rng.randint(1, 20)}",
            description=f"{blurb} You will use {', '.join(skills)}. (Synthetic CI fixture.)",
            location_raw="United States" if remote else f"{city}, {state}",
            location_city=city,
            location_state=state,
            location_country="United States",
            is_remote=remote,
            work_type="FULL_TIME",
            experience_level=level,
            salary_min=salary,
            salary_max=salary + 20_000 if salary else None,
            salary_currency="USD" if salary else None,
            skills=skills,
            posted_at=base - timedelta(days=rng.randint(0, 20)),
            expires_at=base + timedelta(days=30),
        )
        j.content_hash = content_hash(j)
        jobs.append(j)
    return jobs


def seed_if_empty() -> int:
    """Load fixtures into the configured DB if it has no jobs. Returns rows loaded."""
    from ingestion.db import connect, embed_missing, upsert_jobs

    with connect() as conn:
        row = conn.execute("SELECT count(*) FROM jobs").fetchone()
        if row and row[0] > 0:
            return 0
        jobs = fixture_jobs()
        upsert_jobs(conn, jobs)
        embed_missing(conn)
        return len(jobs)
