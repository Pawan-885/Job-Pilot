from __future__ import annotations

import math

import pytest

import ingestion  # noqa: F401  (adds backend to path)
from app.core.skills import extract_skills, normalize_skill
from ingestion.clean import (
    clean_record,
    content_hash,
    dedupe_key,
    embedding_text,
    normalize_experience,
    normalize_salary,
    parse_location,
)


@pytest.mark.parametrize(
    ("raw", "city", "state", "country"),
    [
        ("Chicago, IL", "Chicago", "IL", "United States"),
        ("Los Angeles, California, United States", "Los Angeles", "CA", "United States"),
        ("Greater Houston", "Houston", None, "United States"),
        ("Nashville Metropolitan Area", "Nashville", None, "United States"),
        ("San Francisco Bay Area", "San Francisco", "CA", "United States"),
        ("United States", None, None, "United States"),
        ("Texas, United States", None, "TX", "United States"),
        ("Toronto, Ontario, Canada", "Toronto, Ontario", None, "Canada"),
        (None, None, None, None),
    ],
)
def test_parse_location(
    raw: str | None, city: str | None, state: str | None, country: str | None
) -> None:
    loc = parse_location(raw)
    assert (loc.city, loc.state, loc.country) == (city, state, country)


def test_salary_normalised_to_yearly() -> None:
    assert normalize_salary(20, 25, None, "HOURLY") == (41600, 52000)
    assert normalize_salary(None, None, 5000, "MONTHLY") == (60000, 60000)
    assert normalize_salary(90000, 120000, None, "YEARLY") == (90000, 120000)
    assert normalize_salary(120000, 90000, None, "YEARLY") == (90000, 120000)  # swapped
    assert normalize_salary(1, 2, None, "YEARLY") == (None, None)  # implausible
    assert normalize_salary(math.nan, None, None, None) == (None, None)


def test_experience_falls_back_to_title() -> None:
    assert normalize_experience("Entry level", "Analyst") == "entry"
    assert normalize_experience(None, "Senior Backend Engineer") == "mid_senior"
    assert normalize_experience(None, "Software Engineering Intern") == "internship"
    assert normalize_experience(None, "Junior Developer") == "entry"
    assert normalize_experience(None, "Developer") is None


def test_skill_extraction_handles_symbols_and_ngrams() -> None:
    text = "Python/Django, C++, C#, .NET Core, React Native and Node.js; CI/CD on AWS. Go is fun."
    skills = extract_skills(text)
    for s in ["Python", "Django", "C++", "C#", ".NET", "React Native", "Node.js", "CI/CD", "AWS"]:
        assert s in skills
    assert "React" not in skills  # "react native" must win over "react"
    assert "Go" not in skills  # the bare English word "go" is not a skill
    assert extract_skills("golang microservices") == ["Go", "Microservices"]
    assert normalize_skill("reactjs") == "React"
    assert normalize_skill("Underwater basket weaving") == "Underwater basket weaving"


def _raw(**over: object) -> dict[str, object]:
    rec: dict[str, object] = {
        "job_id": 1,
        "title": "Backend Engineer (Remote)",
        "company_name": "Acme",
        "description": "We build APIs in Python and PostgreSQL. " * 5,
        "location": "Austin, TX",
        "min_salary": 50,
        "max_salary": 60,
        "pay_period": "HOURLY",
        "currency": "USD",
        "remote_allowed": float("nan"),
        "formatted_experience_level": "Entry level",
        "listed_time": 1713400000000.0,
        "expiry": 1716000000000.0,
        "work_type": "FULL_TIME",
    }
    rec.update(over)
    return rec


def test_clean_record_end_to_end() -> None:
    job = clean_record(_raw())
    assert job is not None
    assert job.is_remote  # inferred from title
    assert (job.location_city, job.location_state) == ("Austin", "TX")
    assert (job.salary_min, job.salary_max) == (104000, 124800)
    assert {"Python", "PostgreSQL"} <= set(job.skills)
    assert job.experience_level == "entry"
    assert job.posted_at is not None and job.posted_at.year == 2024
    assert len(job.content_hash) == 64


def test_clean_record_rejects_empty() -> None:
    assert clean_record(_raw(description="too short")) is None
    assert clean_record(_raw(title=None)) is None


def test_content_hash_changes_only_on_content() -> None:
    a = clean_record(_raw())
    b = clean_record(_raw())
    c = clean_record(_raw(max_salary=70))
    assert a and b and c
    assert content_hash(a) == content_hash(b)
    assert content_hash(a) != content_hash(c)


def test_dedupe_key_ignores_case_and_punctuation() -> None:
    assert dedupe_key("Data Analyst!", "ACME", "NYC", "desc") == dedupe_key(
        "data analyst", "acme", "nyc", "Desc"
    )


def test_embedding_text_puts_structured_fields_first() -> None:
    t = embedding_text("Dev", "Acme", "Austin, TX", "mid_senior", ["Python"], "x" * 5000)
    assert t.startswith("Dev at Acme in Austin, TX. Level: mid senior. Skills: Python")
    assert len(t) < 1700
