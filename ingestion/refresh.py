"""Simulate a constantly changing job index.

    uv run python -m ingestion.refresh --new 500 --change 200 --expire 300

One "tick" of the market:
  * NEW      — postings drawn from the held-out pool in clean.pkl (not yet in the DB), stamped as
               posted "now" (newest posting in the index + `--advance-days`).
  * CHANGED  — existing active jobs whose content was edited at the source (salary revised and a
               line appended to the description). Their content_hash changes ⇒ re-embedded.
  * RESEEN   — a sample of unchanged active jobs re-sent by the source. Same hash ⇒ skipped,
               proving we don't waste embedding time on unchanged rows.
  * EXPIRED  — jobs past `expires_at` relative to the simulated clock, plus the oldest
               postings if needed to reach `--expire`. Marked is_active = false (kept for
               interaction history; never hard-deleted).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timedelta
from typing import Any

import psycopg

from app.core.config import get_settings
from ingestion.clean import CleanJob, content_hash
from ingestion.db import JOB_COLS, connect, embed_missing, upsert_jobs
from ingestion.pipeline import load_clean


def _row_to_job(row: tuple[Any, ...]) -> CleanJob:
    return CleanJob(**dict(zip(JOB_COLS, row, strict=True)))


def _sim_now(conn: psycopg.Connection[Any], advance_days: float) -> datetime:
    r = conn.execute("SELECT max(posted_at) FROM jobs").fetchone()
    assert r is not None and r[0] is not None, "index is empty; run the pipeline first"
    latest: datetime = r[0]
    return latest + timedelta(days=advance_days)


def refresh(
    n_new: int, n_change: int, n_reseen: int, n_expire: int, advance_days: float, seed: int
) -> dict[str, Any]:
    rng = random.Random(seed)
    t0 = time.perf_counter()
    with connect() as conn:
        now = _sim_now(conn, advance_days)
        existing = {r[0] for r in conn.execute("SELECT external_id FROM jobs").fetchall()}
        pool = [j for j in load_clean(force=False, seed=42) if j.external_id not in existing]
        new_jobs = []
        for j in pool[:n_new]:
            j.posted_at = now - timedelta(hours=rng.uniform(0, 24 * advance_days))
            j.expires_at = now + timedelta(days=30)
            j.content_hash = content_hash(j)
            new_jobs.append(j)

        active = conn.execute(
            f"SELECT {', '.join(JOB_COLS)} FROM jobs WHERE is_active ORDER BY random() LIMIT %s",
            (n_change + n_reseen,),
        ).fetchall()
        changed, reseen = [], []
        for i, row in enumerate(active):
            job = _row_to_job(row)
            if i < n_change:
                if job.salary_min is not None and job.salary_max is not None:
                    job.salary_min = round(job.salary_min * 1.05)
                    job.salary_max = round(job.salary_max * 1.05)
                job.description += f"\n\nUpdated {now:%Y-%m-%d}: role details revised."
                job.content_hash = content_hash(job)
                changed.append(job)
            else:
                reseen.append(job)

        stats = upsert_jobs(conn, [*new_jobs, *changed, *reseen])

        expired_by_date = conn.execute(
            "UPDATE jobs SET is_active = false WHERE is_active AND expires_at < %s",
            (now,),
        ).rowcount
        remaining = max(0, n_expire - expired_by_date)
        expired_oldest = 0
        if remaining:
            expired_oldest = conn.execute(
                """UPDATE jobs SET is_active = false WHERE id IN (
                     SELECT id FROM jobs WHERE is_active ORDER BY posted_at ASC LIMIT %s)""",
                (remaining,),
            ).rowcount
        conn.commit()

        embedded, embed_secs = embed_missing(conn)
        active_count = conn.execute("SELECT count(*) FROM jobs WHERE is_active").fetchone()

    report = {
        "simulated_now": now.isoformat(),
        "new_inserted": stats.inserted,
        "changed_updated": stats.updated,
        "unchanged_skipped": stats.unchanged,
        "expired_by_date": expired_by_date,
        "expired_oldest": expired_oldest,
        "re_embedded": embedded,
        "embed_seconds": round(embed_secs, 1),
        "active_after": active_count[0] if active_count else None,
        "total_seconds": round(time.perf_counter() - t0, 1),
    }
    return report


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--new", type=int, default=500)
    ap.add_argument("--change", type=int, default=200)
    ap.add_argument("--reseen", type=int, default=1000)
    ap.add_argument("--expire", type=int, default=300)
    ap.add_argument("--advance-days", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=int(time.time()))
    a = ap.parse_args(argv)
    report = refresh(a.new, a.change, a.reseen, a.expire, a.advance_days, a.seed)
    out = get_settings().work_dir / "refresh_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
