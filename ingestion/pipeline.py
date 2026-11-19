"""Ingestion CLI: clean + normalise + dedupe → upsert subset → embed (resumable).

    uv run python -m ingestion.pipeline --subset 20000

Stage 1 writes `data/work/clean.pkl` (all cleaned, deduplicated rows in a seeded random order).
The first `--subset` rows are loaded; the rest form the pool that `ingestion.refresh` draws
"new postings" from. Re-running is safe: unchanged rows are skipped and only rows without an
embedding are embedded.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from app.core.config import get_settings
from ingestion.clean import CleanJob, clean_record, dedupe_key
from ingestion.db import connect, db_size_report, embed_missing, upsert_jobs

RAW_COLS = [
    "job_id", "company_name", "title", "description", "max_salary", "pay_period", "location",
    "med_salary", "min_salary", "remote_allowed", "job_posting_url", "expiry",
    "formatted_experience_level", "skills_desc", "listed_time", "original_listed_time",
    "work_type", "currency",
]  # fmt: skip


def _side_table(
    raw: Path, rel: str, key: str, map_rel: str, map_key: str, name: str
) -> dict[int, list[str]]:
    """job_id → list of mapped names (skill categories / industries)."""
    links = pd.read_csv(raw / rel)
    names = pd.read_csv(raw / map_rel).set_index(map_key)[name].to_dict()
    out: dict[int, list[str]] = defaultdict(list)
    for jid, k in zip(links["job_id"], links[key], strict=True):
        if k in names and isinstance(names[k], str):
            out[int(jid)].append(names[k])
    return out


def clean_all(raw: Path, seed: int) -> list[CleanJob]:
    skill_cats = _side_table(
        raw, "jobs/job_skills.csv", "skill_abr", "mappings/skills.csv", "skill_abr", "skill_name"
    )
    industries = _side_table(
        raw,
        "jobs/job_industries.csv",
        "industry_id",
        "mappings/industries.csv",
        "industry_id",
        "industry_name",
    )
    by_key: dict[str, CleanJob] = {}
    seen = dropped = 0
    reader = pd.read_csv(raw / "postings.csv", usecols=RAW_COLS, chunksize=10_000)
    for chunk in tqdm(reader, desc="clean", unit="10k rows"):
        for raw_rec in chunk.to_dict("records"):
            rec = {str(k): v for k, v in raw_rec.items()}
            seen += 1
            jid = int(rec["job_id"])
            job = clean_record(rec, skill_cats.get(jid), industries.get(jid))
            if job is None:
                dropped += 1
                continue
            key = dedupe_key(job.title, job.company, job.location_raw, job.description)
            prev = by_key.get(key)
            # Keep the most recently posted copy of a re-listed job.
            if prev is None or (job.posted_at or 0) > (prev.posted_at or 0):  # type: ignore[operator]
                by_key[key] = job
    jobs = sorted(by_key.values(), key=lambda j: j.external_id)
    random.Random(seed).shuffle(jobs)
    print(
        f"raw rows: {seen:,} | dropped (no title / description < 100 chars): {dropped:,} | "
        f"duplicates removed: {seen - dropped - len(jobs):,} | clean unique: {len(jobs):,}"
    )
    return jobs


def load_clean(force: bool, seed: int) -> list[CleanJob]:
    settings = get_settings()
    settings.work_dir.mkdir(parents=True, exist_ok=True)
    path = settings.work_dir / "clean.pkl"
    if path.exists() and not force:
        with path.open("rb") as fh:
            jobs: list[CleanJob] = pickle.load(fh)  # our own file, written below
        print(f"loaded cached clean set: {len(jobs):,} jobs ({path})")
        return jobs
    jobs = clean_all(settings.raw_data_dir, seed)
    with path.open("wb") as fh:
        pickle.dump(jobs, fh)
    return jobs


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", type=int, default=20_000, help="number of jobs to load")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-clean", action="store_true", help="ignore cached clean.pkl")
    ap.add_argument("--skip-embed", action="store_true")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args(argv)

    report: dict[str, Any] = {"subset": args.subset}
    t0 = time.perf_counter()
    jobs = load_clean(args.force_clean, args.seed)
    report["clean_unique"] = len(jobs)
    report["clean_seconds"] = round(time.perf_counter() - t0, 1)

    subset = jobs[: args.subset]
    with connect() as conn:
        t1 = time.perf_counter()
        stats = upsert_jobs(conn, subset)
        report["upsert"] = stats.__dict__
        report["upsert_seconds"] = round(time.perf_counter() - t1, 1)
        if not args.skip_embed:
            n, secs = embed_missing(conn, batch_size=args.batch_size)
            report["embedded"] = n
            report["embed_seconds"] = round(secs, 1)
            report["embed_jobs_per_sec"] = round(n / secs, 1) if secs else None
        report["db"] = db_size_report(conn)
    report["total_seconds"] = round(time.perf_counter() - t0, 1)
    out = get_settings().work_dir / "ingest_report.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    return report


if __name__ == "__main__":
    main()
