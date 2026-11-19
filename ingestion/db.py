"""Sync psycopg helpers for bulk loading and embedding (faster + simpler than async ORM here)."""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from tqdm import tqdm

from app.core.config import get_settings
from ingestion.clean import CleanJob, embedding_text

JOB_COLS = [
    "external_id", "title", "company", "description", "location_raw", "location_city",
    "location_state", "location_country", "is_remote", "work_type", "experience_level",
    "salary_min", "salary_max", "salary_currency", "skills", "skill_categories", "industries",
    "url", "posted_at", "expires_at", "content_hash",
]  # fmt: skip

_UPDATE_SET = ", ".join(f"{c} = EXCLUDED.{c}" for c in JOB_COLS if c != "external_id")

# Upsert that only touches rows whose content actually changed (or that were inactive).
# Changed content ⇒ embedding set to NULL ⇒ the embed step picks it up. Unchanged ⇒ no-op,
# so the RETURNING row is absent and we can count skipped rows.
UPSERT_SQL = f"""
INSERT INTO jobs ({", ".join(JOB_COLS)}, is_active)
VALUES ({", ".join(["%s"] * len(JOB_COLS))}, true)
ON CONFLICT (external_id) DO UPDATE SET
  {_UPDATE_SET},
  is_active = true,
  embedding = CASE WHEN jobs.content_hash = EXCLUDED.content_hash THEN jobs.embedding END,
  updated_at = now()
WHERE jobs.content_hash IS DISTINCT FROM EXCLUDED.content_hash OR NOT jobs.is_active
RETURNING (xmax = 0) AS inserted
"""


def libpq_url() -> str:
    return get_settings().sync_database_url.replace("postgresql+psycopg://", "postgresql://")


@contextmanager
def connect() -> Iterator[psycopg.Connection[Any]]:
    with psycopg.connect(libpq_url()) as conn:
        register_vector(conn)
        yield conn


@dataclass
class UpsertStats:
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0


def upsert_jobs(conn: psycopg.Connection[Any], jobs: Iterable[CleanJob]) -> UpsertStats:
    stats = UpsertStats()
    rows = [tuple(getattr(j, c) for c in JOB_COLS) for j in jobs]
    with conn.cursor() as cur:
        for start in tqdm(range(0, len(rows), 1000), desc="upsert", unit="k rows"):
            batch = rows[start : start + 1000]
            cur.executemany(UPSERT_SQL, batch, returning=True)
            touched = 0
            while True:
                r = cur.fetchone()
                if r is not None:
                    touched += 1
                    if r[0]:
                        stats.inserted += 1
                    else:
                        stats.updated += 1
                if not cur.nextset():
                    break
            stats.unchanged += len(batch) - touched
    conn.commit()
    return stats


def count_missing_embeddings(conn: psycopg.Connection[Any]) -> int:
    row = conn.execute("SELECT count(*) FROM jobs WHERE embedding IS NULL").fetchone()
    return int(row[0]) if row else 0


def embed_missing(conn: psycopg.Connection[Any], batch_size: int = 256) -> tuple[int, float]:
    """Embed every job with embedding IS NULL. Resumable by construction: each batch is
    committed, so a crash/restart continues where it stopped. Returns (n, seconds)."""
    from app.search.embeddings import embed_documents

    total = count_missing_embeddings(conn)
    if total == 0:
        ensure_hnsw_index(conn)
        return 0, 0.0
    # Bulk case: building HNSW once at the end is much faster than inserting into the graph
    # row by row. Small refreshes keep the index and update incrementally.
    rebuild_index = total > 5000
    if rebuild_index:
        conn.execute("DROP INDEX IF EXISTS ix_jobs_embedding_hnsw")
        conn.commit()
    t0 = time.perf_counter()
    done = 0
    with tqdm(total=total, desc="embed", unit="job") as bar:
        while True:
            rows = conn.execute(
                """SELECT id, title, company, location_raw, experience_level, skills, description
                   FROM jobs WHERE embedding IS NULL ORDER BY id LIMIT %s""",
                (batch_size,),
            ).fetchall()
            if not rows:
                break
            texts = [embedding_text(r[1], r[2], r[3], r[4], r[5], r[6]) for r in rows]
            vecs = embed_documents(texts)
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE jobs SET embedding = %s WHERE id = %s",
                    [(vecs[i], rows[i][0]) for i in range(len(rows))],
                )
            conn.commit()
            done += len(rows)
            bar.update(len(rows))
    ensure_hnsw_index(conn)
    return done, time.perf_counter() - t0


def ensure_hnsw_index(conn: psycopg.Connection[Any]) -> None:
    """Idempotent: also repairs the index if a previous run crashed after dropping it."""
    conn.execute("SET maintenance_work_mem = '512MB'")
    conn.execute(
        """CREATE INDEX IF NOT EXISTS ix_jobs_embedding_hnsw ON jobs
           USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"""
    )
    conn.commit()


def db_size_report(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    q = """SELECT pg_size_pretty(pg_database_size(current_database())),
                  pg_size_pretty(pg_total_relation_size('jobs')),
                  pg_size_pretty(pg_relation_size('ix_jobs_embedding_hnsw')),
                  pg_size_pretty(pg_relation_size('ix_jobs_search_tsv')),
                  (SELECT count(*) FROM jobs), (SELECT count(*) FROM jobs WHERE is_active),
                  (SELECT count(*) FROM jobs WHERE embedding IS NOT NULL)"""
    r = conn.execute(q).fetchone()
    assert r is not None
    keys = ["db_size", "jobs_table_size", "hnsw_index_size", "gin_tsv_size", "jobs_total",
            "jobs_active", "jobs_embedded"]  # fmt: skip
    return dict(zip(keys, r, strict=True))
