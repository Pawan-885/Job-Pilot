"""Hybrid job search: Postgres full-text + pgvector, fused with RRF, then cross-encoder rerank.

Why each stage exists (details in docs/DESIGN.md):
  * Full-text (tsvector) nails exact terms: "Kubernetes", company names, acronyms.
  * Vectors catch paraphrase: "build backend APIs" ≈ "server-side developer".
  * RRF fuses the two by *rank*, so we never have to calibrate ts_rank against cosine.
  * The cross-encoder reads (query, job) jointly — the most accurate and the most expensive
    stage, so it only sees the top `rerank_top_n` fused candidates.
"""

from __future__ import annotations

import asyncio
import re
import time
from datetime import datetime
from typing import Any, Literal

from pgvector.sqlalchemy import Vector
from pydantic import BaseModel, Field
from sqlalchemy import bindparam, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.search.filters import SearchFilters, build_where

SearchMode = Literal["bm25", "vector", "hybrid", "hybrid_rerank"]

CARD_COLS = """j.id, j.title, j.company, j.location_raw, j.location_city, j.location_state,
  j.is_remote, j.experience_level, j.salary_min, j.salary_max, j.salary_currency, j.skills,
  j.posted_at, j.work_type, j.url, left(j.description, 700) AS snippet"""


class JobCard(BaseModel):
    """What search returns per job: enough to display and to ground explanations."""

    id: int
    title: str
    company: str | None
    location: str | None
    location_city: str | None = None
    location_state: str | None = None
    is_remote: bool
    experience_level: str | None
    salary_min: int | None
    salary_max: int | None
    salary_currency: str | None
    skills: list[str]
    posted_at: datetime | None
    work_type: str | None
    url: str | None = None
    snippet: str = ""


class SearchHit(BaseModel):
    job: JobCard
    score: float
    components: dict[str, float | int | None] = Field(default_factory=dict)


class SearchResult(BaseModel):
    query: str
    mode: SearchMode
    hits: list[SearchHit]
    timings_ms: dict[str, float]


def _card(row: Any) -> JobCard:
    m = row._mapping
    return JobCard(
        id=m["id"],
        title=m["title"],
        company=m["company"],
        location=m["location_raw"],
        location_city=m["location_city"],
        location_state=m["location_state"],
        is_remote=m["is_remote"],
        experience_level=m["experience_level"],
        salary_min=m["salary_min"],
        salary_max=m["salary_max"],
        salary_currency=m["salary_currency"],
        skills=list(m["skills"] or []),
        posted_at=m["posted_at"],
        work_type=m["work_type"],
        url=m["url"],
        snippet=m["snippet"] or "",
    )


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(d) = Σ 1 / (k + rank_i(d)), rank starting at 1.

    k=60 is the value from the original paper (Cormack et al., 2009); it damps the influence of
    the very top ranks so one retriever can't dominate.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


# Words that appear in nearly every job query/posting. Under OR-semantics they match almost the
# whole index, which both hurts ranking and makes ts_rank scan thousands of rows.
QUERY_STOPWORDS = frozenset(
    """job jobs role roles position positions opening openings opportunity opportunities
    looking look want wanted seeking find hiring hire career careers work working worker level
    using use based near around within someone person people would like where who good great
    experience experienced company team""".split()
)


def keyword_query(query: str) -> str:
    """Strip job-search boilerplate before full-text search (Postgres drops English stopwords
    itself)."""
    words = re.findall(r"[\w+#.]+", query)
    kept = [w for w in words if w.lower() not in QUERY_STOPWORDS]
    return " ".join(kept) if kept else query


def rerank_text(card: JobCard) -> str:
    loc = "Remote" if card.is_remote else (card.location or "")
    skills = ", ".join(card.skills[:12])
    return f"{card.title} at {card.company or 'unknown'} ({loc}). Skills: {skills}. {card.snippet}"


class SearchService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.settings = get_settings()

    async def bm25(self, query: str, filters: SearchFilters, limit: int) -> list[tuple[int, float]]:
        """Full-text retrieval: OR-semantics over query lexemes (like BM25), ranked by ts_rank
        with field weights (title A=1.0, company/location/skills B=0.4, description C=0.2).

        ts_rank, not ts_rank_cd: cover density rewards docs containing *all* terms close
        together, which collapses under OR queries (NDCG@10 0.147 vs 0.404 on the search eval,
        see docs/DESIGN.md)."""
        where, params = build_where(filters)
        sql = text(
            f"""
            WITH q AS (
              SELECT NULLIF(
                replace(plainto_tsquery('english', :query)::text, ' & ', ' | '), ''
              )::tsquery AS tsq
            )
            SELECT j.id, ts_rank(j.search_tsv, q.tsq) AS score
            FROM jobs j, q
            WHERE q.tsq IS NOT NULL AND j.search_tsv @@ q.tsq AND {where}
            ORDER BY score DESC, j.id
            LIMIT :limit
            """
        )
        rows = await self.session.execute(
            sql, {**params, "query": keyword_query(query), "limit": limit}
        )
        return [(r[0], float(r[1])) for r in rows]

    async def vector(
        self, query: str, filters: SearchFilters, limit: int
    ) -> list[tuple[int, float]]:
        from app.search.embeddings import embed_query

        qvec = await asyncio.to_thread(embed_query, query)
        return await self.vector_by_embedding(qvec, filters, limit)

    async def vector_by_embedding(
        self, qvec: list[float], filters: SearchFilters, limit: int
    ) -> list[tuple[int, float]]:
        """Nearest neighbours of an arbitrary vector (e.g. the centroid of saved jobs)."""
        where, params = build_where(filters)
        # Filtered HNSW search can return < limit rows because filtering happens after the
        # graph walk. pgvector ≥ 0.8 iterative scans keep walking until enough rows pass.
        await self.session.execute(
            text(f"SET LOCAL hnsw.ef_search = {self.settings.hnsw_ef_search:d}")
        )
        await self.session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
        sql = text(
            f"""
            SELECT j.id, 1 - (j.embedding <=> :qvec) AS score
            FROM jobs j
            WHERE j.embedding IS NOT NULL AND {where}
            ORDER BY j.embedding <=> :qvec
            LIMIT :limit
            """
        ).bindparams(bindparam("qvec", type_=Vector(self.settings.embedding_dim)))
        rows = await self.session.execute(sql, {**params, "qvec": qvec, "limit": limit})
        return [(r[0], float(r[1])) for r in rows]

    async def cards(self, ids: list[int]) -> dict[int, JobCard]:
        if not ids:
            return {}
        rows = await self.session.execute(
            text(f"SELECT {CARD_COLS} FROM jobs j WHERE j.id = ANY(:ids)"), {"ids": ids}
        )
        return {r._mapping["id"]: _card(r) for r in rows}

    async def search(
        self,
        query: str,
        filters: SearchFilters | None = None,
        mode: SearchMode = "hybrid_rerank",
        k: int = 10,
    ) -> SearchResult:
        filters = filters or SearchFilters()
        s = self.settings
        timings: dict[str, float] = {}
        n = max(s.search_candidates, k)
        t = time.perf_counter()

        bm25_hits: list[tuple[int, float]] = []
        vec_hits: list[tuple[int, float]] = []
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            bm25_hits = await self.bm25(query, filters, n)
            timings["bm25"] = (time.perf_counter() - t) * 1000
        if mode in ("vector", "hybrid", "hybrid_rerank"):
            t = time.perf_counter()
            vec_hits = await self.vector(query, filters, n)
            timings["vector"] = (time.perf_counter() - t) * 1000

        bm25_rank = {doc: i for i, (doc, _) in enumerate(bm25_hits, start=1)}
        vec_rank = {doc: i for i, (doc, _) in enumerate(vec_hits, start=1)}
        vec_sim = dict(vec_hits)

        if mode == "bm25":
            ordered = [(d, sc) for d, sc in bm25_hits]
        elif mode == "vector":
            ordered = [(d, sc) for d, sc in vec_hits]
        else:
            fused = rrf_fuse([[d for d, _ in bm25_hits], [d for d, _ in vec_hits]], k=s.rrf_k)
            ordered = sorted(fused.items(), key=lambda x: (-x[1], x[0]))

        rerank: dict[int, float] = {}
        if mode == "hybrid_rerank" and s.reranker_enabled and ordered:
            top_ids = [d for d, _ in ordered[: s.rerank_top_n]]
            cards = await self.cards(top_ids)
            t = time.perf_counter()
            from app.search.embeddings import rerank_scores

            docs = [rerank_text(cards[i]) for i in top_ids if i in cards]
            ids_in = [i for i in top_ids if i in cards]
            scores = await asyncio.to_thread(rerank_scores, query, docs)
            timings["rerank"] = (time.perf_counter() - t) * 1000
            rerank = dict(zip(ids_in, scores, strict=True))
            ordered = sorted(rerank.items(), key=lambda x: (-x[1], x[0]))
            final_ids = [d for d, _ in ordered[:k]]
        else:
            final_ids = [d for d, _ in ordered[:k]]
            cards = await self.cards(final_ids)

        score_of = dict(ordered)
        hits = [
            SearchHit(
                job=cards[d],
                score=round(score_of[d], 6),
                components={
                    "bm25_rank": bm25_rank.get(d),
                    "vector_rank": vec_rank.get(d),
                    "vector_similarity": round(vec_sim[d], 4) if d in vec_sim else None,
                    "rerank_score": round(rerank[d], 4) if d in rerank else None,
                },
            )
            for d in final_ids
            if d in cards
        ]
        timings["total"] = sum(timings.values())
        return SearchResult(
            query=query,
            mode=mode,
            hits=hits,
            timings_ms={k2: round(v, 1) for k2, v in timings.items()},
        )
