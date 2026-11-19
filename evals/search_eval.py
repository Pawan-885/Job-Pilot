"""Search eval: Recall@10 / MRR / NDCG@10 for bm25, vector, hybrid, hybrid+rerank.

    uv run python -m evals.search_eval --generate      # (re)build evals/data/search_queries.jsonl
    uv run python -m evals.search_eval                  # run all modes, write results/search.md

Ground truth: each query is generated *from* a sampled job. Relevant set = that job plus any
active job with the same normalised (title, company) — re-posts of one role in several cities
are indistinguishable from the query, so counting only one of them would punish correct
answers.

Query generators:
  * `llm`      — an LLM writes a natural job-seeker query for the job (preferred; needs a key).
  * `template` — deterministic, LLM-free. Three styles of increasing difficulty:
       role_location : de-seniorised title + city/state       ("data analyst jobs in Austin")
       skills_level  : level + 3 skills, NO title words       ("entry level role using SQL, Excel…")
       description   : one sentence lifted from the description, no title words
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import text

from app.db.session import dispose_engine, get_sessionmaker
from app.search.service import SearchMode, SearchService
from evals.metrics import ndcg_at_k, percentile, recall_at_k, reciprocal_rank

DATA = Path(__file__).parent / "data" / "search_queries.jsonl"
RESULTS = Path(__file__).parent / "results"
MODES: list[SearchMode] = ["bm25", "vector", "hybrid", "hybrid_rerank"]
LEVEL_PHRASE = {
    "internship": "internship",
    "entry": "entry level",
    "associate": "associate level",
    "mid_senior": "experienced",
    "director": "director level",
    "executive": "executive",
}
_SENIORITY = re.compile(r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|i{1,3}|iv|\d)\b", re.I)


@dataclass
class EvalQuery:
    qid: str
    query: str
    style: str
    source_job_id: int
    relevant_ids: list[int]
    needs_human_review: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


def _norm_title(t: str) -> str:
    t = re.sub(r"\(.*?\)", " ", t)
    t = _SENIORITY.sub(" ", t)
    t = re.sub(r"[^A-Za-z0-9+#/ ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _template_query(job: dict[str, Any], style: str, rng: random.Random) -> str | None:
    place = job["location_city"] or job["location_state"]
    if style == "role_location":
        q = _norm_title(job["title"]).lower()
        if job["is_remote"]:
            return f"remote {q} jobs"
        return f"{q} jobs in {place}" if place else f"{q} jobs"
    if style == "skills_level":
        skills = [s for s in job["skills"] if s.lower() not in job["title"].lower()]
        if len(skills) < 3:
            return None
        picked = rng.sample(skills[:8], 3)
        level = LEVEL_PHRASE.get(job["experience_level"] or "", "")
        loc = f" in {job['location_state']}" if job["location_state"] and rng.random() < 0.5 else ""
        return f"{level} role using {picked[0]}, {picked[1]} and {picked[2]}{loc}".strip()
    if style == "description":
        title_words = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", job["title"])}
        sents = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", job["description"])
            if 8 <= len(s.split()) <= 25
        ]
        sents = [
            s
            for s in sents
            if not (title_words & {w.lower() for w in re.findall(r"[A-Za-z]{4,}", s)})
            and (not job["company"] or job["company"].lower() not in s.lower())
        ]
        if not sents:
            return None
        return "job where I would " + rng.choice(sents[:6]).rstrip(".!").lower()
    raise ValueError(style)


LLM_PROMPT = """You write realistic search queries that a job seeker would type into a job \
search chat to find the job below. Don't copy the title verbatim; paraphrase like a real person \
(mention what they want to do, skills, seniority, location or remote if relevant). 6-20 words.
Return JSON: {{"query": "..."}}

JOB
Title: {title}
Company: {company}
Location: {location} (remote: {remote})
Level: {level}
Skills: {skills}
Description: {desc}"""


async def _llm_query(job: dict[str, Any]) -> str | None:
    from app.agent.llm import get_llm

    prompt = LLM_PROMPT.format(
        title=job["title"],
        company=job["company"],
        location=job["location_raw"],
        remote=job["is_remote"],
        level=job["experience_level"],
        skills=", ".join(job["skills"][:10]),
        desc=job["description"][:800],
    )
    resp = await get_llm().complete(
        [{"role": "user", "content": prompt}], json_mode=True, name="eval_query_gen"
    )
    try:
        q = json.loads(resp.content)["query"]
        return str(q).strip() or None
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


async def generate(n: int, seed: int, generator: str) -> list[EvalQuery]:
    rng = random.Random(seed)
    async with get_sessionmaker()() as s:
        rows = (
            (
                await s.execute(
                    text(
                        """SELECT id, title, company, description, location_raw, location_city,
                              location_state, is_remote, experience_level, skills
                       FROM jobs WHERE is_active AND embedding IS NOT NULL
                       ORDER BY md5(id::text || :seed) LIMIT :lim"""
                    ),
                    {"seed": str(seed), "lim": n * 3},
                )
            )
            .mappings()
            .all()
        )
        groups = (
            await s.execute(
                text(
                    """SELECT lower(regexp_replace(title, '\\W+', ' ', 'g')) || '|' ||
                              lower(coalesce(company, '')) AS k, array_agg(id)
                       FROM jobs WHERE is_active GROUP BY 1"""
                )
            )
        ).all()
    group_of: dict[str, list[int]] = {k: list(ids) for k, ids in groups}

    styles = ["role_location", "skills_level", "description"]
    out: list[EvalQuery] = []
    for job in rows:
        if len(out) >= n:
            break
        q: str | None = None
        if generator == "llm":
            style, q = "llm", await _llm_query(dict(job))
        else:
            # Rotate styles for balance; if the preferred style can't apply to this job (e.g.
            # too few skills), fall back to the next one instead of skipping the job.
            start = len(out) % 3
            for style in styles[start:] + styles[:start]:
                q = _template_query(dict(job), style, rng)
                if q:
                    break
        if not q:
            continue
        key = re.sub(r"\W+", " ", job["title"]).lower() + "|" + (job["company"] or "").lower()
        rel = sorted(set(group_of.get(key, [])) | {job["id"]})
        out.append(
            EvalQuery(
                qid=f"q{len(out):03d}",
                query=q,
                style=style,
                source_job_id=job["id"],
                relevant_ids=rel,
                meta={"title": job["title"], "company": job["company"]},
            )
        )
    for picked in rng.sample(out, min(30, len(out))):
        picked.needs_human_review = True
    return out


def load_queries(path: Path = DATA) -> list[EvalQuery]:
    return [EvalQuery(**json.loads(line)) for line in path.read_text().splitlines() if line]


async def run(queries: list[EvalQuery], modes: list[SearchMode], k: int = 10) -> dict[str, Any]:
    results: dict[str, Any] = {}
    sm = get_sessionmaker()
    # Warm up models so the first query's latency isn't model-load time.
    async with sm() as s:
        await SearchService(s).search("warm up", mode="hybrid_rerank", k=3)
    for mode in modes:
        per_style: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
        lat: list[float] = []
        for q in queries:
            async with sm() as s:
                t0 = time.perf_counter()
                res = await SearchService(s).search(q.query, mode=mode, k=k)
                lat.append((time.perf_counter() - t0) * 1000)
            ranked = [h.job.id for h in res.hits]
            rel = set(q.relevant_ids)
            m = (
                recall_at_k(ranked, rel, k),
                reciprocal_rank(ranked, rel),
                ndcg_at_k(ranked, rel, k),
            )
            per_style[q.style].append(m)
            per_style["ALL"].append(m)
        results[mode] = {
            style: {
                "n": len(v),
                "recall@10": sum(x[0] for x in v) / len(v),
                "mrr": sum(x[1] for x in v) / len(v),
                "ndcg@10": sum(x[2] for x in v) / len(v),
            }
            for style, v in per_style.items()
        }
        results[mode]["latency_ms"] = {"p50": percentile(lat, 50), "p95": percentile(lat, 95)}
    return results


def to_markdown(results: dict[str, Any], queries: list[EvalQuery], meta: dict[str, Any]) -> str:
    lines = [
        "# Search eval",
        "",
        f"- Queries: **{len(queries)}** (generator: `{meta['generator']}`), index: "
        f"**{meta['index_size']:,}** active jobs, k = 10",
        f"- Reranker: `{meta['reranker']}` over the top {meta['rerank_top_n']} fused candidates",
        f"- Run at: {meta['ts']}",
        "",
        "## Overall",
        "",
        "| Mode | Recall@10 | MRR | NDCG@10 | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|",
    ]
    for mode, r in results.items():
        a = r["ALL"]
        lines.append(
            f"| {mode} | {a['recall@10']:.3f} | {a['mrr']:.3f} | {a['ndcg@10']:.3f} | "
            f"{r['latency_ms']['p50']:.0f} | {r['latency_ms']['p95']:.0f} |"
        )
    styles = sorted({s for r in results.values() for s in r if s not in ("ALL", "latency_ms")})
    if len(styles) > 1:
        lines += ["", "## By query style (NDCG@10)", ""]
        lines.append(
            "| Mode | "
            + " | ".join(f"{s} (n={results[next(iter(results))][s]['n']})" for s in styles)
            + " |"
        )
        lines.append("|---|" + "---|" * len(styles))
        for mode, r in results.items():
            lines.append(
                f"| {mode} | " + " | ".join(f"{r[s]['ndcg@10']:.3f}" for s in styles) + " |"
            )
    lines += [
        "",
        "Latency includes query embedding (CPU/MPS) and, for rerank, the cross-encoder.",
        "",
    ]
    return "\n".join(lines)


async def amain(argv: list[str] | None = None) -> dict[str, Any]:
    from app.core.config import get_settings

    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--generator", choices=["auto", "llm", "template"], default="auto")
    ap.add_argument("--limit", type=int, default=0, help="only first N queries (smoke)")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--out", default="search.md")
    ap.add_argument("--queries-file", default=str(DATA))
    a = ap.parse_args(argv)
    settings = get_settings()
    generator = a.generator
    if generator == "auto":
        generator = "llm" if settings.llm_available else "template"

    qpath = Path(a.queries_file)
    if a.generate or not qpath.exists():
        qs = await generate(a.n, a.seed, generator)
        qpath.parent.mkdir(parents=True, exist_ok=True)
        qpath.write_text("\n".join(json.dumps(asdict(q)) for q in qs) + "\n")
        print(f"wrote {len(qs)} queries → {qpath}")
    queries = load_queries(qpath)
    if a.limit:
        queries = queries[: a.limit]
    modes: list[SearchMode] = [m for m in a.modes.split(",") if m in MODES]
    results = await run(queries, modes)
    async with get_sessionmaker()() as s:
        size = (await s.execute(text("SELECT count(*) FROM jobs WHERE is_active"))).scalar_one()
    meta = {
        "generator": queries[0].style if queries[0].style == "llm" else "template",
        "index_size": size,
        "reranker": settings.reranker_model,
        "rerank_top_n": settings.rerank_top_n,
        "ts": time.strftime("%Y-%m-%d %H:%M"),
    }
    md = to_markdown(results, queries, meta)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / a.out).write_text(md)
    (RESULTS / a.out.replace(".md", ".json")).write_text(
        json.dumps({"meta": meta, "results": results}, indent=2)
    )
    print(md)
    await dispose_engine()
    return results


if __name__ == "__main__":
    asyncio.run(amain())
