# JobPilot

**A conversational job-search agent: tell it what you want in plain words, and it searches a
changing index of 20k real postings, explains why each job fits, and remembers your
preferences across sessions.**

**Live demo:** _not deployed yet — see [docs/DEPLOY.md](docs/DEPLOY.md)_ · **Demo GIF:**
_placeholder — `docs/demo.gif`_

![demo](docs/demo.gif)

---

## What it does

> "I'm a fresher, good at Python and SQL, looking for data analyst roles" → JobPilot saves
> your skills and level, runs a hybrid search, and replies with real postings (each with its
> id, salary if listed, and "why it fits") as cards you can save or dismiss.
> "Actually, remote only" → the old preference is superseded and the next results are 100% remote.

- **Chat agent** (LangGraph) with 9 typed tools: search, details, compare, recommend,
  save/dismiss, profile update, remember/recall facts. Streaming over SSE.
- **Hybrid search**: Postgres full-text + pgvector (HNSW) → Reciprocal Rank Fusion →
  cross-encoder rerank, with structured filters (location, remote, level, salary, recency, skills).
- **Memory**: a structured profile plus free-text facts, extracted every turn. Contradictions
  are superseded, not appended. Everything is editable in the UI.
- **Personalised ranking**: relevance, skills, location, level, salary, recency and
  saved/dismissed feedback, blended into one score, with every component shown in the UI.
- **Changing index**: refresh job with content hashing — only new or changed postings are
  re-embedded.
- **Evals** for search, memory and the agent, plus CI with an eval smoke test.

## Architecture

```mermaid
flowchart LR
  subgraph Client
    UI[Next.js 14 chat UI<br/>job cards · memory panel]
  end
  subgraph API[FastAPI]
    SSE[/POST /chat · SSE/]
    REST[/search · me · jobs · auth/]
    AG[LangGraph agent<br/>extract_memory → prepare → agent ⇄ tools]
    T[Typed tools]
    RK[Personalised ranker]
    SR[Hybrid search<br/>FTS ∥ HNSW → RRF → cross-encoder]
    MEM[Memory<br/>profile + facts]
  end
  LLM[(LiteLLM<br/>Gemini → Groq fallback)]
  PG[(Postgres 16 + pgvector<br/>jobs · users · memory · interactions · checkpoints)]
  ING[Ingestion<br/>clean → embed → load · refresh]
  LF[Langfuse traces]

  UI -- SSE --> SSE --> AG
  UI --> REST
  AG <--> LLM
  AG --> T --> SR & RK & MEM
  RK --> SR
  SR & RK & MEM --> PG
  AG -- checkpointer --> PG
  ING --> PG
  AG -.-> LF
```

## Results

All numbers come from `evals/results/` on the 20,200-job index (M-series Mac, CPU/MPS).

**Search** — 150 queries, k = 10 ([details](evals/results/search.md))

| Mode | Recall@10 | MRR | NDCG@10 | p50 latency |
|---|---|---|---|---|
| BM25-style full-text | 0.497 | 0.377 | 0.404 | 105 ms |
| Vector (bge-small) | 0.344 | 0.309 | 0.308 | 36 ms |
| Hybrid (RRF) | 0.448 | 0.359 | 0.377 | 137 ms |
| **Hybrid + rerank** | **0.491** | **0.425** | **0.437** | 495 ms |

**Memory** — does session 1 change session 2? ([details](evals/results/memory.md)) —
**7/8 scenarios pass**: "remote only" 20% → 100% remote; "I live in Chicago" 20% → 100% IL;
contradiction (on-site Austin → remote) 0% → 100% remote; saved analytics jobs →
"recommend me something" 0/5 → 5/5 analytics roles.

**Agent** — 40 scripted conversations, deterministic checks + LLM judge
([harness](evals/agent_eval.py)). _Real-LLM numbers pending an API key; the harness runs
end to end with the mock LLM._

**Ingestion** — 123,849 raw postings → 117,142 clean unique; 20k embedded in 316 s (63 jobs/s);
a refresh tick re-embedded only 700 of 1,700 received postings (1,000 unchanged skipped).

## Run it locally

Prereqs: Docker (OrbStack), `uv`, Node 20+, the Kaggle
[LinkedIn Job Postings](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) CSVs
in `data/raw/`.

```bash
make setup            # uv sync + npm install + copies .env.example → .env (add your keys)
make db-up            # Postgres 16 + pgvector on :5433
make migrate
make ingest           # clean → load → embed 20k jobs (~7 min on a laptop)
make dev              # API on :8000, web on :3000
```

No API key yet? `LLM_MOCK=true make api` runs a clearly labelled rule-based stand-in that
drives the real tools, so you can try the UI.

```bash
make test             # 59 tests (unit + Postgres-backed)
make lint typecheck   # ruff + mypy --strict
make eval             # search + memory + agent evals → evals/results/*.md
make refresh          # simulate new/changed/expired postings
```

API reference: [docs/API.md](docs/API.md) · OpenAPI at `/docs`.

## Design decisions & trade-offs

Full rationale in [docs/DESIGN.md](docs/DESIGN.md). Highlights:

- **One Postgres for everything** (rows, full-text, vectors, LangGraph checkpoints): filters and
  vector search in one query, one transaction boundary, no extra service. Revisit beyond ~10M vectors.
- **ts_rank, not ts_rank_cd**, for OR-semantics keyword search — picked by the eval
  (NDCG 0.147 → 0.404).
- **Reranker = MiniLM-L6 (90 MB)** instead of bge-reranker-base (1.1 GB) because of an 8 GB RAM /
  7.8 GB free-disk laptop; it's a config switch.
- **Deterministic, explainable ranking** instead of LLM ranking: zero tokens, unit-testable,
  every component visible to the user. Weights are hand-set and documented, calibrated on the
  memory eval rather than fitted.
- **Hard constraints are never silently relaxed** — only location may relax (to remote), and the
  agent says so.
- **Failures are data**: tools return `{ok: false, error}` so the model can recover; the LLM gateway
  goes retry → fallback provider → friendly message.
- **Prompt-injection defence in depth**: untrusted job text is tagged and sanitised, and
  user-scoped typed tools limit the damage if an injection gets through.
- **Dataset reality**: US-only postings from April 2024 → recency is measured against the newest
  posting, and the agent is honest when you ask for Bengaluru.

## What I'd do next

1. Run the agent eval with real models, then iterate on the prompt and tools using its failures.
2. Generate LLM-paraphrased search queries (closer to real users) and hand-label a graded
   relevance set, instead of single-source relevance.
3. Learn the ranking weights from logged interactions (logistic regression or LambdaMART on
   saved/dismissed), with an offline replay eval.
4. Swap the in-memory rate limiter for Redis and the CPU reranker for an ONNX/int8 build
   (≈3× faster, fits a 512 MB host).
5. Index live postings via job-board APIs, with per-source dedupe.
6. httpOnly-cookie sessions behind a single domain; real email delivery for magic links.

## Repo map

```
backend/app/{api,agent,tools,search,ranking,memory,db,models,core}   FastAPI + agent
backend/tests/          59 tests      ingestion/   clean · embed · refresh
evals/                  search · memory · agent evals + results
frontend/               Next.js 14 + Tailwind + shadcn-style UI
docs/                   DESIGN · EVALS · API · DEPLOY · INTERVIEW_PREP
```
