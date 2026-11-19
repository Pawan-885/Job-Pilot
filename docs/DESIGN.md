# JobPilot — Design

This document explains *why* things are built the way they are. Numbers quoted here come from
`evals/results/*.md` and `data/work/*_report.json`.

## 1. Architecture

```mermaid
flowchart LR
  UI[Next.js chat UI] -- SSE /chat --> API[FastAPI]
  UI -- REST --> API
  API --> AG[LangGraph agent]
  AG -- LiteLLM --> LLM[(Gemini → Groq fallback)]
  AG --> T[Tools]
  T --> S[Hybrid search]
  T --> R[Personalised ranker]
  T --> M[Memory store]
  S --> PG[(Postgres 16 + pgvector)]
  R --> PG
  M --> PG
  ING[Ingestion: clean → embed → load / refresh] --> PG
  AG -. traces .-> LF[Langfuse]
```

One Postgres holds relational data, full-text index and vectors. For 20k–1M jobs that is
simpler and cheaper than Postgres + a separate vector DB: one backup, one transaction boundary
(a job update and its embedding invalidation commit together), and filters + vector search in
one SQL query.

## 2. Data model

See `backend/app/models/orm.py`. Changes vs. the original spec, and why:

| Change | Why |
|---|---|
| `jobs.search_tsv` is a **STORED generated column** | It can never drift from the row; no trigger to forget. Needs an IMMUTABLE expression, so `array_to_string` is wrapped in `jp_array_to_text()` (it's only STABLE in Postgres because element output functions could in theory change). |
| `jobs.location_state`, `location_raw` | Users say "Texas" or "TX" as often as a city; LinkedIn metro names ("Greater Houston") are kept raw for full-text. |
| `jobs.skill_categories[]`, `industries[]` | The dataset's own 35 coarse categories. Kept separately from fine-grained `skills[]`. |
| `jobs.salary_currency`, `work_type`, `url`, `updated_at` | Display + honest salary claims (never assume USD silently). |
| `auth_tokens` table | Magic-link login: only the SHA-256 of the token is stored, single use, 15-minute TTL. |
| `conversations.summary` | Rolling summary for long chats (context-window management). |
| `user_memory.category`, `user_memory.embedding` | Category drives contradiction handling ("location" facts supersede each other); embedding powers `recall_memory`. |
| Array columns get `server_default '{}'` | No NULL-vs-empty ambiguity in `&&` / `ANY` queries. |
| `jobs` rows are never hard-deleted | Expired jobs → `is_active=false`, so interactions/recommendations keep their foreign keys and feedback history. |

### Indexes

| Index | Type | Serves | Why this type |
|---|---|---|---|
| `ix_jobs_embedding_hnsw` | HNSW (`vector_cosine_ops`, m=16, ef_construction=64) | vector search | HNSW gives better recall/latency than IVFFlat and needs no training step, so it stays correct as the index changes (IVFFlat centroids go stale as jobs arrive/expire). m=16/ef=64 are pgvector defaults; at 20k rows the index is 39 MB. |
| `ix_jobs_search_tsv` | GIN | full-text `@@` | GIN is the standard inverted index for tsvector; fast lookups, slower writes — fine for a read-heavy index. |
| `ix_jobs_skills` | GIN | `skills && ARRAY[...]` filter | Array overlap needs GIN; B-tree can't index array membership. |
| `ix_jobs_active_posted` | B-tree `(is_active, posted_at)` | "active jobs, newest first", recency filters, refresh expiry | Equality column first, range column second. |
| `external_id` UNIQUE | B-tree | idempotent upserts from ingestion/refresh | `ON CONFLICT (external_id)` needs it. |
| `ix_interactions_user_type`, `ix_interactions_user_job` | B-tree | "my saved jobs", feedback term in ranking | Every ranking call reads a user's saved/dismissed set. |
| `ix_user_memory_active` | partial B-tree `WHERE superseded_by IS NULL` | loading current memory | Only active facts are read on the hot path. |

**Filtered vector search.** HNSW filters *after* walking the graph, so "Python jobs in Austin"
could return 3 rows when 10 exist. pgvector 0.8's `hnsw.iterative_scan = relaxed_order` keeps
walking until enough rows pass the filter. `hnsw.ef_search = 100` (default 40) trades a few ms
for recall.

## 3. Ingestion

`ingestion/pipeline.py` → `clean.pkl` → upsert → embed. Run report (20k subset, M-series Mac):

| Step | Result |
|---|---|
| Raw rows | 123,849 |
| Dropped (no title / description < 100 chars) | see `data/work/ingest_report.json` |
| Duplicates removed | same normalised (title, company, location, first 500 chars of description) |
| Clean unique jobs | **117,142** |
| Clean time | 83 s (1 pass, chunked 10k rows, peak RSS 1.3 GB) |
| Load 20k | 13 s (`executemany` upsert in 1k batches) |
| Embed 20k | **316 s, 63 jobs/s** (bge-small on Apple MPS, batch 128, max_seq_len 256), peak RSS 1.5 GB |
| DB size | 266 MB total; HNSW 39 MB; GIN tsvector 36 MB |

Key decisions:
- **Normalisation.** Salaries → yearly (hourly×2080, weekly×52, biweekly×26, monthly×12),
  implausible values dropped (<10k or >2M/yr). Experience level falls back to title heuristics
  for the 24% with none ("Senior …" → mid_senior). Remote = flag OR "remote" in title/location.
  Locations parsed from 4 formats incl. metro names ("Greater Houston" → Houston).
- **Skills.** The dataset only has 35 coarse categories, so we extract ~150 canonical skills
  from text. First version was one big regex alternation: **115 ms/row (≈4 h for the
  dataset)**. Replaced with tokenisation + n-gram (1–4) dictionary lookup: **0.36 ms/row,
  ~300× faster**, and "react native" correctly beats "react" (longest match first).
- **Resumable embedding without a checkpoint file.** Rows are loaded with `embedding = NULL`;
  the embed step repeatedly selects `WHERE embedding IS NULL LIMIT 256`, embeds, commits. A
  crash simply resumes. Same code path powers refresh.
- **Bulk-load trick.** For > 5k rows to embed, the HNSW index is dropped and rebuilt once at the
  end (building a graph in one go is much faster than 20k incremental inserts). The rebuild is
  `CREATE INDEX IF NOT EXISTS`, so a crash mid-way is repaired on the next run.
- **Embedding text** puts structured fields first (`title at company in location. Level. Skills.`)
  then the description, truncated to 256 tokens — the fields that matter survive truncation.

### Refresh ("constantly changing index")

`ingestion/refresh.py` simulates a market tick. Change detection is a SHA-256 `content_hash`
over the search/display fields; the upsert only touches rows whose hash changed, and only those
get `embedding = NULL`.

| Tick (seed 7) | Count |
|---|---|
| New postings inserted | 500 |
| Changed postings updated | 200 |
| Unchanged re-sent rows skipped | 1,000 |
| Expired (by date + oldest) | 300 |
| Re-embedded | **700 of 1,700 received** (19 s) |

## 4. Search

Pipeline: full-text (top 100) ∥ vector (top 100) → RRF (k=60) → cross-encoder rerank of top 30.

- **Full-text, "BM25-like".** Postgres has no BM25, so we approximate it: OR-semantics over
  query lexemes (BM25 doesn't require all terms), field weights via `setweight` (title A,
  company/location/skills B, description C), ranked by `ts_rank`. Two eval-driven fixes:
  1. `ts_rank_cd` → `ts_rank`: cover density scores docs by how close *all* terms are, which
     collapses under OR queries. NDCG@10 **0.147 → 0.404** on the same queries.
  2. Domain stop-words ("jobs", "role", "looking", "level"…) are removed from the keyword query;
     they matched nearly every posting, hurting precision and making ranking slow (p50 238 → 105 ms).
  3. Location added to the tsvector (it was missing, so "… in Austin" only matched via vectors).
- **Vectors.** bge-small-en-v1.5 (384-d) with the BGE query instruction prefix on the query
  side only; cosine distance (`<=>`) on normalised vectors.
- **RRF** fuses by rank, so we never calibrate ts_rank against cosine similarity. k=60 from
  Cormack et al. (2009).
- **Reranker.** `cross-encoder/ms-marco-MiniLM-L-6-v2` (≈90 MB) by default instead of
  `BAAI/bge-reranker-base` (≈1.1 GB) because the machine had 7.8 GB free disk and 8 GB RAM; it is
  a config switch (`RERANKER_MODEL`). Runs on CPU over 30 candidates (~350 ms).
- **Filters** are SQL `WHERE` clauses with bind parameters only (no string interpolation of user
  values). Unknown salary is kept when filtering by `salary_min` (71% of postings have none)
  unless `require_salary=true`; jobs with a *known* salary below the minimum are always excluded.

Results (150 template queries, 20,200 active jobs): see `evals/results/search.md`.

| Mode | Recall@10 | MRR | NDCG@10 | p50 ms |
|---|---|---|---|---|
| bm25 | 0.497 | 0.377 | 0.404 | 105 |
| vector | 0.344 | 0.309 | 0.308 | 36 |
| hybrid (RRF) | 0.448 | 0.359 | 0.377 | 137 |
| hybrid + rerank | **0.491** | **0.425** | **0.437** | 495 |

Reading the table honestly: on template queries, which reuse title words, keyword search beats
vectors and plain RRF sits *between* the two (RRF averages a strong and a weaker ranker). The
cross-encoder is what makes hybrid worth it: best on every query style, and +47% NDCG over
bm25 on the hardest style (skills-only queries, 0.112 → 0.164). LLM-paraphrased queries, which
share fewer words with the posting, are expected to favour vectors more — re-run
`python -m evals.search_eval --generate --generator llm` once an API key is set.

## 5. Agent

`START → extract_memory → prepare → agent ⇄ tools → END` (`backend/app/agent/graph.py`).

- **State & checkpointing.** Messages are OpenAI-format dicts in LangGraph state, persisted by
  `AsyncPostgresSaver` with `thread_id = conversation id`. A turn sends only the new user
  message. The product's own `messages` table stores the same turns with token usage and
  latency for the UI and analytics.
- **Context window.** When un-summarised history exceeds 16 messages, the oldest part (cut at a
  user message so a tool call is never separated from its result) is folded into
  `summary`, which goes into the system prompt.
- **Tools.** 9 tools, Pydantic in/out. Errors are returned as data (`{"ok": false, "error":
  {code, message}}`) so the model can correct itself. Schemas are flattened (no `$ref`,
  no `anyOf: null`) because Gemini rejects them.
- **LLM gateway.** LiteLLM → retry with backoff+jitter on transient errors → fallback model →
  friendly error. No retry once tokens have been streamed to the user.
- **Grounding.** Job facts reach the model only via tool results; nulls are explicit; every
  recommendation must carry its id; `seen_job_ids` lets evals check citations.
- **Prompt injection.** Job text is wrapped in `<job_text>` and sanitised (tag look-alikes
  neutralised, "ignore previous instructions"-style lines redacted). The system prompt says tag
  contents are data. Tools are scoped to the signed-in user, so even a successful injection
  can't reach other users' data.

## 6. Memory & personalisation

**Two kinds of memory.** The structured *profile* (roles, skills, locations, remote preference,
experience, salary floor) drives filters and scoring. Free-text *facts* ("doesn't want night
shifts") go into the system prompt and are searchable with `recall_memory`.

**Extraction** runs before the agent on every user message that could contain a fact (a regex
pre-filter skips "thanks" / "show more"). One JSON-mode LLM call proposes a profile update
(`mode: add|replace`) and facts with `supersedes: [ids]`. Deterministic guards: confidence
≥ 0.6, `supersedes` ids must be in this user's active set, skills normalised to the shared
vocabulary, near-duplicate facts (cosine ≥ 0.92) skipped. Superseded facts keep a pointer to
their replacement (audit trail); deleting a fact from the UI deletes its chain.

**Ranking.** Retrieval (hybrid + rerank, top 30) under the user's hard constraints → a third
"more like what you saved" channel (nearest neighbours of the saved-jobs centroid) → blended
score:

| Component | Weight | Signal |
|---|---|---|
| relevance | 0.30 | cross-encoder logit through `sigmoid(logit / 4)` |
| skills | 0.20 | Jaccard(user skills, job skills) |
| location | 0.15 | city/state match, remote vs preference |
| experience | 0.10 | years → expected levels; adjacent level = 0.5 |
| salary | 0.08 | disclosed range vs floor (USD only; other currencies neutral) |
| recency | 0.05 | 0.5^(age / 14 days), age vs newest posting |
| feedback | 0.12 | 0.5 + 2.5 · (max cos-sim to saved − max cos-sim to dismissed) |

Missing information scores 0.5 (neutral) so "salary not disclosed" neither helps nor hurts.
Every component and its human-readable reason are stored in `recommendations.reasons` and shown
in the UI's "why this fits".

**Hard constraints are never silently relaxed.** Only *location* may be relaxed (to remote jobs),
and the response says so. A remote-only user never gets on-site jobs, even if that means fewer
than k results. (A unit test caught an early version that dropped all filters when < k matched.)

**Eval-driven calibration.** The first memory eval run showed the feedback term had no effect:
bge-small cosine similarities cluster in ~[0.6, 0.9], so `sim_saved − sim_dismissed` was ±0.05,
while a plain sigmoid on cross-encoder logits saturated relevance to ~0 or ~1. Fixes: tempered
sigmoid (T=4), feedback difference scaled ×5, feedback weight 0.07 → 0.12, plus the
saved-centroid retrieval channel (re-ranking can't promote what was never retrieved). Results
are in `evals/results/memory.md`. With only 8 scenarios the weights are hand-set, not fitted;
fitting them needs real interaction logs (see "what I'd do next").
