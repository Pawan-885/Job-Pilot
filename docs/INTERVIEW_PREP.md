# Interview prep — 3 questions per phase

## Phase 1 — Foundation

**Q1. Why one Postgres with pgvector instead of Postgres + Pinecone/Qdrant?**
At 20k–1M jobs, pgvector's HNSW is fast enough (vector search p50 ≈ 36 ms here), and one
database means filters + vector search in one SQL query, one backup, and transactional
consistency: when a job's content changes, the row update and the embedding invalidation commit
together. A separate vector DB becomes worth it at tens of millions of vectors or when you need
features like multi-tenancy sharding — not here.

**Q2. Why async SQLAlchemy for the API but sync psycopg for ingestion and Alembic?**
The API is I/O-bound with many concurrent requests (and SSE streams), so async lets one worker
serve many users. Ingestion is a single batch process dominated by CPU (embedding); async adds
complexity with no throughput gain, and psycopg's `executemany` pipeline mode is already fast.
Alembic is simplest with a sync engine; both URLs come from one setting.

**Q3. Why is `search_tsv` a generated column instead of a trigger?**
A STORED generated column is declarative: Postgres guarantees it always matches the row, and
there's no trigger to forget during a bulk load or a migration. The catch: the expression must
be IMMUTABLE, and `array_to_string` is only STABLE, so I wrapped it in an IMMUTABLE SQL
function — safe because text[] → text conversion doesn't depend on settings.

## Phase 2 — Ingestion

**Q1. How does the refresh job avoid re-embedding everything?**
Each job has a SHA-256 `content_hash` over the fields that affect search and display. The upsert
is `ON CONFLICT (external_id) DO UPDATE … WHERE jobs.content_hash IS DISTINCT FROM
EXCLUDED.content_hash`, and it sets `embedding = NULL` only when the hash changed. The embed step
only processes `embedding IS NULL`. In the simulated tick, 1,000 unchanged rows were skipped and
only 700 of 1,700 received rows were re-embedded.

**Q2. How is embedding resumable?**
No checkpoint files: the database *is* the checkpoint. Rows are inserted with `embedding = NULL`;
the embedder loops "select 256 rows where embedding is null → embed → update → commit". If it
crashes, the next run picks up exactly the remaining rows. For bulk loads I drop the HNSW index
and rebuild it once at the end (much faster than 20k incremental graph inserts), with
`CREATE INDEX IF NOT EXISTS` so a crash between drop and rebuild self-heals.

**Q3. Your first skill extractor took 115 ms per row. What did you change?**
It was one regex alternation of ~300 aliases with lookarounds — the engine tries every
alternative at every character position. I switched to tokenising once (keeping `c++`, `c#`,
`node.js`, `ci/cd` intact) and looking up 1–4-gram windows in a dict, longest first. That's
O(tokens × 4) hash lookups: 0.36 ms per row, ~300× faster, and "react native" beats "react"
naturally because the longest match wins.

## Phase 3 — Search

**Q1. Why hybrid search, and why RRF rather than a weighted sum of scores?**
Keyword search is precise for exact terms (tool names, companies, places); vectors catch
paraphrases. Their scores live on different scales (ts_rank is unbounded and query-dependent,
cosine is in [-1, 1]), so a weighted sum needs per-query calibration. RRF only uses ranks:
score = Σ 1/(60 + rank). It's robust, parameter-light, and a standard baseline.

**Q2. Your eval shows plain hybrid scoring *below* BM25. Isn't hybrid pointless then?**
On template queries that reuse title words, keyword search is very strong, and RRF averages a
strong and a weaker ranker, so it lands in between (NDCG 0.377 vs 0.404). The value of hybrid
shows after the cross-encoder: hybrid+rerank is best on every query style (0.437 overall, and
0.164 vs 0.112 on the hardest skills-only queries), because the fused candidate pool contains
relevant jobs that either retriever alone ranks low. I'd also expect vectors to gain on
LLM-paraphrased queries, which is the next eval to run.

**Q3. How do you handle filters with HNSW, which filters after the graph walk?**
Two things: `hnsw.ef_search = 100` widens the candidate list, and pgvector 0.8's
`hnsw.iterative_scan = relaxed_order` keeps scanning the graph until enough rows satisfy the
WHERE clause. Without it, "remote Python jobs in Austin" could return 2 results when 10 exist.
All filters are bind parameters built by `build_where`, never string-formatted user input.

## Phase 4 — Agent

**Q1. Walk me through one chat turn.**
The API saves the user message, then runs the LangGraph graph with `thread_id = conversation
id`, so the Postgres checkpointer restores the previous state and I only send the new message.
`extract_memory` updates profile/facts, `prepare` loads them into the system prompt (and folds
old turns into a summary if the chat is long), then `agent` ⇄ `tools` loops until the model
answers without tool calls (max 5 tool rounds). Tokens and tool events stream out over SSE via
LangGraph's custom stream; at the end, new messages are persisted with token usage and latency.

**Q2. What happens when Gemini is down or rate-limited?**
The gateway classifies errors. Transient ones (timeout, 429, 5xx, connection) get up to 2
retries with exponential backoff and jitter; then it switches to the fallback model on another
provider (Groq). Non-transient errors (bad key) skip retries but still try the fallback. If
everything fails, it raises `LLMUnavailableError` with a user-safe message, which the runner
turns into an SSE `error` event plus a persisted assistant message — the stream always ends
with `done`. One subtlety: once tokens have reached the user, we don't silently retry,
because the user would see a half answer followed by a different full answer.

**Q3. How do you stop the agent from hallucinating jobs?**
Three layers. (1) The model can only learn about jobs through tools, and the prompt requires
the job id with every recommendation and forbids stating fields that aren't in the tool result
— nulls are passed explicitly ("salary: null = not disclosed") so "unknown" is visible.
(2) `ToolContext.seen_job_ids` records every id a tool returned, so evals can check that every
cited id was actually retrieved. (3) The agent eval checks cited salaries/locations against the
DB row. Tests already assert "cited ids ⊆ returned ids" with the scripted LLM.

## Phase 5 — Memory & personalisation

**Q1. How do you handle a user who contradicts themselves ("on-site in Bengaluru" → "remote now")?**
The extractor sees the active facts with ids and returns the new fact with `supersedes: [old id]`
and a profile update with `mode: replace`. The store sets `superseded_by` on the old row (scoped
to the same user; ids not in the user's active set are ignored), so it drops out of the prompt
and recall but stays as history. The memory eval checks this end to end: a user whose memory
still holds "on-site Austin" gets 0/5 remote jobs; after the contradiction, 5/5.

**Q2. Your feedback signal didn't work at first. How did you find and fix it?**
The memory eval: saving three data-analyst jobs changed nothing. Debugging the per-component
scores showed two calibration problems: bge cosine similarities sit in a narrow band, so
"similar to saved minus similar to dismissed" was ±0.05; and a raw sigmoid on cross-encoder
logits made relevance ~0 or ~1, swamping everything personal. I tempered the sigmoid (logit/4),
scaled the feedback difference ×5, and added a retrieval channel for neighbours of the
saved-jobs centroid, because re-ranking can't promote jobs that were never retrieved.
"Recommend me something" after saving analyst jobs went from 0/5 to 5/5 analytics roles.

**Q3. Why not let the LLM do the ranking?**
Cost, latency and auditability. The blend is deterministic, explainable per component (the UI
shows exactly why a job ranks), testable with unit tests, and costs zero tokens. The LLM's job
is the conversation: understanding the user, choosing tools, and turning component scores into
a readable "why this fits" — grounded in the numbers, not inventing them.

## Phase 6 — Frontend

**Q1. Why parse SSE manually instead of using EventSource?**
`EventSource` only does GET and can't set headers, but `/chat` needs a JSON body and a Bearer
token. So the client POSTs with `fetch`, reads `response.body` as a stream, splits on blank
lines and parses `data:` lines. It also handles 401 (redirect to login) and 429 (friendly
"slow down"). The server sends a 15-second ping so proxies don't close idle streams.

**Q2. How does the UI show "why this fits" without the LLM making things up?**
For recommendations, the card renders the server's per-component scores and reason strings
(`recommendations.reasons`) as bars and bullet points — the numbers come from the ranker, not
the LLM. For plain search results there's no per-user scoring, so the card only highlights
the job's skills that are in the user's profile. The LLM's text explanation sits next to
cards whose facts the user can check.

**Q3. Where is the JWT stored, and what are the trade-offs?**
localStorage. The API (Render) and frontend (Vercel) are on different origins, so an httpOnly
cookie would need `SameSite=None; Secure` plus CSRF protection. localStorage is exposed to XSS,
so I avoid rendering raw HTML anywhere (react-markdown without `rehype-raw`; job text shown as
plain text). For a production launch I'd put both behind one domain and switch to httpOnly
cookies.

## Phase 7 — Agent evals + hardening

**Q1. How do you evaluate an agent, not just a model?**
Scripted multi-turn conversations run through the real graph and index, with two layers.
Deterministic checks catch what must never happen and are cheap to run on every change: wrong
or missing tool calls, profile fields not extracted, a shown job violating a stated constraint
(checked against the DB row), a cited job id that no tool returned, a salary that doesn't match
the posting, a leaked system prompt. An LLM judge (a different provider than the agent, to
limit self-preference) scores softer qualities on a rubric. I also log latency, LLM calls,
tokens and cost per conversation, and keep transcripts with 30 flagged for human review.

**Q2. What are your prompt-injection defences, and what are their limits?**
Job descriptions are untrusted, so they're wrapped in `<job_text>` tags that the system prompt
declares as data. Tag look-alikes inside postings are neutralised so a posting can't close the
wrapper, and lines addressed to an AI ("ignore previous instructions…") are redacted. The real
safety net is capability-based: tools are typed and scoped to the signed-in user, there's no
tool that browses URLs or emails anyone, so a successful injection can at worst make one answer
worse. Regex redaction is bypassable; I treat it as defence in depth, not the main control.

**Q3. Why an in-memory rate limiter? Isn't that wrong behind a load balancer?**
For one free-tier instance it's exact and has zero dependencies. It sits behind a
`RateLimiter` protocol, so going multi-instance means a Redis implementation (sorted set per
key, ZREMRANGEBYSCORE + ZCARD in a pipeline) without touching the middleware. Keys are the user
id from the JWT when present, otherwise the client IP from `X-Forwarded-For`, and chat has a
much tighter budget than other endpoints because each turn costs several LLM calls.

## Phase 8 — Deploy

**Q1. Why isn't this on Render's free tier like the spec suggested?**
I measured it: the API container uses ~600 MB warm (torch alone is ~680 MB on disk and a few
hundred MB resident, plus two models). Render free gives 512 MB, so it would OOM-loop. Hugging
Face Spaces' free Docker tier has 16 GB RAM, so that's the recommended free host, with
`render.yaml` kept for a paid plan. The real fix is an ONNX/int8 runtime for the two small
models, which drops torch entirely.

**Q2. How do you get 20k embeddings into the production database?**
Not by re-embedding on a small cloud CPU. `scripts/seed_prod.sh` runs Alembic against Neon
(which creates the pgvector extension), dumps the local `jobs` table data-only (the generated
`search_tsv` column is recomputed on insert) and loads it. It refuses to run if the remote
already has jobs, because `TRUNCATE … CASCADE` would also wipe users' saved jobs; live updates
go through the refresh job instead.

**Q3. What does CI check?**
Two jobs. Backend: ruff, mypy --strict, 59 pytest tests against a pgvector service container,
then an eval smoke that seeds a synthetic 80-job index (the Kaggle data isn't redistributed),
runs the search eval on 10 generated queries and the 10-case agent subset — real LLM if a key
secret is set, mock harness otherwise — and uploads the results. Frontend: lint, `tsc`, and a
production `next build`.

## Phase 9 — Polish

**Q1. What's the weakest part of this project, honestly?**
The agent eval hasn't been run with a real model yet (no API key during the build), so I can't
yet quote a real pass rate or grounding number. The search eval uses template queries with
single-source relevance, which favours keyword search and under-counts other relevant jobs. The
ranking weights are hand-set. Each has a concrete next step in the README.

**Q2. What would change at 10× scale (200k jobs, many users)?**
Embedding: batch on a GPU worker or an embeddings API. Search stays in Postgres (HNSW at 200k
is still small), but I'd add a read replica and tune `ef_search`. Rate limiting moves to Redis,
the API runs several instances (so migrations leave the boot command), and LLM cost becomes the
bottleneck: cache query embeddings and search results, and route memory extraction to a
smaller, cheaper model.

**Q3. If you had one more week?**
Run the real agent eval and fix its top failure modes. Then collect real interaction logs and
learn the ranking weights from saves/dismissals with an offline replay eval, since today the
weights are calibrated on only 8 scenarios.
