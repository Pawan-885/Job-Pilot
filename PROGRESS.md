# JobPilot — Build Progress

Living log for the autonomous build. If a session restarts, read this file and continue from the
first phase that is not marked ✅.

| Phase | Status |
|---|---|
| 0 — Plan | ✅ done |
| 1 — Foundation | ✅ done |
| 2 — Ingestion | ✅ done |
| 3 — Search | ✅ done |
| 4 — Agent | ✅ done (real-LLM run pending keys) |
| 5 — Memory & personalisation | ✅ done |
| 6 — Frontend | ✅ done |
| 7 — Agent evals + hardening | ✅ done (real agent-eval run pending keys) |
| 8 — Deploy | ✅ prepared (manual deploy — no tokens) |
| 9 — Polish | ✅ done |

---

## Phase 0 — Plan

### Prerequisite check (2026-11-19)
| Item | Result |
|---|---|
| Docker | OrbStack was installed but stopped → started it; Docker 29.8 OK |
| Postgres | `pgvector/pgvector:pg16` via docker compose, host port **5433** (avoids clashing with the local Homebrew Postgres 17) |
| Python / uv | uv 0.13.9, Python 3.12 |
| Node | v24.21 |
| Dataset | Present at `~/Downloads/archive` (postings.csv 517 MB, 123,849 rows + skills/industries/salaries side tables). Symlinked to `data/raw` — not copied, to save disk |
| `.env` / API keys | **Missing.** No GEMINI/GROQ/LANGFUSE keys anywhere. See "Blocked / needs human" |
| gh CLI | **Not installed** → cannot create the GitHub repo / push. Commits are local only |
| Kaggle CLI | Not needed (dataset already downloaded) |
| Disk | **7.8 GB free** (spec assumed ~15 GB) → see decisions D3, D4 |
| RAM | 8 GB |

### Dataset findings that shape the design
- US-only LinkedIn postings from **April 2024** (`listed_time` spans ~3 weeks). 99.9% of salaries are USD.
- Only 29% of rows have a salary; 12% are flagged remote; 24% have no experience level.
- `job_skills.csv` holds only **35 coarse categories** (e.g. "IT", "Sales"), not real skills →
  fine-grained skills (Python, React, SQL…) are extracted from the description with a curated
  vocabulary.
- Location is free text: `"Chicago, IL"`, `"Greater Houston"`, `"United States"`.

### Plan
Build in `/Users/pawan/Desktop/CUS` (the session's working folder) instead of `~/projects/jobpilot`.
Run phases 1→9 back to back. Phases 1–3 need no API keys. Phases 4/5/7 need an LLM key: the
LLM sits behind LiteLLM + an interface, with a scripted fake LLM for tests, so code and tests can
land even without keys. Real-LLM evals are run if keys appear in `.env` before Phase 7.

## Phase 1 — Foundation ✅
- uv project (Python 3.12), docker compose (pgvector/pgvector:pg16, 1 GB mem limit, Redis opt-in
  profile), SQLAlchemy 2 async models, Alembic (sync psycopg URL derived from settings),
  pydantic-settings config, structlog, FastAPI `/health`, Makefile, ruff + mypy --strict + pytest.
- Tests: 2 passed. API boots and `/health` reports DB status.

## Phase 2 — Ingestion ✅
- `ingestion/clean.py` (pure normalisers), `app/core/skills.py` (vocab + n-gram extractor),
  `ingestion/db.py` (upsert + resumable embed), `ingestion/pipeline.py` (CLI), `ingestion/refresh.py`.
- Counts: 123,849 raw → **117,142 clean unique** → 20,000 loaded. Clean 83 s; load 13 s; embed
  **316 s (63 jobs/s, MPS)**; peak RSS 1.5 GB; DB **266 MB** (HNSW 39 MB, GIN 36 MB).
- Refresh tick: 500 new + 200 changed re-embedded, **1,000 unchanged skipped**, 300 expired, 19 s.
- Tests: 17 ingestion unit tests.

## Phase 3 — Search ✅
- `app/search/{filters,service,embeddings}.py`, `POST /search`, `evals/search_eval.py`.
- Search eval (150 template queries — no LLM key yet), NDCG@10: bm25 0.404, vector 0.308,
  hybrid 0.377, **hybrid+rerank 0.437** (MRR 0.425, Recall@10 0.491, p50 495 ms).
- Eval-driven fixes: ts_rank_cd → ts_rank (+0.26 NDCG for bm25), domain stop-words, location
  added to tsvector (migration a1c2e3f4b5d6).
- Tests: 28 total pass (search unit + DB tests with fake embeddings).

## Phase 4 — Agent ✅ (code + tests; real-LLM behaviour unverified until keys exist)
- LangGraph graph `START → extract_memory → prepare → agent ⇄ tools → END`
  (`app/agent/graph.py`), context via `Runtime[AgentContext]`, tokens + tool events through the
  custom stream, `AsyncPostgresSaver` checkpointer (thread = conversation id; in-memory in tests).
- 9 typed tools with structured errors and Gemini-safe JSON schemas (`app/tools/*`).
- LiteLLM gateway: retry w/ exponential backoff+jitter on transient errors → fallback model →
  `LLMUnavailableError` with a user-safe message. Unit-tested with a fake `acompletion`.
- `POST /chat` SSE, conversation history endpoints, magic-link auth (JWT via PyJWT), `/me/*`,
  `/jobs/*`. Langfuse tracing (turn → llm generations / tool spans) with a no-op fallback.
- Rolling summary when history > 16 messages (cut at a user message so tool calls/results are
  never split). Prompt-injection layer for job text (`app/agent/safety.py`).
- Verified live: app boots with the Postgres checkpointer; with no keys `/chat` returns the
  friendly error; filtered `/search` returns Austin/Dallas/Plano jobs for `locations:["TX"]`.
- Tests: 39 pass (11 new agent tests: tool loop, grounding, persistence, checkpointer history,
  LLM outage, SSE + auth + cross-user isolation).

## Phase 5 — Memory & personalisation ✅
- Extractor (`app/memory/extractor.py`), fact store with dedupe/supersede/recall/delete-chain
  (`app/memory/store.py`), profile repo, scorer (`app/ranking/scorer.py`), recommender with
  filter ladder + saved-centroid retrieval (`app/ranking/recommender.py`), `/me/*` endpoints.
- **Memory eval (gold extractions, 20,200-job index): 7/8 scenarios pass** — remote 0.2→1.0,
  home city 0.2→1.0, salary floor 0.0→0.6, experience level 0.4→1.0, skills 0.8→2.0 matched,
  contradiction (stale on-site Austin → remote) 0.0→1.0, saved-feedback w/o query 0.0→1.0.
  Fails: saved-feedback with an explicit broad query ("entry level jobs") 0.0→0.2 (target 0.4) —
  the explicit query rightly dominates; logged as a limitation.
- Bugs found by tests/evals and fixed: ladder dropped remote-only constraint; `recommend` for a
  brand-new user violated the FK; feedback term had no effect (calibration, see DESIGN §6);
  a user with saved jobs but no profile got no recommendations.
- Tests: 50 pass.

## Phase 6 — Frontend ✅
- Next.js 14 App Router + Tailwind + shadcn/ui-style components (hand-added: Button, Card,
  Input/Textarea, Badge — shadcn is copy-in source, and its current CLI targets Tailwind v4).
- Pages: `/login` (magic link), `/auth/verify`, `/` chat (conversation list · streaming chat
  with tool chips + job cards · editable "What I know about you" panel), `/saved`.
- SSE-over-POST client (`src/lib/sse.ts`) since EventSource can't send a body/auth header.
- Job cards: save / dismiss / unsave, "why this fits" (server reasons + component bars for
  recommendations; client-side skill match for plain search results), posting excerpt.
- `LLM_MOCK=true` dev mode (rule-based stand-in that drives the real tools) to exercise the UI
  with no API key. Clearly labelled in answers.
- Verified in the browser (mock mode): login → chat → cards → save → profile edit → matched
  skills highlighted → recommendations with reasons → saved page; mobile 375px + light theme.
  Found/fixed: raw JSON validation errors on login; overlapping component label.
- `tsc --noEmit`, `next lint`, `next build` all clean.

## Phase 7 — Agent evals + hardening ✅ (harness done; real-LLM numbers pending keys)
- Hardening (`app/api/middleware.py`): sliding-window rate limiter behind a `RateLimiter`
  protocol (chat 12/min/user, API 120/min/user-or-IP, `Retry-After`), 64 KB body cap, request
  ids + structured access logs, JSON 500 handler without stack traces, `nosniff`. Prod config
  guards: JWT secret ≥ 32 chars, LLM_MOCK forbidden. Prompt-injection sanitiser tests
  (redaction, wrapper can't be closed from inside, benign text untouched).
- Agent eval: 40 cases / 6 personas (`evals/agent_cases.py`), deterministic checks + judge on
  the other provider, latency/tokens/cost, transcripts, 30 flagged for review.
  **Verified with `--llm mock` only** (no keys): 40/40 run; checks behave (mock fails
  profile/constraint checks as it should). Found & fixed a false positive (titles with "$72K").
- `make eval` (`evals/run_all.py`) and `make eval-smoke` (synthetic 80-job fixture index, so
  CI needs no dataset). Smoke verified against an empty DB.
- Tests: 59 pass. `docs/EVALS.md` written.

## Phase 8 — Deploy ✅ prepared (not deployed: no Neon/Vercel/Render tokens, no gh CLI)
- `Dockerfile` (CPU torch from the PyTorch index via uv.lock, models baked in, non-root user,
  migrations at boot, `$PORT` aware), `.dockerignore`, `render.yaml`, `frontend/vercel.json`,
  `deploy/hf-space/README.md`, `scripts/seed_prod.sh` (copies rows + embeddings, refuses to
  overwrite a non-empty prod index), `.github/workflows/ci.yml` (lint, mypy, pytest with a
  pgvector service, eval smoke, frontend lint/tsc/build), `docs/DEPLOY.md`.
- **Verified locally:** image builds (≈5 min); container boots, runs migrations, `/health` OK,
  filtered search OK against the dev DB; **~600 MB RAM warm** → Render free (512 MB) would
  OOM, so DEPLOY.md recommends Hugging Face Spaces (free, 16 GB) and keeps render.yaml for a
  paid plan. Image is **3.0 GB** (torch 683 MB, litellm 182 MB, models 217 MB); moving the
  model download to the non-root user removed a `chown -R` layer but did not change the
  reported size. Rebuilt image re-verified (boots as `app`, /health OK). Slimming = ONNX runtime
  instead of torch (Next steps).
- CI workflow is untested on GitHub (no remote yet).

## Phase 9 — Polish ✅
- README (pitch, live-link + demo-GIF placeholders, Mermaid architecture, eval tables, run
  commands, design trade-offs, next steps), `docs/RESUME_BULLETS.md` (numbers from evals only),
  interview prep for all phases.

## Decisions
- **D1 — Project location:** `/Users/pawan/Desktop/CUS` (the folder Claude Code was opened in).
- **D2 — Postgres on port 5433:** a Homebrew Postgres 17 is installed locally; 5433 avoids conflicts.
- **D3 — Reranker default `cross-encoder/ms-marco-MiniLM-L-6-v2` (~90 MB) instead of
  `BAAI/bge-reranker-base` (~1.1 GB):** only 7.8 GB disk free and 8 GB RAM. The model name is a
  config value (`RERANKER_MODEL`), so bge-reranker-base is a one-line switch. Both are evaluated
  in the search eval if disk allows.
- **D4 — Raw data is symlinked, not copied** (saves 0.5 GB).
- **D5 — Recency is measured against the newest posting in the index, not wall-clock time.** The
  data is from April 2024; against "today" every job would decay to ~0 and the feature would be
  useless. `RECENCY_REFERENCE=index_max|now` in config.
- **D6 — Salaries normalised to yearly USD** (hourly × 2080, weekly × 52, monthly × 12,
  biweekly × 26). Non-USD rows keep their currency in `salary_currency`.
- **D7 — Dataset is US-only.** The agent will be honest when a user asks for Bengaluru/LPA:
  explain the index is US postings, offer remote roles, and convert INR expectations only when
  the user asks. Logged here so this is a known limitation, not a bug.
- **D8 — Schema additions:** `jobs.skill_categories[]`, `jobs.industries[]`, `jobs.work_type`,
  `jobs.location_state`, `jobs.salary_currency`, `jobs.url`, `jobs.updated_at`;
  `search_tsv` is a **generated column** (title weight A, company B, skills/description C) so it
  can never drift from the row; `auth_tokens` for magic-link login; `conversations.summary` for
  long-chat summarisation.

- **D9 — Skill extraction by n-gram lookup**, not regex alternation (115 ms → 0.36 ms per row).
- **D10 — Resumable embedding via `embedding IS NULL`** instead of checkpoint files; same path
  handles refresh. HNSW dropped/rebuilt for bulk loads > 5k rows.
- **D11 — `ts_rank` (not `ts_rank_cd`) with OR-semantics** for the keyword retriever, picked by
  the search eval (see DESIGN.md §4).
- **D12 — Template-generated search queries** while no LLM key exists. The generator switches
  to LLM paraphrases automatically when a key is present (`--generator auto`).
- **D13 — Shared taxonomy/skills live in `app.core`**, ingestion imports from the app (not the
  reverse) so the deployed API doesn't need the ingestion package.

- **D14 — Own LLM gateway instead of LiteLLM Router:** the retry → fallback → friendly-error
  policy is ~60 lines, explicit and unit-testable; Router's config would hide it.
- **D15 — Messages as OpenAI-format dicts in LangGraph state** (not LangChain message objects):
  LiteLLM consumes them directly, one fewer translation layer.
- **D16 — Memory extraction runs *before* the agent** each turn (so this turn already sees
  the new profile), with a cheap regex pre-filter that skips it for messages like "thanks" /
  "show more" (saves ~1 LLM call per such turn on the free tier).
- **D17 — Magic links in AUTH_DEV_MODE are returned in the API response** (no free SMTP).
  Optional Resend integration if `RESEND_API_KEY` is set. Trade-off: in dev mode, anyone can
  sign in as any email — acceptable for a demo, documented in DEPLOY.md.
- **D18 — Models warm up in a background thread at startup** (cold first search was 14 s).

- **D19 — Only location is ever relaxed** in recommendations; remote/on-site and salary floor
  are hard constraints.
- **D20 — Ranking weights hand-set and documented**, calibrated on the memory eval (8 scenarios);
  not fitted — too little data to fit without overfitting.
- **D21 — Contradiction eval uses a "stale memory" control** rather than an empty user, so it
  measures "newest fact wins", not chance.

- **D22 — JWT in localStorage** (not an httpOnly cookie): the API and frontend live on different
  origins (Render vs Vercel); cookies would need SameSite=None + CSRF protection. Trade-off
  (XSS exposure) noted in DESIGN.md; the app renders no user HTML (react-markdown, no raw HTML).
- **D23 — `LLM_MOCK` dev mode** added for UI development without API quota.

- **D24 — In-memory rate limiter** (single free-tier instance) behind a protocol; Redis
  implementation is the swap for multi-instance.
- **D25 — Judge = fallback provider** (Groq) to reduce self-preference bias.
- **D26 — CI smoke uses synthetic fixtures**, not the Kaggle data (licence/size).

- **D27 — Hugging Face Spaces as the recommended free API host** (measured 600 MB > Render
  free 512 MB). render.yaml kept per spec.
- **D28 — seed_prod copies the local index** (pg_dump data-only) instead of re-embedding in
  the cloud.

## Blocked / needs human
- **No API keys.** Create `/Users/pawan/Desktop/CUS/.env` (template: `.env.example`) with
  `GEMINI_API_KEY`, `GROQ_API_KEY`, `LANGFUSE_*`. Without it, LLM features run in tests only.
- **gh CLI not installed** → `brew install gh && gh auth login`, then create the repo and push.
- **No deploy tokens** → deployment is manual; follow `docs/DEPLOY.md` (~30 min).
- **Real-LLM agent eval** not run (needs keys) — harness verified with the mock.

## Human TODO
- [ ] Deploy: Neon → `scripts/seed_prod.sh` → HF Space (or Render paid) → Vercel
      (`docs/DEPLOY.md`), then put the live URL in README.md.
- [ ] Record the demo GIF (`docs/demo.gif`): login → fresher prompt → cards → save →
      "actually remote only" → memory panel updates.
- [ ] Update the first resume bullet with real agent-eval numbers.
- [ ] With keys set, run the real agent eval: `uv run python -m evals.agent_eval --pause 4`,
      then the LLM memory eval `uv run python -m evals.memory_eval --extractor llm`, and
      regenerate LLM search queries `uv run python -m evals.search_eval --generate --generator llm`.
- [ ] Spot-check the 30 agent transcripts flagged in `evals/results/agent_transcripts.jsonl`.
- [ ] Add `.env` with keys (see above).
- [ ] Spot-check the 30 search-eval queries flagged `"needs_human_review": true` in
      `evals/data/search_queries.jsonl` (is the source job really a good answer?).
- [ ] Install gh, create the GitHub repo, `git remote add origin … && git push -u origin main`.
