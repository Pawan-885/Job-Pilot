# JobPilot — Build Progress

Living log for the autonomous build. If a session restarts, read this file and continue from the
first phase that is not marked ✅.

| Phase | Status |
|---|---|
| 0 — Plan | ✅ done |
| 1 — Foundation | ⏳ |
| 2 — Ingestion | ⏳ |
| 3 — Search | ⏳ |
| 4 — Agent | ⏳ |
| 5 — Memory & personalisation | ⏳ |
| 6 — Frontend | ⏳ |
| 7 — Agent evals + hardening | ⏳ |
| 8 — Deploy | ⏳ |
| 9 — Polish | ⏳ |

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

## Blocked / needs human
- **No API keys.** Create `/Users/pawan/Desktop/CUS/.env` (template: `.env.example`) with
  `GEMINI_API_KEY`, `GROQ_API_KEY`, `LANGFUSE_*`. Without it, LLM features run in tests only.
- **gh CLI not installed** → `brew install gh && gh auth login`, then create the repo and push.

## Human TODO
- [ ] Add `.env` with keys (see above).
- [ ] Install gh, create the GitHub repo, `git remote add origin … && git push -u origin main`.
