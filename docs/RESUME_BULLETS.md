# Resume bullets (numbers from evals/results and data/work reports — nothing invented)

- **Built JobPilot**, a conversational AI job-search agent (FastAPI, LangGraph, LiteLLM, Postgres
  + pgvector, Next.js) over 117k cleaned LinkedIn postings: 9 typed tools, SSE token streaming,
  Postgres-checkpointed conversations, retry → fallback-provider LLM routing, prompt-injection
  defences, rate limiting, and 59 tests in CI with an eval smoke stage.
- **Designed hybrid retrieval** (Postgres full-text + HNSW vectors → reciprocal rank fusion →
  cross-encoder rerank) reaching **NDCG@10 0.437 / MRR 0.425** on a 150-query eval — **+8%
  NDCG over keyword-only and +42% over vector-only**; an eval-driven fix to the keyword ranker
  (cover-density → term-frequency ranking) lifted its NDCG from **0.147 to 0.404**.
- **Shipped cross-session memory and explainable personalised ranking** (7-signal blend shown
  per job): a memory eval passes **7/8 scenarios** (e.g. a "remote only" preference moves the
  top 5 from 20% to 100% remote; a contradicted preference is superseded 0% → 100%); the
  ingestion pipeline embeds **63 jobs/s**, and its content-hash refresh re-embedded only
  **700 of 1,700** incoming postings.

_Update the first bullet with agent-eval numbers (case pass rate, grounding %) once the real
LLM run is done._
