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
