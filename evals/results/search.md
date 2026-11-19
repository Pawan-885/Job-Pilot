# Search eval

- Queries: **150** (generator: `template`), index: **20,200** active jobs, k = 10
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` over the top 30 fused candidates
- Run at: 2026-11-19 20:27

## Overall

| Mode | Recall@10 | MRR | NDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|
| bm25 | 0.497 | 0.377 | 0.404 | 105 | 306 |
| vector | 0.344 | 0.309 | 0.308 | 36 | 47 |
| hybrid | 0.448 | 0.359 | 0.377 | 137 | 338 |
| hybrid_rerank | 0.491 | 0.425 | 0.437 | 495 | 723 |

## By query style (NDCG@10)

| Mode | description (n=50) | role_location (n=50) | skills_level (n=50) |
|---|---|---|---|
| bm25 | 0.175 | 0.924 | 0.112 |
| vector | 0.067 | 0.812 | 0.046 |
| hybrid | 0.158 | 0.908 | 0.066 |
| hybrid_rerank | 0.208 | 0.940 | 0.164 |

Latency includes query embedding (CPU/MPS) and, for rerank, the cross-encoder.
