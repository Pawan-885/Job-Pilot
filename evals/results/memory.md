# Memory eval

- Extractor: `gold` · session-2 request: `recommend_jobs(k=5)` · run 2026-11-19 20:46
- **7/8 scenarios pass** (treatment ≥ target and better than control)

| Scenario | Metric | Control | With memory | Target | Pass |
|---|---|---|---|---|---|
| remote preference | share of top-5 that are remote | 0.20 | 1.00 | 1.0 | ✅ |
| home city | share of top-5 in Chicago / IL | 0.20 | 1.00 | 0.8 | ✅ |
| salary floor | share of top-5 with a disclosed salary ≥ $120k (none below) | 0.00 | 0.60 | 0.4 | ✅ |
| experience level | share of top-5 at internship/entry/associate level | 0.40 | 1.00 | 0.8 | ✅ |
| skills | mean # of {Python, SQL, Tableau, Excel} listed per top-5 job | 0.80 | 2.00 | 2.0 | ✅ |
| contradiction (on-site Austin → remote) | share of top-5 remote (control = stale on-site-Austin memory) | 0.00 | 1.00 | 1.0 | ✅ |
| feedback (saved analytics, dismissed sales) | share of top-5 that are data/analytics roles (explicit broad query) | 0.00 | 0.20 | 0.4 | ❌ |
| feedback, no query ('recommend me something') | share of top-5 that are data/analytics roles | 0.00 | 1.00 | 0.6 | ✅ |

Control = same session-2 request from a user with no session 1 (for the contradiction scenario: a user whose memory still holds the *old* preference).

Gold mode isolates *memory → ranking* (does a stored fact change session 2?). `--extractor llm` additionally tests that the extractor produces those facts from raw text.
