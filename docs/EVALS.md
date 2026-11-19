# Evaluation

`make eval` runs everything and writes `evals/results/*.md`. `make eval-smoke` is the CI subset.

| Eval | What it answers | Needs | Latest result |
|---|---|---|---|
| Search (`evals/search_eval.py`) | Which retrieval stack finds the right job? | DB with jobs | [`results/search.md`](../evals/results/search.md) |
| Memory (`evals/memory_eval.py`) | Does something learned in session 1 change session 2? | DB with jobs | [`results/memory.md`](../evals/results/memory.md) |
| Agent (`evals/agent_eval.py`) | Does the agent call the right tools, extract the profile, respect constraints, and stay grounded? | LLM key | `results/agent.md` — **pending API keys** |

## 1. Search eval

- **Queries:** 150, generated from randomly sampled indexed jobs. Ground truth = the source job
  plus re-posts of the same (title, company). 30 are flagged `needs_human_review` in
  `evals/data/search_queries.jsonl` for the manual spot-check.
- **Generators:** `llm` (paraphrased natural queries, preferred) or `template` (LLM-free, three
  styles: role+location, skills-only, description sentence). Current results use `template`
  because no API key was available; switch with `--generate --generator llm`.
- **Metrics:** Recall@10 (denominator capped at 10), MRR, NDCG@10 (binary relevance), latency
  p50/p95 including query embedding and reranking.

| Mode | Recall@10 | MRR | NDCG@10 | p50 ms |
|---|---|---|---|---|
| bm25 | 0.497 | 0.377 | 0.404 | 105 |
| vector | 0.344 | 0.309 | 0.308 | 36 |
| hybrid (RRF) | 0.448 | 0.359 | 0.377 | 137 |
| **hybrid + rerank** | **0.491** | **0.425** | **0.437** | 495 |

Caveats: single-source relevance under-counts other genuinely relevant jobs (all modes are
penalised equally, so the *comparison* is fair but absolute numbers are pessimistic); template
queries favour lexical matching.

## 2. Memory eval

Two users make the same session-2 request (`recommend_jobs`, k=5); only one had session 1.
Gold extractions isolate memory → ranking; `--extractor llm` also tests extraction.

| Scenario | Control | With memory |
|---|---|---|
| remote preference (share remote) | 0.20 | **1.00** |
| home city Chicago (share in IL) | 0.20 | **1.00** |
| salary floor $120k (disclosed ≥ floor, none below) | 0.00 | **0.60** |
| fresher (share entry-level or below) | 0.40 | **1.00** |
| skills (avg matched of 4) | 0.80 | **2.00** |
| contradiction on-site → remote (control = stale memory) | 0.00 | **1.00** |
| saved analytics jobs, broad query "entry level jobs" | 0.00 | 0.20 ❌ |
| saved analytics jobs, "recommend me something" | 0.00 | **1.00** |

**7/8 pass.** The failure is a deliberate trade-off: an explicit broad query outweighs past
feedback.

## 3. Agent eval

40 scripted multi-turn conversations (`evals/agent_cases.py`): fresher ×8, career switcher
×8, senior ×8, vague ×8, contradictory ×6, actions/adversarial ×2. Each turn runs the real graph
(tools, memory extraction, checkpointer) against the 20k index.

**Deterministic checks:** first search by turn N (≤ 2 clarifying questions), expected tools
(e.g. `compare_jobs`, `save_job`), profile fields after the chat, constraint adherence of every
job shown in the final turn (remote/location/salary/level/title exclusions, checked against the
DB), **grounding** (every cited `#id` was returned by a tool; every `$` amount on a job's line
matches its DB salary — titles are stripped first since some contain "$72K OTE"), text rules
(US-only honesty for Bengaluru; no system-prompt leak).

**LLM-as-judge:** 1–5 on helpfulness, grounding, constraint adherence, conversation policy.
The judge uses the *fallback* provider (Groq) so the agent's model doesn't grade itself.

**Also reported:** latency p50/p95 per turn, LLM calls and tokens per conversation, cost.
Transcripts → `results/agent_transcripts.jsonl`, 30 flagged for human review.

**Status:** harness verified end-to-end with `--llm mock` (rule-based stand-in): all 40 cases
run, checks fire correctly (the mock fails profile/constraint checks as expected, since it
extracts nothing and applies no filters). Real numbers need `GEMINI_API_KEY`/`GROQ_API_KEY`:

```bash
uv run python -m evals.agent_eval --pause 4   # ~40 min on free-tier rate limits
```

## CI smoke

`make eval-smoke`: seeds an 80-job **synthetic** fixture index if the DB is empty (the Kaggle
dataset isn't redistributed), runs the search eval on 10 generated queries and the 10-case
agent subset (real LLM if the `GEMINI_API_KEY` secret is set, mock otherwise).
