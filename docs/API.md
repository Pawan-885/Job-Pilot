# JobPilot API

Base URL: `http://localhost:8000` (local). Interactive docs: `/docs` (OpenAPI).
Auth: `Authorization: Bearer <jwt>` from the magic-link flow. Public: `/health`, `/search`,
`/jobs/{id}`, `/auth/*`.

## Auth (magic link)
| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/auth/request-link` | `{email}` | `{sent, dev_link?}` — `dev_link` only when `AUTH_DEV_MODE=true` |
| POST | `/auth/verify` | `{token}` | `{access_token, user}` — token is single-use, 15 min TTL |
| GET | `/auth/me` | – | `{id, email, name}` |

## Chat (Server-Sent Events)
`POST /chat` with `{message, conversation_id?}` → `text/event-stream`. Events, in order:

| event | data | meaning |
|---|---|---|
| `conversation` | `{id}` | always first; use it for follow-up turns |
| `memory` | `{profile_changed[], profile, facts_added[], facts_superseded[]}` | extractor updated memory |
| `tool_start` | `{id, name, args}` | agent called a tool |
| `tool_end` | `{id, name, result}` | tool result (`result.jobs` → render job cards) |
| `token` | `{text}` | streamed answer text |
| `error` | `{message}` | user-safe message (LLM outage etc.) |
| `done` | `{message_id, conversation_id, latency_ms, usage, tool_calls[], final_text}` | always last |

Example:
```bash
curl -N -X POST localhost:8000/chat -H "Authorization: Bearer $JWT" \
  -H 'content-type: application/json' -d '{"message":"remote python backend jobs"}'
```

`GET /conversations` · `GET /conversations/{id}/messages` · `DELETE /conversations/{id}`

## Search
`POST /search`
```json
{"query": "python backend developer", "mode": "hybrid_rerank", "k": 10,
 "filters": {"locations": ["Austin", "CA"], "remote": "include_remote",
             "experience_levels": ["entry"], "salary_min": 80000,
             "posted_within_days": 14, "skills": ["Python"]}}
```
Modes: `bm25`, `vector`, `hybrid`, `hybrid_rerank`. Each hit has `components` (`bm25_rank`,
`vector_rank`, `vector_similarity`, `rerank_score`) and the response has `timings_ms`.

## Me
| Method | Path | Notes |
|---|---|---|
| GET | `/me/memory` | `{profile, facts[]}` — what the agent remembers |
| PATCH | `/me/profile` | partial `ProfileUpdate` (`mode: add|replace`) |
| POST | `/me/memory/facts` | `{fact}` add a fact manually |
| DELETE | `/me/memory/facts/{id}` | forget a fact (and the facts it superseded) |
| GET | `/me/saved` | saved jobs (latest state per job) |
| GET | `/me/recommendations?k=10` | personalised, with per-component `reasons` |

## Jobs
`GET /jobs/{id}` · `POST /jobs/{id}/interactions` with `{type: clicked|saved|unsaved|dismissed|applied, reason?}`

## Health
`GET /health` → `{status, db, jobs_active, llm_configured}`
