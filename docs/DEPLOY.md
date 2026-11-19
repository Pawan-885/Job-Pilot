# Deploying JobPilot (free tiers)

No deploy tokens were available during the build, so everything is prepared and these steps
are manual (~30 minutes). Architecture: **Neon** (Postgres + pgvector) ← **API container**
(Hugging Face Spaces, free; or Render) ← **Vercel** (Next.js).

> **Memory budget.** Measured in the container: the API uses **~600 MB** warm (torch + bge-small
> embedder + MiniLM reranker). Render's free plan (512 MB) will run out of memory, so the
> recommended free host is **Hugging Face Spaces (Docker, CPU basic: 2 vCPU, 16 GB RAM)**.
> Render's smallest paid plan works with the included `render.yaml`.

## 0. Prerequisites
- Accounts: Neon, Vercel, Hugging Face (or Render), GitHub.
- `brew install gh` → `gh auth login`.
- An LLM key: Gemini (https://aistudio.google.com/apikey) and/or Groq (https://console.groq.com/keys).

## 1. GitHub
```bash
gh repo create jobpilot --public --source=. --remote=origin --push
```
Optional: add `GEMINI_API_KEY` / `GROQ_API_KEY` as repository secrets so CI's eval smoke uses
the real LLM (otherwise it runs the mock harness check).

## 2. Database — Neon
1. Create a project (Postgres 16). Copy the connection string, e.g.
   `postgresql://USER:PASS@ep-xxx.region.aws.neon.tech/neondb?sslmode=require`.
2. Seed it from your local index (copies rows **and embeddings**, no re-embedding; 20k jobs
   ≈ 270 MB, within Neon's 0.5 GB free storage):
   ```bash
   PROD_DATABASE_URL='postgresql://USER:PASS@HOST/neondb?sslmode=require' scripts/seed_prod.sh
   ```
   The script runs Alembic against Neon (which creates the `vector` extension), dumps the local
   `jobs` table and loads it.
3. The API's `DATABASE_URL` is the same string with the async driver:
   `postgresql+asyncpg://USER:PASS@HOST/neondb?sslmode=require` (the app translates `sslmode`
   for asyncpg).

## 3. API — Hugging Face Spaces (free, recommended)
1. New Space → SDK **Docker** → blank. Clone it.
2. Copy into the Space repo: `Dockerfile`, `pyproject.toml`, `uv.lock`, `.python-version`,
   `backend/`, and `deploy/hf-space/README.md` as `README.md` (it sets `app_port: 8000`).
3. Space → Settings → **Secrets**:

   | Secret | Value |
   |---|---|
   | `DATABASE_URL` | `postgresql+asyncpg://…?sslmode=require` |
   | `GEMINI_API_KEY`, `GROQ_API_KEY` | your keys |
   | `JWT_SECRET` | `python -c "import secrets; print(secrets.token_urlsafe(48))"` |
   | `FRONTEND_URL` | `https://<your-app>.vercel.app` |
   | `CORS_ORIGINS` | `["https://<your-app>.vercel.app"]` |
   | `AUTH_DEV_MODE` | `true` (sign-in link shown on screen; see note below) |
   | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | optional tracing |

4. Push. The build takes ~5 min (image ≈ 2.8 GB with models baked in). Check
   `https://<user>-<space>.hf.space/health` → `{"status":"ok","db":true,…}`.

### Alternative: Render
`render.yaml` is a Blueprint: Render → New → Blueprint → pick the repo. Set the `sync: false`
env vars in the dashboard. Change `plan: free` to the smallest paid plan, or set
`RERANKER_ENABLED=false` (−~90 MB, lower search quality, still tight on 512 MB).

## 4. Frontend — Vercel
```bash
cd frontend && npx vercel link        # root directory: frontend
npx vercel env add NEXT_PUBLIC_API_URL production   # https://<user>-<space>.hf.space
npx vercel --prod
```
Then update the API's `FRONTEND_URL` / `CORS_ORIGINS` to the final Vercel URL.

## 5. Smoke-test the live deployment
```bash
API=https://<user>-<space>.hf.space
curl -s $API/health
curl -s -X POST $API/search -H 'content-type: application/json' \
  -d '{"query":"remote python backend","k":3}' | python -m json.tool | head -30
```
Then open the Vercel URL → sign in → "Find remote backend jobs with Python".

## Notes & trade-offs
- **Auth in demo mode.** With `AUTH_DEV_MODE=true` the magic link is returned on screen, so
  anyone can sign in as any email. That's fine for a portfolio demo with no personal data, and it
  avoids an email provider. For real users: set `AUTH_DEV_MODE=false` and `RESEND_API_KEY`
  (Resend free tier: 100 emails/day); the API then emails the link and never reveals it.
- **Cold starts.** Free Spaces sleep after inactivity; the first request wakes the container
  (~30–60 s), then models warm up in a background thread.
- **Migrations** run at container start (`alembic upgrade head`) — safe with one instance.
- **Secrets** live only in host secret stores; `.env` is git-ignored and never baked into the
  image (`.dockerignore`).
