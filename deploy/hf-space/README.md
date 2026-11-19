---
title: JobPilot API
emoji: 🧭
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
---

JobPilot API (FastAPI + LangGraph). Copy this README to the root of the Space repo together with
the project's `Dockerfile`, `pyproject.toml`, `uv.lock`, `.python-version` and `backend/`.
Set secrets in the Space settings: `DATABASE_URL`, `GEMINI_API_KEY`, `GROQ_API_KEY`,
`JWT_SECRET`, `FRONTEND_URL`, `CORS_ORIGINS`, optional `LANGFUSE_*`.
