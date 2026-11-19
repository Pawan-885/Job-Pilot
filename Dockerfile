# JobPilot API image. CPU-only torch (Linux wheels come from the PyTorch CPU index via uv.lock),
# models baked in so a cold start doesn't download ~220 MB.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    HF_HOME=/opt/hf \
    TOKENIZERS_PARALLELISM=false \
    ENV=prod \
    LOG_JSON=true \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --extra ml --extra agent --no-install-project

RUN useradd --create-home --uid 1000 app && mkdir -p /opt/hf && chown app /opt/hf
USER app
# Bake the embedding model and reranker into the image (downloaded as `app`, so no chown -R
# layer duplicating ~220 MB).
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
ENV HF_HUB_OFFLINE=1
COPY --chown=app backend ./backend
EXPOSE 8000
# Single instance on free tiers → running migrations at boot is safe and keeps deploys one-step.
CMD ["sh", "-c", "cd backend && alembic upgrade head && cd .. && uvicorn app.api.main:app --app-dir backend --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
