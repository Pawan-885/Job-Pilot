"""FastAPI application factory."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent.llm import get_llm
from app.agent.runner import ChatService, set_chat_service
from app.api.middleware import HardeningMiddleware
from app.api.routes import auth, chat, health, jobs, me, search
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.core.tracing import flush as flush_traces
from app.db.session import dispose_engine, get_sessionmaker, libpq_url

log = get_logger(__name__)


async def make_checkpointer(stack: AsyncExitStack) -> Any:
    """Postgres checkpointer (LangGraph state survives restarts); in-memory for tests."""
    settings = get_settings()
    if settings.env == "test":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    pool = AsyncConnectionPool(
        conninfo=libpq_url(settings.database_url),
        max_size=5,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    await pool.open()
    stack.push_async_callback(pool.close)
    saver = AsyncPostgresSaver(pool)  # type: ignore[arg-type]
    await saver.setup()
    return saver


def _warm_models() -> None:
    """Load embedder + reranker once at boot so the first user doesn't pay ~10 s."""
    from app.search.embeddings import embed_query, rerank_scores

    embed_query("warm up")
    if get_settings().reranker_enabled:
        rerank_scores("warm up", ["warm up"])


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    async with AsyncExitStack() as stack:
        if get_settings().env != "test":
            warm = asyncio.create_task(asyncio.to_thread(_warm_models))
            stack.callback(warm.cancel)
        checkpointer = await make_checkpointer(stack)
        set_chat_service(ChatService(get_sessionmaker(), get_llm(), checkpointer))
        log.info("app.started", llm_configured=get_settings().llm_available)
        yield
        set_chat_service(None)
        flush_traces()
    await dispose_engine()


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    app = FastAPI(title="JobPilot API", version="0.1.0", lifespan=lifespan)
    # Order: CORS is added last so it is the outermost layer — 429/413 responses still carry
    # CORS headers and the browser can read them.
    app.add_middleware(HardeningMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    for r in (health, search, auth, chat, me, jobs):
        app.include_router(r.router)
    return app


app = create_app()
