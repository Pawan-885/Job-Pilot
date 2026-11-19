"""Async SQLAlchemy engine + session factory."""

from __future__ import annotations

import ssl
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings

_engine: AsyncEngine | None = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None


def _asyncpg_url_and_args(url: str) -> tuple[str, dict[str, Any]]:
    """asyncpg rejects libpq's `sslmode=` query param (used by Neon/Supabase URLs).

    Strip it and translate to an SSL context instead.
    """
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query))
    connect_args: dict[str, Any] = {}
    sslmode = query.pop("sslmode", None)
    query.pop("channel_binding", None)
    if sslmode in {"require", "verify-ca", "verify-full"}:
        connect_args["ssl"] = ssl.create_default_context()
    return urlunsplit(parts._replace(query=urlencode(query))), connect_args


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        settings = get_settings()
        url, connect_args = _asyncpg_url_and_args(settings.database_url)
        _engine = create_async_engine(
            url,
            pool_size=settings.db_pool_size,
            pool_pre_ping=True,
            connect_args=connect_args,
        )
    return _engine


def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    global _sessionmaker
    if _sessionmaker is None:
        _sessionmaker = async_sessionmaker(get_engine(), expire_on_commit=False)
    return _sessionmaker


async def get_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency: one session per request."""
    async with get_sessionmaker()() as session:
        yield session


async def dispose_engine() -> None:
    global _engine, _sessionmaker
    if _engine is not None:
        await _engine.dispose()
    _engine, _sessionmaker = None, None


def libpq_url(sqlalchemy_url: str) -> str:
    """postgresql+asyncpg://… → postgresql://… (libpq form, keeps ?sslmode=)."""
    return sqlalchemy_url.replace("+asyncpg", "").replace("+psycopg", "")
