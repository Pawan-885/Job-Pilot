"""Langfuse tracing with a no-op fallback (keys optional; tracing must never break a request).

One trace per chat turn:  turn (agent) → llm.* (generation) / tool.* (tool) observations.
user_id / session_id(=conversation id) are propagated to every child observation.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger

log = get_logger(__name__)


class _NoOp:
    def update(self, **_: Any) -> _NoOp:
        return self


@lru_cache(maxsize=1)
def _client() -> Any | None:
    s = get_settings()
    if not (s.langfuse_public_key and s.langfuse_secret_key) or s.env == "test":
        return None
    try:
        from langfuse import Langfuse

        return Langfuse(
            public_key=s.langfuse_public_key.get_secret_value(),
            secret_key=s.langfuse_secret_key.get_secret_value(),
            host=s.langfuse_host,
            environment=s.env,
        )
    except Exception:  # pragma: no cover
        log.exception("tracing.init_failed")
        return None


def tracing_enabled() -> bool:
    return _client() is not None


@contextmanager
def observe(name: str, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
    client = _client()
    if client is None:
        yield _NoOp()
        return
    with client.start_as_current_observation(name=name, as_type=as_type, **kwargs) as obs:
        yield obs


@contextmanager
def trace_turn(user_id: str, session_id: str, input_text: str) -> Iterator[Any]:
    client = _client()
    if client is None:
        yield _NoOp()
        return
    from langfuse import propagate_attributes

    with (
        client.start_as_current_observation(
            name="chat_turn", as_type="agent", input=input_text
        ) as obs,
        propagate_attributes(user_id=user_id, session_id=session_id),
    ):
        yield obs


def flush() -> None:
    client = _client()
    if client is not None:
        client.flush()
