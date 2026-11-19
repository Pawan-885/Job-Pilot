"""Cross-cutting HTTP concerns: request ids + access logs, body-size cap, rate limiting,
and a JSON error handler that never leaks stack traces."""

from __future__ import annotations

import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Protocol

import structlog
from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from app.core.config import get_settings
from app.core.logging import get_logger
from app.core.security import decode_access_token

log = get_logger("http")
MAX_BODY_BYTES = 64 * 1024  # a chat message is ≤ 4k chars; nothing legit needs more


class RateLimiter(Protocol):
    def hit(self, key: str, limit: int, window_s: float = 60.0) -> float | None:
        """Record a request. Returns None if allowed, else seconds until a slot frees up."""


class InMemoryRateLimiter:
    """Sliding-window log per key. Fine for one API instance (the free-tier deploy). For several
    instances, swap in a Redis implementation of the same `RateLimiter` protocol."""

    def __init__(self, max_keys: int = 50_000) -> None:
        self._hits: dict[str, deque[float]] = {}
        self._max_keys = max_keys

    def hit(self, key: str, limit: int, window_s: float = 60.0) -> float | None:
        now = time.monotonic()
        q = self._hits.get(key)
        if q is None:
            if len(self._hits) >= self._max_keys:  # crude memory bound under a key flood
                self._hits.clear()
            q = self._hits[key] = deque()
        while q and now - q[0] >= window_s:
            q.popleft()
        if len(q) >= limit:
            return window_s - (now - q[0])
        q.append(now)
        return None


def _client_key(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        try:
            return f"user:{decode_access_token(auth[7:])}"
        except Exception:
            pass
    fwd = request.headers.get("x-forwarded-for")  # Render/Fly put the client IP here
    ip = fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")
    return f"ip:{ip}"


class HardeningMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: ASGIApp, limiter: RateLimiter | None = None) -> None:
        super().__init__(app)
        self.limiter = limiter or InMemoryRateLimiter()

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        structlog.contextvars.bind_contextvars(request_id=rid)
        t0 = time.perf_counter()
        try:
            length = int(request.headers.get("content-length") or 0)
            if length > MAX_BODY_BYTES:
                return self._json(413, "Request body too large", rid)
            if request.method != "OPTIONS" and request.url.path not in ("/health",):
                s = get_settings()
                is_chat = request.url.path == "/chat"
                limit = s.rate_limit_chat_per_minute if is_chat else s.rate_limit_default_per_minute
                bucket = f"{'chat' if is_chat else 'api'}:{_client_key(request)}"
                retry = self.limiter.hit(bucket, limit)
                if retry is not None:
                    resp = self._json(429, "Too many requests — please slow down.", rid)
                    resp.headers["Retry-After"] = str(max(1, int(retry) + 1))
                    return resp
            response = await call_next(request)
        except Exception:
            log.exception("http.unhandled", path=request.url.path)
            response = self._json(500, "Internal error", rid)
        finally:
            structlog.contextvars.unbind_contextvars("request_id")
        response.headers["X-Request-ID"] = rid
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        log.info(
            "http.request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            ms=int((time.perf_counter() - t0) * 1000),
            request_id=rid,
        )
        return response

    @staticmethod
    def _json(status: int, detail: str, rid: str) -> JSONResponse:
        return JSONResponse({"detail": detail, "request_id": rid}, status_code=status)
