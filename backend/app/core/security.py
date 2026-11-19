"""Auth primitives: magic-link tokens + JWT sessions. No passwords anywhere.

* Magic link: 32 random bytes (`secrets.token_urlsafe`), only its SHA-256 is stored, single use,
  15-minute TTL. SHA-256 (not bcrypt) is right here: the token has 256 bits of entropy, so
  brute-forcing the hash is infeasible and a slow hash would add nothing.
* Session: HS256 JWT via PyJWT (a vetted library; no hand-rolled crypto), 7-day expiry.
"""

from __future__ import annotations

import hashlib
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import get_settings

ALGORITHM = "HS256"
_bearer = HTTPBearer(auto_error=False)


def new_magic_token() -> tuple[str, str]:
    """Return (token for the link, sha256 hex to store)."""
    token = secrets.token_urlsafe(32)
    return token, hash_token(token)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_access_token(user_id: uuid.UUID, email: str) -> str:
    s = get_settings()
    now = datetime.now(UTC)
    payload = {
        "sub": str(user_id),
        "email": email,
        "iat": now,
        "exp": now + timedelta(hours=s.jwt_ttl_hours),
    }
    return jwt.encode(payload, s.jwt_secret.get_secret_value(), algorithm=ALGORITHM)


def decode_access_token(token: str) -> uuid.UUID:
    s = get_settings()
    try:
        payload = jwt.decode(token, s.jwt_secret.get_secret_value(), algorithms=[ALGORITHM])
        return uuid.UUID(payload["sub"])
    except (jwt.PyJWTError, KeyError, ValueError) as e:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired session") from e


async def current_user_id(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> uuid.UUID:
    if creds is None or creds.scheme.lower() != "bearer":
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not signed in")
    return decode_access_token(creds.credentials)


CurrentUser = Annotated[uuid.UUID, Depends(current_user_id)]
