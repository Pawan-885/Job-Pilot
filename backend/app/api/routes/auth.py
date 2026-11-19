"""Magic-link login. In AUTH_DEV_MODE the link is returned in the response (no SMTP needed);
otherwise it is emailed via Resend if RESEND_API_KEY is set."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger
from app.core.security import CurrentUser, create_access_token, hash_token, new_magic_token
from app.db.session import get_session
from app.models.orm import AuthToken, User

router = APIRouter(prefix="/auth", tags=["auth"])
log = get_logger(__name__)


class LinkRequest(BaseModel):
    email: EmailStr


class LinkResponse(BaseModel):
    sent: bool
    dev_link: str | None = None


class VerifyRequest(BaseModel):
    token: str = Field(min_length=20, max_length=200)


class UserOut(BaseModel):
    id: str
    email: str
    name: str | None


class SessionOut(BaseModel):
    access_token: str
    user: UserOut


async def _send_email(to: str, link: str) -> bool:
    import os

    key = os.environ.get("RESEND_API_KEY")
    if not key:
        return False
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.post(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "from": os.environ.get("EMAIL_FROM", "JobPilot <onboarding@resend.dev>"),
                "to": [to],
                "subject": "Your JobPilot sign-in link",
                "html": f'<p><a href="{link}">Sign in to JobPilot</a> (valid 15 minutes).</p>',
            },
        )
    return r.is_success


@router.post("/request-link", response_model=LinkResponse)
async def request_link(
    req: LinkRequest, session: Annotated[AsyncSession, Depends(get_session)]
) -> LinkResponse:
    s = get_settings()
    token, digest = new_magic_token()
    session.add(
        AuthToken(
            email=req.email.lower(),
            token_hash=digest,
            expires_at=datetime.now(UTC) + timedelta(minutes=s.magic_link_ttl_minutes),
        )
    )
    await session.commit()
    link = f"{s.frontend_url}/auth/verify?token={token}"
    if s.auth_dev_mode:
        return LinkResponse(sent=False, dev_link=link)
    sent = await _send_email(req.email, link)
    if not sent:
        log.warning("auth.email_not_sent")
    # Same response whether or not the address exists: no account enumeration.
    return LinkResponse(sent=sent)


@router.post("/verify", response_model=SessionOut)
async def verify(
    req: VerifyRequest, session: Annotated[AsyncSession, Depends(get_session)]
) -> SessionOut:
    now = datetime.now(UTC)
    # Atomic single-use: the UPDATE only succeeds once, even with concurrent clicks.
    email = (
        await session.execute(
            update(AuthToken)
            .where(
                AuthToken.token_hash == hash_token(req.token),
                AuthToken.used_at.is_(None),
                AuthToken.expires_at > now,
            )
            .values(used_at=now)
            .returning(AuthToken.email)
        )
    ).scalar_one_or_none()
    if email is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Link is invalid or expired")
    user = (await session.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if user is None:
        user = User(email=email, name=email.split("@")[0])
        session.add(user)
    await session.commit()
    return SessionOut(
        access_token=create_access_token(user.id, user.email),
        user=UserOut(id=str(user.id), email=user.email, name=user.name),
    )


@router.get("/me", response_model=UserOut)
async def me(
    user_id: CurrentUser, session: Annotated[AsyncSession, Depends(get_session)]
) -> UserOut:
    user = await session.get(User, user_id)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "User no longer exists")
    return UserOut(id=str(user.id), email=user.email, name=user.name)
