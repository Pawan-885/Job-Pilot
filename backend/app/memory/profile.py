"""User profile repository (the structured half of memory)."""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.skills import normalize_skill
from app.models.orm import User, UserProfile

RemotePref = Literal["remote", "hybrid", "onsite", "any"]


class Profile(BaseModel):
    target_roles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    remote_pref: RemotePref | None = None
    experience_years: float | None = None
    salary_min: int | None = None
    salary_currency: str | None = None

    def is_empty(self) -> bool:
        return not (
            self.target_roles
            or self.skills
            or self.locations
            or self.remote_pref
            or self.experience_years is not None
            or self.salary_min is not None
        )

    def describe(self) -> str:
        parts = []
        if self.target_roles:
            parts.append(f"target roles: {', '.join(self.target_roles)}")
        if self.skills:
            parts.append(f"skills: {', '.join(self.skills)}")
        if self.locations:
            parts.append(f"locations: {', '.join(self.locations)}")
        if self.remote_pref:
            parts.append(f"remote preference: {self.remote_pref}")
        if self.experience_years is not None:
            parts.append(f"experience: {self.experience_years:g} years")
        if self.salary_min is not None:
            parts.append(
                f"minimum salary: {self.salary_min:,} {self.salary_currency or 'USD'}/year"
            )
        return "; ".join(parts) or "(empty)"


class ProfileUpdate(BaseModel):
    """Partial update. List fields: `mode='add'` merges, `mode='replace'` overwrites."""

    target_roles: list[str] | None = Field(default=None, max_length=10)
    skills: list[str] | None = Field(default=None, max_length=40)
    locations: list[str] | None = Field(default=None, max_length=10)
    remote_pref: RemotePref | None = None
    experience_years: float | None = Field(default=None, ge=0, le=60)
    salary_min: int | None = Field(default=None, ge=0, le=5_000_000)
    salary_currency: str | None = Field(default=None, max_length=8)
    mode: Literal["add", "replace"] = "add"


def _merge(old: list[str], new: list[str], mode: str) -> list[str]:
    base = [] if mode == "replace" else list(old)
    lower = {x.lower() for x in base}
    for item in new:
        item = item.strip()
        if item and item.lower() not in lower:
            base.append(item)
            lower.add(item.lower())
    return base


async def ensure_user(session: AsyncSession, user_id: uuid.UUID, email: str | None = None) -> User:
    user = await session.get(User, user_id)
    if user is None:
        user = User(id=user_id, email=email or f"{user_id}@guest.jobpilot.local")
        session.add(user)
        await session.flush()
    return user


async def get_profile(session: AsyncSession, user_id: uuid.UUID) -> Profile:
    row = await session.get(UserProfile, user_id)
    if row is None:
        return Profile()
    return Profile(
        target_roles=list(row.target_roles or []),
        skills=list(row.skills or []),
        locations=list(row.locations or []),
        remote_pref=row.remote_pref,
        experience_years=row.experience_years,
        salary_min=row.salary_min,
        salary_currency=row.salary_currency,
    )


async def update_profile(
    session: AsyncSession, user_id: uuid.UUID, upd: ProfileUpdate
) -> tuple[Profile, list[str]]:
    """Apply a partial update. Returns (new profile, list of changed field names)."""
    await ensure_user(session, user_id)
    row = (
        await session.execute(select(UserProfile).where(UserProfile.user_id == user_id))
    ).scalar_one_or_none()
    if row is None:
        row = UserProfile(user_id=user_id, target_roles=[], skills=[], locations=[])
        session.add(row)
    changed: list[str] = []
    if upd.target_roles is not None:
        new = _merge(row.target_roles or [], upd.target_roles, upd.mode)
        if new != (row.target_roles or []):
            row.target_roles = new
            changed.append("target_roles")
    if upd.skills is not None:
        new = _merge(row.skills or [], [normalize_skill(s) for s in upd.skills], upd.mode)
        if new != (row.skills or []):
            row.skills = new
            changed.append("skills")
    if upd.locations is not None:
        new = _merge(row.locations or [], upd.locations, upd.mode)
        if new != (row.locations or []):
            row.locations = new
            changed.append("locations")
    for name in ("remote_pref", "experience_years", "salary_min", "salary_currency"):
        val = getattr(upd, name)
        if val is not None and getattr(row, name) != val:
            setattr(row, name, val)
            changed.append(name)
    await session.commit()
    return await get_profile(session, user_id), changed
