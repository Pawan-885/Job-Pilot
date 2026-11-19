"""Long-term memory facts: add (with dedupe + superseding), list, and semantic recall."""

from __future__ import annotations

import asyncio
import uuid
from typing import Literal

from pgvector.sqlalchemy import Vector
from pydantic import BaseModel
from sqlalchemy import bindparam, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.memory.profile import ensure_user
from app.models.orm import UserMemory

FactCategory = Literal[
    "location", "remote", "salary", "role", "skill", "experience", "preference", "dislike", "other"
]
# Near-duplicate threshold on bge-small cosine similarity: "wants remote work" vs
# "prefers remote jobs" ≈ 0.9. Above this we keep the old fact instead of adding a copy.
DUPLICATE_SIMILARITY = 0.92


class MemoryFact(BaseModel):
    id: int
    fact: str
    category: str | None
    confidence: float
    created_at: str


async def _embed(fact: str) -> list[float] | None:
    try:
        from app.search.embeddings import embed_documents

        vec = await asyncio.to_thread(embed_documents, [fact])
        return [float(x) for x in vec[0]]
    except Exception:  # pragma: no cover - model unavailable → memory still works, no recall
        return None


async def active_facts(
    session: AsyncSession, user_id: uuid.UUID, limit: int = 50
) -> list[MemoryFact]:
    rows = (
        await session.execute(
            select(UserMemory)
            .where(UserMemory.user_id == user_id, UserMemory.superseded_by.is_(None))
            .order_by(UserMemory.created_at.desc(), UserMemory.id.desc())
            .limit(limit)
        )
    ).scalars()
    return [
        MemoryFact(
            id=r.id,
            fact=r.fact,
            category=r.category,
            confidence=r.confidence,
            created_at=r.created_at.isoformat(),
        )
        for r in rows
    ]


async def add_fact(
    session: AsyncSession,
    user_id: uuid.UUID,
    fact: str,
    category: str | None = "other",
    confidence: float = 0.8,
    supersedes: list[int] | None = None,
    source_message_id: int | None = None,
) -> tuple[MemoryFact | None, list[int]]:
    """Insert a fact. Returns (new fact or None if it was a near-duplicate, superseded ids)."""
    await ensure_user(session, user_id)
    fact = fact.strip()[:500]
    vec = await _embed(fact)
    if vec is not None:
        dup = (
            await session.execute(
                text(
                    """SELECT id, 1 - (embedding <=> :v) AS sim FROM user_memory
                       WHERE user_id = :u AND superseded_by IS NULL AND embedding IS NOT NULL
                       ORDER BY embedding <=> :v LIMIT 1"""
                ).bindparams(bindparam("v", type_=Vector(get_settings().embedding_dim))),
                {"v": vec, "u": user_id},
            )
        ).first()
        if dup is not None and dup[1] >= DUPLICATE_SIMILARITY and not supersedes:
            return None, []
    row = UserMemory(
        user_id=user_id,
        fact=fact,
        category=category,
        confidence=confidence,
        embedding=vec,
        source_message_id=source_message_id,
    )
    session.add(row)
    await session.flush()
    superseded: list[int] = []
    if supersedes:
        res = await session.execute(
            update(UserMemory)
            .where(
                UserMemory.user_id == user_id,  # scoped: can't supersede another user's facts
                UserMemory.id.in_(supersedes),
                UserMemory.superseded_by.is_(None),
                UserMemory.id != row.id,
            )
            .values(superseded_by=row.id)
            .returning(UserMemory.id)
        )
        superseded = [r[0] for r in res]
    await session.commit()
    await session.refresh(row)
    return (
        MemoryFact(
            id=row.id,
            fact=row.fact,
            category=row.category,
            confidence=row.confidence,
            created_at=row.created_at.isoformat(),
        ),
        superseded,
    )


async def recall(
    session: AsyncSession, user_id: uuid.UUID, query: str, k: int = 5
) -> list[MemoryFact]:
    from app.search.embeddings import embed_query

    try:
        vec = await asyncio.to_thread(embed_query, query)
    except Exception:  # pragma: no cover
        return (await active_facts(session, user_id))[:k]
    rows = (
        await session.execute(
            text(
                """SELECT id, fact, category, confidence, created_at FROM user_memory
                   WHERE user_id = :u AND superseded_by IS NULL
                   ORDER BY embedding <=> :v NULLS LAST LIMIT :k"""
            ).bindparams(bindparam("v", type_=Vector(get_settings().embedding_dim))),
            {"u": user_id, "v": vec, "k": k},
        )
    ).all()
    return [
        MemoryFact(id=r[0], fact=r[1], category=r[2], confidence=r[3], created_at=r[4].isoformat())
        for r in rows
    ]


async def delete_fact(session: AsyncSession, user_id: uuid.UUID, fact_id: int) -> bool:
    """User-initiated forget (from the profile panel). Hard delete: it's the user's own data."""
    # Also delete the facts it superseded (its history), recursively, so no FK dangles.
    res = await session.execute(
        text(
            """WITH RECURSIVE chain AS (
                 SELECT id FROM user_memory WHERE id = :id AND user_id = :u
                 UNION
                 SELECT m.id FROM user_memory m JOIN chain c ON m.superseded_by = c.id
               )
               DELETE FROM user_memory WHERE id IN (SELECT id FROM chain) RETURNING id"""
        ),
        {"id": fact_id, "u": user_id},
    )
    await session.commit()
    return res.first() is not None
