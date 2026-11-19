"""Streaming chat (SSE) + conversation history."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sse_starlette.sse import EventSourceResponse

from app.agent.runner import ConversationNotFoundError, get_chat_service
from app.core.security import CurrentUser
from app.db.session import get_session
from app.models.orm import Conversation, Message

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: uuid.UUID | None = None


@router.post("/chat")
async def chat(req: ChatRequest, user_id: CurrentUser) -> EventSourceResponse:
    svc = get_chat_service()
    stream = svc.stream_turn(user_id, req.conversation_id, req.message.strip())
    # Pull the first event eagerly so an unknown conversation id is a clean 404, not a
    # half-open stream.
    try:
        first = await anext(stream)
    except ConversationNotFoundError as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found") from e

    async def events() -> AsyncIterator[dict[str, str]]:
        yield {"event": first["type"], "data": json.dumps(first, default=str)}
        async for ev in stream:
            yield {"event": ev["type"], "data": json.dumps(ev, default=str)}

    return EventSourceResponse(events(), ping=15)


class ConversationOut(BaseModel):
    id: uuid.UUID
    title: str | None
    updated_at: datetime


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    tool_calls: Any = None
    created_at: datetime


@router.get("/conversations", response_model=list[ConversationOut])
async def list_conversations(
    user_id: CurrentUser, session: Annotated[AsyncSession, Depends(get_session)]
) -> list[ConversationOut]:
    rows = (
        await session.execute(
            select(Conversation)
            .where(Conversation.user_id == user_id)
            .order_by(Conversation.updated_at.desc())
            .limit(50)
        )
    ).scalars()
    return [ConversationOut(id=c.id, title=c.title, updated_at=c.updated_at) for c in rows]


async def _own_conversation(session: AsyncSession, user_id: uuid.UUID, cid: uuid.UUID) -> None:
    conv = await session.get(Conversation, cid)
    if conv is None or conv.user_id != user_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")


@router.get("/conversations/{cid}/messages", response_model=list[MessageOut])
async def conversation_messages(
    cid: uuid.UUID, user_id: CurrentUser, session: Annotated[AsyncSession, Depends(get_session)]
) -> list[MessageOut]:
    await _own_conversation(session, user_id, cid)
    rows = (
        await session.execute(
            select(Message).where(Message.conversation_id == cid).order_by(Message.id)
        )
    ).scalars()
    return [
        MessageOut(
            id=m.id,
            role=m.role,
            content=m.content,
            tool_calls=m.tool_calls,
            created_at=m.created_at,
        )
        for m in rows
    ]


@router.delete("/conversations/{cid}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    cid: uuid.UUID, user_id: CurrentUser, session: Annotated[AsyncSession, Depends(get_session)]
) -> None:
    await _own_conversation(session, user_id, cid)
    await session.execute(delete(Conversation).where(Conversation.id == cid))
    await session.commit()
