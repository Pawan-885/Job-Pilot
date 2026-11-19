"""Runs one chat turn through the graph, streams events, and persists messages.

Event protocol (also documented in docs/API.md):
  conversation {id}                      first event of every turn
  memory       {profile_changed, profile, facts_added, facts_superseded}
  tool_start   {id, name, args}
  tool_end     {id, name, result}
  token        {text}
  done         {message_id, latency_ms, usage}
  error        {message}
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.graph import AgentContext, build_graph
from app.agent.llm import ChatLLM, LLMUnavailableError
from app.core.logging import get_logger
from app.core.tracing import trace_turn
from app.memory.profile import ensure_user
from app.models.orm import Conversation, Message

log = get_logger(__name__)


class ConversationNotFoundError(LookupError):
    pass


class ChatService:
    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        llm: ChatLLM,
        checkpointer: Any = None,
        extractor_llm: ChatLLM | None = None,
    ) -> None:
        self.sessionmaker = sessionmaker
        self.llm = llm
        self.extractor_llm = extractor_llm
        self.graph = build_graph(checkpointer)

    async def _open_conversation(
        self, user_id: uuid.UUID, conversation_id: uuid.UUID | None, first_text: str
    ) -> uuid.UUID:
        async with self.sessionmaker() as s:
            await ensure_user(s, user_id)
            if conversation_id is not None:
                conv = (
                    await s.execute(
                        select(Conversation).where(
                            Conversation.id == conversation_id, Conversation.user_id == user_id
                        )
                    )
                ).scalar_one_or_none()
                if conv is None:
                    raise ConversationNotFoundError(str(conversation_id))
                return conv.id
            conv = Conversation(user_id=user_id, title=first_text.strip()[:80] or "New chat")
            s.add(conv)
            await s.commit()
            return conv.id

    async def _save(self, conversation_id: uuid.UUID, rows: list[Message]) -> list[int]:
        async with self.sessionmaker() as s:
            for r in rows:
                r.conversation_id = conversation_id
            s.add_all(rows)
            conv = await s.get(Conversation, conversation_id)
            if conv is not None:
                conv.updated_at = func.now()
            await s.commit()
            return [r.id for r in rows]

    async def stream_turn(
        self, user_id: uuid.UUID, conversation_id: uuid.UUID | None, text: str
    ) -> AsyncIterator[dict[str, Any]]:
        t0 = time.perf_counter()
        conv_id = await self._open_conversation(user_id, conversation_id, text)
        yield {"type": "conversation", "id": str(conv_id)}
        [user_msg_id] = await self._save(conv_id, [Message(role="user", content=text)])

        ctx = AgentContext(
            user_id=user_id,
            conversation_id=conv_id,
            sessionmaker=self.sessionmaker,
            llm=self.llm,
            extractor_llm=self.extractor_llm,
            source_message_id=user_msg_id,
        )
        config = {"configurable": {"thread_id": str(conv_id)}}
        new_messages: list[dict[str, Any]] = []
        error: str | None = None
        with trace_turn(str(user_id), str(conv_id), text) as turn_span:
            try:
                async for mode, chunk in self.graph.astream(
                    {"messages": [{"role": "user", "content": text}]},
                    config,
                    context=ctx,
                    stream_mode=["custom", "updates"],
                ):
                    if mode == "custom":
                        yield chunk
                    elif mode == "updates":
                        for node_update in chunk.values():
                            if isinstance(node_update, dict):
                                new_messages.extend(node_update.get("messages", []))
            except LLMUnavailableError as e:
                error = str(e)
            except Exception:
                log.exception("chat.turn_failed", conversation=str(conv_id))
                error = "Something went wrong on our side. Please try again."
            final = next(
                (
                    m["content"]
                    for m in reversed(new_messages)
                    if m.get("role") == "assistant" and m.get("content")
                ),
                "",
            )
            turn_span.update(output=final or error)

        latency_ms = int((time.perf_counter() - t0) * 1000)
        usage = {
            "llm_calls": len(ctx.usage),
            "prompt_tokens": sum(u["prompt_tokens"] for u in ctx.usage),
            "completion_tokens": sum(u["completion_tokens"] for u in ctx.usage),
            "cost_usd": round(sum(u["cost_usd"] for u in ctx.usage), 6),
            "calls": ctx.usage,
        }
        rows = [
            Message(
                role=m["role"],
                content=m.get("content") or "",
                tool_calls=m.get("tool_calls")
                or (
                    [{"tool_call_id": m.get("tool_call_id"), "name": m.get("name")}]
                    if m["role"] == "tool"
                    else None
                ),
            )
            for m in new_messages
            if m.get("role") in ("assistant", "tool")
        ]
        if error:
            rows.append(Message(role="assistant", content=error))
        if rows:
            rows[-1].token_usage = usage
            rows[-1].latency_ms = latency_ms
        ids = await self._save(conv_id, rows) if rows else []
        if error:
            yield {"type": "error", "message": error}
        yield {
            "type": "done",
            "message_id": ids[-1] if ids else None,
            "conversation_id": str(conv_id),
            "latency_ms": latency_ms,
            "usage": {k: v for k, v in usage.items() if k != "calls"},
            "tool_calls": [
                tc["function"]["name"] for m in new_messages for tc in (m.get("tool_calls") or [])
            ],
            "final_text": final,
        }

    async def run_turn(
        self, user_id: uuid.UUID, conversation_id: uuid.UUID | None, text: str
    ) -> list[dict[str, Any]]:
        """Non-streaming helper (evals, tests): returns every event of the turn."""
        return [e async for e in self.stream_turn(user_id, conversation_id, text)]


_service: ChatService | None = None


def set_chat_service(svc: ChatService | None) -> None:
    global _service
    _service = svc


def get_chat_service() -> ChatService:
    if _service is None:
        raise RuntimeError("ChatService not initialised (app lifespan not run)")
    return _service
