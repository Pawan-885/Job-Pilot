"""The LangGraph agent.

    START → extract_memory → prepare → agent ⇄ tools → END

* extract_memory — lightweight LLM pass over the new user message: proposes profile updates and
  long-term facts (with superseding). Runs first so this very turn sees the fresh profile.
* prepare       — loads profile + active facts; folds old turns into a rolling summary when the
  conversation gets long (context-window management).
* agent         — LLM with tools; streams tokens to the client through LangGraph's custom stream.
* tools         — executes tool calls; emits tool_start/tool_end events (the UI renders job cards).

State lives in a LangGraph checkpointer keyed by conversation id (Postgres in prod, memory in
tests), so each turn only sends the new user message.
"""

from __future__ import annotations

import json
import operator
import uuid
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Checkpointer
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.llm import ChatLLM, LLMResponse, Message
from app.agent.prompts import SUMMARY_PROMPT, build_system_message
from app.core.config import get_settings
from app.core.logging import get_logger
from app.core.tracing import observe
from app.tools.registry import ToolContext, all_tools, execute_tool

log = get_logger(__name__)
MAX_TOOL_ROUNDS = 5


class AgentState(TypedDict, total=False):
    messages: Annotated[list[Message], operator.add]
    summary: str
    summarized_count: int
    rounds: int  # tool rounds in the current turn
    system: str  # system message for the current turn


@dataclass
class AgentContext:
    user_id: uuid.UUID
    conversation_id: uuid.UUID
    sessionmaker: async_sessionmaker[AsyncSession]
    llm: ChatLLM
    extractor_llm: ChatLLM | None = None
    source_message_id: int | None = None
    tool_ctx: ToolContext | None = None
    usage: list[dict[str, Any]] = field(default_factory=list)  # per-turn LLM usage

    def tools(self) -> ToolContext:
        if self.tool_ctx is None:
            self.tool_ctx = ToolContext(self.user_id, self.conversation_id, self.sessionmaker)
        return self.tool_ctx


def _emit(runtime: Runtime[AgentContext], event: dict[str, Any]) -> None:
    runtime.stream_writer(event)


# ---------- nodes ----------


async def extract_memory(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    from app.memory.extractor import run_extraction

    ctx = runtime.context
    msgs = state.get("messages", [])
    if not msgs or msgs[-1].get("role") != "user":
        return {}
    prev_assistant = next(
        (
            m["content"]
            for m in reversed(msgs[:-1])
            if m.get("role") == "assistant" and m.get("content")
        ),
        "",
    )
    try:
        changes = await run_extraction(
            ctx.sessionmaker,
            ctx.extractor_llm or ctx.llm,
            ctx.user_id,
            msgs[-1]["content"],
            prev_assistant,
            ctx.source_message_id,
        )
        if changes.usage:
            ctx.usage.append(changes.usage)
    except Exception as e:  # memory must never break the chat
        log.warning("memory.extract_failed", error=type(e).__name__)
        return {}
    if changes.any():
        _emit(runtime, {"type": "memory", **changes.model_dump()})
    return {}


async def prepare(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    from app.memory.profile import get_profile
    from app.memory.store import active_facts

    ctx = runtime.context
    settings = get_settings()
    async with ctx.sessionmaker() as s:
        profile = await get_profile(s, ctx.user_id)
        facts = await active_facts(s, ctx.user_id)

    update: AgentState = {"rounds": 0}
    summary = state.get("summary", "")
    done = state.get("summarized_count", 0)
    msgs = state.get("messages", [])
    pending = msgs[done:]
    if len(pending) > settings.max_history_messages:
        # Fold everything except the most recent ~half into the summary, cutting at a user
        # message so we never orphan a tool result from its tool call.
        keep_from = len(pending) - settings.max_history_messages // 2
        while keep_from < len(pending) and pending[keep_from].get("role") != "user":
            keep_from += 1
        if 0 < keep_from < len(pending):
            transcript = "\n".join(_render(m) for m in pending[:keep_from])
            try:
                resp = await ctx.llm.complete(
                    [
                        {
                            "role": "user",
                            "content": SUMMARY_PROMPT.format(
                                previous=summary, transcript=transcript
                            ),
                        }
                    ],
                    name="summarize",
                )
                summary = resp.content.strip()
                update["summary"] = summary
                update["summarized_count"] = done + keep_from
                ctx.usage.append(_usage(resp, "summarize"))
            except Exception as e:
                log.warning("summary.failed", error=type(e).__name__)
    update["system"] = build_system_message(
        profile.describe(), [f.fact for f in facts], summary or None
    )
    return update


def _render(m: Message) -> str:
    role = m.get("role", "?")
    if role == "tool":
        return f"[tool {m.get('name', '')} result: {str(m.get('content', ''))[:300]}]"
    if m.get("tool_calls"):
        calls = ", ".join(tc["function"]["name"] for tc in m["tool_calls"])
        return f"assistant called tools: {calls}"
    return f"{role}: {m.get('content', '')}"


def _usage(resp: LLMResponse, name: str) -> dict[str, Any]:
    return {
        "name": name,
        "model": resp.model,
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "cost_usd": resp.cost_usd,
        "latency_ms": resp.latency_ms,
    }


def visible_history(state: AgentState) -> list[Message]:
    msgs = state.get("messages", [])
    return msgs[state.get("summarized_count", 0) :]


async def agent(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    ctx = runtime.context
    rounds = state.get("rounds", 0)
    tools = [t.openai_schema() for t in all_tools()] if rounds < MAX_TOOL_ROUNDS else None
    messages = [{"role": "system", "content": state.get("system", "")}, *visible_history(state)]

    async def on_token(t: str) -> None:
        _emit(runtime, {"type": "token", "text": t})

    resp = await ctx.llm.complete(messages, tools, on_token=on_token, name="agent")
    ctx.usage.append(_usage(resp, "agent"))
    return {"messages": [resp.to_message()]}


async def tools_node(state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
    ctx = runtime.context
    last = state["messages"][-1]
    out: list[Message] = []
    for tc in last.get("tool_calls", []):
        name = tc["function"]["name"]
        try:
            args = json.loads(tc["function"].get("arguments") or "{}")
            if not isinstance(args, dict):
                args = {"value": args}
        except json.JSONDecodeError:
            args = {"__invalid_json__": tc["function"].get("arguments")}
        _emit(runtime, {"type": "tool_start", "id": tc["id"], "name": name, "args": args})
        with observe(f"tool.{name}", as_type="tool", input=args) as span:
            result = await execute_tool(ctx.tools(), name, args)
            span.update(output=result)
        _emit(runtime, {"type": "tool_end", "id": tc["id"], "name": name, "result": result})
        out.append(
            {
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": name,
                "content": json.dumps(result, ensure_ascii=False, default=str),
            }
        )
    return {"messages": out, "rounds": state.get("rounds", 0) + 1}


def route_after_agent(state: AgentState) -> Literal["tools", "__end__"]:
    last = state["messages"][-1]
    return "tools" if last.get("tool_calls") else "__end__"


def build_graph(checkpointer: Checkpointer = None) -> Any:
    g = StateGraph(AgentState, context_schema=AgentContext)
    g.add_node("extract_memory", extract_memory)
    g.add_node("prepare", prepare)
    g.add_node("agent", agent)
    g.add_node("tools", tools_node)
    g.add_edge(START, "extract_memory")
    g.add_edge("extract_memory", "prepare")
    g.add_edge("prepare", "agent")
    g.add_conditional_edges("agent", route_after_agent, ["tools", END])
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer)
