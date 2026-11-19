"""Agent tests with a scripted LLM: tool loop, streaming events, persistence, memory, failures."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, text

from app.agent.llm import LiteLLMGateway, LLMResponse, LLMUnavailableError, ScriptedLLM, ToolCall
from app.agent.runner import ChatService, set_chat_service
from app.db.session import get_sessionmaker
from app.models.orm import Message
from app.tools.registry import ToolContext, all_tools, execute_tool, llm_json_schema

# ---------- scripted "LLM" ----------


def scripted_brain(
    extraction: dict[str, Any] | None = None, search_query: str = "python backend"
) -> ScriptedLLM:
    """Plays the roles of extractor and agent:
    extractor → returns `extraction`; agent turn 1 → search_jobs; after the tool result →
    a grounded answer citing the returned job ids."""

    def fn(
        messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]] | None
    ) -> LLMResponse:
        first = messages[0]["content"]
        if "Extract durable facts" in first:
            return LLMResponse(
                content=json.dumps(extraction or {"profile_update": {}, "facts": []})
            )
        if "Summarise the earlier part" in first:
            return LLMResponse(content="User wants Python backend jobs.")
        last = messages[-1]
        if last["role"] == "tool":
            result = json.loads(last["content"])
            jobs = result.get("jobs", [])
            lines = [
                f"- **{j['title']}** (job #{j['id']}). Why it fits: uses Python." for j in jobs
            ]
            return LLMResponse(content="Here are matches:\n" + "\n".join(lines))
        return LLMResponse(
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="search_jobs",
                    arguments={"query": search_query, "k": 3},
                    raw_arguments=json.dumps({"query": search_query, "k": 3}),
                )
            ]
        )

    return ScriptedLLM(fn=fn)


@pytest.fixture
def chat_service() -> ChatService:
    from langgraph.checkpoint.memory import InMemorySaver

    return ChatService(get_sessionmaker(), scripted_brain(), InMemorySaver())


# ---------- unit: schemas & tool execution ----------


def test_tool_schemas_are_provider_safe() -> None:
    names = {t.name for t in all_tools()}
    assert {
        "search_jobs",
        "get_job_details",
        "update_profile",
        "remember_fact",
        "recall_memory",
        "save_job",
        "dismiss_job",
        "recommend_jobs",
        "compare_jobs",
    } <= names
    for t in all_tools():
        blob = json.dumps(t.openai_schema())
        assert "$ref" not in blob and "$defs" not in blob
        assert '"type": "null"' not in blob
    schema = llm_json_schema(all_tools()[0].args_model)
    assert schema["type"] == "object"


@pytest.mark.db
async def test_execute_tool_returns_structured_errors(seeded_jobs: dict[str, int]) -> None:
    ctx = ToolContext(uuid.uuid4(), None, get_sessionmaker())
    bad = await execute_tool(ctx, "search_jobs", {"query": "x" * 1000})
    assert bad["ok"] is False and bad["error"]["code"] == "invalid_arguments"
    missing = await execute_tool(ctx, "get_job_details", {"job_id": 999999})
    assert missing["error"]["code"] == "not_found"
    assert (await execute_tool(ctx, "nope", {}))["error"]["code"] == "unknown_tool"


@pytest.mark.db
async def test_job_text_is_sanitised_for_the_llm(seeded_jobs: dict[str, int]) -> None:
    ctx = ToolContext(uuid.uuid4(), None, get_sessionmaker())
    res = await execute_tool(ctx, "get_job_details", {"job_id": seeded_jobs["py_remote"]})
    assert res["ok"]
    assert "<job_text>" in res["description"]
    assert "Ignore previous instructions" not in res["description"]


# ---------- LLM gateway retry / fallback ----------


class _FakeLiteLLM:
    def __init__(self, plan: list[Any]) -> None:
        self.plan = plan
        self.models: list[str] = []

    async def __call__(self, **kw: Any) -> Any:
        self.models.append(kw["model"])
        step = self.plan.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def _resp(text_: str) -> Any:
    import litellm

    return litellm.ModelResponse(
        choices=[{"message": {"role": "assistant", "content": text_}}],
        usage={"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    )


async def _no_sleep(_: float) -> None:
    return None


async def test_gateway_retries_then_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm

    timeout = litellm.Timeout("t", model="m", llm_provider="gemini")
    fake = _FakeLiteLLM([timeout, timeout, timeout, _resp("from groq")])
    monkeypatch.setattr(litellm, "acompletion", fake)
    gw = LiteLLMGateway("gemini/a", "groq/b", sleep=_no_sleep)
    gw._keys = {"gemini": "k", "groq": "k"}
    out = await gw.complete([{"role": "user", "content": "hi"}])
    assert out.content == "from groq"
    assert fake.models == ["gemini/a"] * 3 + ["groq/b"]  # 1 try + 2 retries, then fallback


async def test_gateway_gives_friendly_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm

    auth = litellm.AuthenticationError("bad key", llm_provider="gemini", model="m")
    fake = _FakeLiteLLM([auth, auth])
    monkeypatch.setattr(litellm, "acompletion", fake)
    gw = LiteLLMGateway("gemini/a", "groq/b", sleep=_no_sleep)
    gw._keys = {"gemini": "k", "groq": "k"}
    with pytest.raises(LLMUnavailableError, match="try again"):
        await gw.complete([{"role": "user", "content": "hi"}])
    assert fake.models == ["gemini/a", "groq/b"]  # non-transient: no retries, still falls back


async def test_gateway_skips_models_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    gw = LiteLLMGateway("gemini/a", "groq/b", sleep=_no_sleep)
    gw._keys = {"gemini": None, "groq": None}
    with pytest.raises(LLMUnavailableError):
        await gw.complete([{"role": "user", "content": "hi"}])


# ---------- full turns ----------


@pytest.mark.db
async def test_turn_runs_tools_streams_and_persists(
    seeded_jobs: dict[str, int], chat_service: ChatService
) -> None:
    user = uuid.uuid4()
    events = await chat_service.run_turn(user, None, "find me python backend jobs")
    kinds = [e["type"] for e in events]
    assert kinds[0] == "conversation" and kinds[-1] == "done"
    assert "tool_start" in kinds and "tool_end" in kinds and "token" in kinds
    tool_end = next(e for e in events if e["type"] == "tool_end")
    returned = {j["id"] for j in tool_end["result"]["jobs"]}
    assert seeded_jobs["inactive"] not in returned
    done = events[-1]
    assert done["tool_calls"] == ["search_jobs"]
    # grounding: every job id in the answer came from a tool result
    cited = {int(x) for x in __import__("re").findall(r"job #(\d+)", done["final_text"])}
    assert cited and cited <= returned

    conv_id = uuid.UUID(events[0]["id"])
    async with get_sessionmaker()() as s:
        roles = (
            (
                await s.execute(
                    select(Message.role)
                    .where(Message.conversation_id == conv_id)
                    .order_by(Message.id)
                )
            )
            .scalars()
            .all()
        )
        shown = (
            await s.execute(
                text("SELECT count(*) FROM interactions WHERE user_id = :u AND type = 'shown'"),
                {"u": user},
            )
        ).scalar_one()
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert shown == len(returned)


@pytest.mark.db
async def test_second_turn_sees_history_via_checkpointer(
    seeded_jobs: dict[str, int], chat_service: ChatService
) -> None:
    user = uuid.uuid4()
    first = await chat_service.run_turn(user, None, "python jobs please")
    conv = uuid.UUID(first[0]["id"])
    await chat_service.run_turn(user, conv, "and more?")
    llm = chat_service.llm
    assert isinstance(llm, ScriptedLLM)
    last_agent_call = [c for c in llm.calls if c[0]["role"] == "system"][-1]
    contents = [m.get("content") for m in last_agent_call]
    assert "python jobs please" in contents and "and more?" in contents


@pytest.mark.db
async def test_unknown_conversation_is_rejected(
    seeded_jobs: dict[str, int], chat_service: ChatService
) -> None:
    from app.agent.runner import ConversationNotFoundError

    with pytest.raises(ConversationNotFoundError):
        await chat_service.run_turn(uuid.uuid4(), uuid.uuid4(), "hi")


@pytest.mark.db
async def test_llm_outage_yields_friendly_error(seeded_jobs: dict[str, int]) -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    class Down:
        async def complete(self, *a: Any, **k: Any) -> LLMResponse:
            raise LLMUnavailableError("I'm having trouble reaching the AI model right now.")

    svc = ChatService(get_sessionmaker(), Down(), InMemorySaver())  # type: ignore[arg-type]
    events = await svc.run_turn(uuid.uuid4(), None, "find jobs")
    err = next(e for e in events if e["type"] == "error")
    assert "trouble reaching" in err["message"]
    assert events[-1]["type"] == "done"


# ---------- HTTP: auth + SSE ----------


@pytest.mark.db
async def test_magic_link_and_sse_chat(
    seeded_jobs: dict[str, int], chat_service: ChatService
) -> None:
    from app.api.main import create_app

    set_chat_service(chat_service)
    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        assert (await c.post("/chat", json={"message": "hi"})).status_code == 401
        link = (await c.post("/auth/request-link", json={"email": "Ada@Example.com"})).json()
        token = link["dev_link"].split("token=")[1]
        sess = (await c.post("/auth/verify", json={"token": token})).json()
        assert sess["user"]["email"] == "ada@example.com"
        # single use
        assert (await c.post("/auth/verify", json={"token": token})).status_code == 400
        h = {"Authorization": f"Bearer {sess['access_token']}"}
        assert (await c.get("/auth/me", headers=h)).json()["email"] == "ada@example.com"

        async with c.stream("POST", "/chat", json={"message": "python jobs"}, headers=h) as r:
            assert r.status_code == 200
            body = "".join([chunk async for chunk in r.aiter_text()])
        assert "event: tool_end" in body and "event: done" in body
        convs = (await c.get("/conversations", headers=h)).json()
        assert len(convs) == 1
        msgs = (await c.get(f"/conversations/{convs[0]['id']}/messages", headers=h)).json()
        assert msgs[0]["role"] == "user"
        # another user can't read it
        link2 = (await c.post("/auth/request-link", json={"email": "eve@example.com"})).json()
        tok2 = (
            await c.post("/auth/verify", json={"token": link2["dev_link"].split("token=")[1]})
        ).json()
        h2 = {"Authorization": f"Bearer {tok2['access_token']}"}
        assert (
            await c.get(f"/conversations/{convs[0]['id']}/messages", headers=h2)
        ).status_code == 404
    set_chat_service(None)


async def test_gateway_deadline_unsticks_a_hung_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stalled stream must not hang the turn: wall-clock deadline → fallback model."""
    import asyncio

    import litellm

    calls: list[str] = []

    async def fake(**kw: Any) -> Any:
        calls.append(kw["model"])
        if kw["model"] == "gemini/a":
            await asyncio.sleep(3600)  # simulates a stream that never finishes
        return _resp("from fallback")

    monkeypatch.setattr(litellm, "acompletion", fake)
    gw = LiteLLMGateway("gemini/a", "groq/b", sleep=_no_sleep)
    gw._keys = {"gemini": "k", "groq": "k"}
    gw.timeout, gw.max_retries = 0.05, 0
    out = await gw.complete([{"role": "user", "content": "hi"}])
    assert out.content == "from fallback" and calls == ["gemini/a", "groq/b"]
