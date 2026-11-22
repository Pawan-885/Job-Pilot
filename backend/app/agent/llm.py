"""LLM gateway: LiteLLM behind a small interface, with retry → fallback → friendly error.

Failure policy (per spec):
  1. transient error on the primary model → retry with exponential backoff (+ jitter)
  2. still failing → same policy on the fallback model (different provider)
  3. still failing → raise LLMUnavailableError; the agent turns that into a friendly message

Non-transient errors (bad request, auth) skip retries on that model but still try the fallback,
because "Gemini key revoked" should not take the whole product down.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.core.config import get_settings
from app.core.logging import get_logger
from app.core.tracing import observe

log = get_logger(__name__)

Message = dict[str, Any]


class LLMUnavailableError(RuntimeError):
    """All providers failed. Message is safe to show to users."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""

    def to_openai(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.raw_arguments or json.dumps(self.arguments),
            },
        }


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0

    def to_message(self) -> Message:
        msg: Message = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [tc.to_openai() for tc in self.tool_calls]
        return msg


TokenCallback = Callable[[str], Awaitable[None]]


class ChatLLM(Protocol):
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
        *,
        json_mode: bool = False,
        on_token: TokenCallback | None = None,
        name: str = "chat",
    ) -> LLMResponse: ...


def _parse_args(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        val = json.loads(raw)
    except json.JSONDecodeError:
        return {"__invalid_json__": raw}
    return val if isinstance(val, dict) else {"value": val}


def _is_transient(exc: Exception) -> bool:
    import litellm

    transient = (
        litellm.Timeout,
        litellm.RateLimitError,
        litellm.APIConnectionError,
        litellm.ServiceUnavailableError,
        litellm.InternalServerError,
        litellm.BadGatewayError,
        asyncio.TimeoutError,
    )
    return isinstance(exc, transient)


class LiteLLMGateway:
    def __init__(
        self,
        primary: str | None = None,
        fallback: str | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        s = get_settings()
        self.models = [
            m for m in (primary or s.llm_primary_model, fallback or s.llm_fallback_model) if m
        ]
        self.timeout = s.llm_timeout_s
        self.max_retries = s.llm_max_retries
        self.temperature = s.llm_temperature
        self._sleep = sleep
        self._keys = {
            "gemini": s.gemini_api_key.get_secret_value() if s.gemini_api_key else None,
            "groq": s.groq_api_key.get_secret_value() if s.groq_api_key else None,
        }

    def _api_key(self, model: str) -> str | None:
        return self._keys.get(model.split("/", 1)[0])

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
        *,
        json_mode: bool = False,
        on_token: TokenCallback | None = None,
        name: str = "chat",
    ) -> LLMResponse:
        last_exc: Exception | None = None
        for model in self.models:
            if self._api_key(model) is None and not model.startswith(("ollama", "openai")):
                log.warning("llm.skip_model_no_key", model=model)
                continue
            for attempt in range(self.max_retries + 1):
                emitted = False

                async def _tok(t: str) -> None:
                    nonlocal emitted
                    emitted = True
                    if on_token is not None:
                        await on_token(t)

                try:
                    # Hard wall-clock deadline for the whole call *including* reading the
                    # stream: LiteLLM's `timeout` bounds the request, but a stream that stalls
                    # mid-way was observed hanging for 10+ minutes (eval run, Gemini overload).
                    return await asyncio.wait_for(
                        self._call(
                            model, messages, tools, json_mode, _tok if on_token else None, name
                        ),
                        timeout=self.timeout * 2,
                    )
                except Exception as exc:
                    last_exc = exc
                    # Once tokens reached the user we can't silently restart the answer.
                    if emitted:
                        raise LLMUnavailableError(
                            "The AI model stopped mid-answer. Please try again."
                        ) from exc
                    transient = _is_transient(exc)
                    log.warning(
                        "llm.call_failed",
                        model=model,
                        attempt=attempt,
                        transient=transient,
                        error=type(exc).__name__,
                    )
                    if not transient or attempt == self.max_retries:
                        break
                    await self._sleep(min(8.0, 0.5 * 2**attempt) + random.uniform(0, 0.25))
        raise LLMUnavailableError(
            "I'm having trouble reaching the AI model right now. Please try again in a minute."
        ) from last_exc

    async def _call(
        self,
        model: str,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None,
        json_mode: bool,
        on_token: TokenCallback | None,
        name: str,
    ) -> LLMResponse:
        import litellm

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "timeout": self.timeout,
            "api_key": self._api_key(model),
            "metadata": {"generation_name": name},
            # Newer models reject some params (gemini-3.5-flash-lite: temperature). Dropping
            # unsupported params per model keeps one call shape across providers.
            "drop_params": True,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if tools:
            kwargs["tools"] = list(tools)
            kwargs["tool_choice"] = "auto"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        with observe(
            f"llm.{name}",
            as_type="generation",
            model=model,
            input=list(messages),
            model_parameters={"temperature": self.temperature},
        ) as gen:
            out = await self._invoke(litellm, kwargs, messages, on_token, model)
            gen.update(
                output=out.to_message(),
                usage_details={"input": out.prompt_tokens, "output": out.completion_tokens},
                cost_details={"total": out.cost_usd},
            )
        return out

    async def _invoke(
        self,
        litellm: Any,
        kwargs: dict[str, Any],
        messages: Sequence[Message],
        on_token: TokenCallback | None,
        model: str,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        if on_token is None:
            resp = await litellm.acompletion(**kwargs)
        else:
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}
            stream = await litellm.acompletion(**kwargs)
            chunks = []
            async for chunk in stream:
                chunks.append(chunk)
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta is not None and getattr(delta, "content", None):
                    await on_token(delta.content)
            resp = litellm.stream_chunk_builder(chunks, messages=list(messages))
        latency = int((time.perf_counter() - t0) * 1000)
        return self._to_response(resp, model, latency)

    @staticmethod
    def _to_response(resp: Any, model: str, latency: int) -> LLMResponse:
        import litellm

        msg = resp.choices[0].message
        calls = [
            ToolCall(
                id=tc.id or f"call_{i}",
                name=tc.function.name,
                arguments=_parse_args(tc.function.arguments),
                raw_arguments=tc.function.arguments or "",
            )
            for i, tc in enumerate(getattr(msg, "tool_calls", None) or [])
        ]
        usage = getattr(resp, "usage", None)
        try:
            cost = float(litellm.completion_cost(completion_response=resp) or 0.0)
        except Exception:
            cost = 0.0  # free-tier / unmapped models
        return LLMResponse(
            content=msg.content or "",
            tool_calls=calls,
            model=model,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            cost_usd=cost,
            latency_ms=latency,
        )


class ScriptedLLM:
    """Deterministic stand-in for tests/evals: returns queued responses or calls a function."""

    def __init__(
        self,
        responses: Sequence[LLMResponse] | None = None,
        fn: Callable[[Sequence[Message], Sequence[dict[str, Any]] | None], LLMResponse]
        | None = None,
    ) -> None:
        self.queue = list(responses or [])
        self.fn = fn
        self.calls: list[list[Message]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
        *,
        json_mode: bool = False,
        on_token: TokenCallback | None = None,
        name: str = "chat",
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if self.fn is not None:
            resp = self.fn(messages, tools)
        elif self.queue:
            resp = self.queue.pop(0)
        else:
            resp = LLMResponse(content="(no scripted response)")
        if on_token and resp.content:
            for word in resp.content.split(" "):
                await on_token(word + " ")
        return resp


class MockLLM(ScriptedLLM):
    """LLM_MOCK=true: deterministic, rule-based agent for local UI development. It drives the
    real tools (search/recommend) so cards, streaming and memory panels can be exercised
    without an API key. Never used unless explicitly enabled."""

    def __init__(self) -> None:
        super().__init__(fn=self._respond)

    @staticmethod
    def _respond(
        messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None
    ) -> LLMResponse:
        first = str(messages[0].get("content", ""))
        if "Extract durable facts" in first:
            return LLMResponse(content='{"profile_update": {}, "facts": []}', model="mock")
        if "Summarise the earlier part" in first:
            return LLMResponse(content="(mock summary)", model="mock")
        last = messages[-1]
        if last.get("role") == "tool":
            result = json.loads(str(last.get("content") or "{}"))
            jobs = result.get("jobs", [])
            if not jobs:
                return LLMResponse(
                    content="I couldn't find matches. Try a broader search.", model="mock"
                )
            lines = []
            for j in jobs[:5]:
                why = (
                    ", ".join(j.get("reasons", {}).get("matched_skills", [])[:3])
                    or "matches your search"
                )
                loc = "Remote" if j.get("remote") else j.get("location") or "location not listed"
                lines.append(
                    f"- **{j['title']} — {j.get('company') or 'company not listed'}** "
                    f"(job #{j['id']}), {loc}, {j.get('salary') or 'salary not listed'}. "
                    f"Why it fits: {why}."
                )
            return LLMResponse(
                content="Here's what I found:\n"
                + "\n".join(lines)
                + "\n\n_(mock LLM mode — set GEMINI_API_KEY for real answers)_",
                model="mock",
            )
        text = str(last.get("content", ""))
        if not tools:
            return LLMResponse(content="(mock) Done.", model="mock")
        name, args = (
            ("recommend_jobs", {"k": 5})
            if "recommend" in text.lower()
            else ("search_jobs", {"query": text[:300], "k": 5})
        )
        return LLMResponse(
            tool_calls=[
                ToolCall(id="mock_1", name=name, arguments=args, raw_arguments=json.dumps(args))
            ],
            model="mock",
        )


_default: ChatLLM | None = None


def get_llm() -> ChatLLM:
    global _default
    if _default is None:
        _default = MockLLM() if get_settings().llm_mock else LiteLLMGateway()
    return _default


def set_llm(llm: ChatLLM | None) -> None:
    """Override the process-wide LLM (tests, evals)."""
    global _default
    _default = llm
