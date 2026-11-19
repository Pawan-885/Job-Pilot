"""Tool registry: Pydantic-typed inputs/outputs, LLM-safe JSON schemas, structured errors.

Every tool returns a JSON object. Failures are *data*, not exceptions, so the model can read
the error and recover (e.g. fix an argument) instead of the whole turn crashing:

    {"ok": false, "error": {"code": "not_found", "message": "No job with id 42"}}
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.logging import get_logger

log = get_logger(__name__)


class ToolError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class ToolContext:
    user_id: uuid.UUID
    conversation_id: uuid.UUID | None
    sessionmaker: async_sessionmaker[AsyncSession]
    # Job ids that tools returned during this conversation — used for grounding checks.
    seen_job_ids: set[int] = field(default_factory=set)


ToolFn = Callable[[ToolContext, Any], Awaitable[BaseModel]]


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: ToolFn

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": llm_json_schema(self.args_model),
            },
        }


_REGISTRY: dict[str, ToolSpec] = {}


def tool(name: str, description: str, args_model: type[BaseModel]) -> Callable[[ToolFn], ToolFn]:
    def deco(fn: ToolFn) -> ToolFn:
        _REGISTRY[name] = ToolSpec(name, description, args_model, fn)
        return fn

    return deco


def all_tools() -> list[ToolSpec]:
    # Import side-effect registers the tools.
    from app.tools import job_tools, memory_tools, profile_tools  # noqa: F401

    return list(_REGISTRY.values())


def get_tool(name: str) -> ToolSpec | None:
    all_tools()
    return _REGISTRY.get(name)


def llm_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic schema → the subset of JSON Schema every provider accepts.

    Gemini's function-calling rejects `$ref/$defs`, `anyOf: [X, null]`, `title`, and
    `default` in places; Groq/OpenAI accept the simplified form too. So: inline refs, collapse
    Optional[X] to X (optional = not in `required`), drop titles/defaults.
    """
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            if "anyOf" in node:
                variants = [v for v in node["anyOf"] if v.get("type") != "null"]
                merged = {k: v for k, v in node.items() if k != "anyOf"}
                if len(variants) == 1:
                    merged.update(walk(variants[0]))
                    return walk(merged)
                merged["anyOf"] = [walk(v) for v in variants]
                return {k: walk(v) for k, v in merged.items()}
            return {
                k: walk(v) for k, v in node.items() if k not in ("title", "default", "examples")
            }
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    out: dict[str, Any] = walk(schema)
    out.setdefault("type", "object")
    out.setdefault("properties", {})
    return out


async def execute_tool(ctx: ToolContext, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Validate args, run the tool, and always return a JSON-able dict (never raise)."""
    spec = get_tool(name)
    t0 = time.perf_counter()
    if spec is None:
        return _err("unknown_tool", f"No tool named '{name}'.")
    if "__invalid_json__" in arguments:
        return _err("invalid_arguments", "Arguments were not valid JSON.")
    try:
        args = spec.args_model.model_validate(arguments)
    except ValidationError as e:
        details = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()[:5]
        )
        return _err("invalid_arguments", details)
    try:
        result = await spec.fn(ctx, args)
        payload: dict[str, Any] = {"ok": True, **json.loads(result.model_dump_json())}
    except ToolError as e:
        payload = _err(e.code, e.message)
    except Exception as e:  # pragma: no cover - defensive
        log.exception("tool.crashed", tool=name)
        payload = _err("internal_error", f"{type(e).__name__} while running {name}.")
    log.info("tool.done", tool=name, ok=payload["ok"], ms=int((time.perf_counter() - t0) * 1000))
    return payload


def _err(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": {"code": code, "message": message}}
