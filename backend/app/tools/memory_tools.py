"""Long-term memory tools."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.memory.store import FactCategory, MemoryFact, add_fact, recall
from app.tools.registry import ToolContext, tool


class RememberArgs(BaseModel):
    fact: str = Field(
        min_length=3,
        max_length=300,
        description="One self-contained fact about the user, third person, e.g. "
        "'Prefers startups over large companies'.",
    )
    category: FactCategory = "preference"
    supersedes: list[int] = Field(
        default_factory=list, description="Ids of existing facts this one contradicts/replaces."
    )


class RememberResult(BaseModel):
    stored: bool
    fact: MemoryFact | None
    superseded: list[int]
    note: str | None = None


@tool(
    "remember_fact",
    "Store a durable fact about the user that isn't a profile field (e.g. dislikes night "
    "shifts, wants visa sponsorship, prefers startups). Pass `supersedes` when it replaces an "
    "older fact.",
    RememberArgs,
)
async def remember_fact(ctx: ToolContext, args: RememberArgs) -> RememberResult:
    async with ctx.sessionmaker() as s:
        fact, superseded = await add_fact(
            s, ctx.user_id, args.fact, args.category, 0.9, args.supersedes
        )
    if fact is None:
        return RememberResult(stored=False, fact=None, superseded=[], note="Already known.")
    return RememberResult(stored=True, fact=fact, superseded=superseded)


class RecallArgs(BaseModel):
    query: str = Field(min_length=2, max_length=300)
    k: int = Field(default=5, ge=1, le=20)


class RecallResult(BaseModel):
    facts: list[MemoryFact]


@tool(
    "recall_memory",
    "Search what you remember about the user (facts from earlier conversations).",
    RecallArgs,
)
async def recall_memory(ctx: ToolContext, args: RecallArgs) -> RecallResult:
    async with ctx.sessionmaker() as s:
        return RecallResult(facts=await recall(s, ctx.user_id, args.query, args.k))
