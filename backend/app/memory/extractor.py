"""Per-turn memory extraction: user message → profile update + long-term facts.

The extractor is an LLM call in JSON mode with a strict schema, followed by deterministic
guards (confidence threshold, allowed categories, superseded ids must belong to this user,
skills normalised to the shared vocabulary). Contradictions are resolved by superseding:
"now wants remote" → new fact {category: remote, supersedes: [id of "wants on-site in
Bengaluru"]}, and the profile's remote_pref/locations are replaced, not merged.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.llm import ChatLLM
from app.core.logging import get_logger
from app.memory.profile import Profile, ProfileUpdate, get_profile, update_profile
from app.memory.store import FactCategory, MemoryFact, active_facts, add_fact

log = get_logger(__name__)
MIN_CONFIDENCE = 0.6

# Cheap pre-filter: skip the LLM call for messages that can't contain facts about the user
# ("show me more", "thanks", "save #123"). Saves ~1 call per turn on the free tier.
_SELF_SIGNAL = re.compile(
    r"\b(i|i'm|im|i've|ive|my|me|mine|we|our|want|wants|prefer|looking|need|hate|love|like|"
    r"don't|dont|can't|cant|know|experience|years?|yrs?|fresher|graduate|student|senior|junior|"
    r"salary|lpa|ctc|k|usd|inr|\$|remote|hybrid|on-?site|office|based|live|living|move|"
    r"moving|relocat\w*|visa|skills?|good at|worked|working)\b",
    re.I,
)

EXTRACTION_PROMPT = """Extract durable facts about the USER from their latest message, for a \
job-search assistant's memory. Only use what the user says about themselves (not job \
descriptions, not the assistant's suggestions). Return JSON only.

Current profile: {profile}
Active remembered facts (id: fact):
{facts}
Assistant's previous message (context only): {assistant}
User's latest message: {message}

Return:
{{
  "profile_update": {{            // omit keys that didn't change
    "target_roles": [str],       // job titles/role types they want, e.g. "Backend Engineer"
    "skills": [str],             // skills they say they have
    "locations": [str],          // cities/states/countries they want to work in
    "remote_pref": "remote" | "hybrid" | "onsite" | "any",
    "experience_years": number,  // fresher/new grad/student = 0
    "salary_min": integer,       // yearly amount in salary_currency (8 LPA = 800000 INR)
    "salary_currency": "USD" | "INR" | ...,
    "mode": "add" | "replace"    // "replace" if this CHANGES earlier preferences
  }},
  "facts": [                     // durable preferences NOT captured by the profile fields,
                                 // plus a fact for each profile change worth remembering
    {{"fact": "third-person sentence", "category": one of [location, remote, salary, role, \
skill, experience, preference, dislike, other], "confidence": 0..1, "supersedes": [ids of \
active facts this contradicts or replaces]}}
  ]
}}
If nothing durable was said, return {{"profile_update": {{}}, "facts": []}}."""


class ProposedFact(BaseModel):
    fact: str = Field(min_length=3, max_length=300)
    category: FactCategory = "other"
    confidence: float = Field(default=0.8, ge=0, le=1)
    supersedes: list[int] = Field(default_factory=list)


class Extraction(BaseModel):
    profile_update: ProfileUpdate = Field(default_factory=ProfileUpdate)
    facts: list[ProposedFact] = Field(default_factory=list, max_length=8)


class MemoryChanges(BaseModel):
    profile_changed: list[str] = Field(default_factory=list)
    profile: Profile | None = None
    facts_added: list[MemoryFact] = Field(default_factory=list)
    facts_superseded: list[int] = Field(default_factory=list)
    usage: dict[str, Any] | None = Field(default=None, exclude=True)

    def any(self) -> bool:
        return bool(self.profile_changed or self.facts_added or self.facts_superseded)


def should_extract(message: str) -> bool:
    return bool(_SELF_SIGNAL.search(message))


def parse_extraction(raw: str) -> Extraction:
    """Lenient parse: strip code fences, drop invalid facts instead of failing the batch."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return Extraction()
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return Extraction()
    if not isinstance(data, dict):
        return Extraction()
    try:
        upd = ProfileUpdate.model_validate(
            {k: v for k, v in (data.get("profile_update") or {}).items() if v not in (None, [], "")}
        )
    except ValidationError:
        upd = ProfileUpdate()
    facts = []
    for f in data.get("facts") or []:
        try:
            facts.append(ProposedFact.model_validate(f))
        except ValidationError:
            continue
    return Extraction(profile_update=upd, facts=facts)


async def apply_extraction(
    session: AsyncSession,
    user_id: uuid.UUID,
    ext: Extraction,
    active_ids: set[int],
    source_message_id: int | None,
) -> MemoryChanges:
    changes = MemoryChanges()
    if ext.profile_update.model_dump(exclude_none=True, exclude={"mode"}):
        profile, changed = await update_profile(session, user_id, ext.profile_update)
        changes.profile_changed, changes.profile = changed, profile
    for f in ext.facts:
        if f.confidence < MIN_CONFIDENCE:
            continue
        sup = [i for i in f.supersedes if i in active_ids]  # never trust ids blindly
        fact, superseded = await add_fact(
            session, user_id, f.fact, f.category, f.confidence, sup, source_message_id
        )
        if fact is not None:
            changes.facts_added.append(fact)
        changes.facts_superseded.extend(superseded)
    return changes


async def run_extraction(
    sessionmaker: async_sessionmaker[AsyncSession],
    llm: ChatLLM,
    user_id: uuid.UUID,
    message: str,
    prev_assistant: str = "",
    source_message_id: int | None = None,
) -> MemoryChanges:
    if not should_extract(message):
        return MemoryChanges()
    async with sessionmaker() as s:
        profile = await get_profile(s, user_id)
        facts = await active_facts(s, user_id)
    prompt = EXTRACTION_PROMPT.format(
        profile=profile.describe(),
        facts="\n".join(f"{f.id}: {f.fact}" for f in facts) or "(none)",
        assistant=(prev_assistant or "(none)")[:600],
        message=message[:2000],
    )
    resp = await llm.complete(
        [{"role": "user", "content": prompt}], json_mode=True, name="extract_memory"
    )
    ext = parse_extraction(resp.content)
    async with sessionmaker() as s:
        changes = await apply_extraction(s, user_id, ext, {f.id for f in facts}, source_message_id)
    changes.usage = {
        "name": "extract_memory",
        "model": resp.model,
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "cost_usd": resp.cost_usd,
        "latency_ms": resp.latency_ms,
    }
    log.info("memory.extracted", changed=changes.profile_changed, facts=len(changes.facts_added))
    return changes
