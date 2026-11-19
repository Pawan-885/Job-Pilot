"""Profile tool: explicit profile edits requested by the user."""

from __future__ import annotations

from pydantic import BaseModel

from app.memory.profile import Profile, ProfileUpdate
from app.memory.profile import update_profile as repo_update
from app.tools.registry import ToolContext, ToolError, tool


class UpdateProfileResult(BaseModel):
    changed: list[str]
    profile: Profile


@tool(
    "update_profile",
    "Update the user's job-search profile (roles, skills, locations, remote preference, "
    "years of experience, minimum yearly salary). mode='add' merges list fields, "
    "mode='replace' overwrites them (use replace when the user changes their mind).",
    ProfileUpdate,
)
async def update_profile(ctx: ToolContext, args: ProfileUpdate) -> UpdateProfileResult:
    if not args.model_dump(exclude_none=True, exclude={"mode"}):
        raise ToolError("invalid_arguments", "No profile fields given.")
    async with ctx.sessionmaker() as s:
        profile, changed = await repo_update(s, ctx.user_id, args)
    return UpdateProfileResult(changed=changed, profile=profile)
