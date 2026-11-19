"""Public search endpoint (no auth: the job index is public data)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_session
from app.search.filters import SearchFilters
from app.search.service import SearchMode, SearchResult, SearchService

router = APIRouter(tags=["search"])


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    mode: SearchMode = "hybrid_rerank"
    k: int = Field(default=10, ge=1, le=50)


@router.post("/search", response_model=SearchResult)
async def search(
    req: SearchRequest, session: Annotated[AsyncSession, Depends(get_session)]
) -> SearchResult:
    return await SearchService(session).search(req.query, req.filters, req.mode, req.k)
