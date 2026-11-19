from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from httpx import AsyncClient

from app.search import embeddings
from app.search.filters import SearchFilters, build_where
from app.search.service import SearchService, rrf_fuse
from tests.factories import fake_vec, insert_job, truncate_all

# ---------- pure unit tests ----------


def test_rrf_rewards_agreement() -> None:
    fused = rrf_fuse([[1, 2, 3], [3, 1, 4]], k=60)
    assert max(fused, key=fused.__getitem__) == 1  # rank 1 + rank 2 beats rank 3 + rank 1
    assert fused[4] < fused[2] or fused[4] == pytest.approx(1 / 63)
    assert set(fused) == {1, 2, 3, 4}


def test_build_where_is_parameterised() -> None:
    f = SearchFilters(
        locations=["Austin", "California"],
        remote="include_remote",
        experience_levels=["entry"],
        salary_min=80000,
        skills=["reactjs"],
    )
    sql, params = build_where(f)
    assert "Austin" not in sql  # values only travel as bind params
    assert params["loc_0"] == "%Austin%"
    assert params["loc_state_1"] == "CA"
    assert params["skills"] == ["React"]  # normalised to canonical names
    assert "salary_max IS NULL OR" in sql
    assert "OR j.is_remote" in sql


def test_build_where_remote_only_ignores_location_as_hard_filter() -> None:
    sql, _ = build_where(SearchFilters(locations=["Austin"], remote="remote_only"))
    assert "j.is_remote" in sql and "ILIKE" not in sql


# ---------- DB-backed tests (fake embeddings, no model download) ----------


@pytest.fixture
async def seeded(
    migrated_db: None, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[dict[str, int]]:
    from app.db.session import dispose_engine, get_sessionmaker

    monkeypatch.setattr(embeddings, "embed_query", lambda q: fake_vec("python backend"))
    async with get_sessionmaker()() as s:
        await truncate_all(s)
        ids = {
            "py_austin": await insert_job(
                s,
                title="Python Backend Engineer",
                description="Django REST APIs in Python.",
                skills=["Python", "Django"],
                embedding=fake_vec("python backend"),
                salary_min=90000,
                salary_max=120000,
            ),
            "java_remote": await insert_job(
                s,
                title="Java Developer",
                description="Spring services.",
                skills=["Java"],
                is_remote=True,
                location_raw="United States",
                location_city=None,
                location_state=None,
                embedding=fake_vec("java"),
                experience_level="mid_senior",
            ),
            "nurse_ca": await insert_job(
                s,
                title="Registered Nurse",
                description="Patient care.",
                skills=["Nursing"],
                location_raw="San Diego, CA",
                location_city="San Diego",
                location_state="CA",
                embedding=fake_vec("nurse"),
                salary_min=60000,
                salary_max=70000,
            ),
            "inactive": await insert_job(
                s,
                title="Python Developer",
                description="Old Python job.",
                is_active=False,
                embedding=fake_vec("python backend"),
            ),
        }
        await s.commit()
    yield ids
    await dispose_engine()


async def _svc_search(**kw: object) -> list[int]:
    from app.db.session import get_sessionmaker

    async with get_sessionmaker()() as s:
        res = await SearchService(s).search(**kw)  # type: ignore[arg-type]
        return [h.job.id for h in res.hits]


@pytest.mark.db
async def test_bm25_finds_keyword_and_skips_inactive(seeded: dict[str, int]) -> None:
    ids = await _svc_search(query="python", mode="bm25")
    assert ids[0] == seeded["py_austin"]
    assert seeded["inactive"] not in ids


@pytest.mark.db
async def test_vector_and_hybrid(seeded: dict[str, int]) -> None:
    assert (await _svc_search(query="server side dev", mode="vector"))[0] == seeded["py_austin"]
    hyb = await _svc_search(query="python", mode="hybrid")
    assert hyb[0] == seeded["py_austin"]


@pytest.mark.db
async def test_filters_respected(seeded: dict[str, int]) -> None:
    ids = await _svc_search(
        query="engineer developer nurse",
        mode="hybrid",
        filters=SearchFilters(remote="remote_only"),
    )
    assert ids == [seeded["java_remote"]]
    ids = await _svc_search(
        query="nurse python java", mode="hybrid", filters=SearchFilters(salary_min=80000)
    )
    assert seeded["nurse_ca"] not in ids
    ids = await _svc_search(query="nurse", mode="hybrid", filters=SearchFilters(locations=["CA"]))
    assert ids == [seeded["nurse_ca"]]


@pytest.mark.db
async def test_search_endpoint(seeded: dict[str, int], client: AsyncClient) -> None:
    resp = await client.post("/search", json={"query": "python", "mode": "hybrid", "k": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["hits"][0]["job"]["id"] == seeded["py_austin"]
    assert body["hits"][0]["components"]["bm25_rank"] == 1
    assert (await client.post("/search", json={"query": ""})).status_code == 422
