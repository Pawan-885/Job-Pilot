"""Application settings, loaded from environment variables / `.env` (never hard-coded)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class RankingWeights(BaseModel):
    """Weights for the personalised score blend (see ranking/scorer.py).

    They are deliberately config, not code: tuning them is an eval-driven exercise.
    """

    relevance: float = 0.30  # cross-encoder score through a tempered sigmoid
    skills: float = 0.20  # Jaccard overlap of user skills vs job skills
    location: float = 0.15  # city/state/remote match
    experience: float = 0.10  # experience-level fit
    salary: float = 0.08  # job salary vs user's minimum
    recency: float = 0.05  # exponential decay on posting age
    feedback: float = 0.12  # similarity to saved jobs minus similarity to dismissed jobs


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    log_json: bool = False

    # --- database ---
    database_url: str = "postgresql+asyncpg://jobpilot:jobpilot@localhost:5433/jobpilot"
    db_pool_size: int = 5

    # --- LLM ---
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    llm_primary_model: str = "gemini/gemini-3.1-flash-lite"
    llm_fallback_model: str = "gemini/gemini-3.5-flash-lite"  # or groq/llama-3.3-70b-versatile
    # Dev-only: a rule-based stand-in LLM that calls the real tools (UI work without API quota).
    llm_mock: bool = False
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    # None = provider default. Gemini 3 models are tuned for 1.0 and warn that lower values can
    # cause looping/slow generations, so we only send a temperature when explicitly configured.
    llm_temperature: float | None = None
    # Max messages kept verbatim before older turns are folded into a running summary.
    max_history_messages: int = 16

    # --- observability ---
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # --- ML models ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_enabled: bool = True
    # Candidates sent to the cross-encoder. Bigger = better recall, slower (CPU).
    rerank_top_n: int = 30

    # --- search ---
    rrf_k: int = 60
    search_candidates: int = 100  # per retriever, before fusion
    hnsw_ef_search: int = 100

    # --- ranking ---
    ranking_weights: RankingWeights = Field(default_factory=RankingWeights)
    recency_half_life_days: float = 14.0
    # Cross-encoder logits span roughly [-11, 11]; a plain sigmoid saturates to 0/1 and lets
    # relevance swamp every personal signal. logit/4 keeps the ordering but leaves headroom.
    relevance_temperature: float = 4.0
    # bge-small cosine similarities cluster in ~[0.6, 0.9], so saved-vs-dismissed differences
    # are small (±0.1); scale them before mapping to [0, 1].
    feedback_scale: float = 5.0
    recency_reference: Literal["index_max", "now"] = "index_max"

    # --- auth ---
    jwt_secret: SecretStr = SecretStr("dev-insecure-secret-change-me")
    jwt_ttl_hours: int = 24 * 7
    magic_link_ttl_minutes: int = 15
    auth_dev_mode: bool = True
    frontend_url: str = "http://localhost:3000"
    cors_origins: list[str] = ["http://localhost:3000"]

    # --- rate limiting ---
    rate_limit_chat_per_minute: int = 12
    rate_limit_default_per_minute: int = 120

    # --- data ---
    raw_data_dir: Path = REPO_ROOT / "data" / "raw"
    work_dir: Path = REPO_ROOT / "data" / "work"

    @model_validator(mode="after")
    def _prod_guards(self) -> Settings:
        if self.env == "prod":
            secret = self.jwt_secret.get_secret_value()
            if len(secret) < 32 or "change-me" in secret or "insecure" in secret:
                raise ValueError("JWT_SECRET must be a random string of at least 32 chars in prod")
            if self.llm_mock:
                raise ValueError("LLM_MOCK must not be enabled in prod")
        return self

    @property
    def sync_database_url(self) -> str:
        """psycopg (sync) URL for Alembic and the ingestion bulk loader."""
        return self.database_url.replace("+asyncpg", "+psycopg")

    @property
    def llm_available(self) -> bool:
        return bool(self.gemini_api_key or self.groq_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
