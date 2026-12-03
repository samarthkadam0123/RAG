"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for ingestion, retrieval, guardrails, and API."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys
    google_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    )
    cohere_api_key: str = Field(default="", alias="COHERE_API_KEY")

    # Infrastructure
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    milvus_uri: str = Field(default="http://localhost:19530", alias="MILVUS_URI")
    milvus_collection: str = Field(
        default="enterprise_policies", alias="MILVUS_COLLECTION"
    )
    sql_record_manager_db: str = Field(
        default="sqlite:///record_manager.sqlite", alias="SQL_RECORD_MANAGER_DB"
    )

    # Models
    llm_model: str = Field(default="gemini-3.5-flash-lite", alias="LLM_MODEL")
    embedding_model: str = Field(
        default="gemini-embedding-001", alias="EMBEDDING_MODEL"
    )
    embedding_dim: int = Field(default=3072, alias="EMBEDDING_DIM")
    cohere_rerank_model: str = Field(
        default="rerank-v3.5", alias="COHERE_RERANK_MODEL"
    )

    # Chunking & Retrieval
    parent_chunk_tokens: int = 1500
    child_chunk_tokens: int = 250
    child_chunk_overlap: int = 30
    hybrid_search_top_k: int = 15
    rerank_top_n: int = 5
    max_parent_contexts: int = 4

    # Semantic Cache
    cache_similarity_threshold: float = Field(
        default=0.92, alias="CACHE_SIMILARITY_THRESHOLD"
    )
    cache_ttl_seconds: int = Field(default=3600, alias="CACHE_TTL_SECONDS")
    cache_index_name: str = "idx:policy_semantic_cache"

    # Paths
    policies_dir: Path = PROJECT_ROOT / "data" / "sample_policies"
    rails_config_dir: Path = PROJECT_ROOT / "config" / "rails"
    api_base_url: str = Field(default="http://127.0.0.1:8000", alias="API_BASE_URL")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
