"""Centralized validated configuration for ResearchLens."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]

RetrievalMode = Literal["vector", "bm25", "hybrid"]

KNOWN_EMBEDDING_DIMENSIONS: dict[str, int] = {
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-base-en-v1.5": 768,
    "BAAI/bge-large-en-v1.5": 1024,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
}


def _read_colab_secret(name: str) -> str | None:
    """Attempt to read a secret from Google Colab Secrets when running in Colab."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        value = userdata.get(name)
        return value.strip() if isinstance(value, str) and value.strip() else None
    except Exception:
        return None


def is_allowed_free_model(model_id: str) -> bool:
    """Return True iff the OpenRouter model identifier complies with the free-only policy."""
    cleaned = model_id.strip()
    if cleaned == "openrouter/free":
        return True
    if cleaned.endswith(":free"):
        prefix = cleaned[: -len(":free")]
        parts = prefix.split("/", 1)
        return len(parts) == 2 and bool(parts[0]) and bool(parts[1])
    return False


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    # OpenRouter LLM configuration
    openrouter_api_key: SecretStr | None = Field(default=None, alias="OPENROUTER_API_KEY")
    openrouter_model: str = Field(default="openrouter/free", alias="OPENROUTER_MODEL")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        alias="OPENROUTER_BASE_URL",
    )

    # Embedding configuration
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL")
    embedding_dimension: int = Field(default=384, gt=0, alias="EMBEDDING_DIMENSION")

    # Chunking configuration
    chunk_size: int = Field(default=350, gt=0, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=50, ge=0, alias="CHUNK_OVERLAP")

    # Retrieval configuration
    vector_top_k: int = Field(default=10, gt=0, alias="VECTOR_TOP_K")
    keyword_top_k: int = Field(default=10, gt=0, alias="KEYWORD_TOP_K")
    final_top_k: int = Field(default=4, gt=0, alias="FINAL_TOP_K")
    rrf_k: int = Field(default=60, gt=0, alias="RRF_K")
    retrieval_mode: RetrievalMode = Field(default="vector", alias="RETRIEVAL_MODE")
    enable_reranking: bool = Field(default=False, alias="ENABLE_RERANKING")

    # Storage paths
    database_path: Path = Field(default=ROOT / "knowledge.duckdb", alias="DATABASE_PATH")
    agno_database_path: Path = Field(
        default=ROOT / "tmp" / "agno_sessions.db",
        alias="AGNO_DATABASE_PATH",
    )

    # Runtime limits
    max_retrieval_attempts: int = Field(default=2, gt=0, alias="MAX_RETRIEVAL_ATTEMPTS")
    max_output_repair_attempts: int = Field(default=1, ge=0, alias="MAX_OUTPUT_REPAIR_ATTEMPTS")
    request_timeout: int = Field(default=60, gt=0, alias="REQUEST_TIMEOUT")

    @field_validator("openrouter_api_key", mode="before")
    @classmethod
    def _normalize_empty_key(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("openrouter_model")
    @classmethod
    def _validate_free_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not is_allowed_free_model(cleaned):
            raise ValueError(
                f"Model {cleaned!r} violates the free-only policy. "
                "Use 'openrouter/free' or a verified '<provider>/<model>:free' identifier."
            )
        return cleaned

    @field_validator("openrouter_base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("https://", "http://")):
            raise ValueError("OPENROUTER_BASE_URL must start with https:// or http://")
        return cleaned

    @field_validator("embedding_model")
    @classmethod
    def _validate_embedding_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("EMBEDDING_MODEL must not be empty")
        return cleaned

    @field_validator("database_path", "agno_database_path", mode="before")
    @classmethod
    def _resolve_relative_path(cls, value: object) -> Path:
        if isinstance(value, str):
            if value == ":memory:":
                return Path(value)
            path = Path(value)
        elif isinstance(value, Path):
            path = value
        else:
            raise TypeError("Storage path must be a string or Path")
        if str(path) == ":memory:":
            return path
        return path if path.is_absolute() else ROOT / path

    @model_validator(mode="after")
    def _validate_cross_field_constraints(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) must be strictly smaller than "
                f"CHUNK_SIZE ({self.chunk_size})"
            )

        expected_dim = KNOWN_EMBEDDING_DIMENSIONS.get(self.embedding_model)
        if expected_dim is not None and self.embedding_dimension != expected_dim:
            raise ValueError(
                f"EMBEDDING_DIMENSION ({self.embedding_dimension}) does not match "
                f"model {self.embedding_model!r} (expected {expected_dim})"
            )

        return self

    def resolve_openrouter_api_key(self) -> str | None:
        """Return the configured OpenRouter API key from settings, env, or Colab Secrets."""
        if self.openrouter_api_key is not None:
            secret = self.openrouter_api_key.get_secret_value().strip()
            if secret:
                return secret
        env_value = os.getenv("OPENROUTER_API_KEY", "").strip()
        if env_value:
            return env_value
        return _read_colab_secret("OPENROUTER_API_KEY")

    def require_openrouter_api_key(self) -> str:
        """Return the OpenRouter API key or raise RuntimeError when live inference needs one."""
        value = self.resolve_openrouter_api_key()
        if not value:
            raise RuntimeError(
                "Missing OPENROUTER_API_KEY in environment, .env file, or Google Colab Secrets. "
                "Offline workflows do not require a key, but live LLM inference does."
            )
        return value

    def safe_summary(self) -> dict[str, object]:
        """Return a log-safe dictionary representation with credentials strictly redacted."""
        data = self.model_dump(mode="json")
        data["openrouter_api_key"] = "[REDACTED]" if self.openrouter_api_key is not None else None
        return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached default Settings instance."""
    return Settings()


# Backward-compatible module-level aliases preserved for legacy Phase 0 callers
# (src/client.py, colab_runner.py, offline_test.py) until later phases migrate them.
_default_settings = get_settings()
BASE = _default_settings.openrouter_base_url
MODEL = _default_settings.openrouter_model


def key() -> str:
    """Backward-compatible credential resolver for live OpenRouter calls."""
    return get_settings().require_openrouter_api_key()
