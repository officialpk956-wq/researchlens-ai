"""Foundation tests for centralized Pydantic Settings configuration (src/config.py)."""

from __future__ import annotations

import json
import sys
import types

import pytest
from pydantic import ValidationError

from src.config import Settings, is_allowed_free_model


def test_default_settings_valid_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)

    settings = Settings(_env_file=None)

    assert settings.openrouter_api_key is None
    assert settings.openrouter_model == "openrouter/free"
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.embedding_dimension == 384
    assert settings.chunk_size == 350
    assert settings.chunk_overlap == 50
    assert settings.vector_top_k == 10
    assert settings.keyword_top_k == 10
    assert settings.final_top_k == 4
    assert settings.rrf_k == 60
    assert settings.retrieval_mode == "vector"
    assert settings.enable_reranking is False
    assert settings.max_retrieval_attempts == 2
    assert settings.max_output_repair_attempts == 1
    assert settings.request_timeout == 60
    assert settings.resolve_openrouter_api_key() is None


def test_missing_api_key_raises_only_for_live_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    settings = Settings(_env_file=None)

    with pytest.raises(RuntimeError, match="Missing OPENROUTER_API_KEY"):
        settings.require_openrouter_api_key()


def test_blank_api_key_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "   ")
    settings = Settings(_env_file=None)

    assert settings.openrouter_api_key is None
    with pytest.raises(RuntimeError, match="Missing OPENROUTER_API_KEY"):
        settings.require_openrouter_api_key()


def test_api_key_redacted_in_repr_str_and_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy_secret = "dummy-test-token-do-not-leak-987654321"
    monkeypatch.setenv("OPENROUTER_API_KEY", dummy_secret)

    settings = Settings(_env_file=None)

    assert dummy_secret not in repr(settings)
    assert dummy_secret not in str(settings)
    assert dummy_secret not in json.dumps(settings.model_dump(mode="json"))
    assert dummy_secret not in json.dumps(settings.safe_summary())
    assert settings.safe_summary()["openrouter_api_key"] == "[REDACTED]"
    assert settings.require_openrouter_api_key() == dummy_secret


def test_colab_secrets_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    fake_google = types.ModuleType("google")
    fake_colab = types.ModuleType("google.colab")
    fake_userdata = types.SimpleNamespace(
        get=lambda name: "colab-dummy-key" if name == "OPENROUTER_API_KEY" else None
    )
    fake_colab.userdata = fake_userdata  # type: ignore[attr-defined]
    fake_google.colab = fake_colab  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)

    settings = Settings(_env_file=None)
    assert settings.require_openrouter_api_key() == "colab-dummy-key"


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (350, 350),
        (200, 250),
        (0, 0),
        (-10, 0),
        (100, -1),
    ],
)
def test_invalid_chunk_configuration_rejected(chunk_size: int, chunk_overlap: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vector_top_k": 0},
        {"vector_top_k": -5},
        {"keyword_top_k": 0},
        {"final_top_k": 0},
        {"rrf_k": 0},
        {"retrieval_mode": "semantic_magic"},
        {"embedding_model": "BAAI/bge-small-en-v1.5", "embedding_dimension": 768},
        {"embedding_dimension": 0},
        {"max_retrieval_attempts": 0},
        {"max_output_repair_attempts": -1},
        {"request_timeout": 0},
    ],
)
def test_invalid_retrieval_and_runtime_settings_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **kwargs)


@pytest.mark.parametrize(
    "valid_model",
    [
        "openrouter/free",
        "meta-llama/llama-3.3-70b-instruct:free",
        "google/gemma-3-27b-it:free",
    ],
)
def test_allowed_free_models_accepted(valid_model: str) -> None:
    assert is_allowed_free_model(valid_model) is True
    settings = Settings(_env_file=None, openrouter_model=valid_model)
    assert settings.openrouter_model == valid_model


@pytest.mark.parametrize(
    "paid_or_invalid_model",
    [
        "openai/gpt-4o",
        "anthropic/claude-3.7-sonnet",
        "openrouter/auto",
        ":free",
        "model-without-provider:free",
        "/missing-provider:free",
        "provider/:free",
        "",
    ],
)
def test_paid_or_malformed_models_rejected(paid_or_invalid_model: str) -> None:
    assert is_allowed_free_model(paid_or_invalid_model) is False
    with pytest.raises(ValidationError, match="free-only policy"):
        Settings(_env_file=None, openrouter_model=paid_or_invalid_model)


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_supported_retrieval_modes_accepted(mode: str) -> None:
    settings = Settings(_env_file=None, retrieval_mode=mode)
    assert settings.retrieval_mode == mode
