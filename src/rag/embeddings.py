"""Real BGE embedding service and strictly isolated offline hash fixture backend.

Design invariants:
- No model weights are loaded at module import time (lazy initialization + process cache).
- Document passages never receive the BGE retrieval query prefix.
- Queries receive the BGE v1.5 short-query-to-passage prefix exactly once (never duplicated).
- Oversized document chunks and queries exceeding the model token limit (512 including special
  tokens) are rejected explicitly rather than silently truncated.
- Offline hashed vectors carry a distinct model identity (``offline-hash-v1``) and are never
  silently substituted when real BGE embeddings are requested.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from src.rag.chunking import (
    DeterministicTestTokenizer,
    HuggingFaceTokenizerAdapter,
    TokenizerAdapter,
    load_hf_tokenizer,
)
from src.schemas import EmbeddingModelIdentity

BGE_SMALL_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
OFFLINE_FIXTURE_MODEL = "offline-hash-v1"
DOCUMENT_ENCODING_VERSION = "doc-raw-v1"
DEFAULT_BATCH_SIZE = 32
NORM_TOLERANCE = 1e-3

_MODEL_CACHE: dict[tuple[str, str], object] = {}


class EmbeddingError(RuntimeError):
    """Raised when embedding model loading or inference fails."""


class EmbeddingService(Protocol):
    """Common interface implemented by real and offline fixture embedding backends."""

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> list[list[float]]: ...

    def encode_query(self, query: str) -> list[float]: ...

    def get_model_identity(self) -> EmbeddingModelIdentity: ...

    def validate_embedding(self, vector: Sequence[float]) -> list[float]: ...


def validate_embedding_vector(
    vector: Sequence[float],
    expected_dim: int,
    *,
    require_unit_norm: bool = True,
    norm_tolerance: float = NORM_TOLERANCE,
) -> list[float]:
    """Validate dimensionality, finiteness, float32 compatibility, and unit L2 norm."""
    if len(vector) != expected_dim:
        raise ValueError(f"Expected embedding dimension {expected_dim}, got {len(vector)}")

    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != expected_dim:
        raise ValueError(f"Expected 1D embedding of length {expected_dim}, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vector contains NaN or infinite values")

    norm = float(np.linalg.norm(arr))
    if norm == 0.0 or not math.isfinite(norm):
        raise ValueError("Embedding vector has zero or non-finite L2 norm")
    if require_unit_norm and abs(norm - 1.0) > norm_tolerance:
        raise ValueError(
            f"Embedding vector is not unit-normalized: L2 norm={norm:.6f} "
            f"(tolerance={norm_tolerance})"
        )
    return arr.tolist()


def prepare_bge_query(query: str, prefix: str = BGE_QUERY_PREFIX) -> str:
    """Validate and apply the BGE v1.5 retrieval query prefix without duplicating it."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Query text must not be empty or whitespace-only")
    if prefix and not cleaned.startswith(prefix):
        return prefix + cleaned
    return cleaned


def _detect_hf_revision(model_name: str) -> str | None:
    """Best-effort lookup of the cached Hugging Face snapshot commit hash."""
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_name, "config.json")
        if isinstance(cached, str):
            parts = Path(cached).parts
            if "snapshots" in parts:
                idx = parts.index("snapshots")
                if idx + 1 < len(parts):
                    return parts[idx + 1]
    except Exception:
        return None
    return None


class BGEEmbeddingService:
    """Real local semantic embedding service backed by SentenceTransformers (BGE-small-en-v1.5).

    Lazy-loads and caches the ``SentenceTransformer`` model per ``(model_name, device)``.
    Never falls back silently to offline fixture vectors.
    """

    def __init__(
        self,
        model_name: str = BGE_SMALL_MODEL,
        *,
        expected_dimension: int = 384,
        device: str = "cpu",
        batch_size: int = DEFAULT_BATCH_SIZE,
        query_prefix: str | None = None,
        normalize_embeddings: bool = True,
        local_files_only: bool | None = None,
        tokenizer: TokenizerAdapter | None = None,
        _model_override: object | None = None,
    ) -> None:
        if expected_dimension <= 0:
            raise ValueError(f"expected_dimension must be positive, got {expected_dimension}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.model_name = model_name
        self.expected_dimension = expected_dimension
        self.device = device
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.local_files_only = (
            (
                os.getenv("HF_HUB_OFFLINE", "").strip() == "1"
                or os.getenv("TRANSFORMERS_OFFLINE", "").strip() == "1"
            )
            if local_files_only is None
            else local_files_only
        )
        self.query_prefix = (
            BGE_QUERY_PREFIX
            if query_prefix is None and "bge-" in model_name.lower()
            else (query_prefix or "")
        )
        self._tokenizer_override = tokenizer
        self._model_override = _model_override
        self._model_revision: str | None = None
        self._max_seq_length: int = 512

    def _get_model(self) -> object:
        if self._model_override is not None:
            return self._model_override

        cache_key = (self.model_name, self.device)
        if cache_key in _MODEL_CACHE:
            model = _MODEL_CACHE[cache_key]
            self._sync_model_metadata(model)
            return model

        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                self.model_name,
                device=self.device,
                trust_remote_code=False,
                local_files_only=self.local_files_only,
            )
        except Exception as exc:
            mode_note = (
                " (local_files_only=True; ensure model files are pre-cached locally)"
                if self.local_files_only
                else ""
            )
            raise EmbeddingError(
                f"Failed to load real embedding model {self.model_name!r} on device "
                f"{self.device!r}{mode_note}: {exc}. Offline fixture fallback is disabled."
            ) from exc

        self._sync_model_metadata(model)
        _MODEL_CACHE[cache_key] = model
        return model

    def _sync_model_metadata(self, model: object) -> None:
        get_dim = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", None
        )
        if callable(get_dim):
            actual_dim = int(get_dim())
            if actual_dim != self.expected_dimension:
                raise EmbeddingError(
                    f"Loaded model {self.model_name!r} reports dimension {actual_dim}, "
                    f"expected {self.expected_dimension}"
                )
        raw_max = getattr(model, "max_seq_length", 512)
        if isinstance(raw_max, int) and 0 < raw_max < 100_000:
            self._max_seq_length = raw_max
        if self._model_revision is None:
            self._model_revision = _detect_hf_revision(self.model_name)

    def get_tokenizer(self) -> TokenizerAdapter:
        """Return the model-aligned tokenizer without downloading full weights if not loaded."""
        if self._tokenizer_override is not None:
            return self._tokenizer_override
        cache_key = (self.model_name, self.device)
        if cache_key in _MODEL_CACHE and hasattr(_MODEL_CACHE[cache_key], "tokenizer"):
            return HuggingFaceTokenizerAdapter(
                self.model_name,
                hf_tokenizer=_MODEL_CACHE[cache_key].tokenizer,  # type: ignore[attr-defined]
            )
        return load_hf_tokenizer(self.model_name, local_files_only=self.local_files_only)

    def get_model_identity(self) -> EmbeddingModelIdentity:
        tokenizer = self.get_tokenizer()
        max_seq = min(self._max_seq_length, tokenizer.max_model_tokens)
        max_content = max(1, max_seq - tokenizer.special_token_overhead)
        revision = self._model_revision or _detect_hf_revision(self.model_name)
        return EmbeddingModelIdentity(
            model_name=self.model_name,
            storage_model_id=self.model_name,
            backend="bge_sentence_transformers",
            is_fixture=False,
            embedding_dimension=self.expected_dimension,
            max_seq_length=max_seq,
            max_content_tokens=max_content,
            normalize_embeddings=self.normalize_embeddings,
            document_encoding_version=DOCUMENT_ENCODING_VERSION,
            query_prefix=self.query_prefix,
            model_revision=revision,
        )

    def validate_embedding(self, vector: Sequence[float]) -> list[float]:
        return validate_embedding_vector(
            vector,
            self.expected_dimension,
            require_unit_norm=self.normalize_embeddings,
        )

    def _encode_batch(self, texts: list[str], *, batch_size: int) -> list[list[float]]:
        import torch

        model = self._get_model()
        with torch.inference_mode():
            raw = model.encode(  # type: ignore[attr-defined]
                texts,
                batch_size=batch_size,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] != len(texts):
            raise EmbeddingError(
                f"Model returned {arr.shape[0]} embeddings for {len(texts)} inputs"
            )
        return [self.validate_embedding(arr[i]) for i in range(arr.shape[0])]

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Encode document passages in batches without applying the retrieval query prefix."""
        if not texts:
            raise ValueError("texts must be a non-empty sequence of document strings")

        effective_batch = self.batch_size if batch_size is None else batch_size
        if effective_batch <= 0:
            raise ValueError(f"batch_size must be positive, got {effective_batch}")

        tokenizer = self.get_tokenizer()
        max_seq = min(self._max_seq_length, tokenizer.max_model_tokens)
        cleaned: list[str] = []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Document text at index {idx} must be a non-empty string")
            if self.query_prefix and text.lstrip().startswith(self.query_prefix):
                raise ValueError(
                    f"Document text at index {idx} must not include the retrieval query prefix"
                )
            tok_total = tokenizer.count_tokens_with_special(text)
            if tok_total > max_seq:
                raise ValueError(
                    f"Document text at index {idx} has {tok_total} tokens (including special "
                    f"tokens), exceeding model limit {max_seq}. Rechunk before embedding."
                )
            cleaned.append(text)

        return self._encode_batch(cleaned, batch_size=effective_batch)

    def encode_query(self, query: str) -> list[float]:
        """Encode a single search query using the BGE v1.5 short-query instruction."""
        prepared = prepare_bge_query(query, prefix=self.query_prefix)
        tokenizer = self.get_tokenizer()
        max_seq = min(self._max_seq_length, tokenizer.max_model_tokens)
        tok_total = tokenizer.count_tokens_with_special(prepared)
        if tok_total > max_seq:
            raise ValueError(
                f"Query exceeds model token limit ({tok_total} > {max_seq} tokens including "
                "special tokens and query prefix). Shorten the query rather than silently "
                "truncating constraints."
            )
        return self._encode_batch([prepared], batch_size=1)[0]


class OfflineHashEmbeddingService:
    """Deterministic hashed-term embedding fixture strictly for offline contract tests.

    Never interchangeable with real BGE embeddings (uses ``storage_model_id='offline-hash-v1'``).
    """

    def __init__(
        self,
        *,
        storage_model_id: str = OFFLINE_FIXTURE_MODEL,
        embedding_dimension: int = 384,
        max_seq_length: int = 512,
    ) -> None:
        if embedding_dimension <= 0:
            raise ValueError(f"embedding_dimension must be positive, got {embedding_dimension}")
        self.storage_model_id = storage_model_id
        self.embedding_dimension = embedding_dimension
        self.max_seq_length = max_seq_length
        self._tokenizer = DeterministicTestTokenizer(max_model_tokens=max_seq_length)

    def get_model_identity(self) -> EmbeddingModelIdentity:
        return EmbeddingModelIdentity(
            model_name=self.storage_model_id,
            storage_model_id=self.storage_model_id,
            backend="offline_hash_fixture",
            is_fixture=True,
            embedding_dimension=self.embedding_dimension,
            max_seq_length=self.max_seq_length,
            max_content_tokens=self._tokenizer.max_content_tokens,
            normalize_embeddings=True,
            document_encoding_version="offline-hash-bow-v1",
            query_prefix="",
            model_revision=None,
        )

    def validate_embedding(self, vector: Sequence[float]) -> list[float]:
        return validate_embedding_vector(
            vector,
            self.embedding_dimension,
            require_unit_norm=True,
        )

    def _hash_one(self, text: str) -> list[float]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must not be empty or whitespace-only")
        vec = np.zeros(self.embedding_dimension, dtype=np.float32)
        for term in re.findall(r"\w+", text.lower()):
            bucket = int(hashlib.sha256(term.encode("utf-8")).hexdigest(), 16) % (
                self.embedding_dimension
            )
            vec[bucket] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            raise ValueError("Input text produced a zero-norm offline fixture vector")
        vec = vec / norm
        return self.validate_embedding(vec)

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> list[list[float]]:
        if not texts:
            raise ValueError("texts must be a non-empty sequence of document strings")
        return [self._hash_one(t) for t in texts]

    def encode_query(self, query: str) -> list[float]:
        return self._hash_one(query)
