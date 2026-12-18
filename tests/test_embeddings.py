"""Phase 3 tests for real BGE embedding service, validation, and offline fixture isolation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import (
    BGE_QUERY_PREFIX,
    BGE_SMALL_MODEL,
    BGEEmbeddingService,
    EmbeddingError,
    OfflineHashEmbeddingService,
    prepare_bge_query,
    validate_embedding_vector,
)


class _StubModel:
    """Deterministic unit-norm stub for testing BGEEmbeddingService without touching disk/net."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.max_seq_length = 512
        self.calls: list[list[str]] = []

    def get_embedding_dimension(self) -> int:
        return self.dim

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.calls.append(list(texts))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            idx = sum(ord(ch) for ch in text) % self.dim
            out[i, idx] = 1.0
            out[i, (idx + 1) % self.dim] = 0.5
            if normalize_embeddings:
                out[i] /= np.linalg.norm(out[i])
        return out


def test_validate_embedding_vector_rules() -> None:
    unit = np.zeros(384, dtype=np.float32)
    unit[0] = 1.0
    valid = validate_embedding_vector(unit.tolist(), 384, require_unit_norm=True)
    assert len(valid) == 384
    assert math.isclose(float(np.linalg.norm(valid)), 1.0, abs_tol=1e-5)

    # Wrong dimension
    with pytest.raises(ValueError, match="dimension"):
        validate_embedding_vector([1.0, 0.0], 384)

    # NaN rejected
    bad_nan = [float("nan")] + [0.0] * 383
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_embedding_vector(bad_nan, 384)

    # Infinity rejected
    bad_inf = [float("inf")] + [0.0] * 383
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_embedding_vector(bad_inf, 384)

    # Zero-norm rejected
    with pytest.raises(ValueError, match="zero"):
        validate_embedding_vector([0.0] * 384, 384)

    # Non-unit norm rejected when require_unit_norm=True
    non_unit = [2.0] + [0.0] * 383
    with pytest.raises(ValueError, match="not unit-normalized"):
        validate_embedding_vector(non_unit, 384, require_unit_norm=True)


def test_query_prefix_and_document_vs_query_distinction() -> None:
    q = "What was the baseline accuracy?"
    prepared = prepare_bge_query(q)
    assert prepared == BGE_QUERY_PREFIX + q
    # Must never duplicate prefix
    assert prepare_bge_query(prepared) == prepared

    with pytest.raises(ValueError, match="empty"):
        prepare_bge_query("   ")

    stub = _StubModel(384)
    svc = BGEEmbeddingService(
        BGE_SMALL_MODEL,
        tokenizer=DeterministicTestTokenizer(),
        _model_override=stub,
    )

    doc_vecs = svc.encode_documents(["Passage one.", "Passage two."], batch_size=2)
    assert len(doc_vecs) == 2
    assert stub.calls[-1] == ["Passage one.", "Passage two."]
    assert not stub.calls[-1][0].startswith(BGE_QUERY_PREFIX)

    q_vec = svc.encode_query(q)
    assert len(q_vec) == 384
    assert stub.calls[-1] == [BGE_QUERY_PREFIX + q]

    # Documents accidentally prefixed with query instruction are rejected
    with pytest.raises(ValueError, match="query prefix"):
        svc.encode_documents([BGE_QUERY_PREFIX + "Passage one."])

    # Empty inputs rejected
    with pytest.raises(ValueError, match="non-empty"):
        svc.encode_documents([])
    with pytest.raises(ValueError, match="non-empty"):
        svc.encode_documents(["   "])


def test_oversized_document_and_query_rejected_without_silent_truncation() -> None:
    stub = _StubModel(384)
    svc = BGEEmbeddingService(
        BGE_SMALL_MODEL,
        tokenizer=DeterministicTestTokenizer(max_model_tokens=512, special_token_overhead=2),
        _model_override=stub,
    )

    oversized = " ".join(f"tok{i}" for i in range(520))
    with pytest.raises(ValueError, match="exceeding model limit 512"):
        svc.encode_documents([oversized])

    with pytest.raises(ValueError, match="Query exceeds model token limit"):
        svc.encode_query(oversized)


def test_no_silent_fallback_when_model_load_fails() -> None:
    svc = BGEEmbeddingService(
        "nonexistent-org-xyz/nonexistent-bge-model-999999",
        tokenizer=DeterministicTestTokenizer(),
    )
    with pytest.raises(EmbeddingError, match="Offline fixture fallback is disabled"):
        svc.encode_query("test query")


def test_offline_hash_embedding_service_identity_and_validation() -> None:
    fixture = OfflineHashEmbeddingService()
    ident = fixture.get_model_identity()
    assert ident.is_fixture is True
    assert ident.backend == "offline_hash_fixture"
    assert ident.storage_model_id == "offline-hash-v1"
    assert ident.embedding_dimension == 384

    vecs = fixture.encode_documents(["DuckDB stores embeddings.", "Baseline 80% accuracy."])
    assert len(vecs) == 2
    assert all(math.isclose(float(np.linalg.norm(v)), 1.0, abs_tol=1e-4) for v in vecs)

    with pytest.raises(ValueError, match="empty"):
        fixture.encode_query("  ")
    with pytest.raises(ValueError, match="zero-norm"):
        fixture.encode_query("!!! ??? ---")


def test_real_bge_small_model_encoding_and_process_reuse() -> None:
    """Real BGE-small integration test verifying dimensions, float32 norms, and cache reuse."""
    svc_a = BGEEmbeddingService(BGE_SMALL_MODEL, device="cpu")
    svc_b = BGEEmbeddingService(BGE_SMALL_MODEL, device="cpu")

    ident = svc_a.get_model_identity()
    assert ident.model_name == BGE_SMALL_MODEL
    assert ident.storage_model_id == BGE_SMALL_MODEL
    assert ident.is_fixture is False
    assert ident.embedding_dimension == 384
    assert ident.max_seq_length == 512
    assert ident.query_prefix == BGE_QUERY_PREFIX

    docs = [
        "The baseline classifier achieved 80% accuracy on EXP-SYN-BASE-01 with LR_BASE=1.0e-3.",
        "Unicode NFC preserves alpha=0.05, beta=0.99, Delta=-12.5%, L_CE = -(1/N)*sum(y*log(p)).",
    ]
    doc_vecs = svc_a.encode_documents(docs, batch_size=2)
    q_vec = svc_b.encode_query("What accuracy did the baseline model achieve?")

    # Process-wide cache reuses the exact same underlying model instance
    assert svc_a._get_model() is svc_b._get_model()

    assert len(doc_vecs) == 2
    for v in [*doc_vecs, q_vec]:
        assert len(v) == 384
        arr = np.asarray(v, dtype=np.float32)
        assert np.all(np.isfinite(arr))
        assert math.isclose(float(np.linalg.norm(arr)), 1.0, abs_tol=1e-3)

    # Semantic check: accuracy query is closer to accuracy doc than normalization doc
    sim_acc = float(np.dot(q_vec, doc_vecs[0]))
    sim_norm = float(np.dot(q_vec, doc_vecs[1]))
    assert sim_acc > sim_norm


def test_local_files_only_cached_load_and_missing_model_failure() -> None:
    """Verify local_files_only=True loads cached BGE offline and fails clearly if uncached."""
    cached_svc = BGEEmbeddingService(BGE_SMALL_MODEL, device="cpu", local_files_only=True)
    vec = cached_svc.encode_query("What accuracy did the baseline achieve?")
    assert len(vec) == 384
    assert math.isclose(float(np.linalg.norm(vec)), 1.0, abs_tol=1e-3)

    missing_svc = BGEEmbeddingService(
        "nonexistent-org-xyz/not-cached-offline-model",
        device="cpu",
        local_files_only=True,
        tokenizer=DeterministicTestTokenizer(),
    )
    with pytest.raises(EmbeddingError, match="local_files_only=True"):
        missing_svc.encode_query("offline query")
