"""Phase 3 tests for DuckDB exact cosine search, scope filtering, isolation, and BGE acceptance."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.config import ROOT
from src.rag.chunking import DeterministicTestTokenizer, load_hf_tokenizer
from src.rag.embeddings import (
    BGE_SMALL_MODEL,
    BGEEmbeddingService,
    OfflineHashEmbeddingService,
    validate_embedding_vector,
)
from src.rag.ingest import ingest, ingest_file
from src.rag.retrieve import retrieve
from src.rag.store import Store
from src.schemas import EmbeddingModelIdentity, RetrievalRequest, RetrievalResult


class _OrthogonalEmbeddingService:
    """Deterministic orthogonal vector backend for exact mathematical cosine verification."""

    def __init__(self, storage_model_id: str = "ortho-test-v1", dim: int = 384) -> None:
        self.storage_model_id = storage_model_id
        self.dim = dim
        self.doc_calls = 0

    def get_model_identity(self) -> EmbeddingModelIdentity:
        return EmbeddingModelIdentity(
            model_name=self.storage_model_id,
            storage_model_id=self.storage_model_id,
            backend="bge_sentence_transformers",
            is_fixture=False,
            embedding_dimension=self.dim,
            max_seq_length=512,
            max_content_tokens=510,
            normalize_embeddings=True,
        )

    def validate_embedding(self, vector: list[float]) -> list[float]:
        return validate_embedding_vector(vector, self.dim, require_unit_norm=True)

    def _vec_for(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        low = text.lower()
        if "axis_x" in low:
            vec[0] = 1.0
        elif "axis_neg_x" in low:
            vec[0] = -1.0
        elif "axis_y" in low:
            vec[1] = 1.0
        elif "axis_diag" in low:
            vec[0] = 1.0 / math.sqrt(2.0)
            vec[1] = 1.0 / math.sqrt(2.0)
        else:
            vec[2] = 1.0
        return self.validate_embedding(vec.tolist())

    def encode_documents(
        self, texts: list[str], *, batch_size: int | None = None
    ) -> list[list[float]]:
        self.doc_calls += 1
        return [self._vec_for(t) for t in texts]

    def encode_query(self, query: str) -> list[float]:
        return self._vec_for(query)


def test_exact_cosine_math_tie_breaking_and_limits(tmp_path: Path) -> None:
    tok = DeterministicTestTokenizer()
    svc = _OrthogonalEmbeddingService()

    (tmp_path / "x.md").write_text("axis_x identical match", encoding="utf-8")
    (tmp_path / "diag.md").write_text("axis_diag 45 degree match", encoding="utf-8")
    (tmp_path / "y.md").write_text("axis_y orthogonal match", encoding="utf-8")
    (tmp_path / "neg.md").write_text("axis_neg_x opposite match", encoding="utf-8")

    with Store(":memory:", offline=False, load_embedding_model=False) as store:
        ingest(store, tmp_path, tokenizer=tok, generate_embeddings=False)
        embed_res = store.embed_pending_documents(svc)
        assert embed_res["documents_embedded"] == 4
        assert embed_res["chunks_embedded"] == 4
        assert store.check_integrity(embedding_model=svc.storage_model_id)["is_clean"] is True

        # Re-running embed_pending_documents reuses all compatible embeddings (0 extra encode calls)
        calls_before = svc.doc_calls
        reused = store.embed_pending_documents(svc)
        assert reused["documents_reused"] == 4
        assert reused["documents_embedded"] == 0
        assert svc.doc_calls == calls_before

        res = retrieve(
            store,
            RetrievalRequest(query="axis_x", candidate_top_k=10, final_top_k=4),
            svc,
        )
        assert res.status == "ok"
        assert [c.filename for c in res.selected_chunks] == ["x.md", "diag.md", "y.md", "neg.md"]
        assert res.selected_chunks[0].score == pytest.approx(1.0, abs=1e-4)
        assert res.selected_chunks[1].score == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-4)
        assert res.selected_chunks[2].score == pytest.approx(0.0, abs=1e-4)
        assert res.selected_chunks[3].score == pytest.approx(-1.0, abs=1e-4)

        # Final top-k limit strictly respected
        res_top2 = retrieve(
            store,
            RetrievalRequest(query="axis_x", candidate_top_k=3, final_top_k=2),
            svc,
        )
        assert res_top2.candidate_count == 3
        assert res_top2.selected_count == 2
        assert [c.filename for c in res_top2.selected_chunks] == ["x.md", "diag.md"]

        # Valid JSON round-trip
        parsed = RetrievalResult.model_validate_json(res_top2.model_dump_json())
        assert parsed == res_top2


def test_document_scope_filtering_empty_unknown_and_out_of_scope(tmp_path: Path) -> None:
    tok = DeterministicTestTokenizer()
    svc = _OrthogonalEmbeddingService()

    (tmp_path / "baseline.md").write_text("axis_y baseline content", encoding="utf-8")
    (tmp_path / "proposed.md").write_text("axis_x strongest outside baseline", encoding="utf-8")
    (tmp_path / "notes.md").write_text("axis_diag notes content", encoding="utf-8")

    with Store(":memory:", offline=False, load_embedding_model=False) as store:
        ingest(store, tmp_path, tokenizer=tok, generate_embeddings=False)
        store.embed_pending_documents(svc)

        base_id = store.get_document_by_filename("baseline.md").document_id  # type: ignore[union-attr]
        prop_id = store.get_document_by_filename("proposed.md").document_id  # type: ignore[union-attr]

        # Query strongest match is in proposed.md, but scope restricts strictly to baseline.md
        scoped_base = retrieve(
            store,
            RetrievalRequest(query="axis_x", document_ids=[base_id]),
            svc,
        )
        assert scoped_base.status == "ok"
        assert [c.filename for c in scoped_base.selected_chunks] == ["baseline.md"]

        # Restrict to proposed.md by filename
        scoped_prop = retrieve(
            store,
            RetrievalRequest(query="axis_x", filenames=["proposed.md"]),
            svc,
        )
        assert scoped_prop.status == "ok"
        assert [c.filename for c in scoped_prop.selected_chunks] == ["proposed.md"]

        # Multi-document scope with duplicate IDs deduplicated
        scoped_both = retrieve(
            store,
            RetrievalRequest(query="axis_x", document_ids=[base_id, prop_id, base_id]),
            svc,
        )
        assert scoped_both.status == "ok"
        assert scoped_both.resolved_document_ids == [base_id, prop_id]
        assert {c.filename for c in scoped_both.selected_chunks} == {"baseline.md", "proposed.md"}

        # Explicit empty scope must NEVER broaden to unrestricted search
        empty_scope = retrieve(store, RetrievalRequest(query="axis_x", document_ids=[]), svc)
        assert empty_scope.status == "empty_scope"
        assert empty_scope.selected_chunks == []

        # Unknown document ID must NEVER broaden to unrestricted search
        unknown_scope = retrieve(
            store,
            RetrievalRequest(query="axis_x", document_ids=["nonexistent-doc-id"]),
            svc,
        )
        assert unknown_scope.status == "empty_scope"
        assert unknown_scope.selected_chunks == []
        assert any("Unknown document_id" in w for w in unknown_scope.warnings)


def test_empty_kb_unready_docs_and_strict_fixture_vs_real_isolation(tmp_path: Path) -> None:
    tok = DeterministicTestTokenizer()
    fixture_svc = OfflineHashEmbeddingService()
    real_like_svc = _OrthogonalEmbeddingService(storage_model_id=BGE_SMALL_MODEL)

    doc_path = tmp_path / "doc.md"
    doc_path.write_text("# Doc\n\naxis_x test passage about DuckDB.", encoding="utf-8")

    with Store(":memory:", offline=True) as store:
        # 1. Empty KB
        empty_res = retrieve(store, RetrievalRequest(query="DuckDB"), real_like_svc)
        assert empty_res.status == "empty_knowledge_base"

        # 2. Unready document (awaiting_embeddings) excluded
        ingest_file(store, doc_path, tokenizer=tok, generate_embeddings=False)
        unready_res = retrieve(store, RetrievalRequest(query="DuckDB"), real_like_svc)
        assert unready_res.status == "no_compatible_embeddings"
        assert unready_res.selected_chunks == []

        # 3. Index with OFFLINE FIXTURE embeddings -> fixture works, REAL retrieval refuses
        store.embed_pending_documents(fixture_svc)
        fixture_res = retrieve(store, RetrievalRequest(query="DuckDB"), fixture_svc)
        assert fixture_res.status == "ok"
        assert fixture_res.is_fixture_backend is True

        cross_res = retrieve(store, RetrievalRequest(query="DuckDB"), real_like_svc)
        assert cross_res.status == "no_compatible_embeddings"
        assert cross_res.is_fixture_backend is False
        assert cross_res.selected_chunks == []
        assert any("excluded" in w.lower() for w in cross_res.warnings)


def test_partial_embeddings_repaired_and_failed_replacement_rolls_back(tmp_path: Path) -> None:
    tok = DeterministicTestTokenizer()
    svc_v1 = _OrthogonalEmbeddingService(storage_model_id="model-v1")
    svc_v2 = _OrthogonalEmbeddingService(storage_model_id="model-v2")

    db_path = tmp_path / "lifecycle.duckdb"
    doc = tmp_path / "multi.md"
    doc.write_text("# Sec1\n\naxis_x one.\n\n# Sec2\n\naxis_y two.", encoding="utf-8")

    def boom() -> None:
        raise RuntimeError("Simulated rollback failure")

    with Store(db_path, offline=False, load_embedding_model=False) as store:
        res = ingest_file(store, doc, tokenizer=tok, generate_embeddings=False)
        doc_id = res.document_id or ""
        store.embed_pending_documents(svc_v1)
        assert store.count_compatible_embeddings(doc_id, "model-v1", 384) == 2

        # Failed v2 replacement rolls back and preserves v1 embeddings intact
        with pytest.raises(RuntimeError, match="Simulated rollback failure"):
            store.embed_pending_documents(svc_v2, _before_commit_hook=boom)
        assert store.count_compatible_embeddings(doc_id, "model-v1", 384) == 2
        assert store.count_compatible_embeddings(doc_id, "model-v2", 384) == 0

        # Simulate partial missing embedding (delete 1 of 2 rows) -> repaired cleanly
        first_chunk = store.get_chunks(doc_id)[0].chunk_id
        store.db.execute("DELETE FROM embeddings WHERE chunk_id = ?", [first_chunk])
        assert store.count_compatible_embeddings(doc_id, "model-v1", 384) == 1
        repaired = store.embed_pending_documents(svc_v1)
        assert repaired["documents_embedded"] == 1
        assert store.count_compatible_embeddings(doc_id, "model-v1", 384) == 2
        assert store.check_integrity(embedding_model="model-v1")["is_clean"] is True

    # Reopen persisted database and verify vectors remain queryable
    with Store(db_path, offline=False, load_embedding_model=False) as reopened:
        re_res = retrieve(reopened, RetrievalRequest(query="axis_x"), svc_v1)
        assert re_res.status == "ok"
        assert re_res.selected_chunks[0].score == pytest.approx(1.0, abs=1e-4)


def test_real_bge_small_end_to_end_acceptance(tmp_path: Path) -> None:
    """Real BAAI/bge-small-en-v1.5 acceptance test against enriched sample_docs in DuckDB."""
    svc = BGEEmbeddingService(BGE_SMALL_MODEL, device="cpu")
    tok = load_hf_tokenizer(BGE_SMALL_MODEL)
    db_path = tmp_path / "bge_acceptance.duckdb"

    with Store(db_path, offline=False, load_embedding_model=False) as store:
        ingest(store, ROOT / "data" / "sample_docs", tokenizer=tok, generate_embeddings=False)
        embed_stats = store.embed_pending_documents(svc)
        assert embed_stats["documents_embedded"] == 4
        assert embed_stats["chunks_embedded"] == 24
        assert store.check_integrity(embedding_model=BGE_SMALL_MODEL)["is_clean"] is True

        # 1. Baseline accuracy query retrieves 80% evidence
        r_base = retrieve(
            store,
            RetrievalRequest(query="According to the baseline report what accuracy was achieved?"),
            svc,
        )
        assert r_base.status == "ok"
        assert any("80%" in c.text and c.filename == "baseline.md" for c in r_base.selected_chunks)

        # 2. Proposed accuracy query retrieves 90% evidence
        r_prop = retrieve(
            store,
            RetrievalRequest(query="What accuracy did the proposed classifier achieve?"),
            svc,
        )
        assert r_prop.status == "ok"
        assert any("90%" in c.text and c.filename == "proposed.md" for c in r_prop.selected_chunks)

        # 3. Paraphrased experimental question retrieves relevant evidence
        r_para = retrieve(
            store,
            RetrievalRequest(
                query="Why does averaging token vectors lose information on multi-clause sentences?"
            ),
            svc,
        )
        assert r_para.status == "ok"
        assert any("Mean pooling discards" in c.text for c in r_para.selected_chunks)

        # 4. Document-scoped request strictly excludes other documents
        r_scoped = retrieve(
            store,
            RetrievalRequest(
                query="What accuracy did the proposed classifier achieve?",
                filenames=["baseline.md"],
            ),
            svc,
        )
        assert r_scoped.status == "ok"
        assert all(c.filename == "baseline.md" for c in r_scoped.selected_chunks)

        # 5. Hybrid comparison query retrieves evidence from BOTH baseline.md and proposed.md
        r_hybrid = retrieve(
            store,
            RetrievalRequest(
                query=(
                    "Calculate the relative accuracy improvement from baseline to proposed "
                    "model in the reports."
                )
            ),
            svc,
        )
        assert r_hybrid.status == "ok"
        hybrid_files = {c.filename for c in r_hybrid.selected_chunks}
        assert {"baseline.md", "proposed.md"}.issubset(hybrid_files)
