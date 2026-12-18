"""Unit tests for the Phase 4 structured search_documents tool adapter."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import OfflineHashEmbeddingService
from src.rag.ingest import ingest_file
from src.rag.store import Store
from src.tools.search_documents import (
    SearchDocumentsInput,
    make_search_documents_tool,
    search_documents,
)


def _build_indexed_store(
    tmp_path: Path,
) -> tuple[Store, OfflineHashEmbeddingService, dict[str, str]]:
    store = Store(str(tmp_path / "search_tool.duckdb"), load_embedding_model=False)
    embedder = OfflineHashEmbeddingService(embedding_dimension=384)
    tok = DeterministicTestTokenizer()

    docs = {
        "a": (
            "alpha.md",
            "# Alpha Study\n\nAlpha baseline accuracy reached 80% on benchmark X.\n",
        ),
        "b": (
            "beta.md",
            "# Beta Study\n\nBeta proposed accuracy reached 90% on benchmark X.\n",
        ),
        "c": (
            "gamma.md",
            "# Gamma Secret\n\nGamma confidential accuracy is 99% on secret benchmark Z.\n",
        ),
    }
    ids: dict[str, str] = {}
    for key, (name, text) in docs.items():
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        res = ingest_file(store, path, tokenizer=tok, generate_embeddings=False)
        assert res.document_id is not None
        ids[key] = res.document_id
    store.embed_pending_documents(embedder)
    return store, embedder, ids


def test_search_documents_basic_and_metadata_preservation(tmp_path: Path) -> None:
    store, embedder, _ = _build_indexed_store(tmp_path)
    try:
        res = search_documents(
            store,
            embedder,
            SearchDocumentsInput(query="accuracy on benchmark X", top_k=2),
            max_top_k=4,
        )
        assert res.status == "ok"
        assert res.selected_count == 2
        assert res.is_fixture_backend is True
        assert res.embedding_model == embedder.get_model_identity().storage_model_id
        for chunk in res.selected_chunks:
            assert chunk.chunk_id
            assert chunk.document_id
            assert chunk.filename.endswith(".md")
            assert chunk.text
            assert chunk.score_type == "cosine"
    finally:
        store.close()


def test_search_documents_application_scope_takes_precedence(tmp_path: Path) -> None:
    """Allowed = [A, B], model requests [B, C] -> MUST return only B, NEVER C."""
    store, embedder, ids = _build_indexed_store(tmp_path)
    try:
        res = search_documents(
            store,
            embedder,
            SearchDocumentsInput(
                query="confidential accuracy 99%",
                document_ids=[ids["b"], ids["c"]],
                top_k=4,
            ),
            allowed_document_ids=[ids["a"], ids["b"]],
            max_top_k=4,
        )
        assert res.status == "ok"
        assert res.selected_count >= 1
        returned_doc_ids = {c.document_id for c in res.selected_chunks}
        assert returned_doc_ids == {ids["b"]}
        assert ids["c"] not in returned_doc_ids
        assert any("Excluded unauthorized document_id" in w for w in res.warnings)
    finally:
        store.close()


def test_search_documents_disjoint_and_empty_scope_never_broadens(tmp_path: Path) -> None:
    store, embedder, ids = _build_indexed_store(tmp_path)
    try:
        # Disjoint: allowed=[A], requested=[C] -> empty_scope
        disjoint = search_documents(
            store,
            embedder,
            SearchDocumentsInput(query="gamma", document_ids=[ids["c"]]),
            allowed_document_ids=[ids["a"]],
        )
        assert disjoint.status == "empty_scope"
        assert disjoint.selected_chunks == []

        # Explicit empty list requested -> empty_scope
        empty_req = search_documents(
            store,
            embedder,
            SearchDocumentsInput(query="alpha", document_ids=[]),
        )
        assert empty_req.status == "empty_scope"
        assert empty_req.selected_chunks == []

        # Unknown document ID -> empty_scope
        unknown = search_documents(
            store,
            embedder,
            SearchDocumentsInput(query="alpha", document_ids=["doc_unknown_999"]),
        )
        assert unknown.status == "empty_scope"
        assert unknown.selected_chunks == []

        # Application policy permits zero docs -> empty_scope
        zero_allowed = search_documents(
            store,
            embedder,
            SearchDocumentsInput(query="alpha"),
            allowed_document_ids=[],
        )
        assert zero_allowed.status == "empty_scope"
        assert zero_allowed.selected_chunks == []
    finally:
        store.close()


def test_search_documents_validation_limits_empty_kb_and_incompatible_backend(
    tmp_path: Path,
) -> None:
    # Empty KB
    empty_store = Store(str(tmp_path / "empty.duckdb"), load_embedding_model=False)
    embedder = OfflineHashEmbeddingService(embedding_dimension=384)
    try:
        res_empty = search_documents(empty_store, embedder, SearchDocumentsInput(query="anything"))
        assert res_empty.status == "empty_knowledge_base"
        assert res_empty.selected_chunks == []
    finally:
        empty_store.close()

    store, embedder, _ = _build_indexed_store(tmp_path)
    try:
        # top_k exceeding max_top_k is rejected cleanly
        over = search_documents(
            store,
            embedder,
            SearchDocumentsInput(query="alpha", top_k=10),
            max_top_k=4,
        )
        assert over.status == "error"
        assert over.selected_chunks == []
        assert any("exceeds configured maximum limit" in w for w in over.warnings)

        # Incompatible embedding backend identity returns no_compatible_embeddings
        other_embedder = OfflineHashEmbeddingService(
            embedding_dimension=384, storage_model_id="offline-hash-other-space"
        )
        incompat = search_documents(
            store,
            other_embedder,
            SearchDocumentsInput(query="alpha", top_k=2),
        )
        assert incompat.status == "no_compatible_embeddings"
        assert incompat.selected_chunks == []
    finally:
        store.close()

    with pytest.raises(ValidationError):
        SearchDocumentsInput(query="   ")

    with pytest.raises(ValidationError):
        SearchDocumentsInput(query="alpha", top_k=0)


def test_search_documents_agno_tool_factory_binds_dependencies_and_scope(tmp_path: Path) -> None:
    store, embedder, ids = _build_indexed_store(tmp_path)
    try:
        tool_fn = make_search_documents_tool(
            store,
            embedder,
            allowed_document_ids=[ids["a"]],
            max_top_k=2,
        )
        # Model attempts to request C, but bound allowed_document_ids=[A] blocks it
        payload = tool_fn("gamma confidential", document_ids=[ids["c"]], top_k=2)
        assert payload["status"] == "empty_scope"
        assert payload["selected_chunks"] == []

        # Valid call within bound scope returns only A
        ok_payload = tool_fn("alpha accuracy", top_k=2)
        assert ok_payload["status"] == "ok"
        assert all(c["document_id"] == ids["a"] for c in ok_payload["selected_chunks"])
    finally:
        store.close()
