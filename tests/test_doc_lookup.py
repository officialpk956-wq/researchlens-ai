"""Unit tests for the Phase 4 deterministic DuckDB document metadata lookup tool."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import OfflineHashEmbeddingService
from src.rag.ingest import ingest_file
from src.rag.store import Store
from src.schemas import DocumentLookupInput
from src.tools.doc_lookup import Lookup, lookup, lookup_documents, make_doc_lookup_tool


def _populate_store(tmp_path: Path) -> tuple[Store, dict[str, str]]:
    store = Store(str(tmp_path / "meta.duckdb"), load_embedding_model=False)
    embedder = OfflineHashEmbeddingService(embedding_dimension=384)
    tok = DeterministicTestTokenizer()

    f1 = tmp_path / "baseline.md"
    f1.write_text("# Baseline\n\nBaseline accuracy is 80% on the test set.\n", encoding="utf-8")
    r1 = ingest_file(store, f1, tokenizer=tok, generate_embeddings=False)

    f2 = tmp_path / "proposed.md"
    f2.write_text("# Proposed\n\nProposed accuracy is 90% on the test set.\n", encoding="utf-8")
    r2 = ingest_file(store, f2, tokenizer=tok, generate_embeddings=False)

    # Embed f1 and f2 so they become 'indexed'
    store.embed_pending_documents(embedder)

    # Third document ingested WITHOUT embeddings -> awaiting_embeddings
    f3 = tmp_path / "draft_report (v2) [final].txt"
    f3.write_text("Preliminary results pending full embedding generation.\n", encoding="utf-8")
    r3 = ingest_file(store, f3, tokenizer=tok, generate_embeddings=False)

    assert r1.document_id is not None
    assert r2.document_id is not None
    assert r3.document_id is not None
    assert r3.status == "awaiting_embeddings"
    return store, {
        "baseline": r1.document_id,
        "proposed": r2.document_id,
        "draft": r3.document_id,
    }


def test_doc_lookup_empty_database(tmp_path: Path) -> None:
    store = Store(str(tmp_path / "empty.duckdb"), load_embedding_model=False)
    try:
        out_list = lookup_documents(store, DocumentLookupInput(operation="list"))
        assert out_list.success is True
        assert out_list.count == 0
        assert out_list.total_count == 0
        assert out_list.ready_count == 0
        assert out_list.awaiting_embeddings_count == 0
        assert out_list.filenames == []
        assert out_list.documents == []

        out_exists = lookup_documents(
            store, DocumentLookupInput(operation="exists", filename_filter="baseline.md")
        )
        assert out_exists.success is True
        assert out_exists.exists is False
    finally:
        store.close()


def test_doc_lookup_list_count_and_unready_distinction(tmp_path: Path) -> None:
    store, _ = _populate_store(tmp_path)
    try:
        # include_unready=True (default): sees all 3 docs and reports ready vs awaiting
        out_all = lookup_documents(store, DocumentLookupInput(operation="list"))
        assert out_all.success is True
        assert out_all.count == 3
        assert out_all.total_count == 3
        assert out_all.ready_count == 2
        assert out_all.awaiting_embeddings_count == 1
        assert "draft_report (v2) [final].txt" in out_all.filenames

        # include_unready=False: filters to retrieval-ready ('indexed') only
        out_ready = lookup_documents(
            store, DocumentLookupInput(operation="list", include_unready=False)
        )
        assert out_ready.count == 2
        assert out_ready.total_count == 3
        assert out_ready.ready_count == 2
        assert out_ready.awaiting_embeddings_count == 1
        assert set(out_ready.filenames) == {"baseline.md", "proposed.md"}

        out_count = lookup_documents(
            store, DocumentLookupInput(operation="count", include_unready=False)
        )
        assert out_count.success is True
        assert out_count.count == 2
        assert out_count.documents == []
        assert out_count.filenames == []
    finally:
        store.close()


def test_doc_lookup_details_exists_special_chars_and_missing(tmp_path: Path) -> None:
    store, ids = _populate_store(tmp_path)
    try:
        # Details by document_id
        det = lookup_documents(
            store, DocumentLookupInput(operation="details", document_id=ids["baseline"])
        )
        assert det.success is True
        assert det.exists is True
        assert len(det.documents) == 1
        doc = det.documents[0]
        assert doc.filename == "baseline.md"
        assert doc.file_type == "md"
        assert doc.page_count is None
        assert doc.chunk_count >= 1
        assert doc.ingestion_status == "indexed"

        # Special characters in filename
        special = lookup_documents(
            store,
            DocumentLookupInput(
                operation="details",
                filename_filter="draft_report (v2) [final].txt",
            ),
        )
        assert special.success is True
        assert special.documents[0].ingestion_status == "awaiting_embeddings"

        # Unknown document_id
        missing = lookup_documents(
            store, DocumentLookupInput(operation="details", document_id="doc_nonexistent")
        )
        assert missing.success is False
        assert missing.exists is False
        assert missing.error_code == "DOCUMENT_NOT_FOUND"

        # Exists without selector returns controlled error
        no_sel = lookup_documents(store, DocumentLookupInput(operation="exists"))
        assert no_sel.success is False
        assert no_sel.error_code == "MISSING_SELECTOR"

        # SQL-injection-like string is safely parameterized and never crashes
        sqli = lookup_documents(
            store,
            DocumentLookupInput(
                operation="exists",
                filename_filter="baseline.md' OR '1'='1",
            ),
        )
        assert sqli.success is True
        assert sqli.exists is False
    finally:
        store.close()


def test_doc_lookup_respects_canonical_dedup_and_never_runs_vector_search(tmp_path: Path) -> None:
    store, _ = _populate_store(tmp_path)
    try:
        # Ingest a duplicate file with identical content to baseline.md
        dup = tmp_path / "baseline_copy.md"
        dup.write_text(
            "# Baseline\n\nBaseline accuracy is 80% on the test set.\n", encoding="utf-8"
        )
        res = ingest_file(
            store, dup, tokenizer=DeterministicTestTokenizer(), generate_embeddings=False
        )
        assert res.status == "skipped_duplicate"

        # Verify lookup never invokes Store.search or embedding generation
        with patch.object(Store, "search", side_effect=AssertionError("search must not run")):
            out = lookup_documents(store, DocumentLookupInput(operation="list"))
            assert out.total_count == 3
            assert "baseline_copy.md" not in out.filenames

            tool_fn = make_doc_lookup_tool(store)
            payload = tool_fn("count", include_unready=False)
            assert payload["success"] is True
            assert payload["count"] == 2
            assert payload["ready_count"] == 2

            # Legacy adapter compatibility
            inv = lookup(store.db, Lookup(operation="list"))
            assert inv.count == 3
            assert "baseline.md" in inv.filenames
    finally:
        store.close()


def test_doc_lookup_rejects_unsupported_operation() -> None:
    with pytest.raises(ValidationError):
        DocumentLookupInput(operation="delete_all")  # type: ignore[arg-type]
