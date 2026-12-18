"""Phase 2 tests for DuckDB schema, transactions, rollbacks, reopening, and compatibility."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from src.config import ROOT
from src.rag.chunking import DeterministicTestTokenizer
from src.rag.ingest import ingest, ingest_file
from src.rag.store import SchemaCompatibilityError, Store
from src.schemas import DocumentChunk, DocumentMetadata
from src.tools.doc_lookup import Lookup, lookup


def test_schema_initialization_idempotency_and_reopening(tmp_path: Path) -> None:
    db_path = tmp_path / "knowledge.duckdb"
    tok = DeterministicTestTokenizer()

    # First open: initialize schema and ingest sample docs
    with Store(db_path, offline=True) as store:
        results = ingest(store, ROOT / "data" / "sample_docs", tokenizer=tok)
        assert len(results) == 4
        docs_before = store.list_documents()
        chunk_counts_before = {d.filename: d.chunk_count for d in docs_before}

    # Reopen persisted database: idempotent schema init, all records preserved
    with Store(db_path, offline=True) as reopened:
        docs_after = reopened.list_documents()
        assert [d.filename for d in docs_after] == [
            "baseline.md",
            "notes.md",
            "proposed.md",
            "untrusted.md",
        ]
        assert {d.filename: d.chunk_count for d in docs_after} == chunk_counts_before
        assert reopened.count_orphaned_embeddings() == 0

        # Compatible with existing doc_lookup tool
        inv_count = lookup(reopened.db, Lookup(operation="count"))
        assert inv_count.count == 4
        inv_list = lookup(reopened.db, Lookup(operation="list"))
        assert inv_list.filenames == ["baseline.md", "notes.md", "proposed.md", "untrusted.md"]

        # Re-ingesting after reopen skips duplicates without writing new chunks
        second_results = ingest(reopened, ROOT / "data" / "sample_docs", tokenizer=tok)
        assert all(r.status == "skipped_duplicate" for r in second_results)


def test_transaction_rollback_on_initial_failure_and_failed_replacement(tmp_path: Path) -> None:
    db_path = tmp_path / "rollback.duckdb"
    tok = DeterministicTestTokenizer()
    doc_path = tmp_path / "report.md"
    doc_path.write_text("# Report\n\nVersion one verified content.", encoding="utf-8")

    def boom() -> None:
        raise RuntimeError("Simulated persistence failure before commit")

    with Store(db_path, offline=True) as store:
        # 1. Failed initial insert leaves zero partial records
        failed_initial = ingest_file(store, doc_path, tokenizer=tok, _before_commit_hook=boom)
        assert failed_initial.status == "failed"
        assert failed_initial.readiness == "not_indexed"
        assert store.list_documents() == []
        assert store.count_all_embeddings() == 0

        # 2. Successful v1 insert
        ok_v1 = ingest_file(store, doc_path, tokenizer=tok)
        assert ok_v1.status == "indexed"
        doc_id = ok_v1.document_id or ""
        v1_meta = store.get_document_by_id(doc_id)
        v1_chunks = store.get_chunks(doc_id)
        assert v1_meta is not None and len(v1_chunks) == 1
        assert "Version one" in v1_chunks[0].text

        # 3. Failed v2 replacement rolls back and preserves valid v1 content intact
        doc_path.write_text("# Report\n\nVersion two corrupted transaction.", encoding="utf-8")
        failed_v2 = ingest_file(store, doc_path, tokenizer=tok, _before_commit_hook=boom)
        assert failed_v2.status == "failed"
        assert failed_v2.readiness == "not_indexed"

        preserved_meta = store.get_document_by_id(doc_id)
        preserved_chunks = store.get_chunks(doc_id)
        assert preserved_meta is not None
        assert preserved_meta.sha256 == v1_meta.sha256
        assert [c.chunk_id for c in preserved_chunks] == [c.chunk_id for c in v1_chunks]
        assert "Version one" in preserved_chunks[0].text
        assert store.count_all_embeddings(doc_id) == 1
        assert store.count_orphaned_embeddings() == 0


def test_delete_document_and_incompatible_embedding_invalidation(tmp_path: Path) -> None:
    tok = DeterministicTestTokenizer()
    doc_path = tmp_path / "doc.md"
    doc_path.write_text("# Title\n\nSome searchable facts about DuckDB.", encoding="utf-8")

    with Store(":memory:", offline=True, embedding_model="offline-hash-v1") as store:
        res = ingest_file(store, doc_path, tokenizer=tok)
        doc_id = res.document_id or ""
        assert store.search("DuckDB")

        # Switching active embedding model without re-embedding prevents cross-space retrieval
        store.embedding_model = "offline-hash-v2"
        assert store.search("DuckDB") == []

        removed = store.invalidate_incompatible_embeddings("offline-hash-v2", 384)
        assert removed == 1
        meta = store.get_document_by_id(doc_id)
        assert meta is not None
        assert meta.ingestion_status == "awaiting_embeddings"
        assert store.count_all_embeddings() == 0

        # Deleting the document removes chunks and metadata cleanly
        assert store.delete_document(doc_id) is True
        assert store.get_document_by_id(doc_id) is None
        assert store.get_chunks(doc_id) == []
        assert store.count_orphaned_embeddings() == 0
        assert store.delete_document(doc_id) is False


def test_invalid_metadata_and_incompatible_vectors_rejected() -> None:
    sha = "c" * 64
    chunk = DocumentChunk(
        chunk_id="c:0",
        document_id="d1",
        filename="bad.md",
        chunk_index=0,
        text="Valid chunk text.",
        token_count=3,
        source_start=0,
        source_end=17,
        content_hash=sha,
        indexing_fingerprint="fp1",
    )
    meta = DocumentMetadata(
        document_id="d1",
        filename="bad.md",
        file_type="md",
        chunk_count=1,
        sha256=sha,
        ingestion_fingerprint="fp1",
    )

    with Store(":memory:", offline=True) as store:
        # Wrong vector dimension rejected
        with pytest.raises(ValueError, match="dimension"):
            store.upsert_document(meta, [chunk], embeddings=[[0.1, 0.2]])

        # Non-finite vector rejected
        with pytest.raises(ValueError, match="non-finite"):
            store.upsert_document(meta, [chunk], embeddings=[[float("nan")] + [0.0] * 383])

        # Mismatched chunk_count rejected
        bad_meta = meta.model_copy(update={"chunk_count": 2})
        with pytest.raises(ValueError, match="chunk_count"):
            store.upsert_document(bad_meta, [chunk], embeddings=[[0.0] * 384])


def test_pre_phase2_legacy_schema_raises_non_destructive_error(tmp_path: Path) -> None:
    legacy_db = tmp_path / "legacy.duckdb"
    conn = duckdb.connect(str(legacy_db))
    conn.execute("CREATE TABLE documents (id VARCHAR PRIMARY KEY, filename VARCHAR)")
    conn.execute("INSERT INTO documents VALUES ('legacy-1', 'old.md')")
    conn.close()

    with pytest.raises(SchemaCompatibilityError, match="legacy pre-Phase-2"):
        Store(legacy_db, offline=True)

    # Verify the legacy database was NOT modified or deleted
    verify_conn = duckdb.connect(str(legacy_db))
    rows = verify_conn.execute("SELECT id, filename FROM documents").fetchall()
    verify_conn.close()
    assert rows == [("legacy-1", "old.md")]


def test_check_integrity_detects_anomalies_without_mutating_data(tmp_path: Path) -> None:
    """Verify read-only integrity diagnostic reports duplicates, orphans, and mismatches."""
    tok = DeterministicTestTokenizer()
    a_file = tmp_path / "a.md"
    a_file.write_text("integrity test content", encoding="utf-8")

    with Store(":memory:", offline=True) as store:
        res = ingest_file(store, a_file, tokenizer=tok)
        assert res.status == "indexed"
        clean = store.check_integrity()
        assert clean["is_clean"] is True

        a_meta = store.get_document_by_filename("a.md")
        assert a_meta is not None
        now = a_meta.created_at

        # Manually inject anomalies via SQL to test diagnostic detection (without auto-deleting):
        # 1. Duplicate sha256 doc with declared chunk_count=1 and 0 chunks (mismatch + missing emb)
        store.db.execute(
            """
            INSERT INTO documents VALUES (?, 'dup.md', 'md', ?, NULL, 1, 'fp', 'indexed', ?, ?)
            """,
            ["dup-doc-id", a_meta.sha256, now, now],
        )
        # 2. Orphaned chunk
        store.db.execute(
            """
            INSERT INTO chunks VALUES (
                'orphan-chunk', 'missing-doc', 0, 'orphan', NULL, NULL, '', 1, 0, 6, ?, 'fp'
            )
            """,
            ["d" * 64],
        )
        # 3. Orphaned embedding
        vec_json = "[" + ",".join(["0.0"] * 384) + "]"
        store.db.execute(
            """
            INSERT INTO embeddings VALUES ('missing-chunk', 'offline-hash-v1', 384, ?::FLOAT[384])
            """,
            [vec_json],
        )

        report = store.check_integrity()
        assert report["is_clean"] is False
        assert report["duplicate_content_hashes"] == {a_meta.sha256: ["a.md", "dup.md"]}
        assert report["orphaned_chunks"] == 1
        assert report["orphaned_embeddings"] == 1
        assert report["indexed_missing_embeddings"] == ["dup.md"]
        assert report["chunk_count_mismatches"] == ["dup.md"]

        # Confirm diagnostic is strictly read-only (did not delete injected rows).
        assert store.db.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 2
