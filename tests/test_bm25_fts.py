"""Phase 7A tests for DuckDB FTS Okapi BM25 retrieval, tokenization, and index lifecycle."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.rag.chunking import DeterministicTestTokenizer
from src.rag.ingest import ingest, ingest_file
from src.rag.store import FTSStaleIndexError, FTSUnavailableError, Store


def test_bm25_exact_keywords_identifiers_stopwords_and_parameterized_safety(
    tmp_path: Path,
) -> None:
    tok = DeterministicTestTokenizer()
    (tmp_path / "margin_table.md").write_text(
        "# Hyperparameters\n\n| Margin penalty | `MARGIN_M` | `0.15` |",
        encoding="utf-8",
    )
    (tmp_path / "prose_distractor.md").write_text(
        "# Notes\n\nGeneral margin discussion and penalty remarks without the constant.",
        encoding="utf-8",
    )
    (tmp_path / "bench_ids.md").write_text(
        "# Corpus\n\nEvaluated on `SYN-BENCH-V1` and `EXP-SYN-BASE-01` using 1,000 samples, "
        "Macro F1 0.784, and ECE 0.062.",
        encoding="utf-8",
    )

    with Store(":memory:", offline=True) as store:
        ingest(store, tmp_path, tokenizer=tok)

        # 1. Exact snake_case identifier MARGIN_M matches margin_table.md, NOT prose_distractor.md
        r_margin = store.bm25_search("MARGIN_M", keyword_top_k=10)
        assert [c.filename for c in r_margin] == ["margin_table.md"]
        assert r_margin[0].score_type == "bm25"
        assert r_margin[0].bm25_score == pytest.approx(r_margin[0].score)
        assert r_margin[0].bm25_rank == 1
        assert r_margin[0].score > 0.0

        # Case-insensitive identifier match
        r_lower = store.bm25_search("margin_m", keyword_top_k=10)
        assert [c.chunk_id for c in r_lower] == [c.chunk_id for c in r_margin]

        # 2. Hyphenated identifiers, numbers, and acronyms
        for term in ("SYN-BENCH-V1", "EXP-SYN-BASE-01", "1,000", "F1", "ECE"):
            hits = store.bm25_search(term, keyword_top_k=10)
            assert any(c.filename == "bench_ids.md" for c in hits), f"Expected hit for {term!r}"

        # 3. Stopwords-only, no matching tokens, and empty/whitespace queries return [] safely
        assert store.bm25_search("the and of to in", keyword_top_k=5) == []
        assert store.bm25_search("NONEXISTENT_TOKEN_XYZ_999", keyword_top_k=5) == []
        assert store.bm25_search("", keyword_top_k=5) == []
        assert store.bm25_search("   \t\n  ", keyword_top_k=5) == []

        # 4. Adversarial SQL injection string is safely parameterized (never mutates chunks)
        inj = "'; DROP TABLE chunks; --"
        assert store.bm25_search(inj, keyword_top_k=5) == []
        assert len(store.list_documents()) == 3


def test_bm25_scope_filtering_before_top_k_tie_breaking_and_unready_exclusion(
    tmp_path: Path,
) -> None:
    tok = DeterministicTestTokenizer()
    # Two identical-length single-term docs to verify deterministic chunk_id ASC tie-breaking
    (tmp_path / "a.md").write_text("shared_token alpha_pad", encoding="utf-8")
    (tmp_path / "b.md").write_text("shared_token beta_pad", encoding="utf-8")
    # Unauthorized doc has much higher term frequency (would take rank 1 if post-filtered!)
    (tmp_path / "secret.md").write_text(
        "shared_token shared_token shared_token shared_token",
        encoding="utf-8",
    )
    unready_dir = tmp_path / "unready"
    unready_dir.mkdir()
    unready_file = unready_dir / "pending.md"
    unready_file.write_text("shared_token pending_only_token", encoding="utf-8")

    with Store(":memory:", offline=True) as store:
        # Empty corpus safe
        assert store.bm25_search("shared_token", keyword_top_k=4) == []

        ingest_file(store, tmp_path / "a.md", tokenizer=tok)
        ingest_file(store, tmp_path / "b.md", tokenizer=tok)
        ingest_file(store, tmp_path / "secret.md", tokenizer=tok)
        ingest_file(store, unready_file, tokenizer=tok, generate_embeddings=False)

        a_id = store.get_document_by_filename("a.md").document_id  # type: ignore[union-attr]
        b_id = store.get_document_by_filename("b.md").document_id  # type: ignore[union-attr]

        # Unready (awaiting_embeddings) document is never exposed in BM25 results
        assert store.bm25_search("pending_only_token", keyword_top_k=5) == []

        # Explicit empty scope [] returns [] immediately
        assert store.bm25_search("shared_token", keyword_top_k=5, document_ids=[]) == []

        # Pre-ranking scope filter: even with keyword_top_k=1, secret.md cannot crowd out a.md!
        scoped_top1 = store.bm25_search("shared_token", keyword_top_k=1, document_ids=[a_id])
        assert len(scoped_top1) == 1
        assert scoped_top1[0].filename == "a.md"

        # Deterministic tie-breaking: a.md and b.md have equal BM25 score -> ordered by chunk_id ASC
        tied = store.bm25_search("shared_token", keyword_top_k=5, document_ids=[a_id, b_id])
        assert len(tied) == 2
        assert tied[0].score == pytest.approx(tied[1].score, rel=1e-6)
        assert tied[0].chunk_id < tied[1].chunk_id


def test_fts_index_lifecycle_batch_duplicate_replacement_reopen_and_rollback(
    tmp_path: Path,
) -> None:
    tok = DeterministicTestTokenizer()
    db_path = tmp_path / "fts_lifecycle.duckdb"
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    doc_a = docs_dir / "a.md"
    doc_b = docs_dir / "b.md"
    doc_a.write_text("# A\n\nInitial token ALPHA_V1 in doc A.", encoding="utf-8")
    doc_b.write_text("# B\n\nInitial token BETA_V1 in doc B.", encoding="utf-8")

    with Store(db_path, offline=True) as store:
        # 1. First batch ingestion (no FTS schema yet -> 0 FTS builds until keyword search runs)
        ingest(store, docs_dir, tokenizer=tok)
        assert store.fts_build_count == 0

        # First BM25 search builds FTS index once; second search reuses it
        assert len(store.bm25_search("ALPHA_V1")) == 1
        assert store.fts_build_count == 1
        assert len(store.bm25_search("BETA_V1")) == 1
        assert store.fts_build_count == 1

        # 2. Duplicate ingestion (unchanged files) -> 0 FTS rebuilds
        dup_res = ingest(store, docs_dir, tokenizer=tok)
        assert all(r.status == "skipped_duplicate" for r in dup_res)
        assert store.fts_build_count == 1

        # 3. Batch ingestion with 2 modified files + 1 new file -> coalesced into ONE rebuild!
        doc_c = docs_dir / "c.md"
        doc_a.write_text("# A\n\nReplaced token ALPHA_V2 in doc A.", encoding="utf-8")
        doc_b.write_text("# B\n\nReplaced token BETA_V2 in doc B.", encoding="utf-8")
        doc_c.write_text("# C\n\nAdded token GAMMA_V1 in doc C.", encoding="utf-8")

        ingest(store, docs_dir, tokenizer=tok)
        assert store.fts_build_count == 2  # Exactly +1 rebuild for the entire 3-file batch!

        # Obsolete terms completely absent; new/replaced terms immediately searchable
        assert store.bm25_search("ALPHA_V1") == []
        assert store.bm25_search("BETA_V1") == []
        assert [c.filename for c in store.bm25_search("ALPHA_V2")] == ["a.md"]
        assert [c.filename for c in store.bm25_search("BETA_V2")] == ["b.md"]
        assert [c.filename for c in store.bm25_search("GAMMA_V1")] == ["c.md"]

        # 4. Duplicate replacement retirement (doc_c modified to match doc_a) -> doc_c retired!
        doc_c.write_text(doc_a.read_text(encoding="utf-8"), encoding="utf-8")
        retire_res = ingest_file(store, doc_c, tokenizer=tok)
        assert retire_res.reindex_reason == "retired_duplicate_replacement"
        assert store.bm25_search("GAMMA_V1") == []

        # 5. Failed ingestion rolls back and preserves existing consistent FTS index
        def fail_commit() -> None:
            raise RuntimeError("Simulated commit failure")

        doc_b.write_text("# B\n\nShould rollback BROKEN_TOKEN_99.", encoding="utf-8")
        failed = ingest_file(store, doc_b, tokenizer=tok, _before_commit_hook=fail_commit)
        assert failed.status == "failed"
        assert store.bm25_search("BROKEN_TOKEN_99") == []
        assert [c.filename for c in store.bm25_search("BETA_V2")] == ["b.md"]

    # 6. Reopen persistent DuckDB -> existing valid FTS index is reused with ZERO rebuilds!
    with Store(db_path, offline=True) as reopened:
        assert reopened.has_fts_schema() is True
        assert reopened.fts_build_count == 0
        hits = reopened.bm25_search("ALPHA_V2")
        assert [c.filename for c in hits] == ["a.md"]
        assert reopened.fts_build_count == 0


def test_stale_fts_index_rejected_and_missing_extension_preserves_vector_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tok = DeterministicTestTokenizer()
    doc = tmp_path / "doc.md"
    doc.write_text("# Doc\n\nExact keyword STALE_CHECK_TOKEN and vector content.", encoding="utf-8")

    with Store(":memory:", offline=True) as store:
        ingest_file(store, doc, tokenizer=tok)
        assert len(store.bm25_search("STALE_CHECK_TOKEN")) == 1

        # 1. Explicit or out-of-band staleness is refused when auto_rebuild=False
        store.invalidate_fts_index()
        assert store.get_fts_state()["is_stale"] is True
        with pytest.raises(FTSStaleIndexError, match="missing or stale"):
            store.bm25_search("STALE_CHECK_TOKEN", auto_rebuild=False)

        # Auto-rebuild restores consistency cleanly
        assert len(store.bm25_search("STALE_CHECK_TOKEN", auto_rebuild=True)) == 1
        assert store.get_fts_state()["is_ready"] is True

        # 2. Simulate missing/broken DuckDB FTS extension: BM25 fails explicitly, vector works!
        def broken_fts() -> None:
            raise FTSUnavailableError("Simulated missing DuckDB 'fts' extension")

        store._fts_extension_loaded = False
        store._fts_verified_ready = False
        monkeypatch.setattr(store, "_ensure_fts_extension", broken_fts)

        with pytest.raises(FTSUnavailableError, match="Simulated missing"):
            store.bm25_search("STALE_CHECK_TOKEN")

        # Vector retrieval remains 100% functional without FTS
        qvec = store.encode(["vector content"], query=True)[0]
        vec_hits = store.vector_search(
            qvec,
            embedding_model=store.embedding_model,
            embedding_dimension=store.embedding_dimension,
        )
        assert len(vec_hits) == 1
        assert vec_hits[0].filename == "doc.md"
