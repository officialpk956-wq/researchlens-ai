"""Phase 3 unit tests for retrieval evaluation metrics, gold mapping, and dataset validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from eval.retrieval_eval import (
    GoldEvidenceUnit,
    RetrievalEvalCase,
    load_eval_dataset,
    resolve_gold_evidence,
    run_retrieval_evaluation,
    score_query_results,
)
from src.rag.chunking import DeterministicTestTokenizer
from src.rag.ingest import ingest_file
from src.rag.store import Store
from src.schemas import RetrievedChunk


def _chunk(cid: str, filename: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id="d" * 64,
        filename=filename,
        chunk_index=0,
        text=f"text for {cid}",
        score=score,
        score_type="cosine",
    )


def test_manual_metrics_recall_mrr_hit_rate_and_overlap_single_credit() -> None:
    # Single gold evidence unit appearing in TWO overlapping chunks (c1, c2) -> credited ONCE!
    retrieved = [
        _chunk("distractor", "notes.md", 0.9),
        _chunk("c1", "baseline.md", 0.8),
        _chunk("c2", "baseline.md", 0.7),
        _chunk("c3", "proposed.md", 0.6),
    ]
    gold_chunks = {"unit_base": {"c1", "c2"}, "unit_prop": {"c3"}}
    gold_files = {"unit_base": "baseline.md", "unit_prop": "proposed.md"}

    m = score_query_results(retrieved, gold_chunks, gold_files, k=4)
    assert m["recall_at_1"] == pytest.approx(0.0)
    assert m["recall_at_k"] == pytest.approx(1.0)  # 2 distinct units / 2 (not 3/2!)
    assert m["mrr"] == pytest.approx(0.5)  # first relevant is at rank 2
    assert m["hit_at_k"] == pytest.approx(1.0)
    assert m["first_relevant_rank"] == 2
    assert m["all_required_evidence_found"] is True

    # Miss case
    miss = score_query_results(
        [_chunk("other", "notes.md", 0.5)],
        {"unit_base": {"c1"}},
        {"unit_base": "baseline.md"},
        k=4,
    )
    assert miss["recall_at_1"] == 0.0
    assert miss["recall_at_k"] == 0.0
    assert miss["mrr"] == 0.0
    assert miss["hit_at_k"] == 0.0
    assert miss["first_relevant_rank"] is None
    assert miss["all_required_evidence_found"] is False


def test_gold_evidence_mapping_detects_missing_document_and_missing_anchor(tmp_path: Path) -> None:
    tok = DeterministicTestTokenizer()
    doc = tmp_path / "notes.md"
    doc.write_text("# Notes\n\nDuckDB stores vectors locally.", encoding="utf-8")

    with Store(":memory:", offline=True) as store:
        ingest_file(store, doc, tokenizer=tok)

        missing_doc_case = RetrievalEvalCase(
            id="Q1",
            category="direct_factual",
            supported=True,
            query="Missing doc?",
            expected_documents=["missing.md"],
            gold_evidence=[
                GoldEvidenceUnit(
                    evidence_id="e1",
                    filename="missing.md",
                    anchor_text="anything",
                )
            ],
        )
        with pytest.raises(ValueError, match="missing document"):
            resolve_gold_evidence(store, [missing_doc_case])

        missing_anchor_case = RetrievalEvalCase(
            id="Q2",
            category="direct_factual",
            supported=True,
            query="Missing anchor?",
            expected_documents=["notes.md"],
            gold_evidence=[
                GoldEvidenceUnit(
                    evidence_id="e2",
                    filename="notes.md",
                    anchor_text="nonexistent anchor text",
                )
            ],
        )
        with pytest.raises(ValueError, match="anchor not found"):
            resolve_gold_evidence(store, [missing_anchor_case])


def test_invalid_evaluation_dataset_rejected(tmp_path: Path) -> None:
    # Supported query with empty gold_evidence rejected
    with pytest.raises(ValidationError, match="at least one gold_evidence"):
        RetrievalEvalCase(
            id="BAD1",
            category="direct_factual",
            supported=True,
            query="Q",
            gold_evidence=[],
        )

    # Unsupported query with non-empty gold_evidence rejected
    with pytest.raises(ValidationError, match="empty gold_evidence"):
        RetrievalEvalCase(
            id="BAD2",
            category="unsupported",
            supported=False,
            query="Q",
            gold_evidence=[GoldEvidenceUnit(evidence_id="e", filename="a.md", anchor_text="x")],
        )

    # Multi-document query with only 1 document rejected
    with pytest.raises(ValidationError, match=">= 2 documents"):
        RetrievalEvalCase(
            id="BAD3",
            category="multi_document",
            supported=True,
            query="Q",
            gold_evidence=[GoldEvidenceUnit(evidence_id="e", filename="a.md", anchor_text="x")],
        )

    # Duplicate question IDs in JSON file rejected
    dup_file = tmp_path / "dup.json"
    dup_file.write_text(
        json.dumps(
            [
                {
                    "id": "DUP",
                    "category": "unsupported",
                    "supported": False,
                    "query": "Q1",
                    "gold_evidence": [],
                },
                {
                    "id": "DUP",
                    "category": "unsupported",
                    "supported": False,
                    "query": "Q2",
                    "gold_evidence": [],
                },
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate question IDs"):
        load_eval_dataset(dup_file)


def test_fixture_evaluation_runner_end_to_end_and_label_isolation(tmp_path: Path) -> None:
    out_file = tmp_path / "fixture_report.json"
    report = run_retrieval_evaluation(backend="fixture", output_path=out_file)

    assert report["evaluation_mode"] == "FIXTURE_ONLY"
    assert report["model_identity"]["is_fixture"] is True
    assert report["corpus_stats"]["documents_count"] == 4
    assert report["corpus_stats"]["total_questions"] == 25
    assert report["corpus_stats"]["answerable_questions"] == 23
    assert report["corpus_stats"]["unsupported_questions"] == 2
    assert len(report["per_query_results"]) == 23
    assert len(report["unsupported_query_results"]) == 2
    assert out_file.exists()
