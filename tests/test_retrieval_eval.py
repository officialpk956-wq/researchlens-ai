"""Phase 3 unit tests for retrieval evaluation metrics, gold mapping, and dataset validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from eval.retrieval_eval import (
    GoldEvidenceUnit,
    RetrievalEvalCase,
    format_summary,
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
    assert m["evaluation_cutoff"] == 4
    assert m["available_result_count"] == 4
    assert m["recall_at_1"] == pytest.approx(0.0)
    assert m["recall_at_k"] == pytest.approx(1.0)  # 2 distinct units / 2 (not 3/2!)
    assert m["mrr_at_k"] == pytest.approx(0.5)  # first relevant is at rank 2
    assert m["hit_rate_at_k"] == pytest.approx(1.0)
    assert m["first_relevant_rank"] == 2
    assert m["gold_evidence_ids"] == ["unit_base", "unit_prop"]
    assert m["retrieved_chunk_ids"] == ["distractor", "c1", "c2", "c3"]
    assert m["all_required_evidence_found"] is True

    # Miss case
    miss = score_query_results(
        [_chunk("other", "notes.md", 0.5)],
        {"unit_base": {"c1"}},
        {"unit_base": "baseline.md"},
        k=4,
    )
    assert miss["evaluation_cutoff"] == 4
    assert miss["available_result_count"] == 1
    assert miss["recall_at_1"] == 0.0
    assert miss["recall_at_k"] == 0.0
    assert miss["mrr_at_k"] == 0.0
    assert miss["hit_rate_at_k"] == 0.0
    assert miss["first_relevant_rank"] is None
    assert miss["all_required_evidence_found"] is False


def test_truncated_mrr_rank_k_vs_rank_k_plus_1_and_fewer_chunks_than_k() -> None:
    """Verify truncated MRR@K when first relevant passage is at rank 3 across K=1, 2, 3, 4, 8."""
    retrieved = [
        _chunk("d1", "notes.md", 0.9),
        _chunk("d2", "notes.md", 0.8),
        _chunk("gold_rank3", "baseline.md", 0.7),
        _chunk("d4", "proposed.md", 0.6),
    ]
    gold_chunks = {"u1": {"gold_rank3"}}
    gold_files = {"u1": "baseline.md"}

    # Relevant at rank 3 -> outside K=1 and K=2 (rank K+1 for K=2), inside K=3, K=4, K=8
    expected = {
        1: (0.0, 0.0, 0.0, None, 1),
        2: (0.0, 0.0, 0.0, None, 2),
        3: (1.0, 1.0 / 3.0, 1.0, 3, 3),
        4: (1.0, 1.0 / 3.0, 1.0, 3, 4),
        8: (1.0, 1.0 / 3.0, 1.0, 3, 4),  # Only 4 chunks available when K=8
    }
    for k, (exp_r, exp_mrr, exp_hit, exp_rank, exp_avail) in expected.items():
        res = score_query_results(retrieved, gold_chunks, gold_files, k=k)
        assert res["evaluation_cutoff"] == k
        assert res["available_result_count"] == exp_avail
        assert res["recall_at_k"] == pytest.approx(exp_r)
        assert res["mrr_at_k"] == pytest.approx(exp_mrr)
        assert res["hit_rate_at_k"] == pytest.approx(exp_hit)
        assert res["first_relevant_rank"] == exp_rank


@pytest.mark.parametrize(
    ("candidate_top_k", "final_top_k"),
    [
        (0, 1),
        (-5, 1),
        (10, 0),
        (10, -2),
        (3, 4),
    ],
)
def test_invalid_top_k_boundaries_rejected(candidate_top_k: int, final_top_k: int) -> None:
    with pytest.raises(ValueError):
        run_retrieval_evaluation(
            backend="fixture",
            candidate_top_k=candidate_top_k,
            final_top_k=final_top_k,
        )


def test_cli_rejects_invalid_top_k_with_controlled_error() -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "eval.retrieval_eval",
            "--backend",
            "fixture",
            "--candidate-top-k",
            "2",
            "--final-top-k",
            "5",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "cannot exceed candidate_top_k" in proc.stderr


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_cutoff_aware_labels_and_recalculable_json_contract(tmp_path: Path, k: int) -> None:
    out_file = tmp_path / f"fixture_k{k}.json"
    report = run_retrieval_evaluation(
        backend="fixture",
        candidate_top_k=10,
        final_top_k=k,
        output_path=out_file,
    )
    assert out_file.exists()

    agg = report["aggregate_metrics"]
    assert report["config"]["evaluation_cutoff"] == k
    assert report["config"]["final_top_k"] == k
    assert report["config"]["candidate_top_k"] == 10
    assert agg["evaluation_cutoff"] == k
    assert len(report["reproducibility"]["dataset_sha256"]) == 64
    assert len(report["reproducibility"]["corpus_fingerprint"]) == 64

    # Independently recalculate aggregate metrics from per_query_results
    rows = report["per_query_results"]
    assert all(r["evaluation_cutoff"] == k for r in rows)
    assert all(r["available_result_count"] <= k for r in rows)
    assert agg["recall_at_1"] == round(sum(r["recall_at_1"] for r in rows) / len(rows), 4)
    assert agg["recall_at_k"] == round(sum(r["recall_at_k"] for r in rows) / len(rows), 4)
    assert agg["mrr_at_k"] == round(sum(r["mrr_at_k"] for r in rows) / len(rows), 4)
    assert agg["hit_rate_at_k"] == round(sum(r["hit_rate_at_k"] for r in rows) / len(rows), 4)

    # Category-level metrics carry exact cutoff
    for cat_metrics in report["metrics_by_category"].values():
        assert cat_metrics["evaluation_cutoff"] == k
        assert "mrr_at_k" in cat_metrics
        assert "recall_at_k" in cat_metrics
        assert "hit_rate_at_k" in cat_metrics

    # Human-readable summary matches actual K and never mislabels @4 when K != 4
    summary = format_summary(report)
    assert f"Metrics (K={k}):" in summary
    assert f"Hit@{k}=" in summary
    assert f"MRR@{k}=" in summary
    assert f"MultiDocCov@{k}=" in summary
    if k == 1:
        assert summary.count("Recall@1=") == 1  # No duplicate Recall@1 label
        assert "Recall@4=" not in summary
        assert "Hit@4=" not in summary
    else:
        assert f"Recall@{k}=" in summary
        if k != 4:
            assert "Recall@4=" not in summary
            assert "Hit@4=" not in summary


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
