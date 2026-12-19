"""Phase 7A tests: gold remapping across chunk sizes, comparison runner contracts, CLI JSON."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from eval.retrieval_comparison import (
    DECISION_CRITERIA,
    resolve_gold_tolerant,
    run_comparison,
    write_reports,
)
from eval.retrieval_eval import GoldEvidenceUnit, RetrievalEvalCase, score_query_results
from src.rag.chunking import DeterministicTestTokenizer
from src.rag.ingest import ingest
from src.rag.store import Store
from src.schemas import RetrievedChunk


def _case(anchor: str, evidence_id: str = "e1") -> RetrievalEvalCase:
    return RetrievalEvalCase(
        id="Q",
        category="direct_factual",
        supported=True,
        query="q",
        expected_documents=["long.md"],
        gold_evidence=[
            GoldEvidenceUnit(evidence_id=evidence_id, filename="long.md", anchor_text=anchor)
        ],
    )


def test_gold_remap_overlap_credited_once_and_unresolved_reported(tmp_path: Path) -> None:
    words = " ".join(f"w{i}" for i in range(120))
    (tmp_path / "long.md").write_text(f"# T\n\n{words}.", encoding="utf-8")
    tok = DeterministicTestTokenizer()
    anchor = "w55 w56 w57"
    with Store(":memory:", offline=True) as store:
        ingest(store, tmp_path, tokenizer=tok, chunk_size=40, chunk_overlap=20)
        resolved, unresolved = resolve_gold_tolerant(store, [_case(anchor)])
        assert unresolved == []
        ids = resolved["Q"]["e1"]
        assert len(ids) >= 2  # overlap -> multiple chunks hold the same evidence

        # Overlapping chunks matching one evidence unit credit recall at most once.
        chunks = [
            RetrievedChunk(
                chunk_id=cid,
                document_id="d" * 64,
                filename="long.md",
                text="x",
                score=0.5,
                score_type="cosine",
            )
            for cid in sorted(ids)
        ]
        m = score_query_results(chunks, resolved["Q"], {"e1": "long.md"}, k=4)
        assert m["recall_at_k"] == 1.0

        # Anchor that does not exist is reported, never silently dropped.
        resolved2, unresolved2 = resolve_gold_tolerant(store, [_case("absent anchor text")])
        assert unresolved2 == [
            {"case": "Q", "evidence_id": "e1", "reason": "anchor_spans_boundary"}
        ]
        assert resolved2["Q"]["e1"] == set()


@pytest.fixture(scope="module")
def fixture_report() -> dict:
    return run_comparison(backend="fixture", chunk_sizes=(250, 350), passes=1)


def test_comparison_contract_denominators_and_baseline_unchanged(fixture_report: dict) -> None:
    res = fixture_report["results"]
    assert [(r["chunk_size"], r["retrieval_mode"]) for r in res] == [
        (s, m) for s in (250, 350) for m in ("vector", "bm25", "hybrid")
    ]
    assert fixture_report["decision_criteria"] == DECISION_CRITERIA
    assert fixture_report["reproducibility"]["answerable_questions"] == 23
    for r in res:
        assert r["answerable_queries"] == 23
        assert r["unsupported_queries"] == 2
        assert r["evaluation_cutoff"] == 4
        assert r["unresolved_gold_anchors"] == []
        assert all(row["retrieval_mode"] == r["retrieval_mode"] for row in r["per_query_results"])
        for row in r["per_query_results"]:
            assert len(row["retrieved_chunk_ids"]) <= 4
    base = next(r for r in res if (r["chunk_size"], r["retrieval_mode"]) == (350, "vector"))
    # Matches the independently established fixture K=4 baseline from Phase 3 docs.
    assert base["metrics"]["recall_at_k"] == 0.6739
    assert base["metrics"]["mrr_at_k"] == 0.4674
    cmp_ = fixture_report["query_level_vs_baseline_350_vector"]["350/vector"]
    assert cmp_["improved"] == [] and cmp_["regressed"] == []


def test_json_and_csv_agree_and_contain_no_personal_paths(
    fixture_report: dict, tmp_path: Path
) -> None:
    jp, cp = write_reports(fixture_report, tmp_path)
    data = json.loads(jp.read_text(encoding="utf-8"))
    rows = list(csv.DictReader(cp.open(encoding="utf-8")))
    assert len(rows) == len(data["results"]) == 6
    for row, r in zip(rows, data["results"], strict=True):
        assert int(row["chunk_size"]) == r["chunk_size"]
        assert row["retrieval_mode"] == r["retrieval_mode"]
        assert float(row["recall_at_k"]) == r["metrics"]["recall_at_k"]
        assert float(row["mrr_at_k"]) == r["metrics"]["mrr_at_k"]
    blob = jp.read_text(encoding="utf-8") + cp.read_text(encoding="utf-8")
    assert "D:\\\\" not in blob and "C:\\\\" not in blob and "Users" not in blob


def test_cli_json_single_document_and_invalid_args() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "eval.retrieval_comparison",
            "--backend",
            "fixture",
            "--mode",
            "bm25",
            "--chunk-size",
            "350",
            "--passes",
            "1",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(proc.stdout)  # whole stdout must be exactly one JSON document
    assert [r["retrieval_mode"] for r in doc["results"]] == ["bm25"]

    bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "eval.retrieval_comparison",
            "--backend",
            "fixture",
            "--final-top-k",
            "0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2
