"""Integration tests for Phase 5 native Agno hybrid workflow and failure handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import OfflineHashEmbeddingService
from src.rag.ingest import ingest_file
from src.rag.store import Store
from src.schemas import QueryRoute
from src.workflow import build_workflow, run_query
from tests.agno_test_helpers import (
    first_chunk_id,
    json_response,
    make_scripted_model_factory,
    tool_call_response,
)


def _ingest_pair(
    tmp_path: Path,
    base_text: str,
    prop_text: str,
) -> tuple[Store, OfflineHashEmbeddingService, str, str]:
    store = Store(str(tmp_path / "hybrid.duckdb"), load_embedding_model=False)
    embedder = OfflineHashEmbeddingService(embedding_dimension=384)
    tok = DeterministicTestTokenizer()

    p_base = tmp_path / "baseline.md"
    p_base.write_text(f"# Baseline\n\n{base_text}\n", encoding="utf-8")
    p_prop = tmp_path / "proposed.md"
    p_prop.write_text(f"# Proposed\n\n{prop_text}\n", encoding="utf-8")

    rb = ingest_file(store, p_base, tokenizer=tok, generate_embeddings=False)
    rp = ingest_file(store, p_prop, tokenizer=tok, generate_embeddings=False)
    assert rb.document_id is not None and rp.document_id is not None
    store.embed_pending_documents(embedder)

    base_cid = first_chunk_id(store, rb.document_id)
    prop_cid = first_chunk_id(store, rp.document_id)
    return store, embedder, base_cid, prop_cid


@pytest.mark.parametrize(
    ("base_val", "prop_val", "expected_rel", "expected_pp"),
    [
        (80, 90, "12.5 %", "10 percentage points"),
        (72, 81, "12.5 %", "9 percentage points"),
        (60, 75, "25 %", "15 percentage points"),
    ],
)
def test_hybrid_workflow_generic_positive_scenarios(
    tmp_path: Path,
    base_val: int,
    prop_val: int,
    expected_rel: str,
    expected_pp: str,
) -> None:
    """Exercise the exact same native Agno workflow on 80->90, 72->81, and 60->75."""
    base_q = f"The baseline classifier achieved {base_val}% accuracy on the held-out test set."
    prop_q = f"The proposed classifier achieved {prop_val}% accuracy on the held-out test set."
    store, embedder, base_cid, prop_cid = _ingest_pair(tmp_path, base_q, prop_q)
    try:
        wf = build_workflow(
            store,
            embedder,
            model_factory=make_scripted_model_factory(
                [
                    # 1. CoordinatorAgent -> HYBRID
                    [
                        json_response(
                            {
                                "route": "hybrid",
                                "requires_retrieval": True,
                                "required_tools": ["search_documents", "calculator"],
                                "document_scope": None,
                                "routing_reason": "Requires document accuracy retrieval and math.",
                            }
                        )
                    ],
                    # 2. ResearchAgent -> calls search_documents_tool, returns candidate output
                    [
                        tool_call_response(
                            "search_documents",
                            {"query": "baseline proposed accuracy held-out test set", "top_k": 4},
                        ),
                        json_response(
                            {
                                "sufficient_evidence": True,
                                "answer": (
                                    f"Baseline accuracy is {base_val}%; proposed is {prop_val}%."
                                ),
                                "citations": [
                                    {"chunk_id": base_cid, "quote": base_q},
                                    {"chunk_id": prop_cid, "quote": prop_q},
                                ],
                                "facts": [
                                    {
                                        "name": "baseline_accuracy",
                                        "value": base_val,
                                        "unit": "%",
                                        "source_chunk": base_cid,
                                        "quote": base_q,
                                        "context": "held-out test set",
                                        "metric_direction": "higher_is_better",
                                    },
                                    {
                                        "name": "proposed_accuracy",
                                        "value": prop_val,
                                        "unit": "%",
                                        "source_chunk": prop_cid,
                                        "quote": prop_q,
                                        "context": "held-out test set",
                                        "metric_direction": "higher_is_better",
                                    },
                                ],
                            }
                        ),
                    ],
                    # 3. GeneralAgent -> selects approved HybridCalculationDecision
                    [
                        json_response(
                            {
                                "can_calculate": True,
                                "operation": "relative_percentage_change",
                                "operand_names": ["baseline_accuracy", "proposed_accuracy"],
                                "precision": 4,
                                "explanation": "Compute relative percentage accuracy improvement.",
                            }
                        )
                    ],
                ]
            ),
        )
        resp = run_query(
            wf,
            "According to the experimental reports, calculate the relative improvement "
            "in accuracy between the baseline and proposed models.",
        )

        # Verify native Agno sequential execution order: Research Step -> General Step -> Finalize
        assert resp.execution_metrics.steps_executed == [
            "research_step",
            "general_step",
            "finalize_step",
        ]
        assert resp.route == QueryRoute.HYBRID
        assert resp.status == "answered"
        assert resp.agents_used == ["ResearchAgent", "GeneralAgent"]
        assert resp.rag_used is True
        assert set(resp.tools_used) == {"search_documents", "calculator"}
        assert len(resp.retrieved_chunks) == 2
        assert expected_rel in resp.answer
        assert expected_pp in resp.answer
        assert "Formula:" in resp.answer
        assert "Evidence:" in resp.answer
        assert "[C1]" in resp.answer and "[C2]" in resp.answer
        assert resp.execution_metrics.llm_call_count == 4  # 1 coord + 2 research + 1 general
        assert resp.execution_metrics.retrieval_count == 1
        assert resp.execution_metrics.calculator_call_count == 1
        assert resp.execution_metrics.native_tool_calling_used is True
    finally:
        store.close()


def test_hybrid_missing_baseline_skips_general_llm_and_preserves_evidence(tmp_path: Path) -> None:
    """When Research Step finds only 1 operand, General Step skips LLM & calculator."""
    prop_q = "The proposed classifier achieved 90% accuracy on the held-out test set."
    store, embedder, _, prop_cid = _ingest_pair(
        tmp_path,
        "Baseline notes do not mention any accuracy number.",
        prop_q,
    )
    try:
        # Only 2 models scripted (Coordinator + Research); General LLM MUST NOT be invoked!
        wf = build_workflow(
            store,
            embedder,
            model_factory=make_scripted_model_factory(
                [
                    [
                        json_response(
                            {
                                "route": "hybrid",
                                "requires_retrieval": True,
                                "required_tools": ["search_documents", "calculator"],
                                "document_scope": None,
                                "routing_reason": "Hybrid accuracy comparison.",
                            }
                        )
                    ],
                    [
                        tool_call_response(
                            "search_documents",
                            {"query": "baseline proposed accuracy", "top_k": 4},
                        ),
                        json_response(
                            {
                                "sufficient_evidence": True,
                                "answer": "Only proposed accuracy (90%) was found.",
                                "citations": [{"chunk_id": prop_cid, "quote": prop_q}],
                                "facts": [
                                    {
                                        "name": "proposed_accuracy",
                                        "value": 90,
                                        "unit": "%",
                                        "source_chunk": prop_cid,
                                        "quote": prop_q,
                                    }
                                ],
                                "missing_information": ["baseline accuracy"],
                            }
                        ),
                    ],
                ]
            ),
        )
        resp = run_query(wf, "Calculate relative accuracy improvement.")
        assert resp.status == "insufficient_evidence"
        assert resp.execution_metrics.calculator_call_count == 0
        assert resp.execution_metrics.llm_call_count == 3  # 1 coord + 2 research, 0 general!
        assert "proposed_accuracy" in resp.answer
        assert "90%" in resp.answer
        assert "Formula:" not in resp.answer
        assert len(resp.retrieved_chunks) == 1
    finally:
        store.close()


@pytest.mark.parametrize(
    ("scenario", "base_text", "prop_text", "base_fact", "prop_fact", "expected_err"),
    [
        (
            "wrong_metric",
            "Baseline accuracy was 72% on the test set.",
            "Proposed precision was 81% on the test set.",
            ("baseline_accuracy", 72, "%", "Baseline accuracy was 72% on the test set."),
            ("proposed_precision", 81, "%", "Proposed precision was 81% on the test set."),
            "METRIC_MISMATCH",
        ),
        (
            "incompatible_split",
            "Baseline training accuracy was 72%.",
            "Proposed test accuracy was 81%.",
            ("baseline_training_accuracy", 72, "%", "Baseline training accuracy was 72%."),
            ("proposed_test_accuracy", 81, "%", "Proposed test accuracy was 81%."),
            "INCOMPATIBLE_CONTEXTS",
        ),
        (
            "zero_denominator",
            "Baseline accuracy was 0% on the test set.",
            "Proposed accuracy was 10% on the test set.",
            ("baseline_accuracy", 0, "%", "Baseline accuracy was 0% on the test set."),
            ("proposed_accuracy", 10, "%", "Proposed accuracy was 10% on the test set."),
            "ZERO_DENOMINATOR",
        ),
    ],
)
def test_hybrid_failure_modes_rejected_by_phase4_boundary(
    tmp_path: Path,
    scenario: str,
    base_text: str,
    prop_text: str,
    base_fact: tuple[str, int, str, str],
    prop_fact: tuple[str, int, str, str],
    expected_err: str,
) -> None:
    store, embedder, base_cid, prop_cid = _ingest_pair(tmp_path, base_text, prop_text)
    try:
        wf = build_workflow(
            store,
            embedder,
            model_factory=make_scripted_model_factory(
                [
                    [
                        json_response(
                            {
                                "route": "hybrid",
                                "requires_retrieval": True,
                                "required_tools": ["search_documents", "calculator"],
                                "document_scope": None,
                                "routing_reason": f"Hybrid test: {scenario}",
                            }
                        )
                    ],
                    [
                        tool_call_response(
                            "search_documents",
                            {"query": "baseline proposed accuracy precision", "top_k": 4},
                        ),
                        json_response(
                            {
                                "sufficient_evidence": True,
                                "answer": "Extracted candidate metrics.",
                                "citations": [
                                    {"chunk_id": base_cid, "quote": base_fact[3]},
                                    {"chunk_id": prop_cid, "quote": prop_fact[3]},
                                ],
                                "facts": [
                                    {
                                        "name": base_fact[0],
                                        "value": base_fact[1],
                                        "unit": base_fact[2],
                                        "source_chunk": base_cid,
                                        "quote": base_fact[3],
                                    },
                                    {
                                        "name": prop_fact[0],
                                        "value": prop_fact[1],
                                        "unit": prop_fact[2],
                                        "source_chunk": prop_cid,
                                        "quote": prop_fact[3],
                                    },
                                ],
                            }
                        ),
                    ],
                    [
                        json_response(
                            {
                                "can_calculate": True,
                                "operation": "relative_percentage_change",
                                "operand_names": [base_fact[0], prop_fact[0]],
                                "explanation": "Attempt relative percentage change.",
                            }
                        )
                    ],
                ]
            ),
        )
        resp = run_query(wf, f"Calculate relative change ({scenario}).")
        assert resp.status == "insufficient_evidence"
        assert "Formula:" not in resp.answer
        assert any(rec.error_code == expected_err for rec in resp.execution_metrics.tool_records)
    finally:
        store.close()


def test_hybrid_e05_model_false_overridden_when_both_operands_validated(tmp_path: Path) -> None:
    """Case A: E05 reproduction — model says false but both operands & citations validate."""
    store, embedder, base_cid, prop_cid = _ingest_pair(
        tmp_path,
        "Baseline test accuracy was 80% on the held-out set.",
        "Proposed test accuracy was 90% on the held-out set.",
    )
    try:
        wf = build_workflow(
            store,
            embedder,
            model_factory=make_scripted_model_factory(
                [
                    [
                        json_response(
                            {
                                "route": "hybrid",
                                "requires_retrieval": True,
                                "required_tools": ["search_documents", "calculator"],
                                "document_scope": None,
                                "routing_reason": "Hybrid accuracy comparison.",
                            }
                        )
                    ],
                    [
                        tool_call_response(
                            "search_documents", {"query": "baseline proposed accuracy", "top_k": 4}
                        ),
                        json_response(
                            {
                                "sufficient_evidence": False,
                                "answer": "Insufficient evidence to compute the improvement.",
                                "citations": [
                                    {
                                        "chunk_id": base_cid,
                                        "quote": (
                                            "Baseline test accuracy was 80% on the held-out set."
                                        ),
                                    },
                                    {
                                        "chunk_id": prop_cid,
                                        "quote": (
                                            "Proposed test accuracy was 90% on the held-out set."
                                        ),
                                    },
                                ],
                                "facts": [
                                    {
                                        "name": "baseline_test_accuracy",
                                        "value": 80,
                                        "unit": "%",
                                        "source_chunk": base_cid,
                                        "quote": (
                                            "Baseline test accuracy was 80% on the held-out set."
                                        ),
                                    },
                                    {
                                        "name": "proposed_test_accuracy",
                                        "value": 90,
                                        "unit": "%",
                                        "source_chunk": prop_cid,
                                        "quote": (
                                            "Proposed test accuracy was 90% on the held-out set."
                                        ),
                                    },
                                ],
                            }
                        ),
                    ],
                    [
                        json_response(
                            {
                                "can_calculate": True,
                                "operation": "relative_percentage_change",
                                "operand_names": [
                                    "baseline_test_accuracy",
                                    "proposed_test_accuracy",
                                ],
                                "explanation": "Compute relative improvement.",
                            }
                        )
                    ],
                ]
            ),
        )
        resp = run_query(
            wf,
            "Calculate the relative accuracy improvement from the baseline model to proposed.",
        )
        assert resp.status == "answered"
        assert "12.5%" in resp.answer
        assert "10 percentage points" in resp.answer
        assert "Insufficient evidence to compute" not in resp.answer
        assert "baseline.md" in resp.answer
        assert "proposed.md" in resp.answer
        assert "GeneralAgent" in resp.agents_used
        assert "calculator" in resp.tools_used
        diag = resp.execution_metrics.research_diagnostics
        assert diag is not None
        assert diag.model_claimed_sufficient is False
        assert diag.deterministic_evidence_sufficient is True
        assert diag.model_sufficiency_overridden is True
        assert diag.override_reason == "hybrid_required_operands_validated"
    finally:
        store.close()


def test_hybrid_one_valid_operand_with_model_false_abstains_without_general_agent(
    tmp_path: Path,
) -> None:
    """Case B: Only one validated operand + model false -> abstain, no GeneralAgent/calculator."""
    store, embedder, base_cid, _ = _ingest_pair(
        tmp_path,
        "Baseline test accuracy was 80% on the held-out set.",
        "Proposed report has no numerical metrics.",
    )
    try:
        wf = build_workflow(
            store,
            embedder,
            model_factory=make_scripted_model_factory(
                [
                    [
                        json_response(
                            {
                                "route": "hybrid",
                                "requires_retrieval": True,
                                "required_tools": ["search_documents", "calculator"],
                                "document_scope": None,
                                "routing_reason": "Hybrid query.",
                            }
                        )
                    ],
                    [
                        tool_call_response(
                            "search_documents", {"query": "baseline proposed accuracy", "top_k": 4}
                        ),
                        json_response(
                            {
                                "sufficient_evidence": False,
                                "answer": "Only baseline accuracy was found.",
                                "citations": [
                                    {
                                        "chunk_id": base_cid,
                                        "quote": (
                                            "Baseline test accuracy was 80% on the held-out set."
                                        ),
                                    }
                                ],
                                "facts": [
                                    {
                                        "name": "baseline_test_accuracy",
                                        "value": 80,
                                        "unit": "%",
                                        "source_chunk": base_cid,
                                        "quote": (
                                            "Baseline test accuracy was 80% on the held-out set."
                                        ),
                                    }
                                ],
                            }
                        ),
                    ],
                ]
            ),
        )
        resp = run_query(wf, "Calculate accuracy improvement from baseline to proposed.")
        assert resp.status == "insufficient_evidence"
        assert "GeneralAgent" not in resp.agents_used
        assert "calculator" not in resp.tools_used
        diag = resp.execution_metrics.research_diagnostics
        assert diag is not None
        assert diag.model_claimed_sufficient is False
        assert diag.deterministic_evidence_sufficient is False
        assert diag.model_sufficiency_overridden is False
    finally:
        store.close()


def test_hybrid_two_facts_with_one_invalid_citation_remains_insufficient(tmp_path: Path) -> None:
    """Case C: Two model facts but one invalid citation -> remains insufficient_evidence."""
    store, embedder, base_cid, prop_cid = _ingest_pair(
        tmp_path,
        "Baseline test accuracy was 80% on the held-out set.",
        "Proposed test accuracy was 90% on the held-out set.",
    )
    try:
        wf = build_workflow(
            store,
            embedder,
            model_factory=make_scripted_model_factory(
                [
                    [
                        json_response(
                            {
                                "route": "hybrid",
                                "requires_retrieval": True,
                                "required_tools": ["search_documents", "calculator"],
                                "document_scope": None,
                                "routing_reason": "Hybrid query.",
                            }
                        )
                    ],
                    [
                        tool_call_response(
                            "search_documents", {"query": "baseline proposed accuracy", "top_k": 4}
                        ),
                        json_response(
                            {
                                "sufficient_evidence": False,
                                "answer": "Cannot verify all citations.",
                                "citations": [
                                    {
                                        "chunk_id": base_cid,
                                        "quote": (
                                            "Baseline test accuracy was 80% on the held-out set."
                                        ),
                                    },
                                    {
                                        "chunk_id": "forged_chunk_id",
                                        "quote": "Fabricated quote.",
                                    },
                                ],
                                "facts": [
                                    {
                                        "name": "baseline_test_accuracy",
                                        "value": 80,
                                        "unit": "%",
                                        "source_chunk": base_cid,
                                        "quote": (
                                            "Baseline test accuracy was 80% on the held-out set."
                                        ),
                                    },
                                    {
                                        "name": "proposed_test_accuracy",
                                        "value": 90,
                                        "unit": "%",
                                        "source_chunk": prop_cid,
                                        "quote": (
                                            "Proposed test accuracy was 90% on the held-out set."
                                        ),
                                    },
                                ],
                            }
                        ),
                    ],
                ]
            ),
        )
        resp = run_query(wf, "Calculate accuracy improvement from baseline to proposed.")
        assert resp.status == "insufficient_evidence"
        assert "GeneralAgent" not in resp.agents_used
        assert "calculator" not in resp.tools_used
        diag = resp.execution_metrics.research_diagnostics
        assert diag is not None
        assert diag.deterministic_evidence_sufficient is False
        assert diag.model_sufficiency_overridden is False
    finally:
        store.close()


def test_hybrid_two_validated_incompatible_facts_model_false_rejected_by_calculator(
    tmp_path: Path,
) -> None:
    """Case D: Two validated incompatible facts (accuracy vs precision) -> calculator rejects."""
    store, embedder, base_cid, prop_cid = _ingest_pair(
        tmp_path,
        "Baseline accuracy was 80% on the test set.",
        "Proposed precision was 90% on the test set.",
    )
    try:
        wf = build_workflow(
            store,
            embedder,
            model_factory=make_scripted_model_factory(
                [
                    [
                        json_response(
                            {
                                "route": "hybrid",
                                "requires_retrieval": True,
                                "required_tools": ["search_documents", "calculator"],
                                "document_scope": None,
                                "routing_reason": "Hybrid comparison.",
                            }
                        )
                    ],
                    [
                        tool_call_response(
                            "search_documents",
                            {"query": "baseline accuracy proposed precision", "top_k": 4},
                        ),
                        json_response(
                            {
                                "sufficient_evidence": False,
                                "answer": "Different metrics found.",
                                "citations": [
                                    {
                                        "chunk_id": base_cid,
                                        "quote": "Baseline accuracy was 80% on the test set.",
                                    },
                                    {
                                        "chunk_id": prop_cid,
                                        "quote": "Proposed precision was 90% on the test set.",
                                    },
                                ],
                                "facts": [
                                    {
                                        "name": "baseline_accuracy",
                                        "value": 80,
                                        "unit": "%",
                                        "source_chunk": base_cid,
                                        "quote": "Baseline accuracy was 80% on the test set.",
                                    },
                                    {
                                        "name": "proposed_precision",
                                        "value": 90,
                                        "unit": "%",
                                        "source_chunk": prop_cid,
                                        "quote": "Proposed precision was 90% on the test set.",
                                    },
                                ],
                            }
                        ),
                    ],
                    [
                        json_response(
                            {
                                "can_calculate": True,
                                "operation": "relative_percentage_change",
                                "operand_names": ["baseline_accuracy", "proposed_precision"],
                                "explanation": "Attempt comparison.",
                            }
                        )
                    ],
                ]
            ),
        )
        resp = run_query(wf, "Calculate accuracy improvement from baseline to proposed.")
        assert resp.status == "insufficient_evidence"
        assert "12.5%" not in resp.answer
        assert "Formula:" not in resp.answer
        assert any(
            rec.error_code == "METRIC_MISMATCH" for rec in resp.execution_metrics.tool_records
        )
    finally:
        store.close()


def test_non_hybrid_document_query_with_model_false_stays_conservative(tmp_path: Path) -> None:
    """Case E: Non-hybrid document query with model false -> remains conservative (no override)."""
    store, embedder, base_cid, _ = _ingest_pair(
        tmp_path,
        "# Baseline\n\nBaseline test accuracy was 80% on the held-out set.\n",
        "# Proposed\n\nProposed test accuracy was 90% on the held-out set.\n",
    )
    try:
        wf = build_workflow(
            store,
            embedder,
            model_factory=make_scripted_model_factory(
                [
                    [
                        json_response(
                            {
                                "route": "document",
                                "requires_retrieval": True,
                                "required_tools": ["search_documents"],
                                "document_scope": None,
                                "routing_reason": "Document question.",
                            }
                        )
                    ],
                    [
                        tool_call_response(
                            "search_documents", {"query": "baseline accuracy", "top_k": 4}
                        ),
                        json_response(
                            {
                                "sufficient_evidence": False,
                                "answer": "The document does not answer the asked question.",
                                "citations": [
                                    {
                                        "chunk_id": base_cid,
                                        "quote": (
                                            "Baseline test accuracy was 80% on the held-out set."
                                        ),
                                    }
                                ],
                                "facts": [],
                            }
                        ),
                    ],
                ]
            ),
        )
        resp = run_query(wf, "What was the baseline inference latency in milliseconds?")
        assert resp.status == "insufficient_evidence"
        diag = resp.execution_metrics.research_diagnostics
        assert diag is not None
        assert diag.model_claimed_sufficient is False
        assert diag.model_sufficiency_overridden is False
        assert diag.override_reason is None
    finally:
        store.close()


def test_model_claims_true_but_deterministic_validation_fails_remains_insufficient(
    tmp_path: Path,
) -> None:
    """Case F: Model says true but deterministic validation fails -> remains insufficient."""
    store, embedder, base_cid, prop_cid = _ingest_pair(
        tmp_path,
        "Baseline test accuracy was 80% on the held-out set.",
        "Proposed test accuracy was 90% on the held-out set.",
    )
    try:
        wf = build_workflow(
            store,
            embedder,
            model_factory=make_scripted_model_factory(
                [
                    [
                        json_response(
                            {
                                "route": "hybrid",
                                "requires_retrieval": True,
                                "required_tools": ["search_documents", "calculator"],
                                "document_scope": None,
                                "routing_reason": "Hybrid query.",
                            }
                        )
                    ],
                    [
                        tool_call_response(
                            "search_documents", {"query": "baseline proposed accuracy", "top_k": 4}
                        ),
                        json_response(
                            {
                                "sufficient_evidence": True,
                                "answer": "Baseline was 99% and proposed was 90%.",
                                "citations": [
                                    {
                                        "chunk_id": base_cid,
                                        "quote": (
                                            "Baseline test accuracy was 80% on the held-out set."
                                        ),
                                    },
                                    {
                                        "chunk_id": prop_cid,
                                        "quote": (
                                            "Proposed test accuracy was 90% on the held-out set."
                                        ),
                                    },
                                ],
                                "facts": [
                                    {
                                        "name": "baseline_test_accuracy",
                                        "value": 99,
                                        "unit": "%",
                                        "source_chunk": base_cid,
                                        "quote": (
                                            "Baseline test accuracy was 80% on the held-out set."
                                        ),
                                    },
                                    {
                                        "name": "proposed_test_accuracy",
                                        "value": 90,
                                        "unit": "%",
                                        "source_chunk": prop_cid,
                                        "quote": (
                                            "Proposed test accuracy was 90% on the held-out set."
                                        ),
                                    },
                                ],
                            }
                        ),
                    ],
                ]
            ),
        )
        resp = run_query(wf, "Calculate accuracy improvement from baseline to proposed.")
        assert resp.status == "insufficient_evidence"
        assert "GeneralAgent" not in resp.agents_used
        assert "calculator" not in resp.tools_used
        diag = resp.execution_metrics.research_diagnostics
        assert diag is not None
        assert diag.model_claimed_sufficient is True
        assert diag.deterministic_evidence_sufficient is False
        assert diag.model_sufficiency_overridden is False
    finally:
        store.close()
