"""Directionality regression tests for grounded comparisons (src/calculations.py & workflow)."""

from __future__ import annotations

from pathlib import Path

from src.config import Settings
from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import OfflineHashEmbeddingService
from src.rag.ingest import ingest
from src.rag.store import Store
from src.schemas import ValidatedCitation
from src.workflow import build_workflow, run_query
from tests.agno_test_helpers import (
    first_chunk_id,
    json_response,
    make_scripted_model_factory,
    tool_call_response,
)


def _ingest_two_docs(
    tmp_path: Path,
    doc1_name: str,
    doc1_text: str,
    doc2_name: str,
    doc2_text: str,
) -> tuple[Store, OfflineHashEmbeddingService, str, str]:
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    (docs / doc1_name).write_text(doc1_text, encoding="utf-8")
    (docs / doc2_name).write_text(doc2_text, encoding="utf-8")
    cfg = Settings(_env_file=None)
    embedder = OfflineHashEmbeddingService(embedding_dimension=cfg.embedding_dimension)
    store = Store(
        tmp_path / "kb.duckdb",
        offline=True,
        settings=cfg,
        embedding_model=embedder.get_model_identity().storage_model_id,
        embedding_dimension=cfg.embedding_dimension,
        load_embedding_model=False,
    )
    ingest(
        store, docs, settings=cfg, tokenizer=DeterministicTestTokenizer(), generate_embeddings=False
    )
    store.embed_pending_documents(embedder)
    by_name = {d.filename: d.document_id for d in store.list_documents()}
    cid1 = first_chunk_id(store, by_name[doc1_name])
    cid2 = first_chunk_id(store, by_name[doc2_name])
    return store, embedder, cid1, cid2


def test_reproduce_proposed_first_and_swapped_model_plan_must_yield_positive_12_5(
    tmp_path: Path,
) -> None:
    """Reproduces the live AgentOS browser bug: proposed-first facts + swapped model plan."""
    base_q = "The baseline model achieved 80% accuracy on the held-out test set."
    prop_q = "The proposed model achieved 90% accuracy on the held-out test set."
    store, embedder, base_cid, prop_cid = _ingest_two_docs(
        tmp_path,
        "baseline.md",
        base_q,
        "proposed.md",
        prop_q,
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
                            "search_documents",
                            {"query": "proposed baseline accuracy", "top_k": 4},
                        ),
                        json_response(
                            {
                                "sufficient_evidence": True,
                                "answer": "Proposed accuracy is 90% and baseline accuracy is 80%.",
                                # Proposed-first citations AND proposed-first facts
                                "citations": [
                                    {"chunk_id": prop_cid, "quote": prop_q},
                                    {"chunk_id": base_cid, "quote": base_q},
                                ],
                                "facts": [
                                    {
                                        "name": "proposed_accuracy",
                                        "value": 90,
                                        "unit": "%",
                                        "source_chunk": prop_cid,
                                        "quote": prop_q,
                                    },
                                    {
                                        "name": "baseline_accuracy",
                                        "value": 80,
                                        "unit": "%",
                                        "source_chunk": base_cid,
                                        "quote": base_q,
                                    },
                                ],
                            }
                        ),
                    ],
                    [
                        # GeneralAgent deliberately swaps operand_names (proposed, baseline)
                        json_response(
                            {
                                "can_calculate": True,
                                "operation": "relative_percentage_change",
                                "operand_names": ["proposed_accuracy", "baseline_accuracy"],
                                "explanation": "Compute relative accuracy improvement.",
                            }
                        )
                    ],
                ]
            ),
        )
        resp = run_query(
            wf,
            "According to the experimental reports, calculate the relative accuracy "
            "improvement from the baseline model to the proposed model.",
        )
        assert resp.status == "answered"
        assert "12.5%" in resp.answer
        assert "10 percentage points" in resp.answer
        assert "From 80% to 90%" in resp.answer
        assert "relative improvement" in resp.answer.lower()
        assert "-11.1111%" not in resp.answer
    finally:
        store.close()


def _make_citation(
    label: str,
    chunk_id: str,
    doc_id: str,
    filename: str,
    text: str,
) -> ValidatedCitation:
    return ValidatedCitation(
        label=label,
        chunk_id=chunk_id,
        document_id=doc_id,
        filename=filename,
        chunk_index=0,
        section="",
        score=0.9,
        score_type="cosine",
        quote=text,
        full_text=text,
        display_excerpt=text,
    )


def test_directionality_positive_matrix_all_role_pairs_and_reversed_query() -> None:
    """Positive matrix: baseline/proposed, before/after, old/new, control/treatment, reversed."""
    from src.calculations import execute_grounded_calculation
    from src.schemas import CalculationPlan, ExtractedFact

    # 1. Retrieved chunks / citations / facts / plan ALL proposed-first -> still +12.5%
    c_prop = _make_citation("[C1]", "p:0", "dp", "proposed.md", "Proposed accuracy was 90%.")
    c_base = _make_citation("[C2]", "b:0", "db", "baseline.md", "Baseline accuracy was 80%.")
    f_prop = ExtractedFact(
        name="proposed_accuracy",
        value=90,
        unit="%",
        source_chunk="p:0",
        quote="Proposed accuracy was 90%.",
    )
    f_base = ExtractedFact(
        name="baseline_accuracy",
        value=80,
        unit="%",
        source_chunk="b:0",
        quote="Baseline accuracy was 80%.",
    )
    res_bp = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["proposed_accuracy", "baseline_accuracy"],
        ),
        [f_prop, f_base],
        [c_prop, c_base],
        query="Calculate the relative accuracy improvement from the baseline model to proposed.",
    )
    assert res_bp.status == "supported"
    assert res_bp.value == 12.5
    assert res_bp.absolute_difference == 10.0
    assert "From 80% to 90%: 12.5% relative improvement" in res_bp.explanation
    assert "10 percentage points" in res_bp.explanation

    # 2. Explicitly reversed query: "from proposed to baseline" -> MUST yield -11.1111%
    res_rev = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["baseline_accuracy", "proposed_accuracy"],
        ),
        [f_base, f_prop],
        [c_base, c_prop],
        query="Calculate the relative accuracy change from proposed to baseline.",
    )
    assert res_rev.status == "supported"
    assert res_rev.formatted == "-11.1111"
    assert "From 90% to 80%" in res_rev.explanation
    assert "relative decrease" in res_rev.explanation

    # 3. before latency 200 ms -> after latency 150 ms = -25% (even when plan swaps)
    c_bef = _make_citation("[C1]", "bf:0", "dbf", "before.md", "Latency before was 200 ms.")
    c_aft = _make_citation("[C2]", "af:0", "daf", "after.md", "Latency after was 150 ms.")
    f_bef = ExtractedFact(
        name="before_latency",
        value=200,
        unit="ms",
        source_chunk="bf:0",
        quote="Latency before was 200 ms.",
    )
    f_aft = ExtractedFact(
        name="after_latency",
        value=150,
        unit="ms",
        source_chunk="af:0",
        quote="Latency after was 150 ms.",
    )
    res_ba = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["after_latency", "before_latency"],
        ),
        [f_aft, f_bef],
        [c_aft, c_bef],
        query="Calculate the relative latency change from before to after.",
    )
    assert res_ba.status == "supported"
    assert res_ba.value == -25.0
    assert "From 200 ms to 150 ms: -25% relative decrease" in res_ba.explanation

    # 4. old accuracy 72 -> new accuracy 81 = +12.5% (even when plan swaps)
    c_old = _make_citation("[C1]", "o:0", "do", "old.md", "Old accuracy was 72%.")
    c_new = _make_citation("[C2]", "n:0", "dn", "new.md", "New accuracy was 81%.")
    f_old = ExtractedFact(
        name="old_accuracy", value=72, unit="%", source_chunk="o:0", quote="Old accuracy was 72%."
    )
    f_new = ExtractedFact(
        name="new_accuracy", value=81, unit="%", source_chunk="n:0", quote="New accuracy was 81%."
    )
    res_on = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["new_accuracy", "old_accuracy"],
        ),
        [f_new, f_old],
        [c_new, c_old],
        query="Calculate the relative accuracy improvement from old to new.",
    )
    assert res_on.status == "supported"
    assert res_on.value == 12.5
    assert "relative improvement" in res_on.explanation

    # 5. control accuracy 80 -> treatment accuracy 88 = +10% (even when plan swaps)
    c_ctl = _make_citation("[C1]", "ct:0", "dct", "control.md", "Control accuracy was 80%.")
    c_trt = _make_citation("[C2]", "tr:0", "dtr", "treatment.md", "Treatment accuracy was 88%.")
    f_ctl = ExtractedFact(
        name="control_accuracy",
        value=80,
        unit="%",
        source_chunk="ct:0",
        quote="Control accuracy was 80%.",
    )
    f_trt = ExtractedFact(
        name="treatment_accuracy",
        value=88,
        unit="%",
        source_chunk="tr:0",
        quote="Treatment accuracy was 88%.",
    )
    res_ct = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["treatment_accuracy", "control_accuracy"],
        ),
        [f_trt, f_ctl],
        [c_trt, c_ctl],
        query="Calculate the relative accuracy improvement from control to treatment.",
    )
    assert res_ct.status == "supported"
    assert res_ct.value == 10.0
    assert "relative improvement" in res_ct.explanation

    # 6. Generic subtraction without semantic roles is NOT silently reordered
    c_x = _make_citation("[C1]", "x:0", "dx", "a.md", "Sample count was 100 samples.")
    c_y = _make_citation("[C2]", "y:0", "dy", "b.md", "Sample count was 40 samples.")
    f_x = ExtractedFact(
        name="set_a_samples",
        value=100,
        unit="samples",
        source_chunk="x:0",
        quote="Sample count was 100 samples.",
    )
    f_y = ExtractedFact(
        name="set_b_samples",
        value=40,
        unit="samples",
        source_chunk="y:0",
        quote="Sample count was 40 samples.",
    )
    res_sub = execute_grounded_calculation(
        CalculationPlan(operation="subtraction", operand_names=["set_a_samples", "set_b_samples"]),
        [f_x, f_y],
        [c_x, c_y],
        query="Subtract set B samples from set A samples.",
    )
    assert res_sub.status == "supported"
    assert res_sub.value == 60.0


def test_directionality_negative_and_rejection_matrix(tmp_path: Path) -> None:
    """Negative matrix: ambiguous, missing roles, contradictory, duplicate roles, metric/split."""
    from src.calculations import execute_grounded_calculation
    from src.schemas import CalculationPlan, ExtractedFact

    # 1. Ambiguous "compare the two results" (workflow clarification guard)
    store, embedder, _, _ = _ingest_two_docs(
        tmp_path,
        "a.md",
        "Model A accuracy was 80%.",
        "b.md",
        "Model B accuracy was 90%.",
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
                                "routing_reason": "Comparison.",
                            }
                        )
                    ]
                ]
            ),
        )
        r_ambig = run_query(wf, "Compare the two results.")
        assert r_ambig.status == "clarification_needed"
    finally:
        store.close()

    # 2. Baseline/proposed labels missing -> AMBIGUOUS_COMPARISON_DIRECTION
    c_a = _make_citation("[C1]", "a:0", "da", "run1.md", "Model A accuracy was 80%.")
    c_b = _make_citation("[C2]", "b:0", "db", "run2.md", "Model B accuracy was 90%.")
    f_a = ExtractedFact(
        name="model_a_accuracy",
        value=80,
        unit="%",
        source_chunk="a:0",
        quote="Model A accuracy was 80%.",
    )
    f_b = ExtractedFact(
        name="model_b_accuracy",
        value=90,
        unit="%",
        source_chunk="b:0",
        quote="Model B accuracy was 90%.",
    )
    res_missing_roles = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["model_a_accuracy", "model_b_accuracy"],
        ),
        [f_a, f_b],
        [c_a, c_b],
        query="Calculate the relative accuracy improvement.",
    )
    assert res_missing_roles.status == "insufficient_evidence"
    assert res_missing_roles.error_code == "AMBIGUOUS_COMPARISON_DIRECTION"

    # 3. Contradictory fact name vs trusted clause -> CONTRADICTORY_OPERAND_ROLE
    c_prop_clause = _make_citation("[C1]", "p:0", "dp", "proposed.md", "Proposed accuracy was 90%.")
    c_base_clause = _make_citation("[C2]", "b:0", "db", "baseline.md", "Baseline accuracy was 80%.")
    f_contra = ExtractedFact(
        name="baseline_accuracy",
        value=90,
        unit="%",
        source_chunk="p:0",
        quote="Proposed accuracy was 90%.",
    )
    f_real_base = ExtractedFact(
        name="proposed_accuracy",
        value=80,
        unit="%",
        source_chunk="b:0",
        quote="Baseline accuracy was 80%.",
    )
    res_contra = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["baseline_accuracy", "proposed_accuracy"],
        ),
        [f_contra, f_real_base],
        [c_prop_clause, c_base_clause],
        query="Calculate the relative accuracy improvement from baseline to proposed.",
    )
    assert res_contra.status == "invalid_evidence"
    assert res_contra.error_code in ("CONTRADICTORY_OPERAND_ROLE", "METRIC_MISMATCH")
    from src.calculations import _resolve_operand_role

    role_val, role_err = _resolve_operand_role(f_contra, c_prop_clause)
    assert role_val is None and role_err is not None and "contradicting" in role_err.lower()

    # 4. Two baseline operands -> AMBIGUOUS_COMPARISON_DIRECTION
    c_b1 = _make_citation("[C1]", "b1:0", "db1", "baseline1.md", "Baseline accuracy was 80%.")
    c_b2 = _make_citation("[C2]", "b2:0", "db2", "baseline2.md", "Baseline accuracy was 85%.")
    f_b1 = ExtractedFact(
        name="baseline_v1_accuracy",
        value=80,
        unit="%",
        source_chunk="b1:0",
        quote="Baseline accuracy was 80%.",
    )
    f_b2 = ExtractedFact(
        name="baseline_v2_accuracy",
        value=85,
        unit="%",
        source_chunk="b2:0",
        quote="Baseline accuracy was 85%.",
    )
    res_two_base = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["baseline_v1_accuracy", "baseline_v2_accuracy"],
        ),
        [f_b1, f_b2],
        [c_b1, c_b2],
        query="Calculate relative accuracy improvement from baseline to proposed.",
    )
    assert res_two_base.status == "insufficient_evidence"
    assert res_two_base.error_code == "AMBIGUOUS_COMPARISON_DIRECTION"

    # 5. Two proposed operands -> AMBIGUOUS_COMPARISON_DIRECTION
    c_p1 = _make_citation("[C1]", "p1:0", "dp1", "proposed1.md", "Proposed accuracy was 88%.")
    c_p2 = _make_citation("[C2]", "p2:0", "dp2", "proposed2.md", "Proposed accuracy was 90%.")
    f_p1 = ExtractedFact(
        name="proposed_v1_accuracy",
        value=88,
        unit="%",
        source_chunk="p1:0",
        quote="Proposed accuracy was 88%.",
    )
    f_p2 = ExtractedFact(
        name="proposed_v2_accuracy",
        value=90,
        unit="%",
        source_chunk="p2:0",
        quote="Proposed accuracy was 90%.",
    )
    res_two_prop = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["proposed_v1_accuracy", "proposed_v2_accuracy"],
        ),
        [f_p1, f_p2],
        [c_p1, c_p2],
        query="Calculate relative accuracy improvement from baseline to proposed.",
    )
    assert res_two_prop.status == "insufficient_evidence"
    assert res_two_prop.error_code == "AMBIGUOUS_COMPARISON_DIRECTION"

    # 6. Cross-metric accuracy vs precision -> METRIC_MISMATCH
    c_acc = _make_citation("[C1]", "acc:0", "da", "baseline.md", "Baseline accuracy was 80%.")
    c_prec = _make_citation("[C2]", "pr:0", "dp", "proposed.md", "Proposed precision was 90%.")
    f_acc = ExtractedFact(
        name="baseline_accuracy",
        value=80,
        unit="%",
        source_chunk="acc:0",
        quote="Baseline accuracy was 80%.",
    )
    f_prec = ExtractedFact(
        name="proposed_precision",
        value=90,
        unit="%",
        source_chunk="pr:0",
        quote="Proposed precision was 90%.",
    )
    res_metric = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["baseline_accuracy", "proposed_precision"],
        ),
        [f_acc, f_prec],
        [c_acc, c_prec],
        query="Calculate relative improvement from baseline to proposed.",
    )
    assert res_metric.status == "invalid_evidence"
    assert res_metric.error_code == "METRIC_MISMATCH"

    # 7. Cross-split training vs test -> INCOMPATIBLE_CONTEXTS
    c_tr = _make_citation(
        "[C1]", "tr:0", "dt", "baseline.md", "Baseline training accuracy was 80%."
    )
    c_te = _make_citation("[C2]", "te:0", "de", "proposed.md", "Proposed test accuracy was 90%.")
    f_tr = ExtractedFact(
        name="baseline_training_accuracy",
        value=80,
        unit="%",
        source_chunk="tr:0",
        quote="Baseline training accuracy was 80%.",
    )
    f_te = ExtractedFact(
        name="proposed_test_accuracy",
        value=90,
        unit="%",
        source_chunk="te:0",
        quote="Proposed test accuracy was 90%.",
    )
    res_split = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["baseline_training_accuracy", "proposed_test_accuracy"],
        ),
        [f_tr, f_te],
        [c_tr, c_te],
        query="Calculate relative accuracy improvement from baseline to proposed.",
    )
    assert res_split.status == "insufficient_evidence"
    assert res_split.error_code == "INCOMPATIBLE_CONTEXTS"
