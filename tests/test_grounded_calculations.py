"""Unit and grounding regression tests for Phase 4 grounded hybrid calculations."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.calculations import (
    execute_grounded_calculation,
    validate_and_execute_grounded_calculation,
)
from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import OfflineHashEmbeddingService
from src.rag.ingest import ingest_file
from src.rag.retrieve import retrieve
from src.rag.store import Store
from src.schemas import (
    CalculationPlan,
    CalculatorInput,
    ExtractedFact,
    RetrievalRequest,
    ValidatedCitation,
)
from src.tools.calculator import evaluate_expression


def _cit(
    label: str,
    chunk_id: str,
    filename: str,
    quote: str,
    full_text: str | None = None,
) -> ValidatedCitation:
    return ValidatedCitation(
        label=label,
        chunk_id=chunk_id,
        document_id=f"doc_{filename}",
        filename=filename,
        chunk_index=0,
        page_start=None,
        page_end=None,
        section="Results",
        score=0.9,
        score_type="cosine",
        quote=quote,
        full_text=full_text or quote,
        display_excerpt=quote,
    )


def test_relative_improvement_80_to_90_percent() -> None:
    facts = [
        ExtractedFact(
            name="baseline_accuracy",
            value=80,
            unit="%",
            source_chunk="c_base",
            quote="Baseline accuracy was 80%.",
            context="held-out test set",
            metric_direction="higher_is_better",
        ),
        ExtractedFact(
            name="proposed_accuracy",
            value=90,
            unit="%",
            source_chunk="c_prop",
            quote="Proposed accuracy was 90%.",
            context="held-out test set",
            metric_direction="higher_is_better",
        ),
    ]
    cits = [
        _cit("[C1]", "c_base", "baseline.md", "Baseline accuracy was 80%."),
        _cit("[C2]", "c_prop", "proposed.md", "Proposed accuracy was 90%."),
    ]
    plan = CalculationPlan(
        operation="relative_percentage_change",
        operand_names=["baseline_accuracy", "proposed_accuracy"],
    )
    res = execute_grounded_calculation(plan, facts, cits)
    assert res.status == "supported"
    assert res.value == pytest.approx(12.5)
    assert res.formatted == "12.5"
    assert res.result_unit == "%"
    assert res.absolute_difference == pytest.approx(10.0)
    assert res.absolute_difference_unit == "percentage points"
    assert "improvement" in res.explanation.lower()
    assert len(res.citations) == 2


def test_relative_improvement_60_to_75_percent() -> None:
    facts = [
        ExtractedFact(name="base", value=60, unit="%", source_chunk="c1", quote="60%"),
        ExtractedFact(name="prop", value=75, unit="%", source_chunk="c2", quote="75%"),
    ]
    cits = [_cit("[C1]", "c1", "a.md", "60%"), _cit("[C2]", "c2", "b.md", "75%")]
    res = execute_grounded_calculation(
        CalculationPlan(operation="relative_percentage_change", operand_names=["base", "prop"]),
        facts,
        cits,
    )
    assert res.status == "supported"
    assert res.value == pytest.approx(25.0)
    assert res.absolute_difference == pytest.approx(15.0)
    assert res.absolute_difference_unit == "percentage points"


def test_latency_reduction_direction_aware_vs_neutral() -> None:
    facts_dir = [
        ExtractedFact(
            name="baseline_latency",
            value=200,
            unit="ms",
            source_chunk="c1",
            quote="Baseline latency was 200 ms.",
            metric_direction="lower_is_better",
        ),
        ExtractedFact(
            name="proposed_latency",
            value=150,
            unit="ms",
            source_chunk="c2",
            quote="Proposed latency was 150 ms.",
            metric_direction="lower_is_better",
        ),
    ]
    facts_neutral = [
        ExtractedFact(
            name="baseline_latency",
            value=200,
            unit="ms",
            source_chunk="c1",
            quote="Baseline latency was 200 ms.",
        ),
        ExtractedFact(
            name="proposed_latency",
            value=150,
            unit="ms",
            source_chunk="c2",
            quote="Proposed latency was 150 ms.",
        ),
    ]
    cits = [
        _cit("[C1]", "c1", "a.md", "Baseline latency was 200 ms."),
        _cit("[C2]", "c2", "b.md", "Proposed latency was 150 ms."),
    ]

    res_dir = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["baseline_latency", "proposed_latency"],
        ),
        facts_dir,
        cits,
    )
    assert res_dir.status == "supported"
    assert res_dir.value == pytest.approx(-25.0)
    assert res_dir.absolute_difference == pytest.approx(-50.0)
    assert res_dir.absolute_difference_unit == "ms"
    assert "reduction" in res_dir.explanation.lower()

    res_neutral = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["baseline_latency", "proposed_latency"],
        ),
        facts_neutral,
        cits,
    )
    assert res_neutral.status == "supported"
    assert res_neutral.value == pytest.approx(-25.0)
    assert "improvement" not in res_neutral.explanation.lower()
    assert "degradation" not in res_neutral.explanation.lower()


def test_zero_baseline_is_calculation_undefined() -> None:
    facts = [
        ExtractedFact(name="base", value=0, unit="%", source_chunk="c1", quote="0%"),
        ExtractedFact(name="prop", value=10, unit="%", source_chunk="c2", quote="10%"),
    ]
    cits = [_cit("[C1]", "c1", "a.md", "0%"), _cit("[C2]", "c2", "b.md", "10%")]
    res = execute_grounded_calculation(
        CalculationPlan(operation="relative_percentage_change", operand_names=["base", "prop"]),
        facts,
        cits,
    )
    assert res.status == "calculation_undefined"
    assert res.error_code == "ZERO_DENOMINATOR"
    assert res.value is None


def test_missing_operands_preserve_found_evidence() -> None:
    cits = [_cit("[C1]", "c_prop", "proposed.md", "Proposed accuracy was 90%.")]
    only_prop = [
        ExtractedFact(
            name="proposed_accuracy",
            value=90,
            unit="%",
            source_chunk="c_prop",
            quote="Proposed accuracy was 90%.",
        )
    ]

    res_missing_base = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["baseline_accuracy", "proposed_accuracy"],
        ),
        only_prop,
        cits,
    )
    assert res_missing_base.status == "insufficient_evidence"
    assert res_missing_base.error_code == "MISSING_BASELINE"
    assert "90%" in res_missing_base.explanation
    assert "baseline_accuracy" in res_missing_base.explanation
    assert len(res_missing_base.operands) == 1

    res_missing_prop = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["proposed_accuracy", "baseline_accuracy"],
        ),
        only_prop,
        cits,
    )
    assert res_missing_prop.status == "insufficient_evidence"
    assert res_missing_prop.error_code == "MISSING_PROPOSED"


def test_incompatible_units_metrics_contexts_and_conflicts() -> None:
    # 1. Incompatible units (% vs ms) with legitimate grounded quotes
    cits_unit = [
        _cit("[C1]", "c1", "a.md", "80%"),
        _cit("[C2]", "c2", "b.md", "150 ms"),
    ]
    res_unit = execute_grounded_calculation(
        CalculationPlan(operation="absolute_difference", operand_names=["base", "prop"]),
        [
            ExtractedFact(name="base", value=80, unit="%", source_chunk="c1", quote="80%"),
            ExtractedFact(name="prop", value=150, unit="ms", source_chunk="c2", quote="150 ms"),
        ],
        cits_unit,
    )
    assert res_unit.status == "invalid_evidence"
    assert res_unit.error_code == "INCOMPATIBLE_UNITS"
    assert res_unit.value is None

    # 2. Incompatible metric identities (accuracy vs precision, both %)
    cits_metric = [
        _cit("[C1]", "c1", "a.md", "Baseline accuracy was 80%."),
        _cit("[C2]", "c2", "b.md", "Proposed precision was 90%."),
    ]
    res_metric = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["baseline_accuracy", "proposed_precision"],
        ),
        [
            ExtractedFact(
                name="baseline_accuracy",
                value=80,
                unit="%",
                source_chunk="c1",
                quote="Baseline accuracy was 80%.",
            ),
            ExtractedFact(
                name="proposed_precision",
                value=90,
                unit="%",
                source_chunk="c2",
                quote="Proposed precision was 90%.",
            ),
        ],
        cits_metric,
    )
    assert res_metric.status == "invalid_evidence"
    assert res_metric.error_code == "METRIC_MISMATCH"
    assert res_metric.value is None

    # 3. Incompatible experimental contexts (training vs test)
    cits_ctx = [
        _cit("[C1]", "c1", "a.md", "Training accuracy was 95%."),
        _cit("[C2]", "c2", "b.md", "Test accuracy was 80%."),
    ]
    res_ctx = execute_grounded_calculation(
        CalculationPlan(operation="relative_percentage_change", operand_names=["a", "b"]),
        [
            ExtractedFact(
                name="a",
                value=95,
                unit="%",
                source_chunk="c1",
                quote="Training accuracy was 95%.",
                context="training split",
            ),
            ExtractedFact(
                name="b",
                value=80,
                unit="%",
                source_chunk="c2",
                quote="Test accuracy was 80%.",
                context="test split",
            ),
        ],
        cits_ctx,
    )
    assert res_ctx.status == "insufficient_evidence"
    assert res_ctx.error_code == "INCOMPATIBLE_CONTEXTS"

    # 4. Conflicting operand values
    cits_conf = [
        _cit("[C1]", "c1", "a.md", "80%"),
        _cit("[C2]", "c2", "b.md", "82% and 90%"),
    ]
    res_conf = execute_grounded_calculation(
        CalculationPlan(operation="addition", operand_names=["base", "prop"]),
        [
            ExtractedFact(name="base", value=80, unit="%", source_chunk="c1", quote="80%"),
            ExtractedFact(name="base", value=82, unit="%", source_chunk="c2", quote="82%"),
            ExtractedFact(name="prop", value=90, unit="%", source_chunk="c2", quote="90%"),
        ],
        cits_conf,
    )
    assert res_conf.status == "conflicting_evidence"
    assert res_conf.error_code == "CONFLICTING_EVIDENCE"


def test_addition_subtraction_ratio_and_swapped_operands() -> None:
    cits = [
        _cit("[C1]", "c1", "a.md", "First stage latency was 80 ms."),
        _cit("[C2]", "c2", "b.md", "Second stage latency was 20 ms."),
    ]
    facts = [
        ExtractedFact(
            name="first",
            value=80,
            unit="ms",
            source_chunk="c1",
            quote="First stage latency was 80 ms.",
        ),
        ExtractedFact(
            name="second",
            value=20,
            unit="ms",
            source_chunk="c2",
            quote="Second stage latency was 20 ms.",
        ),
    ]

    add_res = execute_grounded_calculation(
        CalculationPlan(operation="addition", operand_names=["first", "second"]), facts, cits
    )
    assert add_res.status == "supported" and add_res.value == pytest.approx(100.0)

    sub_res = execute_grounded_calculation(
        CalculationPlan(operation="subtraction", operand_names=["first", "second"]), facts, cits
    )
    assert sub_res.status == "supported" and sub_res.value == pytest.approx(60.0)

    swap_res = execute_grounded_calculation(
        CalculationPlan(operation="subtraction", operand_names=["second", "first"]), facts, cits
    )
    assert swap_res.status == "supported" and swap_res.value == pytest.approx(-60.0)

    ratio_res = execute_grounded_calculation(
        CalculationPlan(operation="ratio", operand_names=["second", "first"]), facts, cits
    )
    assert ratio_res.status == "supported" and ratio_res.value == pytest.approx(4.0)
    assert ratio_res.result_unit == "ratio"


def test_defect_b_calculation_without_citations_rejected() -> None:
    """Regression reproduction for independently audited Defect B."""
    facts = [
        ExtractedFact(
            name="baseline_accuracy",
            value=72,
            unit="%",
            source_chunk="baseline_accuracy",
        ),
        ExtractedFact(
            name="proposed_accuracy",
            value=81,
            unit="%",
            source_chunk="proposed_accuracy",
        ),
    ]
    plan = CalculationPlan(
        operation="relative_percentage_change",
        operand_names=["baseline_accuracy", "proposed_accuracy"],
    )
    res = execute_grounded_calculation(plan, facts, [])
    assert res.status == "invalid_evidence"
    assert res.value is None
    assert res.error_code == "MISSING_SOURCE_CITATIONS"

    # Standalone arithmetic without citations MUST remain supported via evaluate_expression
    standalone = evaluate_expression(CalculatorInput(expression="((81 - 72) / 72) * 100"))
    assert standalone.success is True
    assert standalone.value == pytest.approx(12.5)


def test_grounded_calculation_provenance_edge_cases() -> None:
    """Cover missing/partial/unrelated/contradictory/tampered/swapped/duplicate citations."""
    plan = CalculationPlan(
        operation="relative_percentage_change",
        operand_names=["baseline_accuracy", "proposed_accuracy"],
    )
    f_base = ExtractedFact(
        name="baseline_accuracy",
        value=72,
        unit="%",
        source_chunk="c_base",
        quote="Baseline accuracy was 72%.",
    )
    f_prop = ExtractedFact(
        name="proposed_accuracy",
        value=81,
        unit="%",
        source_chunk="c_prop",
        quote="Proposed accuracy was 81%.",
    )
    cit_base = _cit("[C1]", "c_base", "base.md", "Baseline accuracy was 72%.")
    cit_prop = _cit("[C2]", "c_prop", "prop.md", "Proposed accuracy was 81%.")

    # Missing baseline citation (partial coverage)
    r_miss_base = execute_grounded_calculation(plan, [f_base, f_prop], [cit_prop])
    assert r_miss_base.status == "invalid_evidence"
    assert r_miss_base.error_code == "MISSING_OPERAND_EVIDENCE"
    assert r_miss_base.value is None

    # Missing proposed citation (partial coverage)
    r_miss_prop = execute_grounded_calculation(plan, [f_base, f_prop], [cit_base])
    assert r_miss_prop.status == "invalid_evidence"
    assert r_miss_prop.error_code == "MISSING_OPERAND_EVIDENCE"
    assert r_miss_prop.value is None

    # Unrelated citation only
    r_unrel = execute_grounded_calculation(
        plan, [f_base, f_prop], [_cit("[C1]", "c_other", "other.md", "Unrelated text.")]
    )
    assert r_unrel.status == "invalid_evidence"
    assert r_unrel.error_code == "MISSING_OPERAND_EVIDENCE"

    # Correct chunk_id with contradictory quotation (72% claimed, citation says 80%)
    cit_wrong_val = _cit("[C1]", "c_base", "base.md", "Baseline accuracy was 80%.")
    r_contra = execute_grounded_calculation(
        plan,
        [f_base.model_copy(update={"quote": None}), f_prop],
        [cit_wrong_val, cit_prop],
    )
    assert r_contra.status == "invalid_evidence"
    assert r_contra.error_code == "UNSUPPORTED_NUMERICAL_VALUE"
    assert r_contra.value is None

    # Previously validated fact tampered before calculation (72 -> 75)
    f_tampered = f_base.model_copy(update={"value": 75})
    r_tampered = execute_grounded_calculation(plan, [f_tampered, f_prop], [cit_base, cit_prop])
    assert r_tampered.status == "invalid_evidence"
    assert r_tampered.value is None

    # Correct numeric value with incorrect metric (precision claimed on accuracy citation)
    f_wrong_metric = ExtractedFact(
        name="baseline_precision",
        value=72,
        unit="%",
        source_chunk="c_base",
        quote="Baseline accuracy was 72%.",
    )
    r_bad_metric = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["baseline_precision", "proposed_accuracy"],
        ),
        [f_wrong_metric, f_prop],
        [cit_base, cit_prop],
    )
    assert r_bad_metric.status == "invalid_evidence"
    assert r_bad_metric.error_code == "METRIC_MISMATCH"

    # Correct numeric value with incorrect unit (unitless 72 vs 72%)
    f_bad_unit = f_base.model_copy(update={"unit": ""})
    r_bad_unit = execute_grounded_calculation(plan, [f_bad_unit, f_prop], [cit_base, cit_prop])
    assert r_bad_unit.status == "invalid_evidence"
    assert r_bad_unit.error_code == "INCOMPATIBLE_UNITS"

    # Swapped baseline and proposed evidence rejected via qualifier mismatch
    f_swapped_base = ExtractedFact(
        name="baseline_accuracy",
        value=81,
        unit="%",
        source_chunk="c_prop",
        quote="Proposed accuracy was 81%.",
    )
    f_swapped_prop = ExtractedFact(
        name="proposed_accuracy",
        value=72,
        unit="%",
        source_chunk="c_base",
        quote="Baseline accuracy was 72%.",
    )
    r_swapped = execute_grounded_calculation(
        plan, [f_swapped_base, f_swapped_prop], [cit_base, cit_prop]
    )
    assert r_swapped.status == "invalid_evidence"
    assert r_swapped.error_code == "METRIC_MISMATCH"

    # Duplicate citations deduplicated cleanly
    r_dup = execute_grounded_calculation(
        plan, [f_base, f_prop], [cit_base, cit_base, cit_prop, cit_prop]
    )
    assert r_dup.status == "supported"
    assert r_dup.value == pytest.approx(12.5)
    assert len(r_dup.citations) == 2


def test_validate_and_execute_same_chunk_separate_docs_scope_and_stale(tmp_path: Path) -> None:
    """End-to-end trust boundary: same-chunk 72->81, separate docs, cross-request, scope, stale."""
    store = Store(str(tmp_path / "calc_e2e.duckdb"), load_embedding_model=False)
    embedder = OfflineHashEmbeddingService(embedding_dimension=384)
    tok = DeterministicTestTokenizer()
    try:
        # 1. Single chunk containing BOTH legitimate operands (72% -> 81%)
        same_doc = tmp_path / "combined.md"
        same_doc.write_text(
            "# Combined Report\n\nBaseline accuracy was 72%. Proposed accuracy was 81%.\n",
            encoding="utf-8",
        )
        other_doc = tmp_path / "other.md"
        other_doc.write_text("# Other\n\nUnrelated study note.\n", encoding="utf-8")

        r_same = ingest_file(store, same_doc, tokenizer=tok, generate_embeddings=False)
        r_other = ingest_file(store, other_doc, tokenizer=tok, generate_embeddings=False)
        assert r_same.document_id is not None and r_other.document_id is not None
        store.embed_pending_documents(embedder)

        ret_same = retrieve(
            store,
            RetrievalRequest(
                query="Baseline accuracy Proposed accuracy",
                document_ids=[r_same.document_id],
                candidate_top_k=4,
                final_top_k=4,
            ),
            embedding_service=embedder,
        )
        chunk = ret_same.selected_chunks[0]

        plan = CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["baseline_accuracy", "proposed_accuracy"],
        )
        facts_same_chunk = [
            ExtractedFact(
                name="baseline_accuracy",
                value=72,
                unit="%",
                source_chunk=chunk.chunk_id,
                quote="Baseline accuracy was 72%.",
                metric_direction="higher_is_better",
            ),
            ExtractedFact(
                name="proposed_accuracy",
                value=81,
                unit="%",
                source_chunk=chunk.chunk_id,
                quote="Proposed accuracy was 81%.",
                metric_direction="higher_is_better",
            ),
        ]

        # Positive case: 72% -> 81% in same chunk preserves BOTH distinct supporting spans!
        res_ok = validate_and_execute_grounded_calculation(
            plan,
            facts_same_chunk,
            ret_same,
            store,
            allowed_document_ids=[r_same.document_id],
        )
        assert res_ok.status == "supported"
        assert res_ok.value == pytest.approx(12.5)
        assert res_ok.absolute_difference == pytest.approx(9.0)
        assert res_ok.absolute_difference_unit == "percentage points"
        assert len(res_ok.citations) == 2
        assert {c.quote for c in res_ok.citations} == {
            "Baseline accuracy was 72%.",
            "Proposed accuracy was 81%.",
        }

        # Unauthorized document scope blocks calculation
        res_unauth = validate_and_execute_grounded_calculation(
            plan,
            facts_same_chunk,
            ret_same,
            store,
            allowed_document_ids=[r_other.document_id],
        )
        assert res_unauth.status == "invalid_evidence"
        assert res_unauth.value is None

        # Citation from a different retrieval request blocks calculation
        ret_other = retrieve(
            store,
            RetrievalRequest(
                query="Unrelated study note",
                document_ids=[r_other.document_id],
                candidate_top_k=4,
                final_top_k=4,
            ),
            embedding_service=embedder,
        )
        res_cross = validate_and_execute_grounded_calculation(
            plan, facts_same_chunk, ret_other, store
        )
        assert res_cross.status == "invalid_evidence"
        assert res_cross.value is None

        # Stale source after document reindexing blocks calculation
        same_doc.write_text(
            "# Combined Report\n\nBaseline accuracy was 70%. Proposed accuracy was 85%.\n",
            encoding="utf-8",
        )
        re_res = ingest_file(store, same_doc, tokenizer=tok, generate_embeddings=False)
        assert re_res.status == "reindexed"
        store.embed_pending_documents(embedder)

        res_stale = validate_and_execute_grounded_calculation(
            plan, facts_same_chunk, ret_same, store
        )
        assert res_stale.status == "invalid_evidence"
        assert res_stale.value is None
    finally:
        store.close()


def test_reproduce_cross_operand_shared_context_and_split_mismatch(tmp_path: Path) -> None:
    """Reproduction of independently audited Case A (shared context) and Case B (empty context)."""
    store = Store(str(tmp_path / "cross_op.duckdb"), load_embedding_model=False)
    embedder = OfflineHashEmbeddingService(embedding_dimension=384)
    tok = DeterministicTestTokenizer()
    try:
        # CASE A: accuracy vs precision with shared descriptive context
        doc_a = tmp_path / "case_a.md"
        doc_a.write_text(
            "# Case A\n\nBaseline accuracy was 72%. Proposed precision was 81%.\n",
            encoding="utf-8",
        )
        ra = ingest_file(store, doc_a, tokenizer=tok, generate_embeddings=False)
        assert ra.document_id is not None

        # CASE B: training accuracy vs test accuracy with empty fact.context
        doc_b = tmp_path / "case_b.md"
        doc_b.write_text(
            "# Case B\n\nBaseline training accuracy was 72%. Proposed test accuracy was 81%.\n",
            encoding="utf-8",
        )
        rb = ingest_file(store, doc_b, tokenizer=tok, generate_embeddings=False)
        assert rb.document_id is not None

        store.embed_pending_documents(embedder)

        ret_a = retrieve(
            store,
            RetrievalRequest(
                query="Baseline accuracy Proposed precision",
                document_ids=[ra.document_id],
                candidate_top_k=4,
                final_top_k=4,
            ),
            embedding_service=embedder,
        )
        chunk_a = ret_a.selected_chunks[0]
        res_a = validate_and_execute_grounded_calculation(
            CalculationPlan(
                operation="relative_percentage_change",
                operand_names=["baseline_accuracy", "proposed_precision"],
            ),
            [
                ExtractedFact(
                    name="baseline_accuracy",
                    value=72,
                    unit="%",
                    source_chunk=chunk_a.chunk_id,
                    quote="Baseline accuracy was 72%.",
                    context="accuracy and precision comparison",
                ),
                ExtractedFact(
                    name="proposed_precision",
                    value=81,
                    unit="%",
                    source_chunk=chunk_a.chunk_id,
                    quote="Proposed precision was 81%.",
                    context="accuracy and precision comparison",
                ),
            ],
            ret_a,
            store,
        )
        assert res_a.status in ("invalid_evidence", "insufficient_evidence")
        assert res_a.value is None

        ret_b = retrieve(
            store,
            RetrievalRequest(
                query="Baseline training accuracy Proposed test accuracy",
                document_ids=[rb.document_id],
                candidate_top_k=4,
                final_top_k=4,
            ),
            embedding_service=embedder,
        )
        chunk_b = ret_b.selected_chunks[0]
        res_b = validate_and_execute_grounded_calculation(
            CalculationPlan(
                operation="relative_percentage_change",
                operand_names=["baseline_training_accuracy", "proposed_test_accuracy"],
            ),
            [
                ExtractedFact(
                    name="baseline_training_accuracy",
                    value=72,
                    unit="%",
                    source_chunk=chunk_b.chunk_id,
                    quote="Baseline training accuracy was 72%.",
                    context="",
                ),
                ExtractedFact(
                    name="proposed_test_accuracy",
                    value=81,
                    unit="%",
                    source_chunk=chunk_b.chunk_id,
                    quote="Proposed test accuracy was 81%.",
                    context="",
                ),
            ],
            ret_b,
            store,
        )
        assert res_b.status in ("invalid_evidence", "insufficient_evidence")
        assert res_b.value is None
    finally:
        store.close()


def test_cross_operand_negative_and_positive_compatibility_matrix(tmp_path: Path) -> None:
    """Like-for-like cross-operand compatibility tests (negative 1-8, positive 1-4)."""
    store = Store(str(tmp_path / "compat_matrix.duckdb"), load_embedding_model=False)
    embedder = OfflineHashEmbeddingService(embedding_dimension=384)
    tok = DeterministicTestTokenizer()
    try:
        doc = tmp_path / "matrix.md"
        doc.write_text(
            (
                "# Compatibility Matrix\n\n"
                "Baseline precision was 70%. Proposed recall was 84%.\n"
                "Baseline training accuracy was 72% on dataset Alpha. "
                "Proposed training accuracy was 81% on dataset Alpha.\n"
                "Baseline validation accuracy was 78% on dataset Alpha.\n"
                "Baseline test accuracy was 72% on CIFAR-10. "
                "Proposed test accuracy was 81% on CIFAR-10.\n"
                "Proposed test accuracy was 88% on ImageNet.\n"
                "Mean latency was 120 ms on benchmark X. Median latency was 95 ms on benchmark X.\n"
                "Baseline latency was 200 ms on benchmark X. "
                "Proposed latency was 150 ms on benchmark X.\n"
                "Latency before optimization was 200 ms. Latency after optimization was 150 ms.\n"
            ),
            encoding="utf-8",
        )
        r = ingest_file(store, doc, tokenizer=tok, generate_embeddings=False)
        assert r.document_id is not None
        store.embed_pending_documents(embedder)

        ret = retrieve(
            store,
            RetrievalRequest(
                query=(
                    "precision recall training validation test accuracy latency CIFAR-10 ImageNet"
                ),
                document_ids=[r.document_id],
                candidate_top_k=4,
                final_top_k=4,
            ),
            embedding_service=embedder,
        )
        chunk = ret.selected_chunks[0]

        def _run_e2e(
            fa: ExtractedFact,
            fb: ExtractedFact,
            op: str = "relative_percentage_change",
        ):
            return validate_and_execute_grounded_calculation(
                CalculationPlan(operation=op, operand_names=[fa.name, fb.name]),  # type: ignore[arg-type]
                [fa, fb],
                ret,
                store,
            )

        # NEGATIVE 2: Precision vs Recall with shared context
        r_pr = _run_e2e(
            ExtractedFact(
                name="baseline_precision",
                value=70,
                unit="%",
                source_chunk=chunk.chunk_id,
                quote="Baseline precision was 70%.",
                context="precision and recall summary",
            ),
            ExtractedFact(
                name="proposed_recall",
                value=84,
                unit="%",
                source_chunk=chunk.chunk_id,
                quote="Proposed recall was 84%.",
                context="precision and recall summary",
            ),
        )
        assert r_pr.status == "invalid_evidence"
        assert r_pr.error_code == "METRIC_MISMATCH"
        assert r_pr.value is None

        # NEGATIVE 4: Training accuracy vs Validation accuracy
        r_tv = _run_e2e(
            ExtractedFact(
                name="baseline_training_accuracy",
                value=72,
                unit="%",
                source_chunk=chunk.chunk_id,
                quote="Baseline training accuracy was 72% on dataset Alpha.",
            ),
            ExtractedFact(
                name="baseline_validation_accuracy",
                value=78,
                unit="%",
                source_chunk=chunk.chunk_id,
                quote="Baseline validation accuracy was 78% on dataset Alpha.",
            ),
        )
        assert r_tv.status == "insufficient_evidence"
        assert r_tv.error_code == "INCOMPATIBLE_CONTEXTS"
        assert r_tv.value is None

        # NEGATIVE 5: Mean latency vs Median latency
        r_mm = _run_e2e(
            ExtractedFact(
                name="mean_latency",
                value=120,
                unit="ms",
                source_chunk=chunk.chunk_id,
                quote="Mean latency was 120 ms on benchmark X.",
            ),
            ExtractedFact(
                name="median_latency",
                value=95,
                unit="ms",
                source_chunk=chunk.chunk_id,
                quote="Median latency was 95 ms on benchmark X.",
            ),
        )
        assert r_mm.status == "insufficient_evidence"
        assert r_mm.error_code == "INCOMPATIBLE_CONTEXTS"
        assert r_mm.value is None

        # NEGATIVE 6: Different identified evaluation datasets (CIFAR-10 vs ImageNet)
        r_ds = _run_e2e(
            ExtractedFact(
                name="baseline_test_accuracy",
                value=72,
                unit="%",
                source_chunk=chunk.chunk_id,
                quote="Baseline test accuracy was 72% on CIFAR-10.",
            ),
            ExtractedFact(
                name="proposed_test_accuracy",
                value=88,
                unit="%",
                source_chunk=chunk.chunk_id,
                quote="Proposed test accuracy was 88% on ImageNet.",
            ),
        )
        assert r_ds.status == "insufficient_evidence"
        assert r_ds.error_code == "INCOMPATIBLE_CONTEXTS"
        assert r_ds.value is None

        # NEGATIVE 7: Model-supplied context contradicts trusted source (claims test on train)
        r_contra_ctx = _run_e2e(
            ExtractedFact(
                name="baseline_accuracy",
                value=72,
                unit="%",
                source_chunk=chunk.chunk_id,
                quote="Baseline training accuracy was 72% on dataset Alpha.",
                context="test split",
            ),
            ExtractedFact(
                name="proposed_accuracy",
                value=81,
                unit="%",
                source_chunk=chunk.chunk_id,
                quote="Proposed test accuracy was 81% on CIFAR-10.",
                context="test split",
            ),
        )
        assert r_contra_ctx.status in ("invalid_evidence", "insufficient_evidence")
        assert r_contra_ctx.value is None

        # NEGATIVE 8 (direct execute_grounded_calculation): Same units (%) but accuracy vs recall
        r_direct_mismatch = execute_grounded_calculation(
            CalculationPlan(
                operation="absolute_difference",
                operand_names=["baseline_accuracy", "proposed_recall"],
            ),
            [
                ExtractedFact(
                    name="baseline_accuracy",
                    value=72,
                    unit="%",
                    source_chunk="c1",
                    quote="Baseline accuracy was 72%.",
                    context="accuracy vs recall",
                ),
                ExtractedFact(
                    name="proposed_recall",
                    value=84,
                    unit="%",
                    source_chunk="c2",
                    quote="Proposed recall was 84%.",
                    context="accuracy vs recall",
                ),
            ],
            [
                _cit("[C1]", "c1", "a.md", "Baseline accuracy was 72%."),
                _cit("[C2]", "c2", "b.md", "Proposed recall was 84%."),
            ],
        )
        assert r_direct_mismatch.status == "invalid_evidence"
        assert r_direct_mismatch.error_code == "METRIC_MISMATCH"
        assert r_direct_mismatch.value is None
        assert len(r_direct_mismatch.citations) == 2

        # POSITIVE 1: Baseline test accuracy 72% vs proposed test accuracy 81% on CIFAR-10
        r_pos1 = _run_e2e(
            ExtractedFact(
                name="baseline_test_accuracy",
                value=72,
                unit="%",
                source_chunk=chunk.chunk_id,
                quote="Baseline test accuracy was 72% on CIFAR-10.",
                metric_direction="higher_is_better",
            ),
            ExtractedFact(
                name="proposed_test_accuracy",
                value=81,
                unit="%",
                source_chunk=chunk.chunk_id,
                quote="Proposed test accuracy was 81% on CIFAR-10.",
                metric_direction="higher_is_better",
            ),
        )
        assert r_pos1.status == "supported"
        assert r_pos1.value == pytest.approx(12.5)
        assert r_pos1.absolute_difference == pytest.approx(9.0)
        assert r_pos1.absolute_difference_unit == "percentage points"

        # POSITIVE 2: Baseline latency 200 ms vs proposed latency 150 ms under same conditions
        r_pos2 = _run_e2e(
            ExtractedFact(
                name="baseline_latency",
                value=200,
                unit="ms",
                source_chunk=chunk.chunk_id,
                quote="Baseline latency was 200 ms on benchmark X.",
                metric_direction="lower_is_better",
            ),
            ExtractedFact(
                name="proposed_latency",
                value=150,
                unit="ms",
                source_chunk=chunk.chunk_id,
                quote="Proposed latency was 150 ms on benchmark X.",
                metric_direction="lower_is_better",
            ),
        )
        assert r_pos2.status == "supported"
        assert r_pos2.value == pytest.approx(-25.0)

        # POSITIVE 3: Baseline training accuracy vs proposed training accuracy on same dataset
        r_pos3 = _run_e2e(
            ExtractedFact(
                name="baseline_training_accuracy",
                value=72,
                unit="%",
                source_chunk=chunk.chunk_id,
                quote="Baseline training accuracy was 72% on dataset Alpha.",
            ),
            ExtractedFact(
                name="proposed_training_accuracy",
                value=81,
                unit="%",
                source_chunk=chunk.chunk_id,
                quote="Proposed training accuracy was 81% on dataset Alpha.",
            ),
        )
        assert r_pos3.status == "supported"
        assert r_pos3.value == pytest.approx(12.5)

        # POSITIVE 4: Before and after values for the same metric
        r_pos4 = _run_e2e(
            ExtractedFact(
                name="before_latency",
                value=200,
                unit="ms",
                source_chunk=chunk.chunk_id,
                quote="Latency before optimization was 200 ms.",
                metric_direction="lower_is_better",
            ),
            ExtractedFact(
                name="after_latency",
                value=150,
                unit="ms",
                source_chunk=chunk.chunk_id,
                quote="Latency after optimization was 150 ms.",
                metric_direction="lower_is_better",
            ),
        )
        assert r_pos4.status == "supported"
        assert r_pos4.value == pytest.approx(-25.0)
    finally:
        store.close()
