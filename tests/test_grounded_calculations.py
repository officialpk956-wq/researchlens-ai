"""Unit tests for Phase 4 grounded hybrid calculations over validated ExtractedFacts."""

from __future__ import annotations

import pytest

from src.calculations import execute_grounded_calculation
from src.schemas import CalculationPlan, ExtractedFact, ValidatedCitation


def _cit(label: str, chunk_id: str, filename: str, quote: str) -> ValidatedCitation:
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
        full_text=quote,
        display_excerpt=quote,
    )


def test_relative_improvement_80_to_90_percent() -> None:
    facts = [
        ExtractedFact(
            name="baseline_accuracy",
            value=80,
            unit="%",
            source_chunk="c_base",
            context="held-out test set",
            metric_direction="higher_is_better",
        ),
        ExtractedFact(
            name="proposed_accuracy",
            value=90,
            unit="%",
            source_chunk="c_prop",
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
        ExtractedFact(name="base", value=60, unit="%", source_chunk="c1"),
        ExtractedFact(name="prop", value=75, unit="%", source_chunk="c2"),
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
            name="base_lat",
            value=200,
            unit="ms",
            source_chunk="c1",
            metric_direction="lower_is_better",
        ),
        ExtractedFact(
            name="prop_lat",
            value=150,
            unit="ms",
            source_chunk="c2",
            metric_direction="lower_is_better",
        ),
    ]
    facts_neutral = [
        ExtractedFact(name="base_lat", value=200, unit="ms", source_chunk="c1"),
        ExtractedFact(name="prop_lat", value=150, unit="ms", source_chunk="c2"),
    ]
    cits = [_cit("[C1]", "c1", "a.md", "200 ms"), _cit("[C2]", "c2", "b.md", "150 ms")]

    # With lower_is_better -> explicitly states reduction / improvement
    res_dir = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["base_lat", "prop_lat"],
        ),
        facts_dir,
        cits,
    )
    assert res_dir.status == "supported"
    assert res_dir.value == pytest.approx(-25.0)
    assert res_dir.absolute_difference == pytest.approx(-50.0)
    assert res_dir.absolute_difference_unit == "ms"
    assert "reduction" in res_dir.explanation.lower()

    # With neutral direction (None) -> avoids assuming better/worse
    res_neutral = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["base_lat", "prop_lat"],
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
        ExtractedFact(name="base", value=0, unit="%", source_chunk="c1"),
        ExtractedFact(name="prop", value=10, unit="%", source_chunk="c2"),
    ]
    cits = [_cit("[C1]", "c1", "a.md", "0%"), _cit("[C2]", "c2", "b.md", "10%")]
    res = execute_grounded_calculation(
        CalculationPlan(operation="relative_percentage_change", operand_names=("base", "prop")),
        facts,
        cits,
    )
    assert res.status == "calculation_undefined"
    assert res.error_code == "ZERO_DENOMINATOR"
    assert res.value is None


def test_missing_operands_preserve_found_evidence() -> None:
    cits = [_cit("[C1]", "c_prop", "proposed.md", "Proposed accuracy was 90%.")]
    only_prop = [ExtractedFact(name="proposed_accuracy", value=90, unit="%", source_chunk="c_prop")]

    res_missing_base = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=("baseline_accuracy", "proposed_accuracy"),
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
            operand_names=("proposed_accuracy", "baseline_accuracy"),
        ),
        only_prop,
        cits,
    )
    assert res_missing_prop.status == "insufficient_evidence"
    assert res_missing_prop.error_code == "MISSING_PROPOSED"


def test_incompatible_units_contexts_and_conflicts() -> None:
    cits = [_cit("[C1]", "c1", "a.md", "a"), _cit("[C2]", "c2", "b.md", "b")]

    # Incompatible units (% vs ms)
    res_unit = execute_grounded_calculation(
        CalculationPlan(operation="absolute_difference", operand_names=("a", "b")),
        [
            ExtractedFact(name="a", value=80, unit="%", source_chunk="c1"),
            ExtractedFact(name="b", value=150, unit="ms", source_chunk="c2"),
        ],
        cits,
    )
    assert res_unit.status == "invalid_evidence"
    assert res_unit.error_code == "INCOMPATIBLE_UNITS"

    # Incompatible experimental contexts (training vs test)
    res_ctx = execute_grounded_calculation(
        CalculationPlan(operation="relative_percentage_change", operand_names=("a", "b")),
        [
            ExtractedFact(
                name="a", value=95, unit="%", source_chunk="c1", context="training split"
            ),
            ExtractedFact(name="b", value=80, unit="%", source_chunk="c2", context="test split"),
        ],
        cits,
    )
    assert res_ctx.status == "insufficient_evidence"
    assert res_ctx.error_code == "INCOMPATIBLE_CONTEXTS"

    # Conflicting operand values
    res_conf = execute_grounded_calculation(
        CalculationPlan(operation="addition", operand_names=("a", "b")),
        [
            ExtractedFact(name="a", value=80, unit="%", source_chunk="c1"),
            ExtractedFact(name="a", value=82, unit="%", source_chunk="c2"),
            ExtractedFact(name="b", value=90, unit="%", source_chunk="c2"),
        ],
        cits,
    )
    assert res_conf.status == "conflicting_evidence"
    assert res_conf.error_code == "CONFLICTING_EVIDENCE"


def test_addition_subtraction_ratio_and_swapped_operands() -> None:
    cits = [_cit("[C1]", "c1", "a.md", "80"), _cit("[C2]", "c2", "b.md", "20")]
    facts = [
        ExtractedFact(name="first", value=80, unit="ms", source_chunk="c1"),
        ExtractedFact(name="second", value=20, unit="ms", source_chunk="c2"),
    ]

    add_res = execute_grounded_calculation(
        CalculationPlan(operation="addition", operand_names=["first", "second"]), facts, cits
    )
    assert add_res.status == "supported" and add_res.value == pytest.approx(100.0)

    sub_res = execute_grounded_calculation(
        CalculationPlan(operation="subtraction", operand_names=["first", "second"]), facts, cits
    )
    assert sub_res.status == "supported" and sub_res.value == pytest.approx(60.0)

    # Swapped operand order yields -60 (first - second vs second - first)
    swap_res = execute_grounded_calculation(
        CalculationPlan(operation="subtraction", operand_names=["second", "first"]), facts, cits
    )
    assert swap_res.status == "supported" and swap_res.value == pytest.approx(-60.0)

    ratio_res = execute_grounded_calculation(
        CalculationPlan(operation="ratio", operand_names=["second", "first"]), facts, cits
    )
    assert ratio_res.status == "supported" and ratio_res.value == pytest.approx(4.0)
    assert ratio_res.result_unit == "ratio"
