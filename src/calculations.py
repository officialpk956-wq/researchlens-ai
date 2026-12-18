"""Grounded hybrid numerical calculations over deterministically validated ExtractedFacts.

Design invariants:
- Consumes only validated ``ExtractedFact`` operands and an approved ``CalculationPlan``.
- Never executes raw expressions extracted from untrusted document text.
- Delegates all arithmetic to the restricted AST calculator (``evaluate_expression``).
- Enforces unit compatibility, experimental context compatibility, and non-zero denominators.
- Preserves direction-neutral phrasing unless ``metric_direction`` is explicitly provided.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

from src.evidence import normalize_unit
from src.schemas import (
    CalculationPlan,
    CalculatorInput,
    ExtractedFact,
    GroundedCalculationResult,
    ValidatedCitation,
)
from src.tools.calculator import evaluate_expression


def _fact_decimal(fact: ExtractedFact) -> Decimal | None:
    if isinstance(fact.value, bool):
        return None
    try:
        dec = Decimal(str(fact.value).strip().replace(",", ""))
    except InvalidOperation:
        return None
    return dec if dec.is_finite() else None


def _contexts_conflict(ctx_a: str, ctx_b: str) -> bool:
    """Return True if two explicit experimental contexts refer to incompatible splits."""
    a, b = ctx_a.strip().lower(), ctx_b.strip().lower()
    if not a or not b or a == b:
        return False
    split_groups = ({"train", "training"}, {"val", "validation"}, {"test", "held-out"})
    a_groups = {i for i, g in enumerate(split_groups) if any(tok in a for tok in g)}
    b_groups = {i for i, g in enumerate(split_groups) if any(tok in b for tok in g)}
    return bool(a_groups and b_groups and a_groups.isdisjoint(b_groups))


def execute_grounded_calculation(
    plan: CalculationPlan,
    facts: list[ExtractedFact],
    citations: list[ValidatedCitation],
) -> GroundedCalculationResult:
    """Execute an approved calculation plan strictly over validated numerical facts."""
    name_a, name_b = plan.operand_names
    by_name: dict[str, list[ExtractedFact]] = {}
    for fact in facts:
        by_name.setdefault(fact.name, []).append(fact)

    matches_a = by_name.get(name_a, [])
    matches_b = by_name.get(name_b, [])

    # 1. Missing operand checks (explain clearly what was found vs missing).
    if not matches_a and not matches_b:
        return GroundedCalculationResult(
            status="insufficient_evidence",
            operation=plan.operation,
            citations=citations,
            explanation=(
                f"Insufficient evidence: neither '{name_a}' nor '{name_b}' was found "
                "in the validated evidence."
            ),
            error_code="MISSING_OPERANDS",
            error_message=f"Missing operands: {name_a}, {name_b}.",
        )
    if not matches_a:
        found_b = matches_b[0]
        return GroundedCalculationResult(
            status="insufficient_evidence",
            operation=plan.operation,
            operands=[found_b],
            citations=[c for c in citations if c.chunk_id == found_b.source_chunk],
            explanation=(
                f"I found '{name_b}' ({found_b.value}{found_b.unit}), but '{name_a}' is missing, "
                f"so I cannot calculate {plan.operation.replace('_', ' ')}."
            ),
            error_code="MISSING_BASELINE",
            error_message=f"Missing operand '{name_a}'.",
        )
    if not matches_b:
        found_a = matches_a[0]
        return GroundedCalculationResult(
            status="insufficient_evidence",
            operation=plan.operation,
            operands=[found_a],
            citations=[c for c in citations if c.chunk_id == found_a.source_chunk],
            explanation=(
                f"I found '{name_a}' ({found_a.value}{found_a.unit}), but '{name_b}' is missing, "
                f"so I cannot calculate {plan.operation.replace('_', ' ')}."
            ),
            error_code="MISSING_PROPOSED",
            error_message=f"Missing operand '{name_b}'.",
        )

    # 2. Conflicting values for the same operand name.
    for label, group in ((name_a, matches_a), (name_b, matches_b)):
        distinct = {(_fact_decimal(f), normalize_unit(f.unit)) for f in group}
        if len(distinct) > 1:
            return GroundedCalculationResult(
                status="conflicting_evidence",
                operation=plan.operation,
                operands=group,
                citations=citations,
                explanation=(
                    f"Conflicting values found for '{label}'; cannot perform a reliable "
                    "calculation without disambiguating the source."
                ),
                error_code="CONFLICTING_EVIDENCE",
                error_message=f"Conflicting values for '{label}'.",
            )

    fact_a, fact_b = matches_a[0], matches_b[0]
    val_a, val_b = _fact_decimal(fact_a), _fact_decimal(fact_b)
    if val_a is None or val_b is None:
        return GroundedCalculationResult(
            status="invalid_evidence",
            operation=plan.operation,
            operands=[fact_a, fact_b],
            citations=citations,
            explanation="One or more operands are non-numeric and cannot be calculated.",
            error_code="NON_NUMERIC_OPERAND",
            error_message="Non-numeric operand.",
        )

    # 3. Verify experimental context compatibility.
    if _contexts_conflict(fact_a.context, fact_b.context):
        return GroundedCalculationResult(
            status="insufficient_evidence",
            operation=plan.operation,
            operands=[fact_a, fact_b],
            citations=citations,
            explanation=(
                f"Operands come from incompatible experimental contexts "
                f"('{fact_a.context}' vs '{fact_b.context}') and cannot be compared directly."
            ),
            error_code="INCOMPATIBLE_CONTEXTS",
            error_message="Incompatible experimental contexts.",
        )

    # 4. Verify unit compatibility.
    unit_a = normalize_unit(fact_a.unit)
    unit_b = normalize_unit(fact_b.unit)
    if unit_a != unit_b:
        return GroundedCalculationResult(
            status="invalid_evidence",
            operation=plan.operation,
            operands=[fact_a, fact_b],
            citations=citations,
            explanation=(
                f"Incompatible units: '{name_a}' uses '{unit_a or 'unitless'}' while "
                f"'{name_b}' uses '{unit_b or 'unitless'}'."
            ),
            error_code="INCOMPATIBLE_UNITS",
            error_message=f"Unit mismatch: {unit_a!r} vs {unit_b!r}.",
        )

    used_citations = [
        c for c in citations if c.chunk_id in {fact_a.source_chunk, fact_b.source_chunk}
    ]

    # 5. Construct approved expression and execute via restricted AST calculator.
    if plan.operation in ("relative_percentage_change", "ratio") and val_a == 0:
        return GroundedCalculationResult(
            status="calculation_undefined",
            operation=plan.operation,
            operands=[fact_a, fact_b],
            citations=used_citations,
            explanation=(
                f"{plan.operation.replace('_', ' ').capitalize()} is undefined because "
                f"the baseline denominator '{name_a}' is 0."
            ),
            error_code="ZERO_DENOMINATOR",
            error_message=f"Denominator '{name_a}' is zero.",
        )

    abs_diff_val: float | None = None
    abs_diff_unit = "percentage points" if unit_a == "%" else unit_a

    if plan.operation == "absolute_difference":
        expr = f"({val_b}) - ({val_a})"
        formula = f"({name_b} - {name_a}) = ({val_b} - {val_a})"
        result_unit = plan.expected_unit or abs_diff_unit
    elif plan.operation == "relative_percentage_change":
        expr = f"(({val_b} - ({val_a})) / ({val_a})) * 100"
        formula = (
            f"(({name_b} - {name_a}) / {name_a}) * 100 = (({val_b} - {val_a}) / {val_a}) * 100"
        )
        result_unit = plan.expected_unit or "%"
        diff_out = evaluate_expression(
            CalculatorInput(expression=f"({val_b}) - ({val_a})", precision=plan.precision)
        )
        abs_diff_val = diff_out.value if diff_out.success else None
    elif plan.operation == "addition":
        expr = f"({val_a}) + ({val_b})"
        formula = f"({name_a} + {name_b}) = ({val_a} + {val_b})"
        result_unit = plan.expected_unit or unit_a
    elif plan.operation == "subtraction":
        expr = f"({val_a}) - ({val_b})"
        formula = f"({name_a} - {name_b}) = ({val_a} - {val_b})"
        result_unit = plan.expected_unit or unit_a
    else:  # ratio
        expr = f"({val_b}) / ({val_a})"
        formula = f"({name_b} / {name_a}) = ({val_b} / {val_a})"
        result_unit = plan.expected_unit or "ratio"

    calc_out = evaluate_expression(CalculatorInput(expression=expr, precision=plan.precision))
    if not calc_out.success or calc_out.value is None or calc_out.formatted is None:
        return GroundedCalculationResult(
            status="calculation_undefined",
            operation=plan.operation,
            formula=formula,
            expression=expr,
            operands=[fact_a, fact_b],
            citations=used_citations,
            explanation=f"Calculation failed: {calc_out.error_message}",
            error_code=calc_out.error_code,
            error_message=calc_out.error_message,
        )

    # 6. Direction-aware explanation (neutral unless metric_direction explicitly set).
    direction = fact_b.metric_direction or fact_a.metric_direction
    u_disp = f" {unit_a}" if unit_a and unit_a != "%" else unit_a
    if plan.operation == "relative_percentage_change":
        abs_str = f"{abs_diff_val:g} {abs_diff_unit}".strip() if abs_diff_val is not None else ""
        if direction == "higher_is_better" and calc_out.value > 0:
            explanation = (
                f"From {val_a}{u_disp} to {val_b}{u_disp}: {calc_out.formatted}% relative "
                f"improvement ({abs_str})."
            )
        elif direction == "lower_is_better" and calc_out.value < 0:
            reduction_pct = abs(calc_out.value)
            explanation = (
                f"From {val_a}{u_disp} to {val_b}{u_disp}: {calc_out.formatted}% relative "
                f"change ({abs_str}; a {reduction_pct:g}% reduction)."
            )
        else:
            explanation = (
                f"From {val_a}{u_disp} to {val_b}{u_disp}: {calc_out.formatted}% relative "
                f"change ({abs_str})."
            )
    else:
        explanation = (
            f"{plan.operation.replace('_', ' ').capitalize()} of {name_a} ({val_a}{u_disp}) "
            f"and {name_b} ({val_b}{u_disp}) is {calc_out.formatted} {result_unit}."
        ).strip()

    return GroundedCalculationResult(
        status="supported",
        operation=plan.operation,
        formula=formula,
        expression=expr,
        value=calc_out.value,
        formatted=calc_out.formatted,
        result_unit=result_unit,
        absolute_difference=abs_diff_val,
        absolute_difference_unit=abs_diff_unit if abs_diff_val is not None else "",
        operands=[fact_a, fact_b],
        citations=used_citations,
        explanation=explanation,
    )
