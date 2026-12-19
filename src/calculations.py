"""Grounded hybrid numerical calculations over deterministically validated ExtractedFacts.

Design invariants:
- Strictly separate from standalone arithmetic (``src.tools.calculator.evaluate_expression``):
  document-grounded calculations REQUIRE verified supporting citations for EVERY operand.
- Re-verifies every operand against its matched ``ValidatedCitation`` (value, unit, metric
  identity, qualifier/role context) so tampered or substituted operands cannot bypass provenance.
- Supports multiple legitimate operands and supporting spans from the same chunk without
  keying solely by ``chunk_id``.
- Delegates all arithmetic to the restricted AST Decimal calculator (``evaluate_expression``).
- Enforces unit compatibility, metric compatibility, experimental context compatibility, and
  non-zero denominators.
- Provides ``validate_and_execute_grounded_calculation()`` as the single application-controlled
  trust boundary combining live DuckDB/retrieval validation with grounded execution.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from src.evidence import (
    _recover_trusted_clauses,
    extract_measurement_context,
    normalize_unit,
    resolve_primary_metric_identity,
    validate_extracted_facts,
    verify_fact_against_citation,
)
from src.rag.store import Store
from src.schemas import (
    CalculationPlan,
    CalculatorInput,
    ExtractedFact,
    GroundedCalculationResult,
    RetrievalResult,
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


def _deduplicate_citations(citations: list[ValidatedCitation]) -> list[ValidatedCitation]:
    """Preserve distinct (chunk_id, quote) spans while removing exact duplicates."""
    seen: set[tuple[str, str]] = set()
    unique: list[ValidatedCitation] = []
    for cit in citations:
        key = (cit.chunk_id, cit.quote.strip())
        if key not in seen:
            seen.add(key)
            unique.append(cit)
    return unique


def _match_and_verify_operand_citation(
    fact: ExtractedFact,
    citations: list[ValidatedCitation],
) -> tuple[ValidatedCitation | None, str | None, str | None]:
    """Find a citation for ``fact`` and verify it genuinely supports ``fact``."""
    same_chunk = [c for c in citations if c.chunk_id == fact.source_chunk]
    if not same_chunk:
        return (
            None,
            "MISSING_OPERAND_EVIDENCE",
            f"Operand '{fact.name}' references chunk '{fact.source_chunk}' which has no "
            "accepted citation.",
        )

    # Prefer exact quote match when fact.quote is provided so multiple spans in the same chunk
    # are never conflated.
    ordered = same_chunk
    if fact.quote is not None:
        q = fact.quote.strip()
        exact = [c for c in same_chunk if c.quote.strip() == q]
        others = [c for c in same_chunk if c.quote.strip() != q]
        ordered = [*exact, *others]

    first_code: str | None = None
    first_msg: str | None = None
    for cit in ordered:
        ok, err_code, err_msg = verify_fact_against_citation(fact, cit)
        if ok:
            return cit, None, None
        if first_code is None:
            first_code = err_code
            first_msg = err_msg

    return (
        None,
        first_code or "UNSUPPORTED_NUMERICAL_VALUE",
        first_msg
        or f"Operand '{fact.name}' is not supported by its cited passage '{fact.source_chunk}'.",
    )


_COMPARISON_ROLE_PAIRS: tuple[tuple[str, str], ...] = (
    ("baseline", "proposed"),
    ("before", "after"),
    ("old", "new"),
    ("control", "treatment"),
)

_ROLE_ALIASES: dict[str, str] = {
    "baseline": "baseline",
    "base": "baseline",
    "proposed": "proposed",
    "candidate": "proposed",
    "before": "before",
    "prior": "before",
    "initial": "before",
    "original": "before",
    "after": "after",
    "post": "after",
    "updated": "after",
    "revised": "after",
    "old": "old",
    "previous": "old",
    "legacy": "old",
    "new": "new",
    "current": "new",
    "control": "control",
    "treatment": "treatment",
    "variant": "treatment",
}

_ROLE_PAIR_BY_ROLE: dict[str, tuple[str, str]] = {}
for _ref, _cmp in _COMPARISON_ROLE_PAIRS:
    _ROLE_PAIR_BY_ROLE[_ref] = (_ref, _cmp)
    _ROLE_PAIR_BY_ROLE[_cmp] = (_ref, _cmp)

_ROLE_TOKEN_RE = re.compile(
    r"\b(" + "|".join(sorted(_ROLE_ALIASES.keys(), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_FROM_TO_RE = re.compile(r"\bfrom\s+(.+?)\s+to\s+(.+?)(?:[.,;?!]|$)", re.IGNORECASE)
_OVER_VS_RE = re.compile(
    r"\b([a-z0-9_\s-]{1,40}?)\s+(?:over|compared\s+to|relative\s+to)\s+"
    r"([a-z0-9_\s-]{1,40}?)(?:[.,;?!]|$)",
    re.IGNORECASE,
)


def _extract_roles_from_text(text: str) -> set[str]:
    cleaned = re.sub(r"[_-]+", " ", text or "")
    return {_ROLE_ALIASES[m.group(1).lower()] for m in _ROLE_TOKEN_RE.finditer(cleaned)}


def _resolve_operand_role(
    fact: ExtractedFact,
    citation: ValidatedCitation,
) -> tuple[str | None, str | None]:
    """Resolve an operand's canonical comparison role and detect name/clause contradictions."""
    name_roles = _extract_roles_from_text(fact.name)
    occurrences = _recover_trusted_clauses(citation.full_text, fact.quote or citation.quote)
    clause = " ".join(occurrences[0]) if len(occurrences) == 1 else (fact.quote or citation.quote)
    clause_roles = _extract_roles_from_text(clause)
    if not clause_roles:
        clause_roles = _extract_roles_from_text(citation.filename.rsplit(".", 1)[0])

    # Detect explicit contradiction between fact.name and the trusted source clause
    if len(name_roles) == 1 and len(clause_roles) == 1:
        nr = next(iter(name_roles))
        cr = next(iter(clause_roles))
        if nr != cr and _ROLE_PAIR_BY_ROLE.get(nr) == _ROLE_PAIR_BY_ROLE.get(cr):
            return (
                None,
                f"Operand '{fact.name}' claims role '{nr}', contradicting trusted source "
                f"clause role '{cr}' in {citation.filename}.",
            )

    combined = name_roles or clause_roles
    if len(combined) == 1:
        return next(iter(combined)), None
    return None, None


def _extract_query_direction(query: str) -> tuple[str, str] | None:
    """Extract explicit ``(reference_role, comparison_role)`` from a directional user query."""
    m_from = _FROM_TO_RE.search(query)
    if m_from:
        ref_roles = _extract_roles_from_text(m_from.group(1))
        cmp_roles = _extract_roles_from_text(m_from.group(2))
        if len(ref_roles) == 1 and len(cmp_roles) == 1:
            r, c = next(iter(ref_roles)), next(iter(cmp_roles))
            if r != c and _ROLE_PAIR_BY_ROLE.get(r) == _ROLE_PAIR_BY_ROLE.get(c):
                return (r, c)

    m_over = _OVER_VS_RE.search(query)
    if m_over:
        cmp_roles = _extract_roles_from_text(m_over.group(1))
        ref_roles = _extract_roles_from_text(m_over.group(2))
        if len(ref_roles) == 1 and len(cmp_roles) == 1:
            r, c = next(iter(ref_roles)), next(iter(cmp_roles))
            if r != c and _ROLE_PAIR_BY_ROLE.get(r) == _ROLE_PAIR_BY_ROLE.get(c):
                return (r, c)

    return None


def _resolve_comparison_direction(
    *,
    operation: str,
    query: str | None,
    fact_a: ExtractedFact,
    cit_a: ValidatedCitation,
    fact_b: ExtractedFact,
    cit_b: ValidatedCitation,
) -> tuple[
    tuple[ExtractedFact, ValidatedCitation],
    tuple[ExtractedFact, ValidatedCitation],
    str | None,
    str | None,
]:
    """Deterministically validate and normalize operand direction for comparison operations.

    Returns ``((ref_fact, ref_cit), (cmp_fact, cmp_cit), error_code, error_message)``.
    Never infers semantic direction from retrieval order, citation order, or model plan position.
    """
    if operation not in ("relative_percentage_change", "absolute_difference", "ratio"):
        return (fact_a, cit_a), (fact_b, cit_b), None, None

    role_a, err_a = _resolve_operand_role(fact_a, cit_a)
    if err_a is not None:
        return (fact_a, cit_a), (fact_b, cit_b), "CONTRADICTORY_OPERAND_ROLE", err_a

    role_b, err_b = _resolve_operand_role(fact_b, cit_b)
    if err_b is not None:
        return (fact_a, cit_a), (fact_b, cit_b), "CONTRADICTORY_OPERAND_ROLE", err_b

    # Reject duplicate identical comparison roles (e.g., two baseline or two proposed operands)
    if role_a is not None and role_a == role_b:
        return (
            (fact_a, cit_a),
            (fact_b, cit_b),
            "AMBIGUOUS_COMPARISON_DIRECTION",
            f"Both operands share the same comparison role '{role_a}' "
            f"('{fact_a.name}' and '{fact_b.name}'); cannot determine reference vs comparison.",
        )

    explicit_dir = _extract_query_direction(query) if query else None
    if explicit_dir is not None:
        want_ref, want_cmp = explicit_dir
        if role_a == want_ref and role_b == want_cmp:
            return (fact_a, cit_a), (fact_b, cit_b), None, None
        if role_a == want_cmp and role_b == want_ref:
            return (fact_b, cit_b), (fact_a, cit_a), None, None
        return (
            (fact_a, cit_a),
            (fact_b, cit_b),
            "AMBIGUOUS_COMPARISON_DIRECTION",
            f"Query specifies direction '{want_ref}' -> '{want_cmp}', but operand roles "
            f"could not be unambiguously matched ({role_a!r}, {role_b!r}).",
        )

    # No explicit 'from X to Y' in query: if both operands are opposite members of a
    # recognized canonical pair, normalize to canonical reference -> comparison order.
    if (
        role_a is not None
        and role_b is not None
        and _ROLE_PAIR_BY_ROLE.get(role_a) == _ROLE_PAIR_BY_ROLE.get(role_b)
    ):
        canon_ref, canon_cmp = _ROLE_PAIR_BY_ROLE[role_a]
        if role_a == canon_ref and role_b == canon_cmp:
            return (fact_a, cit_a), (fact_b, cit_b), None, None
        if role_a == canon_cmp and role_b == canon_ref:
            return (fact_b, cit_b), (fact_a, cit_a), None, None

    # When a query asks for a directional relative change/improvement without identifiable
    # semantic roles on the operands, abstain instead of guessing from list order.
    if query is not None and operation == "relative_percentage_change":
        return (
            (fact_a, cit_a),
            (fact_b, cit_b),
            "AMBIGUOUS_COMPARISON_DIRECTION",
            "Cannot determine which operand is the reference (denominator) and which is the "
            "comparison value without explicit comparison roles.",
        )

    return (fact_a, cit_a), (fact_b, cit_b), None, None


def execute_grounded_calculation(
    plan: CalculationPlan,
    facts: list[ExtractedFact],
    citations: list[ValidatedCitation],
    *,
    query: str | None = None,
) -> GroundedCalculationResult:
    """Execute an approved calculation plan strictly over citation-verified numerical facts."""
    name_a, name_b = plan.operand_names
    unique_citations = _deduplicate_citations(citations)

    # 0. Reject empty citation lists immediately (document-grounded math requires citations).
    if not unique_citations:
        return GroundedCalculationResult(
            status="invalid_evidence",
            operation=plan.operation,
            citations=[],
            explanation=(
                "Cannot execute a document-grounded calculation without verified supporting "
                "citations. Use the standalone calculator for ungrounded arithmetic."
            ),
            error_code="MISSING_SOURCE_CITATIONS",
            error_message="Grounded calculation requires non-empty validated citations.",
        )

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
            citations=[],
            explanation=(
                f"Insufficient evidence: neither '{name_a}' nor '{name_b}' was found "
                "in the validated evidence."
            ),
            error_code="MISSING_OPERANDS",
            error_message=f"Missing operands: {name_a}, {name_b}.",
        )
    if not matches_a:
        found_b = matches_b[0]
        cit_b, _, _ = _match_and_verify_operand_citation(found_b, unique_citations)
        return GroundedCalculationResult(
            status="insufficient_evidence",
            operation=plan.operation,
            operands=[found_b] if cit_b is not None else [],
            citations=[cit_b] if cit_b is not None else [],
            explanation=(
                f"I found '{name_b}' ({found_b.value}{found_b.unit}), but '{name_a}' is missing, "
                f"so I cannot calculate {plan.operation.replace('_', ' ')}."
            ),
            error_code="MISSING_BASELINE",
            error_message=f"Missing operand '{name_a}'.",
        )
    if not matches_b:
        found_a = matches_a[0]
        cit_a, _, _ = _match_and_verify_operand_citation(found_a, unique_citations)
        return GroundedCalculationResult(
            status="insufficient_evidence",
            operation=plan.operation,
            operands=[found_a] if cit_a is not None else [],
            citations=[cit_a] if cit_a is not None else [],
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
                citations=[],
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
            operands=[],
            citations=[],
            explanation="One or more operands are non-numeric and cannot be calculated.",
            error_code="NON_NUMERIC_OPERAND",
            error_message="Non-numeric operand.",
        )

    # 3. Verify EVERY operand has a matching citation that genuinely supports its value, unit,
    #    metric identity, and qualifiers (blocks tampered operands and ungrounded math).
    cit_a, err_a_code, err_a_msg = _match_and_verify_operand_citation(fact_a, unique_citations)
    if cit_a is None:
        return GroundedCalculationResult(
            status="invalid_evidence",
            operation=plan.operation,
            operands=[],
            citations=[],
            explanation=err_a_msg or f"Operand '{name_a}' lacks verified supporting evidence.",
            error_code=err_a_code or "MISSING_OPERAND_EVIDENCE",
            error_message=err_a_msg or f"Unverified operand '{name_a}'.",
        )

    cit_b, err_b_code, err_b_msg = _match_and_verify_operand_citation(fact_b, unique_citations)
    if cit_b is None:
        return GroundedCalculationResult(
            status="invalid_evidence",
            operation=plan.operation,
            operands=[],
            citations=[],
            explanation=err_b_msg or f"Operand '{name_b}' lacks verified supporting evidence.",
            error_code=err_b_code or "MISSING_OPERAND_EVIDENCE",
            error_message=err_b_msg or f"Unverified operand '{name_b}'.",
        )

    used_citations = _deduplicate_citations([cit_a, cit_b])
    used_citations = [
        c.model_copy(update={"label": f"[C{idx}]"}) for idx, c in enumerate(used_citations, start=1)
    ]

    # 4. Verify primary metric identity compatibility between operands
    #    (derived from fact.name + trusted source clause; never broadened by shared fact.context).
    metrics_a = resolve_primary_metric_identity(fact_a, cit_a)
    metrics_b = resolve_primary_metric_identity(fact_b, cit_b)
    if metrics_a and metrics_b and metrics_a != metrics_b:
        return GroundedCalculationResult(
            status="invalid_evidence",
            operation=plan.operation,
            operands=[fact_a, fact_b],
            citations=used_citations,
            explanation=(
                f"Incompatible metrics: '{name_a}' measures {sorted(metrics_a)} while "
                f"'{name_b}' measures {sorted(metrics_b)}."
            ),
            error_code="METRIC_MISMATCH",
            error_message=f"Metric mismatch: {sorted(metrics_a)} vs {sorted(metrics_b)}.",
        )

    # 5. Verify cross-operand measurement context compatibility (splits, statistics, datasets).
    #    Comparison roles (baseline/proposed, before/after) are intentionally allowed.
    splits_a, stats_a, datasets_a = extract_measurement_context(fact_a, cit_a)
    splits_b, stats_b, datasets_b = extract_measurement_context(fact_b, cit_b)
    if _contexts_conflict(fact_a.context, fact_b.context) or (
        splits_a and splits_b and splits_a != splits_b
    ):
        return GroundedCalculationResult(
            status="insufficient_evidence",
            operation=plan.operation,
            operands=[fact_a, fact_b],
            citations=used_citations,
            explanation=(
                f"Operands come from incompatible evaluation splits "
                f"({sorted(splits_a) or [fact_a.context]} vs "
                f"{sorted(splits_b) or [fact_b.context]}) and cannot be compared directly "
                f"with {plan.operation.replace('_', ' ')}."
            ),
            error_code="INCOMPATIBLE_CONTEXTS",
            error_message="Incompatible evaluation splits.",
        )

    if stats_a and stats_b and stats_a != stats_b:
        return GroundedCalculationResult(
            status="insufficient_evidence",
            operation=plan.operation,
            operands=[fact_a, fact_b],
            citations=used_citations,
            explanation=(
                f"Operands use incompatible summary statistics "
                f"({sorted(stats_a)} vs {sorted(stats_b)}) and cannot be compared like-for-like."
            ),
            error_code="INCOMPATIBLE_CONTEXTS",
            error_message=f"Incompatible statistics: {sorted(stats_a)} vs {sorted(stats_b)}.",
        )

    if datasets_a and datasets_b and datasets_a != datasets_b:
        return GroundedCalculationResult(
            status="insufficient_evidence",
            operation=plan.operation,
            operands=[fact_a, fact_b],
            citations=used_citations,
            explanation=(
                f"Operands come from different evaluation datasets "
                f"({sorted(datasets_a)} vs {sorted(datasets_b)}) and cannot be compared directly."
            ),
            error_code="INCOMPATIBLE_CONTEXTS",
            error_message=f"Incompatible datasets: {sorted(datasets_a)} vs {sorted(datasets_b)}.",
        )

    # 6. Verify unit compatibility.
    unit_a = normalize_unit(fact_a.unit)
    unit_b = normalize_unit(fact_b.unit)
    if unit_a != unit_b:
        return GroundedCalculationResult(
            status="invalid_evidence",
            operation=plan.operation,
            operands=[fact_a, fact_b],
            citations=used_citations,
            explanation=(
                f"Incompatible units: '{name_a}' uses '{unit_a or 'unitless'}' while "
                f"'{name_b}' uses '{unit_b or 'unitless'}'."
            ),
            error_code="INCOMPATIBLE_UNITS",
            error_message=f"Unit mismatch: {unit_a!r} vs {unit_b!r}.",
        )

    # 6.5. Deterministic semantic comparison-direction validation (never trust LLM operand order).
    (fact_a, cit_a), (fact_b, cit_b), dir_err_code, dir_err_msg = _resolve_comparison_direction(
        operation=plan.operation,
        query=query,
        fact_a=fact_a,
        cit_a=cit_a,
        fact_b=fact_b,
        cit_b=cit_b,
    )
    if dir_err_code is not None:
        return GroundedCalculationResult(
            status=(
                "invalid_evidence"
                if dir_err_code == "CONTRADICTORY_OPERAND_ROLE"
                else "insufficient_evidence"
            ),
            operation=plan.operation,
            operands=[fact_a, fact_b],
            citations=used_citations,
            explanation=dir_err_msg or "Comparison direction could not be verified.",
            error_code=dir_err_code,
            error_message=dir_err_msg or "Comparison direction rejected.",
        )

    # Re-bind names, numeric values, and citation ordering after any deterministic normalization.
    name_a, name_b = fact_a.name, fact_b.name
    val_a = _fact_decimal(fact_a)
    val_b = _fact_decimal(fact_b)
    assert val_a is not None and val_b is not None
    used_citations = _deduplicate_citations([cit_a, cit_b])
    used_citations = [
        c.model_copy(update={"label": f"[C{idx}]"}) for idx, c in enumerate(used_citations, start=1)
    ]

    # 7. Construct approved expression and execute via restricted AST calculator.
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

    # 8. Direction-aware explanation with accurate positive/negative phrasing.
    direction = fact_b.metric_direction or fact_a.metric_direction
    u_disp = f" {unit_a}" if unit_a and unit_a != "%" else unit_a
    if plan.operation == "relative_percentage_change":
        abs_str = f"{abs_diff_val:g} {abs_diff_unit}".strip() if abs_diff_val is not None else ""
        if calc_out.value > 0:
            if direction == "lower_is_better":
                explanation = (
                    f"From {val_a}{u_disp} to {val_b}{u_disp}: {calc_out.formatted}% relative "
                    f"change ({abs_str})."
                )
            else:
                explanation = (
                    f"From {val_a}{u_disp} to {val_b}{u_disp}: {calc_out.formatted}% relative "
                    f"improvement ({abs_str})."
                )
        elif calc_out.value < 0:
            if direction == "lower_is_better":
                reduction_pct = abs(calc_out.value)
                explanation = (
                    f"From {val_a}{u_disp} to {val_b}{u_disp}: {calc_out.formatted}% relative "
                    f"decrease ({abs_str}; a {reduction_pct:g}% reduction)."
                )
            else:
                explanation = (
                    f"From {val_a}{u_disp} to {val_b}{u_disp}: {calc_out.formatted}% relative "
                    f"decrease ({abs_str})."
                )
        else:
            explanation = (
                f"From {val_a}{u_disp} to {val_b}{u_disp}: {calc_out.formatted}% relative "
                f"change ({abs_str})."
            )
    elif plan.operation == "absolute_difference":
        explanation = (
            f"Absolute difference from {name_a} ({val_a}{u_disp}) to {name_b} ({val_b}{u_disp}): "
            f"{calc_out.formatted} {result_unit}.".strip()
        )
    elif plan.operation == "addition":
        explanation = (
            f"Sum of {name_a} ({val_a}{u_disp}) and {name_b} ({val_b}{u_disp}): "
            f"{calc_out.formatted} {result_unit}.".strip()
        )
    elif plan.operation == "subtraction":
        explanation = (
            f"Difference {name_a} ({val_a}{u_disp}) minus {name_b} ({val_b}{u_disp}): "
            f"{calc_out.formatted} {result_unit}.".strip()
        )
    else:
        explanation = (
            f"Ratio of {name_b} ({val_b}{u_disp}) to {name_a} ({val_a}{u_disp}): "
            f"{calc_out.formatted}."
        )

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


def validate_and_execute_grounded_calculation(
    plan: CalculationPlan,
    candidate_facts: list[ExtractedFact],
    current_retrieval: RetrievalResult,
    store: Store,
    *,
    allowed_document_ids: list[str] | None = None,
    query: str | None = None,
) -> GroundedCalculationResult:
    """Single application-controlled trust boundary: validate against DuckDB, then calculate."""
    validation = validate_extracted_facts(
        candidate_facts,
        current_retrieval,
        store,
        allowed_document_ids=allowed_document_ids,
    )
    if validation.status == "conflicting_evidence":
        return GroundedCalculationResult(
            status="conflicting_evidence",
            operation=plan.operation,
            operands=validation.valid_facts,
            citations=[],
            explanation="Conflicting numerical evidence detected; calculation aborted.",
            error_code="CONFLICTING_EVIDENCE",
            error_message="; ".join(validation.conflicts),
        )
    if not validation.valid_facts or not validation.valid_citations:
        reason = (
            "; ".join(validation.rejected_reasons)
            if validation.rejected_reasons
            else "No valid supporting citations found in current retrieval."
        )
        return GroundedCalculationResult(
            status="invalid_evidence" if validation.rejected_reasons else "insufficient_evidence",
            operation=plan.operation,
            operands=[],
            citations=[],
            explanation=f"Grounded calculation rejected: {reason}",
            error_code="MISSING_OPERAND_EVIDENCE",
            error_message=reason,
        )
    return execute_grounded_calculation(
        plan,
        validation.valid_facts,
        validation.valid_citations,
        query=query,
    )
