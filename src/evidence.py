"""Deterministic citation validation, numerical provenance verification, and response assembly.

Validation boundaries (explicitly documented):
- Deterministic validation verifies: (1) citation existence in current retrieval and DuckDB,
  (2) authorized document scope, (3) verbatim quotation presence, (4) exact numerical & unit
  support, and (5) clause-level metric qualifier consistency.
- Deterministic validation does NOT claim to establish the full semantic truth of arbitrary
  free-text paraphrases.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from src.rag.store import Store
from src.schemas import (
    CandidateCitation,
    EvidenceValidationResult,
    ExecutionMetrics,
    ExtractedFact,
    FinalResponse,
    GroundedCalculationResult,
    QueryRoute,
    RetrievalResult,
    RetrievedChunk,
    ToolName,
    ValidatedCitation,
)

DEFAULT_MAX_DISPLAY_CHARS = 240

# Boundary-aware numeric pattern: sign, scientific notation, thousands separators, decimals,
# followed by optional unit token (%, percentage points, pp, ms, s, samples, etc.).
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?<!\d[.,])"
    r"(?P<num>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"(?![A-Za-z0-9_]|[.,]\d)"
    r"(?:\s*(?P<unit>percentage\s+points|%|percent|pp|ms|milliseconds|seconds|sec|s|samples|records|epochs)\b|"
    r"(?P<pct>%))?",
    re.IGNORECASE,
)

_UNIT_ALIASES: dict[str, str] = {
    "": "",
    "%": "%",
    "percent": "%",
    "percentage": "%",
    "percentage points": "percentage points",
    "pp": "percentage points",
    "ms": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
    "s": "s",
    "sec": "s",
    "second": "s",
    "seconds": "s",
    "sample": "samples",
    "samples": "samples",
    "record": "records",
    "records": "records",
    "epoch": "epochs",
    "epochs": "epochs",
}

# Mutually exclusive qualifier pairs used to catch wrong metric-to-number associations
# (e.g., citing "Training accuracy = 95%" as "test_accuracy = 95%").
_QUALIFIER_GROUPS: tuple[set[str], ...] = (
    {"train", "training", "validation", "val", "test", "testing"},
    {"baseline", "proposed"},
)


def normalize_unit(unit: str) -> str:
    """Normalize common unit spellings into canonical form."""
    cleaned = " ".join(unit.strip().lower().split())
    return _UNIT_ALIASES.get(cleaned, cleaned)


def _parse_decimal(value: float | int | str) -> Decimal | None:
    if isinstance(value, bool):
        return None
    cleaned = str(value).strip().replace(",", "")
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None
    return dec if dec.is_finite() else None


def _build_display_excerpt(
    full_text: str,
    quote: str,
    max_chars: int = DEFAULT_MAX_DISPLAY_CHARS,
) -> str:
    """Create a readable excerpt preserving the cited quote and explicitly marking truncation."""
    collapsed_full = " ".join(full_text.split())
    if len(collapsed_full) <= max_chars:
        return collapsed_full

    collapsed_quote = " ".join(quote.split())
    idx = collapsed_full.find(collapsed_quote)
    if idx == -1:
        return collapsed_full[: max(1, max_chars - 16)].rstrip() + "... [truncated]"

    if len(collapsed_quote) >= max_chars - 16:
        return collapsed_quote[: max(1, max_chars - 16)].rstrip() + "... [truncated]"

    spare = max_chars - len(collapsed_quote) - 16
    start = max(0, idx - spare // 2)
    end = min(len(collapsed_full), idx + len(collapsed_quote) + (spare - (idx - start)))
    excerpt = collapsed_full[start:end].strip()
    prefix = "... " if start > 0 else ""
    suffix = "... [truncated]" if end < len(collapsed_full) else ""
    return f"{prefix}{excerpt}{suffix}"


def _extract_numeric_mentions(text: str) -> list[tuple[Decimal, str, str]]:
    """Extract ``(decimal_value, canonical_unit, raw_match)`` tuples from text."""
    mentions: list[tuple[Decimal, str, str]] = []
    for match in _NUMERIC_TOKEN_RE.finditer(text):
        dec = _parse_decimal(match.group("num"))
        if dec is None:
            continue
        raw_unit = match.group("unit") or match.group("pct") or ""
        mentions.append((dec, normalize_unit(raw_unit), match.group(0)))
    return mentions


def _split_clauses(text: str) -> list[str]:
    """Split text into sentence/line clauses for local metric-to-number association checks."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+|;\s*", text) if part.strip()]


def _qualifier_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def _check_clause_association(
    supporting_text: str,
    fact: ExtractedFact,
    target_val: Decimal,
    target_unit: str,
) -> tuple[bool, str | None]:
    """Verify the target numeric value is not solely bound to a conflicting metric qualifier."""
    clauses = _split_clauses(supporting_text)
    if len(clauses) <= 1:
        return True, None

    matching_clauses = [
        clause
        for clause in clauses
        if any(
            val == target_val and unit == target_unit
            for val, unit, _ in _extract_numeric_mentions(clause)
        )
    ]
    if not matching_clauses:
        return False, "Numeric value not found in any clause."

    fact_tokens = _qualifier_tokens(f"{fact.name} {fact.context}")
    # Identify qualifiers explicitly requested by the fact (e.g. 'test', 'baseline').
    for group in _QUALIFIER_GROUPS:
        requested = fact_tokens & group
        if not requested:
            continue
        # Does at least one clause containing the target value match the requested qualifier
        # (or remain qualifier-neutral)?
        matched_requested = False
        has_conflicting_only = False
        for clause in matching_clauses:
            clause_quals = _qualifier_tokens(clause) & group
            if clause_quals & requested:
                matched_requested = True
                break
            if clause_quals and not (clause_quals & requested):
                has_conflicting_only = True
        if not matched_requested and has_conflicting_only:
            return (
                False,
                f"Metric qualifier mismatch for fact '{fact.name}': value {fact.value}{fact.unit} "
                "appears only in a clause with conflicting qualifier(s) outside "
                f"{sorted(requested)}.",
            )

    return True, None


def validate_citations(
    candidate_citations: list[CandidateCitation],
    current_retrieval: RetrievalResult,
    store: Store,
    *,
    allowed_document_ids: list[str] | None = None,
    max_display_chars: int = DEFAULT_MAX_DISPLAY_CHARS,
) -> tuple[list[ValidatedCitation], list[str]]:
    """Deterministically validate candidate citations against current retrieval and DuckDB."""
    if not candidate_citations:
        return [], ["No citations provided."]

    retrieved_map: dict[str, RetrievedChunk] = {
        c.chunk_id: c for c in current_retrieval.selected_chunks
    }
    permitted_set = set(allowed_document_ids) if allowed_document_ids is not None else None

    valid: list[ValidatedCitation] = []
    rejected: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()

    for cand in candidate_citations:
        chunk = retrieved_map.get(cand.chunk_id)
        if chunk is None:
            rejected.append(
                f"Rejected citation chunk_id='{cand.chunk_id}': not present in current retrieval."
            )
            continue

        if permitted_set is not None and chunk.document_id not in permitted_set:
            rejected.append(
                f"Rejected citation chunk_id='{cand.chunk_id}': document_id='{chunk.document_id}' "
                "is outside permitted document scope."
            )
            continue

        # Verify against live DuckDB row to detect stale references after reindexing.
        row = store.db.execute(
            """
            SELECT c.document_id, d.filename, c.text, c.page_start, c.page_end, c.section
            FROM chunks c
            JOIN documents d ON d.document_id = c.document_id
            WHERE c.chunk_id = ?
            """,
            [cand.chunk_id],
        ).fetchone()
        if row is None:
            rejected.append(
                f"Rejected stale citation chunk_id='{cand.chunk_id}': no longer exists in DuckDB."
            )
            continue

        db_doc_id, db_filename, db_text, db_page_start, db_page_end, db_section = (
            str(row[0]),
            str(row[1]),
            str(row[2]),
            None if row[3] is None else int(row[3]),
            None if row[4] is None else int(row[4]),
            str(row[5]),
        )

        if db_doc_id != chunk.document_id or db_text != chunk.text:
            rejected.append(
                f"Rejected stale citation chunk_id='{cand.chunk_id}': stored content changed."
            )
            continue

        # Reject candidate metadata that contradicts trusted stored records.
        if cand.document_id is not None and cand.document_id != db_doc_id:
            rejected.append(
                f"Rejected citation chunk_id='{cand.chunk_id}': mismatched document_id "
                f"'{cand.document_id}' != '{db_doc_id}'."
            )
            continue
        if cand.filename is not None and cand.filename != db_filename:
            rejected.append(
                f"Rejected citation chunk_id='{cand.chunk_id}': mismatched filename "
                f"'{cand.filename}' != '{db_filename}'."
            )
            continue
        if cand.page_start is not None and cand.page_start != db_page_start:
            rejected.append(
                f"Rejected citation chunk_id='{cand.chunk_id}': mismatched page_start "
                f"{cand.page_start} != {db_page_start}."
            )
            continue

        quote = cand.quote.strip()
        if not quote or quote not in db_text:
            rejected.append(
                f"Rejected citation chunk_id='{cand.chunk_id}': quote is not a verbatim "
                "substring of stored chunk text."
            )
            continue

        pair_key = (cand.chunk_id, quote)
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        label = f"[C{len(valid) + 1}]"
        valid.append(
            ValidatedCitation(
                label=label,
                chunk_id=chunk.chunk_id,
                document_id=db_doc_id,
                filename=db_filename,
                chunk_index=chunk.chunk_index,
                page_start=db_page_start,
                page_end=db_page_end,
                section=db_section,
                score=chunk.score,
                score_type=chunk.score_type,
                quote=quote,
                full_text=db_text,
                display_excerpt=_build_display_excerpt(db_text, quote, max_display_chars),
            )
        )

    return valid, rejected


def validate_extracted_facts(
    facts: list[ExtractedFact],
    current_retrieval: RetrievalResult,
    store: Store,
    *,
    allowed_document_ids: list[str] | None = None,
    max_display_chars: int = DEFAULT_MAX_DISPLAY_CHARS,
) -> EvidenceValidationResult:
    """Validate numerical facts, verbatim quotes, units, metric associations, and conflicts."""
    if not current_retrieval.selected_chunks:
        return EvidenceValidationResult(
            status="insufficient_evidence",
            missing_requirements=["No retrieved chunks available in current retrieval."],
        )

    # First build candidate citations from all facts that include quotes (or chunk text fallback).
    retrieved_map = {c.chunk_id: c for c in current_retrieval.selected_chunks}
    cand_citations: list[CandidateCitation] = []
    for fact in facts:
        chunk = retrieved_map.get(fact.source_chunk)
        quote = fact.quote if fact.quote is not None else (chunk.text if chunk else "<missing>")
        cand_citations.append(CandidateCitation(chunk_id=fact.source_chunk, quote=quote))

    valid_citations, cit_rejected = validate_citations(
        cand_citations,
        current_retrieval,
        store,
        allowed_document_ids=allowed_document_ids,
        max_display_chars=max_display_chars,
    )
    valid_by_chunk = {c.chunk_id: c for c in valid_citations}

    valid_facts: list[ExtractedFact] = []
    rejected = list(cit_rejected)

    for fact in facts:
        cit = valid_by_chunk.get(fact.source_chunk)
        if cit is None:
            rejected.append(
                f"Rejected fact '{fact.name}': source_chunk '{fact.source_chunk}' "
                "failed citation validation."
            )
            continue

        supporting_text = fact.quote if fact.quote is not None else cit.full_text
        if supporting_text not in cit.full_text:
            rejected.append(
                f"Rejected fact '{fact.name}': supporting quote not found verbatim in chunk."
            )
            continue

        target_val = _parse_decimal(fact.value)
        if target_val is None:
            rejected.append(f"Rejected fact '{fact.name}': non-numeric value {fact.value!r}.")
            continue

        target_unit = normalize_unit(fact.unit)
        mentions = _extract_numeric_mentions(supporting_text)

        # Require exact numeric value AND compatible unit (no substring false positives,
        # no automatic 0.8 <-> 80% conflation).
        exact_unit_matches = [m for m in mentions if m[0] == target_val and m[1] == target_unit]
        if not exact_unit_matches:
            # Diagnose whether value matched with wrong unit or value was absent.
            val_only = [m for m in mentions if m[0] == target_val]
            if val_only:
                found_units = sorted({m[1] or "<unitless>" for m in val_only})
                rejected.append(
                    f"Rejected fact '{fact.name}': unit mismatch "
                    f"(claimed {target_unit or '<unitless>'!r}, evidence has {found_units})."
                )
            else:
                rejected.append(
                    f"Rejected fact '{fact.name}': exact value {fact.value} not found in evidence."
                )
            continue

        assoc_ok, assoc_err = _check_clause_association(
            supporting_text, fact, target_val, target_unit
        )
        if not assoc_ok:
            rejected.append(assoc_err or f"Ambiguous metric association for fact '{fact.name}'.")
            continue

        valid_facts.append(fact)

    # Detect conflicting values for the same normalized (name, context).
    conflicts: list[str] = []
    seen_metrics: dict[tuple[str, str], tuple[Decimal, str]] = {}
    for fact in valid_facts:
        key = (fact.name.strip().lower(), fact.context.strip().lower())
        val = _parse_decimal(fact.value)
        unit = normalize_unit(fact.unit)
        if val is None:
            continue
        if key in seen_metrics:
            prev_val, prev_unit = seen_metrics[key]
            if prev_val != val or prev_unit != unit:
                conflicts.append(
                    f"Conflicting values for '{fact.name}' (context={fact.context!r}): "
                    f"{prev_val}{prev_unit} vs {val}{unit}."
                )
        else:
            seen_metrics[key] = (val, unit)

    if conflicts:
        status = "conflicting_evidence"
    elif not valid_facts:
        status = "invalid_evidence" if rejected else "insufficient_evidence"
    elif rejected:
        status = "partial"
    else:
        status = "supported"

    # Keep only citations actually referenced by valid facts when facts were supplied.
    used_chunk_ids = {f.source_chunk for f in valid_facts}
    final_citations = (
        [c for c in valid_citations if c.chunk_id in used_chunk_ids] if valid_facts else []
    )

    return EvidenceValidationResult(
        status=status,
        valid_citations=final_citations,
        valid_facts=valid_facts,
        rejected_reasons=rejected,
        conflicts=conflicts,
    )


def render_evidence_section(citations: list[ValidatedCitation]) -> str:
    """Render a transparent, deterministic Evidence section from validated citations."""
    if not citations:
        return "Evidence:\nNo supporting passages accepted."

    lines = ["Evidence:"]
    for cit in citations:
        if cit.page_start is not None:
            loc = (
                f"page={cit.page_start}"
                if cit.page_end in (None, cit.page_start)
                else f"pages={cit.page_start}-{cit.page_end}"
            )
        else:
            loc = f"section={cit.section or 'N/A'}"
        lines.append(
            f"{cit.label} {cit.filename} | {loc} | chunk={cit.chunk_id} | "
            f"{cit.score_type}={cit.score:.4f}\n"
            f'  "{cit.display_excerpt}"'
        )
    return "\n".join(lines)


def _citations_to_retrieved_chunks(citations: list[ValidatedCitation]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            filename=c.filename,
            chunk_index=c.chunk_index,
            text=c.full_text,
            page_start=c.page_start,
            page_end=c.page_end,
            section=c.section,
            score=c.score,
            score_type=c.score_type,
            quote=c.quote,
        )
        for c in citations
    ]


def assemble_final_response(
    *,
    query: str,
    route: QueryRoute,
    agent: str,
    agents_used: list[str],
    answer_body: str,
    tools_used: list[ToolName],
    execution_metrics: ExecutionMetrics,
    rag_used: bool = False,
    citations: list[ValidatedCitation] | None = None,
    calculation: GroundedCalculationResult | None = None,
    status: str = "answered",
) -> FinalResponse:
    """Deterministically assemble a transparent, Pydantic-validated FinalResponse."""
    valid_citations = citations or []

    if not rag_used:
        return FinalResponse(
            query=query,
            route=route,
            agent=agent,
            agents_used=agents_used,
            rag_used=False,
            retrieved_chunks=[],
            tools_used=tools_used,
            answer=answer_body.strip(),
            status=status,  # type: ignore[arg-type]
            execution_metrics=execution_metrics,
        )

    parts: list[str] = [answer_body.strip()]
    if calculation is not None and calculation.status == "supported":
        operand_summary = ", ".join(f"{op.name}={op.value}{op.unit}" for op in calculation.operands)
        cite_labels = " ".join(c.label for c in valid_citations)
        calc_block = [
            f"Formula: {calculation.formula}",
            f"Inputs: {operand_summary}",
            f"Result: {calculation.formatted} {calculation.result_unit}".strip(),
        ]
        if calculation.absolute_difference is not None:
            calc_block.append(
                f"Absolute difference: {calculation.absolute_difference:g} "
                f"{calculation.absolute_difference_unit}".strip()
            )
        if cite_labels:
            calc_block.append(f"Citations: {cite_labels}")
        parts.append("\n".join(calc_block))

    parts.append(render_evidence_section(valid_citations))
    rendered_answer = "\n\n".join(p for p in parts if p)

    return FinalResponse(
        query=query,
        route=route,
        agent=agent,
        agents_used=agents_used,
        rag_used=True,
        retrieved_chunks=_citations_to_retrieved_chunks(valid_citations),
        tools_used=tools_used,
        answer=rendered_answer,
        status=status,  # type: ignore[arg-type]
        execution_metrics=execution_metrics,
    )
