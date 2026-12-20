"""Pure view-model builders and sanitization helpers for the ResearchLens AI UI.

All functions in this module are pure Python (no Streamlit runtime dependency) so they can
be exhaustively unit-tested offline without fragile browser/pixel tests.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from src.agents.provider import redact_secrets
from src.schemas import FinalResponse

LayerState = Literal["Passed", "Executed", "Not required", "Blocked", "Timed out"]

_LOCAL_ABS_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\(?:Users|Assignment|[^\s\"'<>|]+\\[^\s\"'<>|]+)"
    r"|[A-Za-z]:/(?:Users|Assignment|[^\s\"'<>|]+/[^\s\"'<>|]+)"
    r"|/(?:Users|home)/[^\s\"'<>]+)"
)
_AUTH_HEADER_RE = re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"']+")
_FORMULA_LINE_RE = re.compile(r"^Formula:\s*(.+)$", re.MULTILINE)
_INPUTS_LINE_RE = re.compile(r"^Inputs:\s*(.+)$", re.MULTILINE)
_RESULT_LINE_RE = re.compile(r"^Result:\s*(.+)$", re.MULTILINE)
_ABS_DIFF_LINE_RE = re.compile(r"^Absolute difference:\s*(.+)$", re.MULTILINE)
_CITATIONS_LINE_RE = re.compile(r"^Citations:\s*(.+)$", re.MULTILINE)

PROGRESS_STAGES: tuple[str, ...] = (
    "Detecting purpose",
    "Retrieving authorized evidence",
    "Executing approved tools",
    "Validating grounded response",
)


def sanitize_ui_text(text: str) -> str:
    """Scrub API keys, authorization headers, and machine-specific absolute paths."""
    if not text:
        return ""
    cleaned = redact_secrets(text)
    cleaned = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _LOCAL_ABS_PATH_RE.sub("[LOCAL_PATH]", cleaned)
    return cleaned


@dataclass(frozen=True)
class StatusDisplay:
    """Normalized UI status badge and controlled user guidance."""

    code: str
    label: str
    severity: Literal["success", "info", "warning", "error"]
    message: str


@dataclass(frozen=True)
class CitationView:
    """Sanitized citation entry exposed in the expandable Evidence panel."""

    label: str
    filename: str
    section: str
    quote: str
    score: float
    score_type: str
    chunk_id: str


@dataclass(frozen=True)
class CalculationView:
    """Structured calculation metadata rendered for standalone or hybrid math answers."""

    formula: str | None = None
    inputs: str | None = None
    result: str | None = None
    absolute_difference: str | None = None
    citations: str | None = None
    tool_status: str = "Executed"


@dataclass(frozen=True)
class LayerStatus:
    """Safe status summary for one layer of the four-layer execution model."""

    number: int
    name: str
    status: LayerState
    detail: str


@dataclass(frozen=True)
class AnswerView:
    """Complete sanitized presentation model for a single FinalResponse."""

    status_display: StatusDisplay
    main_answer: str
    route: str
    detected_purpose: str
    agents_used: list[str]
    tools_used: list[str]
    provider: str
    requested_model: str
    returned_model: str
    latency_ms: float
    llm_call_count: int
    retrieval_count: int
    tool_call_count: int
    rag_used: bool
    citations: list[CitationView] = field(default_factory=list)
    calculation: CalculationView | None = None
    four_layers: list[LayerStatus] = field(default_factory=list)
    execution_details: dict[str, Any] = field(default_factory=dict)


def classify_ui_status(resp: FinalResponse) -> StatusDisplay:
    """Map ``FinalResponse`` to one of the 10 distinct controlled UI states."""
    m = resp.execution_metrics
    err_cat = (m.provider_error_category or "").strip().lower()
    rej = set(m.guardrail_rejection_codes)
    diag_rej = (
        set(m.research_diagnostics.evidence_rejection_codes)
        if m.research_diagnostics is not None
        else set()
    )

    if resp.status == "answered":
        return StatusDisplay(
            code="answered",
            label="Answered",
            severity="success",
            message="Grounded response completed within execution policy.",
        )
    if resp.status == "clarification_needed":
        return StatusDisplay(
            code="clarification_needed",
            label="Clarification needed",
            severity="info",
            message=(
                "The request is underspecified; please clarify what should be compared "
                "or retrieved."
            ),
        )
    if resp.status == "insufficient_evidence":
        if diag_rej & {
            "NON_VERBATIM_QUOTE",
            "CHUNK_NOT_IN_RETRIEVAL",
            "STALE_CHUNK",
            "UNAUTHORIZED_DOCUMENT",
            "METRIC_MISMATCH",
            "UNSUPPORTED_NUMERICAL_VALUE",
        }:
            return StatusDisplay(
                code="invalid_evidence",
                label="Invalid evidence rejected",
                severity="warning",
                message="Candidate evidence failed deterministic citation or numerical validation.",
            )
        return StatusDisplay(
            code="insufficient_evidence",
            label="Insufficient evidence",
            severity="warning",
            message="Authorized documents do not contain enough verified evidence to answer.",
        )

    # Error states derived deterministically from structured telemetry
    if m.deadline_status == "timeout" or err_cat == "timeout":
        return StatusDisplay(
            code="timeout",
            label="Request timed out",
            severity="error",
            message=(
                "The overall request deadline was exceeded. "
                "Any already-retrieved evidence is preserved."
            ),
        )
    if err_cat in ("authentication_error", "authorization_error", "missing_api_key"):
        return StatusDisplay(
            code="provider_auth_error",
            label="Provider authentication error",
            severity="error",
            message=(
                "The selected provider key is missing or rejected. Check local .env configuration."
            ),
        )
    if err_cat in ("daily_quota_exhausted", "rate_limited", "payment_required"):
        return StatusDisplay(
            code="provider_quota_or_rate_limit",
            label="Provider quota / rate limit",
            severity="warning",
            message="Free-tier provider quota or rolling rate limit was reached.",
        )
    if err_cat in ("model_unavailable", "provider_server_error", "connection_error"):
        return StatusDisplay(
            code="provider_unavailable",
            label="Provider unavailable",
            severity="error",
            message="The selected free provider or model is temporarily unavailable.",
        )
    if err_cat == "budget_exhausted" or "TOOL_BUDGET_EXCEEDED" in rej:
        return StatusDisplay(
            code="request_budget_exhausted",
            label="Request budget exhausted",
            severity="warning",
            message="The configured per-request LLM or tool-call budget was reached safely.",
        )
    return StatusDisplay(
        code="internal_error",
        label="Controlled error",
        severity="error",
        message="The request stopped safely due to a controlled application or validation error.",
    )


def derive_four_layer_status(resp: FinalResponse) -> list[LayerStatus]:
    """Derive safe four-layer status labels purely from ``FinalResponse.execution_metrics``."""
    m = resp.execution_metrics
    rej = set(m.guardrail_rejection_codes)

    # Layer 1: Intent and purpose
    if rej & {"EMPTY_QUERY", "INVALID_QUERY_TYPE", "QUERY_TOO_LONG", "DISALLOWED_MODEL_POLICY"}:
        l1_status: LayerState = "Blocked"
        l1_detail = "Blocked by pre-execution input or model policy check."
    elif m.deadline_status == "timeout" and not m.route:
        l1_status = "Timed out"
        l1_detail = "Deadline expired during intent detection."
    else:
        l1_status = "Passed"
        l1_detail = f"Route '{resp.route.value}' ({m.detected_purpose or 'classified'})."

    # Layer 2: Timeout and budgets
    if m.deadline_status == "timeout" or m.provider_error_category == "timeout":
        l2_status: LayerState = "Timed out"
        l2_detail = "Monotonic request deadline exceeded."
    elif m.provider_error_category == "budget_exhausted" or "TOOL_BUDGET_EXCEEDED" in rej:
        l2_status = "Blocked"
        l2_detail = "Per-request LLM or tool budget reached."
    else:
        l2_status = "Passed"
        l2_detail = f"Deadline OK; {m.llm_call_count} LLM call(s)."

    # Layer 3: Authorized Python tools
    if rej & {"UNKNOWN_TOOL", "UNAUTHORIZED_AGENT_TOOL", "UNAUTHORIZED_ROUTE_TOOL"}:
        l3_status: LayerState = "Blocked"
        l3_detail = "Unauthorized tool invocation rejected."
    elif m.tool_records or resp.tools_used:
        any_failed = any(not rec.success for rec in m.tool_records)
        l3_status = "Executed" if not any_failed else "Blocked"
        l3_detail = f"Tools: {', '.join(resp.tools_used) or 'recorded'}."
    else:
        l3_status = "Not required"
        l3_detail = "No backend tools required for this route."

    # Layer 4: Guardrails and grounded output
    if resp.status == "answered":
        l4_status: LayerState = "Passed"
        l4_detail = f"{len(m.guardrails_executed)} guardrail(s) verified."
    elif resp.status in ("insufficient_evidence", "clarification_needed"):
        l4_status = "Blocked"
        l4_detail = f"Controlled {resp.status.replace('_', ' ')}."
    elif m.deadline_status == "timeout":
        l4_status = "Timed out"
        l4_detail = "Output finalized after timeout."
    else:
        l4_status = "Blocked"
        l4_detail = "Controlled error returned with sanitized text."

    return [
        LayerStatus(1, "Intent and purpose", l1_status, sanitize_ui_text(l1_detail)),
        LayerStatus(2, "Timeout and budgets", l2_status, sanitize_ui_text(l2_detail)),
        LayerStatus(3, "Authorized Python tools", l3_status, sanitize_ui_text(l3_detail)),
        LayerStatus(4, "Guardrails and grounded output", l4_status, sanitize_ui_text(l4_detail)),
    ]


def build_execution_details(resp: FinalResponse) -> dict[str, Any]:
    """Build the sanitized Execution Details dictionary purely from ``execution_metrics``."""
    m = resp.execution_metrics
    safe_tool_records = [
        {
            "tool_name": rec.tool_name,
            "success": rec.success,
            "latency_ms": rec.latency_ms,
            "summary": sanitize_ui_text(rec.summary),
            "error_code": rec.error_code,
        }
        for rec in m.tool_records
    ]
    safe_fallbacks = [
        {
            "source_provider": ev.source_provider,
            "source_model": ev.source_model,
            "target_provider": ev.target_provider,
            "target_model": ev.target_model,
            "error_category": ev.error_category,
            "http_calls_before_fallback": ev.http_calls_before_fallback,
            "latency_ms": ev.latency_ms,
            "final_provider": ev.final_provider,
            "final_model": ev.final_model,
        }
        for ev in m.fallback_events
    ]
    safe_diag: dict[str, Any] | None = None
    if m.research_diagnostics is not None:
        d = m.research_diagnostics
        safe_diag = {
            "retrieval_candidate_count": d.retrieval_candidate_count,
            "retrieved_chunk_ids": list(d.retrieved_chunk_ids),
            "tool_call_result_count": d.tool_call_result_count,
            "execution_mode": d.execution_mode,
            "candidate_output_present": d.candidate_output_present,
            "model_claimed_sufficient": d.model_claimed_sufficient,
            "deterministic_evidence_sufficient": d.deterministic_evidence_sufficient,
            "model_sufficiency_overridden": d.model_sufficiency_overridden,
            "override_reason": d.override_reason,
            "citations_before_validation": d.citations_before_validation,
            "citations_after_validation": d.citations_after_validation,
            "facts_before_validation": d.facts_before_validation,
            "facts_after_validation": d.facts_after_validation,
            "evidence_rejection_codes": list(d.evidence_rejection_codes),
            "reformulation_count": d.reformulation_count,
            "abstention_branch": d.abstention_branch,
            "deterministic_fact_recovery_attempted": d.deterministic_fact_recovery_attempted,
            "deterministic_fact_recovery_used": d.deterministic_fact_recovery_used,
            "recovered_fact_count": d.recovered_fact_count,
            "fact_recovery_rejection_codes": list(d.fact_recovery_rejection_codes),
            "fact_recovery_reason": (
                sanitize_ui_text(d.fact_recovery_reason) if d.fact_recovery_reason else None
            ),
        }

    return {
        "detected_purpose": sanitize_ui_text(m.detected_purpose),
        "selected_route": resp.route.value,
        "steps_executed": list(m.steps_executed),
        "execution_policy": (
            m.execution_policy.model_dump(mode="json") if m.execution_policy is not None else None
        ),
        "budget_used": dict(m.budget_used),
        "deadline_status": m.deadline_status,
        "authorized_tools": list(m.authorized_tools),
        "tool_records": safe_tool_records,
        "retrieval_path": m.retrieval_path,
        "provider_http_calls": dict(m.provider_http_calls),
        "provider_retry_count": m.provider_retry_count,
        "repair_count": m.repair_count,
        "fallback_events": safe_fallbacks,
        "guardrails_executed": list(m.guardrails_executed),
        "guardrail_rejection_codes": list(m.guardrail_rejection_codes),
        "deterministic_fallback_used": m.deterministic_fallback_used,
        "research_diagnostics": safe_diag,
    }


def _extract_calculation_view(resp: FinalResponse, answer_body: str) -> CalculationView | None:
    if "calculator" not in resp.tools_used and resp.route.value not in ("calculation", "hybrid"):
        return None
    calc_records = [r for r in resp.execution_metrics.tool_records if r.tool_name == "calculator"]
    tool_status = (
        "Executed"
        if calc_records and all(r.success for r in calc_records)
        else ("Failed" if calc_records else "Not executed")
    )
    formula_m = _FORMULA_LINE_RE.search(answer_body)
    inputs_m = _INPUTS_LINE_RE.search(answer_body)
    result_m = _RESULT_LINE_RE.search(answer_body)
    abs_m = _ABS_DIFF_LINE_RE.search(answer_body)
    cit_m = _CITATIONS_LINE_RE.search(answer_body)

    if any((formula_m, inputs_m, result_m, abs_m, cit_m)):
        return CalculationView(
            formula=sanitize_ui_text(formula_m.group(1).strip()) if formula_m else None,
            inputs=sanitize_ui_text(inputs_m.group(1).strip()) if inputs_m else None,
            result=sanitize_ui_text(result_m.group(1).strip()) if result_m else None,
            absolute_difference=sanitize_ui_text(abs_m.group(1).strip()) if abs_m else None,
            citations=sanitize_ui_text(cit_m.group(1).strip()) if cit_m else None,
            tool_status=tool_status,
        )

    if calc_records:
        summary = sanitize_ui_text(calc_records[-1].summary)
        expr, _, val = summary.partition("=")
        return CalculationView(
            formula=expr.strip() if val else None,
            result=val.strip() if val else sanitize_ui_text(answer_body.splitlines()[0].strip()),
            tool_status=tool_status,
        )
    return None


def _extract_quote_for_chunk(answer_evidence_block: str, chunk_id: str, fallback_text: str) -> str:
    """Recover the sanitized quote shown in the Evidence block without dumping full chunk text."""
    lines = answer_evidence_block.splitlines()
    for idx, line in enumerate(lines):
        if chunk_id in line and idx + 1 < len(lines):
            nxt = lines[idx + 1].strip()
            if nxt.startswith('"') and nxt.endswith('"') and len(nxt) >= 2:
                return sanitize_ui_text(nxt[1:-1])
            if nxt:
                return sanitize_ui_text(nxt)
    collapsed = " ".join(fallback_text.split())
    excerpt = collapsed[:220].rstrip() + ("... [truncated]" if len(collapsed) > 220 else "")
    return sanitize_ui_text(excerpt)


def build_answer_view(resp: FinalResponse) -> AnswerView:
    """Build the complete sanitized presentation view-model from ``FinalResponse``."""
    raw_answer = sanitize_ui_text(resp.answer)
    if "\n\nEvidence:\n" in raw_answer:
        body, _, evidence_block = raw_answer.partition("\n\nEvidence:\n")
    elif "\nEvidence:\n" in raw_answer:
        body, _, evidence_block = raw_answer.partition("\nEvidence:\n")
    else:
        body, evidence_block = raw_answer, ""

    citations: list[CitationView] = []
    if resp.rag_used and resp.retrieved_chunks:
        for i, chunk in enumerate(resp.retrieved_chunks, start=1):
            quote = _extract_quote_for_chunk(evidence_block, chunk.chunk_id, chunk.text)
            citations.append(
                CitationView(
                    label=f"[C{i}]",
                    filename=sanitize_ui_text(chunk.filename),
                    section=sanitize_ui_text(chunk.section or "(root)"),
                    quote=quote,
                    score=round(float(chunk.score), 4),
                    score_type=chunk.score_type,
                    chunk_id=chunk.chunk_id,
                )
            )

    m = resp.execution_metrics
    tool_call_count = (
        m.budget_used.get("tool_calls", len(m.tool_records))
        if m.budget_used
        else len(m.tool_records)
    )

    return AnswerView(
        status_display=classify_ui_status(resp),
        main_answer=body.strip() or raw_answer.strip(),
        route=resp.route.value,
        detected_purpose=sanitize_ui_text(m.detected_purpose),
        agents_used=list(resp.agents_used),
        tools_used=list(resp.tools_used),
        provider=sanitize_ui_text(m.provider or "none"),
        requested_model=sanitize_ui_text(m.requested_model or "none"),
        returned_model=sanitize_ui_text(m.model_id or "none"),
        latency_ms=round(float(m.latency_ms), 2),
        llm_call_count=m.llm_call_count,
        retrieval_count=m.retrieval_count,
        tool_call_count=tool_call_count,
        rag_used=resp.rag_used,
        citations=citations,
        calculation=_extract_calculation_view(resp, body),
        four_layers=derive_four_layer_status(resp),
        execution_details=build_execution_details(resp),
    )
