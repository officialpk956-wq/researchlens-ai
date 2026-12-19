"""Layer 3: Centralized authorized Python-backend ToolDispatcher.

Does NOT replace Agno tool registration; instead acts as the deterministic authorization,
validation, timeout, and budget boundary invoked by workflow executors before any Python
tool runs.

Permissions:
- CoordinatorAgent: no tools
- ResearchAgent: search_documents only
- GeneralAgent: calculator and doc_lookup only
- CalculatorTool (fast path): calculator only
- DocumentLookupTool (fast path): doc_lookup only
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from src.agents.provider import redact_secrets
from src.rag.embeddings import EmbeddingService
from src.rag.store import Store
from src.schemas import (
    CalculatorInput,
    CalculatorOutput,
    DocumentLookupInput,
    DocumentLookupOutput,
    ExecutionPolicy,
    QueryRoute,
    RetrievalResult,
    ToolExecutionRecord,
    ToolName,
)
from src.tools.calculator import evaluate_expression
from src.tools.doc_lookup import lookup_documents
from src.tools.search_documents import SearchDocumentsInput, search_documents

REGISTERED_TOOLS: frozenset[str] = frozenset({"search_documents", "calculator", "doc_lookup"})

# Canonical alias normalization so "document_lookup" maps cleanly to "doc_lookup".
_TOOL_ALIASES: dict[str, ToolName] = {
    "search_documents": "search_documents",
    "calculator": "calculator",
    "doc_lookup": "doc_lookup",
    "document_lookup": "doc_lookup",
}

AGENT_TOOL_PERMISSIONS: dict[str, frozenset[ToolName]] = {
    "CoordinatorAgent": frozenset(),
    "ResearchAgent": frozenset({"search_documents"}),
    "GeneralAgent": frozenset({"calculator", "doc_lookup"}),
    "CalculatorTool": frozenset({"calculator"}),
    "DocumentLookupTool": frozenset({"doc_lookup"}),
}

ROUTE_TOOL_PERMISSIONS: dict[QueryRoute, frozenset[ToolName]] = {
    QueryRoute.GENERAL: frozenset(),
    QueryRoute.DOCUMENT: frozenset({"search_documents"}),
    QueryRoute.CALCULATION: frozenset({"calculator"}),
    QueryRoute.DOCUMENT_LOOKUP: frozenset({"doc_lookup"}),
    QueryRoute.HYBRID: frozenset({"search_documents", "calculator"}),
    QueryRoute.CLARIFICATION: frozenset(),
}

FORBIDDEN_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "python",
        "run_python",
        "sql",
        "execute_sql",
        "raw_sql",
        "shell",
        "bash",
        "powershell",
        "cmd",
        "filesystem",
        "read_file",
        "write_file",
        "delete_file",
        "candidate_output",
    }
)


@dataclass(frozen=True)
class ToolDispatchOutcome:
    """Structured result returned by ``ToolDispatcher.dispatch``."""

    allowed: bool
    tool_name: str
    output: CalculatorOutput | DocumentLookupOutput | RetrievalResult | None
    record: ToolExecutionRecord
    error_code: str | None = None
    error_message: str | None = None


def authorized_tools_for_route(route: QueryRoute) -> list[str]:
    """Return the sorted list of tools permitted for ``route``."""
    return sorted(ROUTE_TOOL_PERMISSIONS.get(route, frozenset()))


class ToolDispatcher:
    """Central deterministic authorization & execution boundary for Python backend tools."""

    def __init__(
        self,
        store: Store,
        embedding_service: EmbeddingService,
    ) -> None:
        self._store = store
        self._embedding_service = embedding_service

    def authorize(
        self,
        *,
        tool_name: str,
        agent_name: str,
        route: QueryRoute,
        tool_calls_used: int,
        policy: ExecutionPolicy,
        deadline_monotonic: float,
    ) -> tuple[ToolName | None, str | None, str | None]:
        """Validate tool registration, agent/route permissions, call budget, and deadline."""
        raw_name = (tool_name or "").strip()
        low = raw_name.lower()
        if low in FORBIDDEN_TOOL_NAMES or low not in _TOOL_ALIASES:
            return (
                None,
                "UNKNOWN_TOOL",
                f"Tool '{raw_name}' is not registered or is explicitly forbidden.",
            )
        canonical: ToolName = _TOOL_ALIASES[low]

        allowed_by_agent = AGENT_TOOL_PERMISSIONS.get(agent_name, frozenset())
        if canonical not in allowed_by_agent:
            return (
                canonical,
                "UNAUTHORIZED_AGENT_TOOL",
                f"Agent '{agent_name}' is not authorized to invoke tool '{canonical}'.",
            )

        allowed_by_route = ROUTE_TOOL_PERMISSIONS.get(route, frozenset())
        if canonical not in allowed_by_route:
            return (
                canonical,
                "UNAUTHORIZED_ROUTE_TOOL",
                f"Route '{route.value}' does not permit tool '{canonical}'.",
            )

        if time.monotonic() >= deadline_monotonic:
            return (
                canonical,
                "DEADLINE_EXCEEDED",
                f"Request deadline expired before executing tool '{canonical}'.",
            )

        if tool_calls_used >= policy.maximum_tool_calls:
            return (
                canonical,
                "TOOL_BUDGET_EXCEEDED",
                f"Tool call budget ({policy.maximum_tool_calls}) exhausted before '{canonical}'.",
            )

        return canonical, None, None

    def dispatch(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        agent_name: str,
        route: QueryRoute,
        policy: ExecutionPolicy,
        deadline_monotonic: float,
        tool_calls_used: int,
        allowed_document_ids: list[str] | None = None,
    ) -> ToolDispatchOutcome:
        """Authorize, validate via Pydantic, execute, and record a Python backend tool call."""
        t0 = time.perf_counter()
        canonical, err_code, err_msg = self.authorize(
            tool_name=tool_name,
            agent_name=agent_name,
            route=route,
            tool_calls_used=tool_calls_used,
            policy=policy,
            deadline_monotonic=deadline_monotonic,
        )
        if err_code is not None or canonical is None:
            record_name: ToolName = canonical or "calculator"
            safe_msg = redact_secrets(err_msg or "Tool call rejected.")
            rec = ToolExecutionRecord(
                tool_name=record_name,
                success=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                summary=f"Rejected ({err_code}): {safe_msg}",
                error_code=err_code,
            )
            return ToolDispatchOutcome(
                allowed=False,
                tool_name=tool_name,
                output=None,
                record=rec,
                error_code=err_code,
                error_message=safe_msg,
            )

        if canonical == "calculator":
            try:
                calc_in = CalculatorInput.model_validate(arguments)
            except ValidationError as exc:
                msg = f"Invalid calculator arguments: {exc.error_count()} validation error(s)."
                rec = ToolExecutionRecord(
                    tool_name="calculator",
                    success=False,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    summary=msg,
                    error_code="INVALID_TOOL_ARGUMENTS",
                )
                return ToolDispatchOutcome(
                    allowed=False,
                    tool_name="calculator",
                    output=None,
                    record=rec,
                    error_code="INVALID_TOOL_ARGUMENTS",
                    error_message=msg,
                )
            calc_out = evaluate_expression(calc_in)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rec = ToolExecutionRecord(
                tool_name="calculator",
                success=calc_out.success,
                latency_ms=elapsed_ms,
                summary=(
                    f"{calc_out.expression} = {calc_out.formatted}"
                    if calc_out.success
                    else f"Failed ({calc_out.error_code}): {calc_out.error_message}"
                ),
                error_code=calc_out.error_code,
            )
            return ToolDispatchOutcome(
                allowed=True,
                tool_name="calculator",
                output=calc_out,
                record=rec,
                error_code=calc_out.error_code,
                error_message=calc_out.error_message,
            )

        if canonical == "doc_lookup":
            try:
                doc_in = DocumentLookupInput.model_validate(arguments)
            except ValidationError as exc:
                msg = f"Invalid doc_lookup arguments: {exc.error_count()} validation error(s)."
                rec = ToolExecutionRecord(
                    tool_name="doc_lookup",
                    success=False,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    summary=msg,
                    error_code="INVALID_TOOL_ARGUMENTS",
                )
                return ToolDispatchOutcome(
                    allowed=False,
                    tool_name="doc_lookup",
                    output=None,
                    record=rec,
                    error_code="INVALID_TOOL_ARGUMENTS",
                    error_message=msg,
                )
            doc_out = lookup_documents(self._store, doc_in)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rec = ToolExecutionRecord(
                tool_name="doc_lookup",
                success=True,
                latency_ms=elapsed_ms,
                summary=(
                    f"operation={doc_in.operation}, matched={doc_out.total_count}, "
                    f"ready={doc_out.ready_count}"
                ),
            )
            return ToolDispatchOutcome(
                allowed=True,
                tool_name="doc_lookup",
                output=doc_out,
                record=rec,
            )

        # canonical == "search_documents"
        try:
            search_in = SearchDocumentsInput.model_validate(arguments)
        except ValidationError as exc:
            msg = f"Invalid search_documents arguments: {exc.error_count()} validation error(s)."
            rec = ToolExecutionRecord(
                tool_name="search_documents",
                success=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                summary=msg,
                error_code="INVALID_TOOL_ARGUMENTS",
            )
            return ToolDispatchOutcome(
                allowed=False,
                tool_name="search_documents",
                output=None,
                record=rec,
                error_code="INVALID_TOOL_ARGUMENTS",
                error_message=msg,
            )

        # Explicitly reject unauthorized document_ids outside allowed_document_ids
        if allowed_document_ids is not None and search_in.document_ids:
            allowed_set = set(allowed_document_ids)
            unauthorized = [d for d in search_in.document_ids if d not in allowed_set]
            if unauthorized:
                msg = "Requested document_ids are outside the authorized document scope."
                rec = ToolExecutionRecord(
                    tool_name="search_documents",
                    success=False,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    summary=f"Rejected (UNAUTHORIZED_DOCUMENT_SCOPE): {msg}",
                    error_code="UNAUTHORIZED_DOCUMENT_SCOPE",
                )
                return ToolDispatchOutcome(
                    allowed=False,
                    tool_name="search_documents",
                    output=None,
                    record=rec,
                    error_code="UNAUTHORIZED_DOCUMENT_SCOPE",
                    error_message=msg,
                )

        res = search_documents(
            self._store,
            self._embedding_service,
            search_in,
            allowed_document_ids=allowed_document_ids,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rec = ToolExecutionRecord(
            tool_name="search_documents",
            success=res.status == "ok",
            latency_ms=elapsed_ms,
            summary=(
                f"status={res.status}, mode={res.retrieval_mode}, "
                f"selected={res.selected_count}, backend={res.embedding_model}"
            ),
            error_code=None if res.status == "ok" else res.status.upper(),
        )
        return ToolDispatchOutcome(
            allowed=True,
            tool_name="search_documents",
            output=res,
            record=rec,
            error_code=rec.error_code,
        )
