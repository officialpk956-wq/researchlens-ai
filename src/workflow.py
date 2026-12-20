"""Authoritative native Agno Workflow for ResearchLens AI multi-agent orchestration.

Topology:
    Workflow(steps=[Router(name="researchlens_router", selector=..., choices=[...]), finalize_step])

Key invariants:
- Single production workflow usable from tests, CLI, Colab, and future AgentOS.
- Zero global mutable query state: all per-request state lives in an isolated ``RequestContext``
  passed through ``workflow.run(input=query, additional_data={"ctx": ctx})``.
- Deterministic fast paths bypass LLM calls and retrieval for unambiguous arithmetic and
  document inventory queries.
- Strict least-privilege agent separation:
  - CoordinatorAgent: zero business tools (RoutingDecision only).
  - ResearchAgent: search_documents only (with MAX_RETRIEVAL_ATTEMPTS cap + deterministic fallback).
  - GeneralAgent: calculator / doc_lookup only (NEVER search_documents; hybrid uses
    validate_and_execute_grounded_calculation so uncited values cannot bypass provenance).
- Shared deterministic ``finalize_step`` assembles ``FinalResponse`` via Phase 4's
  ``assemble_final_response`` using only trusted evidence and tool results.
"""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agno.models.base import Model
from agno.tools.function import Function
from agno.workflow import Router, Step, StepInput, StepOutput, Workflow

from src.agents.coordinator import build_coordinator_prompt, create_coordinator_agent
from src.agents.general_agent import (
    build_general_prompt,
    build_hybrid_plan_prompt,
    create_general_agent,
)
from src.agents.provider import (
    FALLBACK_ELIGIBLE_CATEGORIES,
    InferenceBudget,
    ModelCallTracker,
    ProviderExecutionError,
    create_llm_model,
    instrument_model_for_tracking,
    run_agent_for_schema,
)
from src.agents.retriever_agent import (
    build_research_fallback_prompt,
    build_research_prompt,
    create_research_agent,
    create_research_synthesis_agent,
    is_groq_model,
)
from src.calculations import (
    infer_required_operation_from_query,
    recover_numerical_facts_from_validated_citations,
    validate_and_execute_grounded_calculation,
)
from src.config import LLMProvider, Settings, get_settings
from src.evidence import (
    _parse_decimal,
    assemble_final_response,
    build_verified_evidence_answer,
    extract_metric_identities,
    extract_qualifiers,
    validate_citations,
    validate_extracted_facts,
    verify_answer_numerical_grounding,
)
from src.guardrails import (
    GuardrailTracker,
    build_execution_policy,
    sanitize_output_text,
    validate_pre_execution_provider_policy,
    validate_pre_execution_query,
)
from src.observability import record_run_metrics
from src.rag.embeddings import EmbeddingService
from src.rag.store import Store
from src.schemas import (
    CalculationPlan,
    CalculatorInput,
    CandidateCitation,
    CandidateResearchOutput,
    DocumentLookupInput,
    DocumentMetadata,
    EvidenceValidationResult,
    ExecutionMetrics,
    ExecutionPolicy,
    ExtractedFact,
    FinalResponse,
    GeneralAnswerOutput,
    GroundedCalculationResult,
    HybridCalculationDecision,
    ProviderFallbackEvent,
    QueryRoute,
    ResearchDiagnostics,
    ResearchHandoff,
    ResearchResult,
    ResponseStatus,
    RetrievalPath,
    RetrievalResult,
    RetrievedChunk,
    RoutingDecision,
    ToolExecutionRecord,
    ToolName,
    ValidatedCitation,
)
from src.tools.calculator import evaluate_expression, make_calculator_tool
from src.tools.dispatcher import ToolDispatcher, authorized_tools_for_route
from src.tools.doc_lookup import lookup_documents
from src.tools.search_documents import SearchDocumentsInput, search_documents

ModelFactory = Callable[[], Model]
ProviderModelFactory = Callable[[LLMProvider, str, bool], Model]

# Pure arithmetic fast-path pattern: optional simple prefix + strictly arithmetic characters.
_ARITHMETIC_FAST_RE = re.compile(
    r"^\s*(?:(?:compute|calculate|evaluate|what\s+is)\s+)?([0-9+\-*/().\s]+?)\s*\??\s*$",
    re.IGNORECASE,
)

# Document inventory fast-path patterns (never matches content queries like 'how many samples').
_INVENTORY_COUNT_RE = re.compile(
    r"^\s*how\s+many\s+(?:indexed\s+|available\s+|loaded\s+)?documents"
    r"(?:\s+are\s+(?:indexed|available|loaded|in\s+the\s+(?:knowledge\s+base|database|store)))?"
    r"\s*\??\s*$",
    re.IGNORECASE,
)
_INVENTORY_LIST_RE = re.compile(
    r"^\s*(?:(?:which|what)\s+(?:indexed\s+|available\s+)?documents\s+are\s+"
    r"(?:indexed|available|loaded)|(?:list|show)\s+(?:all\s+|the\s+)?"
    r"(?:indexed\s+|available\s+)?documents)\s*[.?!]?\s*$",
    re.IGNORECASE,
)


_EXTRA_METRIC_TERMS_RE = re.compile(
    r"\b(?:epochs?|dropout|weight\s+decay|margin|chunk\s*size|overlap|tokens?|"
    r"percentage\s+points?|pp|samples?|records?|cost|salary|price|ratio|score)\b",
    re.IGNORECASE,
)
_SPELLED_NUMBERS_RE = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    r"thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million)\b",
    re.IGNORECASE,
)
_FILENAME_OR_ID_RE = re.compile(
    r"\b[\w-]+\.(?:md|txt|pdf)\b|\b[A-Z]{2,}[A-Z0-9_-]*_[A-Z0-9_-]+\b|\b[A-Z]{2,}-[A-Z0-9-]+\b"
)


def is_underspecified_comparison_or_calculation(
    query: str,
    decision: RoutingDecision,
) -> tuple[bool, str]:
    """Deterministically detect underspecified comparison/calculation routes before retrieval.

    Uses structured ``RoutingDecision`` fields plus general metric, operand, and target
    signals (never exact-string query matching). Returns ``(is_ambiguous, reason)``.
    """
    if decision.route not in (QueryRoute.HYBRID, QueryRoute.CALCULATION):
        return False, ""

    digits = re.findall(r"(?<![A-Za-z_])\d+(?:\.\d+)?", query)
    spelled = _SPELLED_NUMBERS_RE.findall(query)
    has_numeric_operands = (len(digits) + len(spelled)) >= 2

    if decision.route == QueryRoute.CALCULATION:
        if has_numeric_operands or re.search(r"\d\s*[+\-*/^]\s*\d", query):
            return False, ""
        return (
            True,
            "Please specify the exact numbers or expression you would like me to calculate.",
        )

    # HYBRID route: requires either an identified metric/quantity or identified targets/scope.
    has_metric = bool(extract_metric_identities(query)) or bool(
        _EXTRA_METRIC_TERMS_RE.search(query)
    )
    has_scope = bool(decision.document_scope)
    has_role_or_split = any(bool(qset) for qset in extract_qualifiers(query))
    has_explicit_target = has_scope or has_role_or_split or bool(_FILENAME_OR_ID_RE.search(query))

    if not has_metric and not has_explicit_target:
        return (
            True,
            "Your comparison or calculation request does not specify which metric, documents, "
            "or models to compare. Please clarify the target documents and metric.",
        )
    return False, ""


def _classify_rejection_codes(reasons: list[str]) -> list[str]:
    """Derive concise machine-readable rejection codes from deterministic validation messages."""
    codes: list[str] = []
    for r in reasons:
        low = r.lower()
        if "not present in current retrieval" in low:
            code = "CHUNK_NOT_IN_RETRIEVAL"
        elif "outside permitted document scope" in low:
            code = "OUTSIDE_PERMITTED_SCOPE"
        elif "no longer exists in duckdb" in low or "stored content changed" in low:
            code = "STALE_CHUNK"
        elif "not a verbatim substring" in low:
            code = "NON_VERBATIM_QUOTE"
        elif "non-numeric value" in low:
            code = "NON_NUMERIC_FACT"
        elif "unit mismatch" in low:
            code = "UNIT_MISMATCH"
        elif "metric mismatch" in low or "qualifier mismatch" in low:
            code = "METRIC_OR_QUALIFIER_MISMATCH"
        elif "ambiguous" in low:
            code = "AMBIGUOUS_ASSOCIATION"
        elif "unsupported numerical claim" in low:
            code = "UNSUPPORTED_ANSWER_NUMBER"
        elif "no citations provided" in low:
            code = "NO_CITATIONS"
        else:
            code = "EVIDENCE_REJECTED"
        if code not in codes:
            codes.append(code)
    return codes


def detect_fast_path(query: str) -> tuple[str, str] | None:
    """Detect unambiguous pure arithmetic or document inventory requests before LLM routing.

    Returns ``("arithmetic", expression)``, ``("inventory", "count"|"list")``, or ``None``.
    """
    stripped = query.strip()
    if not stripped:
        return None

    m_arith = _ARITHMETIC_FAST_RE.fullmatch(stripped)
    if m_arith:
        expr = m_arith.group(1).strip()
        if re.search(r"\d", expr) and re.search(r"[+\-*/]", expr):
            return ("arithmetic", expr)

    if _INVENTORY_COUNT_RE.fullmatch(stripped):
        return ("inventory", "count")

    if _INVENTORY_LIST_RE.fullmatch(stripped):
        return ("inventory", "list")

    return None


@dataclass
class ScopeResolution:
    """Result of deterministic application-controlled document scope policy."""

    effective_document_ids: list[str] | None
    status: str  # "ok" | "empty_app_scope" | "empty_model_scope" | "invalid_requested" | "empty_kb"
    warnings: list[str] = field(default_factory=list)
    unavailable_refs: list[str] = field(default_factory=list)


def _filter_docs_by_allowed(
    docs: list[DocumentMetadata],
    allowed_document_ids: list[str] | None,
) -> list[DocumentMetadata]:
    if allowed_document_ids is None:
        return docs
    allowed_set = {d.strip() for d in allowed_document_ids if d.strip()}
    return [d for d in docs if d.document_id in allowed_set]


def compute_effective_document_scope(
    store: Store,
    *,
    allowed_document_ids: list[str] | None,
    requested_scope: list[str] | None,
) -> ScopeResolution:
    """Deterministically compute effective document IDs respecting application policy.

    Contract:
    - ``None`` = all permitted documents.
    - ``[]`` = explicitly empty scope (NEVER converted to ``None``).
    - ``[refs]`` = specific document IDs or filenames intersected with ``allowed_document_ids``.
    """
    all_docs = store.list_documents()
    if not all_docs:
        return ScopeResolution(
            effective_document_ids=[],
            status="empty_kb",
            warnings=["Knowledge base contains no indexed documents."],
        )

    if allowed_document_ids is not None and len(allowed_document_ids) == 0:
        return ScopeResolution(
            effective_document_ids=[],
            status="empty_app_scope",
            warnings=["Application policy permits zero documents."],
        )

    permitted_docs = _filter_docs_by_allowed(all_docs, allowed_document_ids)
    permitted_ids = [d.document_id for d in permitted_docs]
    permitted_id_set = set(permitted_ids)
    by_id = {d.document_id: d.document_id for d in all_docs}
    by_name = {d.filename.lower(): d.document_id for d in all_docs}

    if allowed_document_ids is not None and not permitted_ids:
        return ScopeResolution(
            effective_document_ids=[],
            status="empty_app_scope",
            warnings=["None of the application-allowed document IDs exist in the store."],
        )

    if requested_scope is None:
        return ScopeResolution(
            effective_document_ids=permitted_ids if allowed_document_ids is not None else None,
            status="ok",
        )

    if len(requested_scope) == 0:
        return ScopeResolution(
            effective_document_ids=[],
            status="empty_model_scope",
            warnings=["Requested document_scope is explicitly empty."],
        )

    resolved: list[str] = []
    unavailable: list[str] = []
    warnings: list[str] = []

    for ref in requested_scope:
        cleaned = ref.strip()
        doc_id = by_id.get(cleaned) or by_name.get(cleaned.lower())
        if doc_id is None:
            unavailable.append(cleaned)
            warnings.append(f"Requested document '{cleaned}' is not in the knowledge base.")
            continue
        if allowed_document_ids is not None and doc_id not in permitted_id_set:
            unavailable.append(cleaned)
            warnings.append(f"Requested document '{cleaned}' is outside permitted scope.")
            continue
        if doc_id not in resolved:
            resolved.append(doc_id)

    if not resolved:
        return ScopeResolution(
            effective_document_ids=[],
            status="invalid_requested",
            warnings=warnings,
            unavailable_refs=unavailable,
        )

    return ScopeResolution(
        effective_document_ids=resolved,
        status="ok",
        warnings=warnings,
        unavailable_refs=unavailable,
    )


@dataclass
class RequestContext:
    """Per-request isolated execution state (never stored globally)."""

    run_id: str
    query: str
    allowed_document_ids: list[str] | None
    started_monotonic: float
    deadline_monotonic: float
    session_id: str | None = None
    managed_by_caller: bool = False
    tracker: ModelCallTracker = field(default_factory=ModelCallTracker)
    routing_decision: RoutingDecision | None = None
    effective_scope: list[str] | None = None
    scope_warnings: list[str] = field(default_factory=list)
    fast_path_kind: str | None = None
    fast_path_arg: str = ""
    steps_executed: list[str] = field(default_factory=list)
    agents_used: list[str] = field(default_factory=list)
    tools_used: list[ToolName] = field(default_factory=list)
    tool_records: list[ToolExecutionRecord] = field(default_factory=list)
    retrieval_attempts: int = 0
    retrieval_queries_seen: list[str] = field(default_factory=list)
    latest_retrieval: RetrievalResult | None = None
    retrieved_chunks_by_id: dict[str, RetrievedChunk] = field(default_factory=dict)
    tool_call_result_count: int = 0
    research_diagnostics: ResearchDiagnostics | None = None
    calculator_call_count: int = 0
    lookup_call_count: int = 0
    validated_citations: list[ValidatedCitation] = field(default_factory=list)
    grounded_calculation: GroundedCalculationResult | None = None
    rag_used: bool = False
    final_status: ResponseStatus = "answered"
    final_answer_body: str = ""
    clarification_message: str | None = None
    provider_error: ProviderExecutionError | None = None
    active_provider: LLMProvider | None = None
    failed_providers: list[str] = field(default_factory=list)
    policy: ExecutionPolicy = field(default_factory=ExecutionPolicy)
    guardrails: GuardrailTracker = field(default_factory=GuardrailTracker)
    deadline_expired: bool = False

    def record_agent(self, name: str) -> None:
        if name not in self.agents_used:
            self.agents_used.append(name)

    def record_tool(self, record: ToolExecutionRecord) -> None:
        self.tool_records.append(record)
        if record.tool_name not in self.tools_used:
            self.tools_used.append(record.tool_name)


# Server-side per-request context (never serialized into Agno SQLite or trusted from HTTP).
_ACTIVE_REQUEST_CTX: ContextVar[RequestContext | None] = ContextVar(
    "researchlens_active_request_ctx",
    default=None,
)


def _create_server_request_context(
    step_input: StepInput,
    *,
    default_allowed_document_ids: list[str] | None,
    timeout_seconds: float,
) -> RequestContext:
    """Create a fresh, server-owned RequestContext for direct AgentOS HTTP requests.

    Intentionally ignores any user-supplied ``additional_data`` fields (such as forged
    ``ctx``, ``allowed_document_ids``, ``validated_citations``, or counters).
    """
    wf_session = getattr(step_input, "workflow_session", None)
    sess_id = getattr(wf_session, "session_id", None) if wf_session is not None else None
    now = time.perf_counter()
    now_mono = time.monotonic()
    return RequestContext(
        run_id=f"run-{uuid.uuid4().hex[:12]}",
        query=step_input.get_input_as_string().strip(),
        allowed_document_ids=(
            list(default_allowed_document_ids) if default_allowed_document_ids is not None else None
        ),
        started_monotonic=now,
        deadline_monotonic=now_mono + max(0.1, float(timeout_seconds)),
        session_id=str(sess_id) if sess_id else None,
    )


def _get_ctx(
    step_input: StepInput,
    *,
    default_allowed_document_ids: list[str] | None = None,
    timeout_seconds: float = 60.0,
) -> RequestContext:
    ctx = _ACTIVE_REQUEST_CTX.get()
    if isinstance(ctx, RequestContext):
        return ctx
    fresh = _create_server_request_context(
        step_input,
        default_allowed_document_ids=default_allowed_document_ids,
        timeout_seconds=timeout_seconds,
    )
    _ACTIVE_REQUEST_CTX.set(fresh)
    return fresh


def build_workflow(
    store: Store,
    embedding_service: EmbeddingService,
    *,
    model_factory: ModelFactory | None = None,
    provider_model_factory: ProviderModelFactory | None = None,
    settings: Settings | None = None,
    db: Any | None = None,
    max_transient_retries: int = 2,
    sleep_fn: Callable[[float], None] = time.sleep,
    default_allowed_document_ids: list[str] | None = None,
    runs_log_path: Path | None = None,
    inference_budget: InferenceBudget | None = None,
    provider_budgets: dict[str, InferenceBudget] | None = None,
    execution_policy: ExecutionPolicy | None = None,
) -> Workflow:
    """Build the authoritative native Agno Workflow for ResearchLens AI."""
    cfg = settings or store.settings or get_settings()
    provider_order = cfg.effective_fallback_order()
    effective_policy = execution_policy or build_execution_policy(
        cfg,
        max_transient_retries=max_transient_retries,
    )
    dispatcher = ToolDispatcher(store, embedding_service)

    def _ctx(step_input: StepInput) -> RequestContext:
        ctx_obj = _get_ctx(
            step_input,
            default_allowed_document_ids=default_allowed_document_ids,
            timeout_seconds=float(effective_policy.overall_timeout_seconds),
        )
        ctx_obj.policy = effective_policy
        return ctx_obj

    def _run_step_with_provider(
        ctx: RequestContext,
        build_agent: Callable[[Model], Any],
        prompt: str | Callable[[Model], str],
        schema: type[Any],
    ) -> tuple[Any, Any]:
        """Execute an Agno agent with availability-only provider fallback and loop prevention."""
        ctx.guardrails.mark("during:timeout_and_budget_enforcement")
        if time.monotonic() >= ctx.deadline_monotonic:
            ctx.deadline_expired = True
            ctx.guardrails.reject("DEADLINE_EXCEEDED")
            err = ProviderExecutionError(
                "timeout",
                "Overall request deadline expired before model execution.",
            )
            ctx.tracker.provider_error_category = err.category
            raise err
        if model_factory is not None and provider_model_factory is None:
            tracked = instrument_model_for_tracking(
                model_factory(),
                ctx.tracker,
                budget=inference_budget,
                deadline_monotonic=ctx.deadline_monotonic,
                max_llm_calls=ctx.policy.maximum_llm_calls,
            )
            agent = build_agent(tracked)
            resolved_prompt = prompt(tracked) if callable(prompt) else prompt
            return run_agent_for_schema(
                agent,
                resolved_prompt,
                schema,
                ctx.tracker,
                max_repair_attempts=ctx.policy.maximum_repairs,
                max_transient_retries=ctx.policy.maximum_transient_retries,
                deadline_monotonic=ctx.deadline_monotonic,
                sleep_fn=sleep_fn,
                provider=ctx.tracker.provider or None,
            )

        if ctx.active_provider is None:
            ctx.active_provider = provider_order[0]

        candidates = [
            p for p in [ctx.active_provider, *provider_order] if p not in ctx.failed_providers
        ]
        dedup_candidates: list[LLMProvider] = []
        for p in candidates:
            if p not in dedup_candidates:
                dedup_candidates.append(p)

        for idx, prov in enumerate(dedup_candidates):
            is_fb = prov != provider_order[0]
            target_model_id = cfg.model_for_provider(prov, is_fallback=is_fb)
            prov_budget = (provider_budgets or {}).get(prov, inference_budget)
            t0 = time.perf_counter()
            try:
                if provider_model_factory is not None:
                    raw_model = provider_model_factory(prov, target_model_id, is_fb)
                else:
                    raw_model = create_llm_model(
                        cfg,
                        provider=prov,
                        model_id=target_model_id,
                        is_fallback=is_fb,
                    )
                tracked = instrument_model_for_tracking(
                    raw_model,
                    ctx.tracker,
                    budget=prov_budget,
                    provider=prov,
                    deadline_monotonic=ctx.deadline_monotonic,
                    max_llm_calls=ctx.policy.maximum_llm_calls,
                )
                agent = build_agent(tracked)
                resolved_prompt = prompt(tracked) if callable(prompt) else prompt
                result, run_out = run_agent_for_schema(
                    agent,
                    resolved_prompt,
                    schema,
                    ctx.tracker,
                    max_repair_attempts=ctx.policy.maximum_repairs,
                    max_transient_retries=ctx.policy.maximum_transient_retries,
                    deadline_monotonic=ctx.deadline_monotonic,
                    sleep_fn=sleep_fn,
                    provider=prov,
                )
                ctx.active_provider = prov
                ctx.tracker.provider = prov
                if ctx.tracker.fallback_events:
                    last_ev = ctx.tracker.fallback_events[-1]
                    last_ev["final_provider"] = prov
                    last_ev["final_model"] = ctx.tracker.reported_model or target_model_id
                return result, run_out
            except ProviderExecutionError as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                ctx.tracker.provider_error_category = exc.category
                if exc.category in FALLBACK_ELIGIBLE_CATEGORIES and idx + 1 < len(dedup_candidates):
                    if prov not in ctx.failed_providers:
                        ctx.failed_providers.append(prov)
                    next_prov = dedup_candidates[idx + 1]
                    next_model_id = cfg.model_for_provider(next_prov, is_fallback=True)
                    ctx.tracker.fallback_events.append(
                        {
                            "source_provider": prov,
                            "source_model": target_model_id,
                            "target_provider": next_prov,
                            "target_model": next_model_id,
                            "error_category": exc.category,
                            "http_calls_before_fallback": ctx.tracker.llm_call_count,
                            "latency_ms": elapsed_ms,
                            "final_provider": next_prov,
                            "final_model": next_model_id,
                        }
                    )
                    ctx.tracker.provider_fallback_used = True
                    ctx.guardrails.mark("during:availability_only_provider_fallback")
                    ctx.tracker.provider_error_category = None
                    ctx.active_provider = next_prov
                    continue
                raise

        raise ProviderExecutionError(
            "unknown_provider_error",
            "All configured LLM providers failed without a remaining fallback.",
        )

    # ------------------------------------------------------------------
    # STEP 1: Fast-path Calculator Step (0 LLM calls, 0 retrieval calls)
    # ------------------------------------------------------------------
    def calculator_executor(step_input: StepInput) -> StepOutput:
        ctx = _ctx(step_input)
        ctx.steps_executed.append("calculator_step")
        ctx.record_agent("CalculatorTool")
        expr = ctx.fast_path_arg or ctx.query
        t0 = time.perf_counter()
        try:
            calc_out = evaluate_expression(CalculatorInput(expression=expr))
        except Exception as exc:  # noqa: BLE001
            ctx.calculator_call_count += 1
            ctx.record_tool(
                ToolExecutionRecord(
                    tool_name="calculator",
                    success=False,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    summary=f"Invalid calculator input: {exc}",
                    error_code="INVALID_INPUT",
                )
            )
            ctx.final_status = "error"
            ctx.final_answer_body = f"Calculation rejected: {exc}"
            return StepOutput(content=ctx.final_answer_body)

        ctx.calculator_call_count += 1
        ctx.record_tool(
            ToolExecutionRecord(
                tool_name="calculator",
                success=calc_out.success,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                summary=(
                    f"{calc_out.expression} = {calc_out.formatted}"
                    if calc_out.success
                    else f"Failed ({calc_out.error_code}): {calc_out.error_message}"
                ),
                error_code=calc_out.error_code,
            )
        )
        if calc_out.success and calc_out.formatted is not None:
            ctx.final_status = "answered"
            ctx.final_answer_body = calc_out.formatted
        else:
            ctx.final_status = "error"
            ctx.final_answer_body = (
                f"Calculation failed ({calc_out.error_code}): {calc_out.error_message}"
            )
        return StepOutput(content=calc_out)

    # ------------------------------------------------------------------
    # STEP 2: Document Lookup Step (0 LLM calls, 0 retrieval, scope-safe)
    # ------------------------------------------------------------------
    def doc_lookup_executor(step_input: StepInput) -> StepOutput:
        ctx = _ctx(step_input)
        ctx.steps_executed.append("doc_lookup_step")
        ctx.record_agent("DocumentLookupTool")
        op = (
            ctx.fast_path_arg
            if ctx.fast_path_arg in ("count", "list", "details", "exists")
            else "list"
        )
        q_low = ctx.query.lower()
        if not ctx.fast_path_arg:
            if "how many" in q_low or "count" in q_low:
                op = "count"
            elif "detail" in q_low or "metadata" in q_low:
                op = "details"
            elif "exist" in q_low or "available" in q_low and "which" not in q_low:
                op = "list"

        t0 = time.perf_counter()
        raw_out = lookup_documents(store, DocumentLookupInput(operation="list"))
        req_scope = ctx.routing_decision.document_scope if ctx.routing_decision else None
        scope_res = compute_effective_document_scope(
            store,
            allowed_document_ids=ctx.allowed_document_ids,
            requested_scope=req_scope,
        )
        if scope_res.effective_document_ids is None:
            filtered_docs = list(raw_out.documents)
        else:
            eff_set = set(scope_res.effective_document_ids)
            filtered_docs = [d for d in raw_out.documents if d.document_id in eff_set]

        ctx.lookup_call_count += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ready_count = sum(1 for d in filtered_docs if d.ingestion_status == "indexed")
        awaiting_count = sum(
            1 for d in filtered_docs if d.ingestion_status == "awaiting_embeddings"
        )
        names = [d.filename for d in filtered_docs]

        ctx.record_tool(
            ToolExecutionRecord(
                tool_name="doc_lookup",
                success=True,
                latency_ms=elapsed_ms,
                summary=f"operation={op}, matched={len(filtered_docs)}, ready={ready_count}",
            )
        )

        if op == "count":
            ctx.final_answer_body = (
                f"{len(filtered_docs)} document(s) indexed "
                f"({ready_count} retrieval-ready, {awaiting_count} awaiting embeddings)."
            )
        elif op == "details" and filtered_docs:
            lines = [
                f"- {d.filename} (id={d.document_id[:12]}..., type={d.file_type}, "
                f"chunks={d.chunk_count}, status={d.ingestion_status})"
                for d in filtered_docs
            ]
            ctx.final_answer_body = "Document metadata:\n" + "\n".join(lines)
        elif names:
            ctx.final_answer_body = (
                f"{len(filtered_docs)} document(s) available: {', '.join(names)}."
            )
        else:
            ctx.final_answer_body = "0 documents available within the permitted scope."

        ctx.final_status = "answered"
        return StepOutput(
            content={"operation": op, "count": len(filtered_docs), "filenames": names}
        )

    # ------------------------------------------------------------------
    # STEP 3: Clarification Step (deterministic, 0 retrieval, 0 tools)
    # ------------------------------------------------------------------
    def clarification_executor(step_input: StepInput) -> StepOutput:
        ctx = _ctx(step_input)
        ctx.steps_executed.append("clarification_step")
        ctx.record_agent("CoordinatorAgent")
        ctx.final_status = "clarification_needed"
        ctx.final_answer_body = (
            ctx.clarification_message
            or "Please clarify which document, metric, or calculation you want me to analyze."
        )
        return StepOutput(content=ctx.final_answer_body)

    # ------------------------------------------------------------------
    # STEP 4: Research Step (Agno ResearchAgent + search_documents + Phase 4 validation)
    # ------------------------------------------------------------------
    def research_executor(step_input: StepInput) -> StepOutput:
        ctx = _ctx(step_input)
        ctx.steps_executed.append("research_step")
        ctx.record_agent("ResearchAgent")
        ctx.rag_used = True
        is_hybrid = bool(ctx.routing_decision and ctx.routing_decision.route == QueryRoute.HYBRID)

        def _execute_bounded_search(
            query: str,
            document_ids: list[str] | None = None,
            filenames: list[str] | None = None,
            top_k: int | None = None,
        ) -> dict[str, Any]:
            ctx.guardrails.mark("during:bounded_retrieval")
            ctx.guardrails.mark("during:tool_authorization_and_validation")
            route_now = ctx.routing_decision.route if ctx.routing_decision else QueryRoute.DOCUMENT
            _, auth_err_code, auth_err_msg = dispatcher.authorize(
                tool_name="search_documents",
                agent_name="ResearchAgent",
                route=route_now,
                tool_calls_used=len(ctx.tool_records),
                policy=ctx.policy,
                deadline_monotonic=ctx.deadline_monotonic,
            )
            if auth_err_code is not None:
                ctx.guardrails.reject(auth_err_code)
                if auth_err_code == "DEADLINE_EXCEEDED":
                    ctx.deadline_expired = True
                ctx.record_tool(
                    ToolExecutionRecord(
                        tool_name="search_documents",
                        success=False,
                        latency_ms=0.0,
                        summary=auth_err_msg or f"Rejected ({auth_err_code})",
                        error_code=auth_err_code,
                    )
                )
                return {
                    "status": "error",
                    "selected_chunks": [],
                    "warnings": [auth_err_msg or auth_err_code],
                }

            cleaned_q = query.strip()
            if ctx.retrieval_attempts >= ctx.policy.maximum_retrieval_attempts:
                err_msg = (
                    f"Retrieval attempt limit ({ctx.policy.maximum_retrieval_attempts}) reached; "
                    "no further searches permitted."
                )
                ctx.guardrails.reject("RETRIEVAL_LIMIT_EXCEEDED")
                ctx.record_tool(
                    ToolExecutionRecord(
                        tool_name="search_documents",
                        success=False,
                        latency_ms=0.0,
                        summary=err_msg,
                        error_code="RETRIEVAL_LIMIT_EXCEEDED",
                    )
                )
                return {
                    "status": "error",
                    "selected_chunks": [],
                    "warnings": [err_msg],
                }

            norm_q = cleaned_q.lower()
            if norm_q in ctx.retrieval_queries_seen and ctx.latest_retrieval is not None:
                return ctx.latest_retrieval.model_dump(mode="json")

            ctx.retrieval_attempts += 1
            ctx.retrieval_queries_seen.append(norm_q)
            t0 = time.perf_counter()
            req = SearchDocumentsInput(
                query=cleaned_q or ctx.query,
                document_ids=document_ids,
                filenames=filenames,
                top_k=top_k,
            )
            res = search_documents(
                store,
                embedding_service,
                req,
                allowed_document_ids=ctx.effective_scope,
                max_top_k=cfg.final_top_k,
                candidate_top_k=cfg.vector_top_k,
                keyword_top_k=cfg.keyword_top_k,
                retrieval_mode=cfg.retrieval_mode,
                rrf_k=cfg.rrf_k,
                allow_degraded_fallback=(cfg.retrieval_mode == "hybrid"),
                settings=cfg,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ctx.latest_retrieval = res
            ctx.tool_call_result_count += res.selected_count
            for ch in res.selected_chunks:
                ctx.retrieved_chunks_by_id.setdefault(ch.chunk_id, ch)
            ctx.record_tool(
                ToolExecutionRecord(
                    tool_name="search_documents",
                    success=res.status == "ok",
                    latency_ms=elapsed_ms,
                    summary=(
                        f"status={res.status}, mode={res.retrieval_mode}, "
                        f"selected={res.selected_count}, backend={res.embedding_model}"
                    ),
                    error_code=None if res.status == "ok" else res.status.upper(),
                )
            )
            return res.model_dump(mode="json")

        def search_documents_tool(
            query: str,
            document_ids: list[str] | None = None,
            filenames: list[str] | None = None,
            top_k: int | None = None,
        ) -> dict[str, Any]:
            """Search authorized knowledge-base documents using exact semantic cosine retrieval."""
            return _execute_bounded_search(
                query=query,
                document_ids=document_ids,
                filenames=filenames,
                top_k=top_k,
            )

        search_tool = Function.from_callable(search_documents_tool, name="search_documents")

        candidate_out: CandidateResearchOutput | None = None
        fallback_used = False

        def _preserve_timeout_evidence() -> None:
            """Preserve already-retrieved trusted chunks on timeout without claiming answered."""
            if not ctx.retrieved_chunks_by_id:
                return
            merged_chunks = list(ctx.retrieved_chunks_by_id.values())
            merged_res = (
                ctx.latest_retrieval.model_copy(
                    update={
                        "selected_chunks": merged_chunks,
                        "selected_count": len(merged_chunks),
                    }
                )
                if ctx.latest_retrieval is not None
                else None
            )
            if merged_res is None:
                return
            cands = [
                CandidateCitation(chunk_id=c.chunk_id, quote=c.text.strip()) for c in merged_chunks
            ]
            valid_cits, _ = validate_citations(
                cands,
                merged_res,
                store,
                allowed_document_ids=ctx.effective_scope,
            )
            if valid_cits:
                ctx.validated_citations = valid_cits

        def _build_diag(
            *,
            cand_out: CandidateResearchOutput | None,
            val: EvidenceValidationResult | None,
            abstention_branch: str | None,
            model_claimed_sufficient: bool | None = None,
            deterministic_evidence_sufficient: bool = False,
            model_sufficiency_overridden: bool = False,
            override_reason: str | None = None,
            fact_recovery_attempted: bool = False,
            fact_recovery_used: bool = False,
            recovered_fact_count: int = 0,
            fact_recovery_rejection_codes: list[str] | None = None,
            fact_recovery_reason: str | None = None,
        ) -> ResearchDiagnostics:
            exec_mode: Any = (
                "deterministic_fallback"
                if fallback_used
                else ("native_tool_calling" if ctx.retrieval_attempts > 0 else "none")
            )
            return ResearchDiagnostics(
                retrieval_candidate_count=len(ctx.retrieved_chunks_by_id),
                retrieved_chunk_ids=list(ctx.retrieved_chunks_by_id),
                tool_call_result_count=ctx.tool_call_result_count,
                execution_mode=exec_mode,
                candidate_output_present=cand_out is not None,
                candidate_sufficient_evidence=(
                    cand_out.sufficient_evidence if cand_out is not None else None
                ),
                model_claimed_sufficient=model_claimed_sufficient,
                deterministic_evidence_sufficient=deterministic_evidence_sufficient,
                model_sufficiency_overridden=model_sufficiency_overridden,
                override_reason=override_reason,
                citations_before_validation=len(cand_out.citations) if cand_out is not None else 0,
                citations_after_validation=len(val.valid_citations) if val is not None else 0,
                facts_before_validation=len(cand_out.facts) if cand_out is not None else 0,
                facts_after_validation=len(val.valid_facts) if val is not None else 0,
                evidence_rejection_codes=(
                    _classify_rejection_codes(val.rejected_reasons) if val is not None else []
                ),
                reformulation_count=max(0, ctx.retrieval_attempts - 1),
                abstention_branch=abstention_branch,
                deterministic_fact_recovery_attempted=fact_recovery_attempted,
                deterministic_fact_recovery_used=fact_recovery_used,
                recovered_fact_count=recovered_fact_count,
                fact_recovery_rejection_codes=list(fact_recovery_rejection_codes or []),
                fact_recovery_reason=fact_recovery_reason,
            )

        # Groq forbids combining response_format={"type":"json_object"} with tool calling.
        # Use the supported compatibility path: deterministic application-controlled retrieval
        # followed by one tool-free JSON-mode Research synthesis call.
        active_prov = ctx.active_provider or provider_order[0]
        use_deterministic_groq_path = (
            model_factory is None or provider_model_factory is not None
        ) and active_prov == "groq"

        if not use_deterministic_groq_path:
            try:
                prompt = build_research_prompt(
                    ctx.query,
                    is_hybrid=is_hybrid,
                    effective_scope=ctx.effective_scope,
                )
                candidate_out, _ = _run_step_with_provider(
                    ctx,
                    lambda m: create_research_agent(
                        m,
                        search_tool,
                        tool_call_limit=cfg.max_retrieval_attempts,
                    ),
                    prompt,
                    CandidateResearchOutput,
                )
            except ProviderExecutionError as exc:
                if exc.category == "unsupported_tool_calling":
                    # Free model lacks native tool calling -> deterministic retrieval fallback!
                    fallback_used = True
                    ctx.tracker.deterministic_fallback_used = True
                    ctx.tracker.provider_error_category = None
                else:
                    ctx.provider_error = exc
                    ctx.final_status = "error"
                    ctx.final_answer_body = (
                        f"Research step failed ({exc.category}): {exc.safe_message}"
                    )
                    if exc.category == "timeout":
                        _preserve_timeout_evidence()
                    ctx.research_diagnostics = _build_diag(
                        cand_out=None, val=None, abstention_branch="provider_error"
                    )
                    return StepOutput(
                        content=ctx.final_answer_body, success=False, error=exc.safe_message
                    )

        # Deterministic retrieval compatibility path (Groq) OR fallback when a native-tool model
        # answered without calling search_documents / lacked tool calling.
        if ctx.latest_retrieval is None:
            fallback_used = True
            ctx.tracker.deterministic_fallback_used = True
            _execute_bounded_search(ctx.query)
            if ctx.deadline_expired:
                timeout_err = ProviderExecutionError(
                    "timeout",
                    "Overall request deadline expired before retrieval could execute.",
                )
                ctx.provider_error = timeout_err
                ctx.tracker.provider_error_category = timeout_err.category
                ctx.final_status = "error"
                ctx.final_answer_body = (
                    f"Retrieval timed out ({timeout_err.category}): {timeout_err.safe_message}"
                )
                _preserve_timeout_evidence()
                ctx.research_diagnostics = _build_diag(
                    cand_out=None, val=None, abstention_branch="provider_error"
                )
                return StepOutput(
                    content=ctx.final_answer_body,
                    success=False,
                    error=timeout_err.safe_message,
                )
            if ctx.latest_retrieval is not None and ctx.latest_retrieval.selected_chunks:
                retrieved_for_synthesis = ctx.latest_retrieval
                try:
                    candidate_out, _ = _run_step_with_provider(
                        ctx,
                        create_research_synthesis_agent,
                        lambda m: build_research_fallback_prompt(
                            ctx.query,
                            retrieved_for_synthesis,
                            is_hybrid=is_hybrid,
                            use_json_mode=is_groq_model(m),
                        ),
                        CandidateResearchOutput,
                    )
                except ProviderExecutionError as exc:
                    ctx.provider_error = exc
                    ctx.final_status = "error"
                    ctx.final_answer_body = (
                        f"Research synthesis failed ({exc.category}): {exc.safe_message}"
                    )
                    if exc.category == "timeout":
                        _preserve_timeout_evidence()
                    ctx.research_diagnostics = _build_diag(
                        cand_out=None, val=None, abstention_branch="provider_error"
                    )
                    return StepOutput(
                        content=ctx.final_answer_body, success=False, error=exc.safe_message
                    )

        # Merge all trusted chunks retrieved across bounded searches in this request so a
        # second search (e.g. separate baseline/proposed lookups) never erases search #1.
        if ctx.latest_retrieval is not None and ctx.retrieved_chunks_by_id:
            merged_selected = list(ctx.retrieved_chunks_by_id.values())
            retrieval = ctx.latest_retrieval.model_copy(
                update={
                    "selected_chunks": merged_selected,
                    "selected_count": len(merged_selected),
                }
            )
        else:
            retrieval = ctx.latest_retrieval or RetrievalResult(
                query=ctx.query,
                status="no_candidates",
                embedding_model=embedding_service.get_model_identity().storage_model_id,
                is_fixture_backend=embedding_service.get_model_identity().is_fixture,
            )

        # Phase 4 deterministic validation of candidate citations and extracted numerical facts.
        abstention_branch: str | None = None
        model_claimed_sufficient: bool | None = None
        deterministic_evidence_sufficient = False
        model_sufficiency_overridden = False
        override_reason: str | None = None
        fact_recovery_attempted = False
        fact_recovery_used = False
        recovered_fact_count = 0
        fact_recovery_rejection_codes: list[str] = []
        fact_recovery_reason: str | None = None
        if candidate_out is None or not retrieval.selected_chunks:
            abstention_branch = "no_retrieved_chunks"
            validation = EvidenceValidationResult(
                status="insufficient_evidence",
                missing_requirements=["No relevant passages were retrieved from authorized docs."],
            )
            research_res = ResearchResult(
                query=ctx.query,
                sufficient_evidence=False,
                answer="Insufficient evidence in the authorized documents.",
                retrieved_chunks=[],
                extracted_facts=[],
                citations=[],
                abstention_reason="No relevant passages were retrieved from authorized docs.",
                missing_information=validation.missing_requirements,
            )
        else:
            # Separate numeric facts (for Phase 4 numerical validation) from non-numeric string
            # facts so a non-numeric string fact never discards valid verbatim citations.
            cit_quote_by_chunk: dict[str, str] = {}
            for cand_cit in candidate_out.citations:
                cit_quote_by_chunk.setdefault(cand_cit.chunk_id, cand_cit.quote.strip())

            numeric_facts: list[ExtractedFact] = []
            non_numeric_facts: list[ExtractedFact] = []
            for fact in candidate_out.facts:
                if _parse_decimal(fact.value) is not None:
                    if fact.quote is None and fact.source_chunk in cit_quote_by_chunk:
                        numeric_facts.append(
                            fact.model_copy(update={"quote": cit_quote_by_chunk[fact.source_chunk]})
                        )
                    else:
                        numeric_facts.append(fact)
                else:
                    non_numeric_facts.append(fact)

            if numeric_facts:
                validation = validate_extracted_facts(
                    numeric_facts,
                    retrieval,
                    store,
                    allowed_document_ids=ctx.effective_scope,
                )
                # On hybrid queries, also validate candidate_out.citations so an invalid or
                # tampered citation cannot be silently ignored by deterministic readiness.
                if candidate_out.citations and is_hybrid:
                    _, hybrid_cit_rej = validate_citations(
                        candidate_out.citations,
                        retrieval,
                        store,
                        allowed_document_ids=ctx.effective_scope,
                    )
                    if hybrid_cit_rej:
                        validation = validation.model_copy(
                            update={
                                "status": (
                                    "partial" if validation.valid_citations else "invalid_evidence"
                                ),
                                "rejected_reasons": [
                                    *validation.rejected_reasons,
                                    *hybrid_cit_rej,
                                ],
                            }
                        )
                # Preserve any additional valid verbatim citations not already covered by facts.
                if candidate_out.citations and not is_hybrid:
                    extra_cits, _ = validate_citations(
                        candidate_out.citations,
                        retrieval,
                        store,
                        allowed_document_ids=ctx.effective_scope,
                    )
                    existing_pairs = {(c.chunk_id, c.quote) for c in validation.valid_citations}
                    merged_cits = list(validation.valid_citations)
                    for ec in extra_cits:
                        if (ec.chunk_id, ec.quote) not in existing_pairs:
                            merged_cits.append(ec)
                            existing_pairs.add((ec.chunk_id, ec.quote))
                    if len(merged_cits) > len(validation.valid_citations):
                        relabeled = [
                            c.model_copy(update={"label": f"[C{i}]"})
                            for i, c in enumerate(merged_cits, start=1)
                        ]
                        validation = validation.model_copy(update={"valid_citations": relabeled})
            elif candidate_out.citations:
                valid_cits, rej = validate_citations(
                    candidate_out.citations,
                    retrieval,
                    store,
                    allowed_document_ids=ctx.effective_scope,
                )
                validation = EvidenceValidationResult(
                    status="supported"
                    if valid_cits and not rej
                    else ("partial" if valid_cits else "invalid_evidence"),
                    valid_citations=valid_cits,
                    valid_facts=[],
                    rejected_reasons=rej,
                )
            elif non_numeric_facts:
                # Model emitted only non-numeric facts without citations: still reject cleanly.
                validation = validate_extracted_facts(
                    non_numeric_facts,
                    retrieval,
                    store,
                    allowed_document_ids=ctx.effective_scope,
                )
            else:
                validation = EvidenceValidationResult(
                    status="insufficient_evidence",
                    missing_requirements=candidate_out.missing_information
                    or ["No supporting citations provided."],
                    conflicts=candidate_out.conflicts,
                )

            # Strict deterministic numerical-fact recovery for hybrid queries when the model
            # omitted structured facts despite returning already-validated citations.
            # Recovered facts are untrusted candidates that MUST re-enter Phase 4 validation.
            if (
                is_hybrid
                and validation.valid_citations
                and not validation.rejected_reasons
                and len(validation.valid_facts) < 2
            ):
                req_op = infer_required_operation_from_query(ctx.query)
                fact_recovery_attempted = True
                recovery = recover_numerical_facts_from_validated_citations(
                    ctx.query,
                    validation.valid_citations,
                    required_operation=req_op,
                )
                fact_recovery_rejection_codes = list(recovery.rejection_codes)
                fact_recovery_reason = recovery.recovery_reason
                if recovery.status == "recovered" and len(recovery.recovered_facts) >= 2:
                    reval = validate_extracted_facts(
                        recovery.recovered_facts,
                        retrieval,
                        store,
                        allowed_document_ids=ctx.effective_scope,
                    )
                    if (
                        reval.status == "supported"
                        and len(reval.valid_facts) >= 2
                        and not reval.rejected_reasons
                    ):
                        validation = reval
                        fact_recovery_used = True
                        recovered_fact_count = len(reval.valid_facts)
                        ctx.guardrails.mark("during:deterministic_fact_recovery")
                    else:
                        for code in _classify_rejection_codes(reval.rejected_reasons):
                            if code not in fact_recovery_rejection_codes:
                                fact_recovery_rejection_codes.append(code)
                        if not fact_recovery_rejection_codes:
                            fact_recovery_rejection_codes.append("REVALIDATION_FAILED")
                        fact_recovery_reason = (
                            "Recovered facts failed Phase 4 trust-boundary revalidation."
                        )

            # Trust-boundary policy:
            # - candidate_out.sufficient_evidence is advisory only.
            # - For hybrid requests, deterministic readiness from Phase 4 validation governs
            #   handoff to GeneralAgent + grounded calculator so a conservative model Boolean
            #   cannot veto complete, validated operands and citations.
            # - Non-hybrid document answers remain conservative and never override false.
            model_claimed_sufficient = bool(candidate_out.sufficient_evidence)
            if is_hybrid:
                cited_chunk_ids = {vc.chunk_id for vc in validation.valid_citations}
                operands_cited = len(validation.valid_facts) >= 2 and all(
                    f.source_chunk in cited_chunk_ids for f in validation.valid_facts
                )
                deterministic_evidence_sufficient = (
                    validation.status == "supported"
                    and operands_cited
                    and not validation.rejected_reasons
                    and not validation.missing_requirements
                )
                model_sufficiency_overridden = (
                    deterministic_evidence_sufficient and not model_claimed_sufficient
                )
                override_reason = (
                    "hybrid_required_operands_validated" if model_sufficiency_overridden else None
                )
                sufficient = deterministic_evidence_sufficient
            else:
                deterministic_evidence_sufficient = validation.status in (
                    "supported",
                    "partial",
                ) and bool(validation.valid_citations)
                model_sufficiency_overridden = False
                override_reason = None
                sufficient = model_claimed_sufficient and deterministic_evidence_sufficient

            answer_grounded = True
            answer_violations: list[str] = []
            if sufficient and not model_sufficiency_overridden:
                answer_grounded, answer_violations = verify_answer_numerical_grounding(
                    candidate_out.answer,
                    validation.valid_citations,
                    validation.valid_facts,
                )

            if not sufficient:
                if not model_claimed_sufficient and not validation.rejected_reasons:
                    abstention_branch = "model_claimed_insufficient"
                elif (
                    is_hybrid
                    and not validation.rejected_reasons
                    and len(validation.valid_facts) < 2
                ):
                    abstention_branch = "hybrid_insufficient_facts"
                elif numeric_facts and (
                    not validation.valid_facts or (is_hybrid and len(validation.valid_facts) < 2)
                ):
                    abstention_branch = "fact_validation_failed"
                else:
                    abstention_branch = "citation_validation_failed"
                answer_text = "Insufficient verified evidence in the authorized documents."
            elif model_sufficiency_overridden:
                # Never reuse a model answer claiming evidence is missing when overriding
                # hybrid sufficiency from deterministic validation.
                answer_text = build_verified_evidence_answer(
                    validation.valid_citations,
                    partial_omission_note=False,
                )
            elif validation.status == "partial" or not answer_grounded:
                # Replace unverified/partial draft with strictly trusted verbatim evidence.
                answer_text = build_verified_evidence_answer(
                    validation.valid_citations,
                    partial_omission_note=True,
                )
                if answer_violations:
                    validation = validation.model_copy(
                        update={
                            "rejected_reasons": [
                                *validation.rejected_reasons,
                                *answer_violations,
                            ]
                        }
                    )
            else:
                answer_text = candidate_out.answer

            research_res = ResearchResult(
                query=ctx.query,
                sufficient_evidence=sufficient,
                answer=answer_text,
                retrieved_chunks=[
                    c
                    for c in retrieval.selected_chunks
                    if c.chunk_id in {vc.chunk_id for vc in validation.valid_citations}
                ],
                extracted_facts=validation.valid_facts,
                citations=[vc.chunk_id for vc in validation.valid_citations],
                abstention_reason=(
                    None
                    if sufficient
                    else "Insufficient verified evidence in the authorized documents."
                ),
                missing_information=validation.missing_requirements,
                conflicts=validation.conflicts,
            )

        ctx.validated_citations = validation.valid_citations
        ctx.research_diagnostics = _build_diag(
            cand_out=candidate_out,
            val=validation,
            abstention_branch=abstention_branch,
            model_claimed_sufficient=model_claimed_sufficient,
            deterministic_evidence_sufficient=deterministic_evidence_sufficient,
            model_sufficiency_overridden=model_sufficiency_overridden,
            override_reason=override_reason,
            fact_recovery_attempted=fact_recovery_attempted,
            fact_recovery_used=fact_recovery_used,
            recovered_fact_count=recovered_fact_count,
            fact_recovery_rejection_codes=fact_recovery_rejection_codes,
            fact_recovery_reason=fact_recovery_reason,
        )
        ctx.final_status = (
            "answered" if research_res.sufficient_evidence else "insufficient_evidence"
        )
        ctx.final_answer_body = research_res.answer

        handoff = ResearchHandoff(
            query=ctx.query,
            research_result=research_res,
            validation_result=validation,
            retrieval_result=retrieval,
            allowed_document_ids=ctx.effective_scope,
            fallback_used=fallback_used,
            warnings=ctx.scope_warnings,
        )
        return StepOutput(content=handoff)

    # ------------------------------------------------------------------
    # STEP 5: General Step (General / Calculation / Hybrid Stage 2)
    # ------------------------------------------------------------------
    def general_executor(step_input: StepInput) -> StepOutput:
        ctx = _ctx(step_input)
        ctx.steps_executed.append("general_step")
        route = ctx.routing_decision.route if ctx.routing_decision else QueryRoute.GENERAL

        # ---- HYBRID STAGE 2: consume structured ResearchHandoff from previous step ----
        if route == QueryRoute.HYBRID:
            prev = step_input.previous_step_content
            if not isinstance(prev, ResearchHandoff):
                ctx.final_status = "insufficient_evidence"
                ctx.final_answer_body = (
                    "Hybrid calculation aborted: missing structured research handoff."
                )
                return StepOutput(content=ctx.final_answer_body)

            # If research failed or has < 2 validated facts, skip unnecessary General LLM call!
            valid_facts = prev.validation_result.valid_facts
            if ctx.provider_error is not None:
                return StepOutput(content=ctx.final_answer_body, success=False)
            if not prev.research_result.sufficient_evidence or len(valid_facts) < 2:
                ctx.validated_citations = prev.validation_result.valid_citations
                ctx.final_status = "insufficient_evidence"
                if (
                    ctx.research_diagnostics is not None
                    and not ctx.research_diagnostics.abstention_branch
                ):
                    ctx.research_diagnostics = ctx.research_diagnostics.model_copy(
                        update={"abstention_branch": "hybrid_insufficient_facts"}
                    )
                if len(valid_facts) == 1:
                    f0 = valid_facts[0]
                    missing_hint = (
                        f" ({'; '.join(prev.research_result.missing_information)})"
                        if prev.research_result.missing_information
                        else ""
                    )
                    ctx.final_answer_body = (
                        f"I found '{f0.name}' ({f0.value}{f0.unit}), but another required "
                        f"numerical operand was unavailable{missing_hint}. I cannot calculate "
                        "the requested result from the available evidence."
                    )
                else:
                    ctx.final_answer_body = (
                        prev.research_result.answer
                        or "Insufficient verified evidence to perform the requested calculation."
                    )
                return StepOutput(content=ctx.final_answer_body)

            ctx.record_agent("GeneralAgent")
            try:
                # Hybrid GeneralAgent has NO raw calculator tool so it cannot bypass Phase 4
                # grounded provenance; it selects an approved CalculationPlan only.
                plan_prompt = build_hybrid_plan_prompt(ctx.query, valid_facts)
                decision, _ = _run_step_with_provider(
                    ctx,
                    lambda m: create_general_agent(m, tools=[]),
                    plan_prompt,
                    HybridCalculationDecision,
                )
            except ProviderExecutionError as exc:
                ctx.provider_error = exc
                ctx.final_status = "error"
                ctx.final_answer_body = (
                    f"Hybrid calculation planning failed ({exc.category}): {exc.safe_message}"
                )
                return StepOutput(
                    content=ctx.final_answer_body, success=False, error=exc.safe_message
                )

            if (
                not decision.can_calculate
                or decision.operation is None
                or not decision.operand_names
            ):
                ctx.validated_citations = prev.validation_result.valid_citations
                ctx.final_status = "insufficient_evidence"
                if ctx.research_diagnostics is not None:
                    ctx.research_diagnostics = ctx.research_diagnostics.model_copy(
                        update={"abstention_branch": "hybrid_planner_abstained"}
                    )
                # Never leak unverified numbers from model explanation into FinalResponse
                exp_ok, _ = verify_answer_numerical_grounding(
                    decision.explanation,
                    prev.validation_result.valid_citations,
                    prev.validation_result.valid_facts,
                )
                ctx.final_answer_body = (
                    decision.explanation
                    if exp_ok
                    else "Insufficient verified evidence to execute the requested calculation."
                )
                return StepOutput(content=decision)

            t0 = time.perf_counter()
            plan = CalculationPlan(
                operation=decision.operation,
                operand_names=decision.operand_names,
                precision=decision.precision,
            )
            grounded = validate_and_execute_grounded_calculation(
                plan,
                valid_facts,
                prev.retrieval_result,
                store,
                allowed_document_ids=prev.allowed_document_ids,
                query=ctx.query,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ctx.calculator_call_count += 1
            ctx.record_tool(
                ToolExecutionRecord(
                    tool_name="calculator",
                    success=grounded.status == "supported",
                    latency_ms=elapsed_ms,
                    summary=(
                        f"{grounded.operation}: {grounded.formatted} {grounded.result_unit}".strip()
                        if grounded.status == "supported"
                        else f"Rejected ({grounded.error_code}): {grounded.explanation}"
                    ),
                    error_code=grounded.error_code,
                )
            )
            ctx.grounded_calculation = grounded
            ctx.validated_citations = grounded.citations
            if grounded.status == "supported":
                ctx.final_status = "answered"
                ctx.final_answer_body = grounded.explanation
            else:
                ctx.final_status = "insufficient_evidence"
                ctx.final_answer_body = grounded.explanation
                if ctx.research_diagnostics is not None:
                    ctx.research_diagnostics = ctx.research_diagnostics.model_copy(
                        update={"abstention_branch": "hybrid_calculation_rejected"}
                    )
            return StepOutput(content=grounded)

        # ---- GENERAL or NATURAL-LANGUAGE CALCULATION ----
        ctx.record_agent("GeneralAgent")
        allow_calc = route == QueryRoute.CALCULATION
        calc_tool_results: list[dict[str, Any]] = []

        def tracked_calculator(expression: str, precision: int | None = None) -> dict[str, Any]:
            """Evaluate a restricted arithmetic expression deterministically."""
            t0 = time.perf_counter()
            payload = make_calculator_tool()(expression, precision=precision)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ctx.calculator_call_count += 1
            calc_tool_results.append(payload)
            ctx.record_tool(
                ToolExecutionRecord(
                    tool_name="calculator",
                    success=bool(payload.get("success")),
                    latency_ms=elapsed_ms,
                    summary=(
                        f"{payload.get('expression')} = {payload.get('formatted')}"
                        if payload.get("success")
                        else f"Failed ({payload.get('error_code')}): {payload.get('error_message')}"
                    ),
                    error_code=payload.get("error_code"),
                )
            )
            return payload

        try:
            prompt = build_general_prompt(ctx.query, allow_calculator=allow_calc)
            gen_out, _ = _run_step_with_provider(
                ctx,
                lambda m: create_general_agent(
                    m,
                    tools=[tracked_calculator] if allow_calc else [],
                    tool_call_limit=2,
                ),
                prompt,
                GeneralAnswerOutput,
            )
        except ProviderExecutionError as exc:
            ctx.provider_error = exc
            ctx.final_status = "error"
            ctx.final_answer_body = f"General step failed ({exc.category}): {exc.safe_message}"
            return StepOutput(content=ctx.final_answer_body, success=False, error=exc.safe_message)

        # On calculation route, NEVER trust raw model arithmetic: use the trusted calculator
        # result (or deterministically evaluate gen_out.calculation_expression as fallback).
        if allow_calc:
            if not calc_tool_results and gen_out.calculation_expression:
                ctx.tracker.deterministic_fallback_used = True
                tracked_calculator(gen_out.calculation_expression)
            if calc_tool_results:
                last_calc = calc_tool_results[-1]
                if last_calc.get("success"):
                    ctx.final_status = "answered"
                    ctx.final_answer_body = str(last_calc["formatted"])
                else:
                    ctx.final_status = "error"
                    ctx.final_answer_body = (
                        f"Calculation failed ({last_calc.get('error_code')}): "
                        f"{last_calc.get('error_message')}"
                    )
            else:
                ctx.final_status = "error"
                ctx.final_answer_body = (
                    "Calculation could not be verified through the restricted calculator tool."
                )
        else:
            ctx.final_status = "answered"
            ctx.final_answer_body = gen_out.answer

        return StepOutput(content=gen_out)

    # ------------------------------------------------------------------
    # STEP 6: Shared Deterministic Finalize & Response Assembly Step
    # ------------------------------------------------------------------
    def finalize_executor(step_input: StepInput) -> StepOutput:
        ctx = _ctx(step_input)
        try:
            ctx.steps_executed.append("finalize_step")
            elapsed_ms = (time.perf_counter() - ctx.started_monotonic) * 1000.0
            route = ctx.routing_decision.route if ctx.routing_decision else QueryRoute.CLARIFICATION
            agents_used = ctx.agents_used or ["CoordinatorAgent"]
            agent_label = " -> ".join(agents_used)
            if ctx.retrieval_attempts > 0 and ctx.latest_retrieval is not None:
                retrieval_path: RetrievalPath = ctx.latest_retrieval.retrieval_mode
            elif ctx.retrieval_attempts > 0:
                retrieval_path = cfg.retrieval_mode
            else:
                retrieval_path = "none"

            ctx.guardrails.mark("post:pydantic_output_validation")
            if ctx.rag_used:
                ctx.guardrails.mark("post:citation_and_verbatim_quote_validation")
                ctx.guardrails.mark("post:mandatory_evidence_section")
            if ctx.grounded_calculation is not None:
                ctx.guardrails.mark("post:grounded_calculation_provenance")
                ctx.guardrails.mark("post:semantic_comparison_direction")
            if ctx.final_status in ("insufficient_evidence", "clarification_needed"):
                ctx.guardrails.mark("post:evidence_aware_abstention")
            if ctx.provider_error is not None and ctx.provider_error.category == "timeout":
                ctx.deadline_expired = True

            safe_answer_body = sanitize_output_text(
                ctx.final_answer_body or "Unable to produce a response.",
                ctx.guardrails,
            )

            metrics = ExecutionMetrics(
                run_id=ctx.run_id,
                route=route.value,
                detected_purpose=(
                    ctx.routing_decision.purpose if ctx.routing_decision is not None else ""
                ),
                steps_executed=list(ctx.steps_executed),
                llm_call_count=ctx.tracker.llm_call_count,
                retrieval_count=ctx.retrieval_attempts,
                calculator_call_count=ctx.calculator_call_count,
                lookup_call_count=ctx.lookup_call_count,
                repair_count=ctx.tracker.repair_count,
                provider_retry_count=ctx.tracker.provider_retry_count,
                latency_ms=round(elapsed_ms, 2),
                provider=ctx.tracker.provider,
                requested_model=ctx.tracker.requested_model,
                model_id=ctx.tracker.reported_model,
                retrieval_path=retrieval_path,
                native_tool_calling_used=ctx.tracker.native_tool_calling_used,
                deterministic_fallback_used=ctx.tracker.deterministic_fallback_used,
                provider_fallback_used=ctx.tracker.provider_fallback_used,
                fallback_events=[
                    ProviderFallbackEvent.model_validate(ev) for ev in ctx.tracker.fallback_events
                ],
                provider_http_calls=dict(ctx.tracker.provider_http_calls),
                provider_error_category=ctx.tracker.provider_error_category,
                execution_policy=ctx.policy,
                budget_used={
                    "llm_calls": ctx.tracker.llm_call_count,
                    "retrieval_attempts": ctx.retrieval_attempts,
                    "tool_calls": len(ctx.tool_records),
                    "repairs": ctx.tracker.repair_count,
                    "transient_retries": ctx.tracker.provider_retry_count,
                },
                deadline_status=(
                    "timeout"
                    if (ctx.deadline_expired or ctx.tracker.provider_error_category == "timeout")
                    else "ok"
                ),
                authorized_tools=authorized_tools_for_route(route),
                tool_records=list(ctx.tool_records),
                guardrails_executed=list(ctx.guardrails.executed),
                guardrail_rejection_codes=list(ctx.guardrails.rejection_codes),
                research_diagnostics=ctx.research_diagnostics,
            )

            status = "error" if ctx.provider_error is not None else ctx.final_status
            final_resp = assemble_final_response(
                query=ctx.query,
                route=route,
                agent=agent_label,
                agents_used=agents_used,
                answer_body=safe_answer_body,
                tools_used=list(ctx.tools_used),
                execution_metrics=metrics,
                rag_used=ctx.rag_used,
                citations=ctx.validated_citations if ctx.rag_used else [],
                calculation=ctx.grounded_calculation,
                status=status,
            )
            if runs_log_path is not None:
                record_run_metrics(final_resp, session_id=ctx.session_id, log_path=runs_log_path)
            return StepOutput(content=final_resp)
        finally:
            # Always clear active context after finalize_step so direct AgentOS HTTP calls
            # never leak state across sequential requests on the same worker thread.
            _ACTIVE_REQUEST_CTX.set(None)

    # Register native Agno Steps (max_retries=0 so step retries never multiply provider calls)
    calc_step = Step(name="calculator_step", executor=calculator_executor, max_retries=0)
    doc_lookup_step = Step(name="doc_lookup_step", executor=doc_lookup_executor, max_retries=0)
    research_step = Step(name="research_step", executor=research_executor, max_retries=0)
    general_step = Step(name="general_step", executor=general_executor, max_retries=0)
    clarification_step = Step(
        name="clarification_step", executor=clarification_executor, max_retries=0
    )
    finalize_step = Step(name="finalize_step", executor=finalize_executor, max_retries=0)

    # ------------------------------------------------------------------
    # NATIVE AGNO ROUTER SELECTOR
    # ------------------------------------------------------------------
    def router_selector(step_input: StepInput) -> Step | list[Step]:
        # On direct AgentOS HTTP requests (managed_by_caller=False), ALWAYS allocate a fresh
        # server-owned RequestContext at router entry so a prior crashed/aborted request on the
        # same worker thread can never leak stale state into the next request.
        existing = _ACTIVE_REQUEST_CTX.get()
        if existing is None or not existing.managed_by_caller:
            fresh = _create_server_request_context(
                step_input,
                default_allowed_document_ids=default_allowed_document_ids,
                timeout_seconds=float(effective_policy.overall_timeout_seconds),
            )
            fresh.policy = effective_policy
            _ACTIVE_REQUEST_CTX.set(fresh)
            ctx = fresh
        else:
            existing.policy = effective_policy
            ctx = existing

        # Layer 4 pre-execution guardrails
        _, q_err = validate_pre_execution_query(ctx.query, ctx.guardrails)
        if q_err is not None:
            ctx.routing_decision = RoutingDecision(
                route=QueryRoute.CLARIFICATION,
                requires_retrieval=False,
                required_tools=[],
                document_scope=None,
                routing_reason=q_err,
            )
            ctx.final_status = "clarification_needed"
            ctx.clarification_message = q_err
            ctx.final_answer_body = q_err
            return clarification_step

        validate_pre_execution_provider_policy(cfg, ctx.guardrails)
        ctx.guardrails.mark("pre:document_scope_authorization")
        ctx.guardrails.mark("pre:prompt_injection_isolation")

        # 1. Deterministic fast paths (0 LLM calls, 0 retrieval calls)
        fast = detect_fast_path(ctx.query)
        if fast is not None:
            ctx.guardrails.mark("pre:route_tool_permission_validation")
            ctx.guardrails.mark("during:restricted_ast_calculator")
            kind, arg = fast
            ctx.fast_path_kind = kind
            ctx.fast_path_arg = arg
            if kind == "arithmetic":
                ctx.routing_decision = RoutingDecision(
                    route=QueryRoute.CALCULATION,
                    requires_retrieval=False,
                    required_tools=["calculator"],
                    document_scope=None,
                    routing_reason="Deterministic pure-arithmetic fast path.",
                )
                return calc_step
            ctx.routing_decision = RoutingDecision(
                route=QueryRoute.DOCUMENT_LOOKUP,
                requires_retrieval=False,
                required_tools=["doc_lookup"],
                document_scope=None,
                routing_reason="Deterministic document-inventory fast path.",
            )
            return doc_lookup_step

        # 2. Natural-language intent classification via Agno CoordinatorAgent
        visible_docs = _filter_docs_by_allowed(store.list_documents(), ctx.allowed_document_ids)
        try:
            coord_prompt = build_coordinator_prompt(
                ctx.query, visible_docs, ctx.allowed_document_ids
            )
            decision, _ = _run_step_with_provider(
                ctx,
                create_coordinator_agent,
                coord_prompt,
                RoutingDecision,
            )
        except ProviderExecutionError as exc:
            ctx.provider_error = exc
            ctx.tracker.provider_error_category = exc.category
            ctx.routing_decision = RoutingDecision(
                route=QueryRoute.CLARIFICATION,
                requires_retrieval=False,
                required_tools=[],
                document_scope=None,
                routing_reason=f"Provider failure during routing ({exc.category}).",
            )
            ctx.final_status = "error"
            ctx.clarification_message = f"Routing failed ({exc.category}): {exc.safe_message}"
            ctx.final_answer_body = ctx.clarification_message
            return clarification_step

        ctx.routing_decision = decision
        ctx.guardrails.mark("pre:route_tool_permission_validation")

        # 2b. General deterministic clarification guard for underspecified comparisons/calculations
        is_ambig, ambig_msg = is_underspecified_comparison_or_calculation(ctx.query, decision)
        if is_ambig:
            ctx.guardrails.reject("UNDERSPECIFIED_COMPARISON")
            ctx.routing_decision = RoutingDecision(
                route=QueryRoute.CLARIFICATION,
                requires_retrieval=False,
                required_tools=[],
                document_scope=None,
                routing_reason=(
                    f"Deterministic clarification guard: {decision.route.value} route lacked "
                    "specified metric, operands, or comparison targets."
                ),
            )
            ctx.clarification_message = ambig_msg
            return clarification_step

        # 3. Deterministic document scope policy for retrieval-dependent routes
        if decision.route in (QueryRoute.DOCUMENT, QueryRoute.HYBRID):
            scope_res = compute_effective_document_scope(
                store,
                allowed_document_ids=ctx.allowed_document_ids,
                requested_scope=decision.document_scope,
            )
            ctx.effective_scope = scope_res.effective_document_ids
            ctx.scope_warnings = scope_res.warnings

            if scope_res.status == "empty_kb":
                ctx.clarification_message = (
                    "No documents are currently indexed in the knowledge base. "
                    "Please ingest documents before asking document-grounded questions."
                )
                return clarification_step
            if scope_res.status in ("empty_app_scope", "empty_model_scope", "invalid_requested"):
                refs = ", ".join(scope_res.unavailable_refs)
                detail = (
                    f" Unavailable/unauthorized references: {refs}."
                    if scope_res.unavailable_refs
                    else ""
                )
                ctx.clarification_message = (
                    "The requested document scope is empty or unavailable under the current "
                    f"permissions.{detail} Please select an available permitted document."
                )
                return clarification_step

        # 4. Return native Agno Step or sequential list[Step]
        if decision.route == QueryRoute.GENERAL:
            return general_step
        if decision.route == QueryRoute.CALCULATION:
            return general_step
        if decision.route == QueryRoute.DOCUMENT_LOOKUP:
            return doc_lookup_step
        if decision.route == QueryRoute.DOCUMENT:
            return research_step
        if decision.route == QueryRoute.HYBRID:
            return [research_step, general_step]
        ctx.clarification_message = (
            decision.routing_reason
            or "Please clarify which document, metric, or calculation you mean."
        )
        return clarification_step

    router = Router(
        name="researchlens_router",
        selector=router_selector,
        choices=[
            calc_step,
            doc_lookup_step,
            research_step,
            general_step,
            clarification_step,
        ],
    )

    return Workflow(
        id="researchlens-workflow",
        name="ResearchLens Multi-Agent Workflow",
        description="Native Agno Workflow with Router, fast paths, and grounded Phase 4 tools.",
        db=db,
        steps=[router, finalize_step],
        telemetry=False,
    )


def run_query(
    workflow: Workflow,
    query: str,
    *,
    allowed_document_ids: list[str] | None = None,
    session_id: str | None = None,
    run_id: str | None = None,
    request_timeout_seconds: float | None = None,
) -> FinalResponse:
    """Execute a single isolated query through the native Agno Workflow."""
    cfg = get_settings()
    timeout_s = float(
        cfg.request_timeout if request_timeout_seconds is None else request_timeout_seconds
    )
    now = time.perf_counter()
    now_mono = time.monotonic()
    eff_run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
    eff_session_id = session_id or f"sess-{eff_run_id}"
    ctx = RequestContext(
        run_id=eff_run_id,
        query=query.strip(),
        allowed_document_ids=(
            list(allowed_document_ids) if allowed_document_ids is not None else None
        ),
        started_monotonic=now,
        deadline_monotonic=now_mono + max(0.0, timeout_s),
        session_id=eff_session_id,
        managed_by_caller=True,
    )

    token = _ACTIVE_REQUEST_CTX.set(ctx)
    try:
        run_output = workflow.run(
            input=ctx.query,
            session_id=eff_session_id,
            run_id=eff_run_id,
        )
    finally:
        _ACTIVE_REQUEST_CTX.reset(token)

    content = getattr(run_output, "content", None)
    if isinstance(content, FinalResponse):
        return content

    raise RuntimeError(f"Workflow did not produce a FinalResponse (got {type(content).__name__})")
