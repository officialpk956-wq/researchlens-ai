"""Shared Pydantic v2 data contracts for ResearchLens."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ToolName = Literal["search_documents", "calculator", "doc_lookup"]
ScoreType = Literal["cosine", "bm25", "rrf", "rerank"]
RetrievalPath = Literal["none", "vector", "bm25", "hybrid", "hybrid_rerank"]
ResponseStatus = Literal["answered", "insufficient_evidence", "clarification_needed", "error"]
LookupOperation = Literal["list", "count", "details", "exists"]
DocumentReadinessStatus = Literal["indexed", "awaiting_embeddings"]
EvidenceStatus = Literal[
    "supported",
    "partial",
    "insufficient_evidence",
    "conflicting_evidence",
    "invalid_evidence",
    "calculation_undefined",
]
CalculationOperation = Literal[
    "absolute_difference",
    "relative_percentage_change",
    "addition",
    "subtraction",
    "ratio",
]
MetricDirection = Literal["higher_is_better", "lower_is_better", "neutral"]
IngestionOperationStatus = Literal[
    "indexed",
    "awaiting_embeddings",
    "skipped_duplicate",
    "reindexed",
    "empty",
    "failed",
]
IngestionReadiness = Literal["indexed", "awaiting_embeddings", "not_indexed"]
EmbeddingBackend = Literal["bge_sentence_transformers", "offline_hash_fixture"]
RetrievalStatus = Literal[
    "ok",
    "empty_knowledge_base",
    "empty_scope",
    "no_compatible_embeddings",
    "no_candidates",
    "invalid_query",
    "error",
]


class QueryRoute(StrEnum):
    """Supported intent routes in the Agno Router workflow."""

    GENERAL = "general"
    DOCUMENT = "document"
    CALCULATION = "calculation"
    DOCUMENT_LOOKUP = "document_lookup"
    HYBRID = "hybrid"
    CLARIFICATION = "clarification"


_DEFAULT_ROUTE_PURPOSES: dict[QueryRoute, str] = {
    QueryRoute.GENERAL: "answer_general_knowledge",
    QueryRoute.DOCUMENT: "answer_from_authorized_documents",
    QueryRoute.CALCULATION: "evaluate_deterministic_calculation",
    QueryRoute.DOCUMENT_LOOKUP: "inspect_document_inventory_metadata",
    QueryRoute.HYBRID: "retrieve_evidence_and_compute_grounded_metric",
    QueryRoute.CLARIFICATION: "request_user_clarification",
}

_ROUTE_ALLOWED_TOOLS: dict[QueryRoute, frozenset[str]] = {
    QueryRoute.GENERAL: frozenset(),
    QueryRoute.DOCUMENT: frozenset({"search_documents"}),
    QueryRoute.CALCULATION: frozenset({"calculator"}),
    QueryRoute.DOCUMENT_LOOKUP: frozenset({"doc_lookup"}),
    QueryRoute.HYBRID: frozenset({"search_documents", "calculator"}),
    QueryRoute.CLARIFICATION: frozenset(),
}


class RoutingDecision(BaseModel):
    """Structured routing output produced by the Coordinator or deterministic fast paths."""

    model_config = ConfigDict(extra="forbid")

    route: QueryRoute
    purpose: str = Field(default="", max_length=200)
    requires_retrieval: bool
    required_tools: list[ToolName] = Field(default_factory=list)
    document_scope: list[str] | None = None
    routing_reason: str = Field(min_length=1, max_length=500)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)

    @field_validator("required_tools")
    @classmethod
    def _validate_unique_tools(cls, tools: list[ToolName]) -> list[ToolName]:
        if len(tools) != len(set(tools)):
            raise ValueError("required_tools must not contain duplicates")
        return tools

    @field_validator("document_scope")
    @classmethod
    def _validate_document_scope(cls, scope: list[str] | None) -> list[str] | None:
        if scope is None:
            return None
        cleaned = [item.strip() for item in scope if item.strip()]
        if len(cleaned) != len(scope):
            raise ValueError("document_scope entries must be non-empty strings")
        return cleaned

    @model_validator(mode="after")
    def _validate_route_invariants(self) -> RoutingDecision:
        tools = set(self.required_tools)

        if self.route in (QueryRoute.DOCUMENT, QueryRoute.HYBRID):
            if not self.requires_retrieval:
                raise ValueError(f"route={self.route.value!r} requires requires_retrieval=True")
            if "search_documents" not in tools:
                raise ValueError(
                    f"route={self.route.value!r} requires 'search_documents' in required_tools"
                )
        else:
            if self.requires_retrieval:
                raise ValueError(f"route={self.route.value!r} must have requires_retrieval=False")
            if "search_documents" in tools:
                raise ValueError(
                    f"route={self.route.value!r} cannot include 'search_documents' "
                    "in required_tools"
                )

        if self.route == QueryRoute.DOCUMENT and "calculator" in tools:
            raise ValueError("route='document' cannot include 'calculator'; use 'hybrid' instead")

        if self.route == QueryRoute.CALCULATION and "calculator" not in tools:
            raise ValueError("route='calculation' requires 'calculator' in required_tools")

        if self.route == QueryRoute.DOCUMENT_LOOKUP and "doc_lookup" not in tools:
            raise ValueError("route='document_lookup' requires 'doc_lookup' in required_tools")

        if self.route == QueryRoute.HYBRID and "calculator" not in tools:
            raise ValueError("route='hybrid' requires 'calculator' in required_tools")

        if self.route == QueryRoute.CLARIFICATION and tools:
            raise ValueError("route='clarification' must not require any tools")

        allowed = _ROUTE_ALLOWED_TOOLS[self.route]
        disallowed = tools - allowed
        if disallowed:
            raise ValueError(
                f"route={self.route.value!r} does not permit tool(s): {sorted(disallowed)}"
            )

        if not self.purpose.strip():
            self.purpose = _DEFAULT_ROUTE_PURPOSES[self.route]
        else:
            self.purpose = self.purpose.strip()

        return self


class DocumentMetadata(BaseModel):
    """Metadata describing an indexed knowledge-base document."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    file_type: Literal["pdf", "md", "txt"]
    page_count: int | None = Field(default=None, ge=1)
    chunk_count: int = Field(default=0, ge=0)
    sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    ingestion_fingerprint: str = ""
    ingestion_status: DocumentReadinessStatus = "awaiting_embeddings"
    ingested_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class DocumentChunk(BaseModel):
    """A single indexed text chunk derived from a source document.

    Note: ``source_start`` and ``source_end`` are normalized-source character offsets
    pointing into the conservatively normalized text of the document (or PDF page).
    """

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    section: str = ""
    token_count: int | None = Field(default=None, ge=1)
    source_start: int | None = Field(default=None, ge=0)
    source_end: int | None = Field(default=None, ge=0)
    content_hash: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    indexing_fingerprint: str | None = None

    @model_validator(mode="after")
    def _validate_page_and_source_ranges(self) -> DocumentChunk:
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("page_start and page_end must both be set or both be None")
        if self.page_start is not None and self.page_end is not None:
            if self.page_end < self.page_start:
                raise ValueError("page_end must be greater than or equal to page_start")
        if (self.source_start is None) != (self.source_end is None):
            raise ValueError("source_start and source_end must both be set or both be None")
        if self.source_start is not None and self.source_end is not None:
            if self.source_end < self.source_start:
                raise ValueError("source_end must be greater than or equal to source_start")
        return self


class IngestionResult(BaseModel):
    """Structured outcome returned by a single-document ingestion operation."""

    model_config = ConfigDict(extra="forbid")

    document_id: str | None = None
    filename: str = Field(min_length=1)
    status: IngestionOperationStatus
    readiness: IngestionReadiness = "not_indexed"
    page_count: int | None = Field(default=None, ge=0)
    chunks_created: int = Field(default=0, ge=0)
    chunks_reused: int = Field(default=0, ge=0)
    embeddings_created: int = Field(default=0, ge=0)
    embeddings_pending: int = Field(default=0, ge=0)
    duplicate_detected: bool = False
    reindex_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_status_invariants(self) -> IngestionResult:
        if self.status in ("empty", "failed"):
            if self.readiness != "not_indexed":
                raise ValueError(f"status={self.status!r} must have readiness='not_indexed'")
            if self.chunks_created != 0:
                raise ValueError(f"status={self.status!r} cannot report chunks_created > 0")
        return self

    def summary(self) -> str:
        """Return a concise single-line summary suitable for CLI display."""
        parts = [
            f"{self.filename}: status={self.status}",
            f"readiness={self.readiness}",
            f"chunks_created={self.chunks_created}",
            f"chunks_reused={self.chunks_reused}",
            f"embeddings_created={self.embeddings_created}",
            f"embeddings_pending={self.embeddings_pending}",
        ]
        if self.reindex_reason:
            parts.append(f"reason={self.reindex_reason}")
        if self.warnings:
            parts.append(f"warnings={len(self.warnings)}")
        if self.errors:
            parts.append(f"errors={len(self.errors)}")
        return " | ".join(parts)


class RetrievedChunk(BaseModel):
    """A chunk returned by DuckDB retrieval along with provenance and relevance score."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    chunk_index: int | None = Field(default=None, ge=0)
    text: str = Field(min_length=1)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    section: str = ""
    score: float = Field(allow_inf_nan=False)
    score_type: ScoreType
    vector_score: float | None = Field(default=None, allow_inf_nan=False)
    bm25_score: float | None = Field(default=None, allow_inf_nan=False)
    vector_rank: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)
    fusion_score: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    quote: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_retrieved_chunk(self) -> RetrievedChunk:
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("page_start and page_end must both be set or both be None")
        if self.page_start is not None and self.page_end is not None:
            if self.page_end < self.page_start:
                raise ValueError("page_end must be greater than or equal to page_start")
        if self.score_type == "cosine" and not (-1.001 <= self.score <= 1.001):
            raise ValueError("cosine score must lie within [-1.001, 1.001]")
        if self.vector_score is not None and not (-1.001 <= self.vector_score <= 1.001):
            raise ValueError("vector_score must lie within [-1.001, 1.001]")
        if self.score_type == "bm25" and self.score < 0.0:
            raise ValueError("bm25 score must be non-negative")
        if self.bm25_score is not None and self.bm25_score < 0.0:
            raise ValueError("bm25_score must be non-negative")
        if self.score_type == "rrf" and self.score <= 0.0:
            raise ValueError("rrf score must be positive")
        if self.quote is not None and self.quote not in self.text:
            raise ValueError("quote must be a verbatim substring of text")
        return self


class ExtractedFact(BaseModel):
    """A structured quantitative or factual claim grounded in a specific retrieved chunk."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    value: float | int | str
    unit: str = ""
    source_chunk: str = Field(min_length=1)
    quote: str | None = Field(default=None, min_length=1)
    context: str = ""
    metric_direction: MetricDirection | None = None


class ResearchResult(BaseModel):
    """Structured evidence handoff produced by the Research Agent."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    sufficient_evidence: bool
    answer: str = Field(min_length=1)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    extracted_facts: list[ExtractedFact] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    abstention_reason: str | None = None

    @model_validator(mode="after")
    def _validate_evidence_grounding(self) -> ResearchResult:
        chunk_ids = {chunk.chunk_id for chunk in self.retrieved_chunks}
        for fact in self.extracted_facts:
            if fact.source_chunk not in chunk_ids:
                raise ValueError(
                    f"ExtractedFact source_chunk={fact.source_chunk!r} is not in retrieved_chunks"
                )
        for citation in self.citations:
            if citation not in chunk_ids:
                raise ValueError(f"Citation {citation!r} is not in retrieved_chunks")
        if self.sufficient_evidence and not self.retrieved_chunks:
            raise ValueError("sufficient_evidence=True requires at least one retrieved_chunk")
        if not self.sufficient_evidence and not self.abstention_reason:
            raise ValueError("sufficient_evidence=False requires a non-empty abstention_reason")
        return self


class GeneralResult(BaseModel):
    """Structured output produced by the General Agent."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    tools_used: list[ToolName] = Field(default_factory=list)
    used_supplied_evidence: bool = False
    calculation_expression: str | None = None
    calculation_result: float | None = Field(default=None, allow_inf_nan=False)


class CalculatorInput(BaseModel):
    """Validated input for the deterministic AST arithmetic calculator tool."""

    model_config = ConfigDict(extra="forbid")

    expression: str = Field(min_length=1, max_length=200)
    precision: int | None = Field(default=None, ge=0, le=12)

    @field_validator("expression")
    @classmethod
    def _strip_expression(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("expression must not be blank")
        return stripped


class CalculatorOutput(BaseModel):
    """Structured result returned by the deterministic AST arithmetic calculator tool."""

    model_config = ConfigDict(extra="forbid")

    success: bool = True
    expression: str = Field(min_length=1)
    value: float | None = Field(default=None, allow_inf_nan=False)
    formatted: str | None = Field(default=None, min_length=1)
    error_code: str | None = None
    error_message: str | None = None

    @model_validator(mode="after")
    def _validate_calculator_state(self) -> CalculatorOutput:
        if self.success:
            if self.value is None or self.formatted is None:
                raise ValueError(
                    "Successful CalculatorOutput requires non-null value and formatted"
                )
            if self.error_code is not None or self.error_message is not None:
                raise ValueError("Successful CalculatorOutput cannot carry error fields")
        else:
            if self.value is not None or self.formatted is not None:
                raise ValueError("Failed CalculatorOutput must not carry value or formatted result")
            if not self.error_code or not self.error_message:
                raise ValueError("Failed CalculatorOutput requires error_code and error_message")
        return self


class DocumentLookupInput(BaseModel):
    """Validated input for querying indexed document metadata."""

    model_config = ConfigDict(extra="forbid")

    operation: LookupOperation = "list"
    document_id: str | None = None
    filename_filter: str | None = None
    include_unready: bool = True


class DocumentLookupOutput(BaseModel):
    """Structured metadata inventory returned by the document lookup tool."""

    model_config = ConfigDict(extra="forbid")

    success: bool = True
    operation: LookupOperation
    count: int = Field(ge=0)
    total_count: int = Field(default=0, ge=0)
    ready_count: int = Field(default=0, ge=0)
    awaiting_embeddings_count: int = Field(default=0, ge=0)
    exists: bool | None = None
    filenames: list[str] = Field(default_factory=list)
    documents: list[DocumentMetadata] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None


class ToolExecutionRecord(BaseModel):
    """Structured telemetry record for a single deterministic tool invocation."""

    model_config = ConfigDict(extra="forbid")

    tool_name: ToolName
    success: bool
    latency_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    summary: str = Field(min_length=1)
    error_code: str | None = None


class ResearchDiagnostics(BaseModel):
    """Sanitized structured diagnostics for evaluation/traces (never exposed in user answer)."""

    model_config = ConfigDict(extra="forbid")

    retrieval_candidate_count: int = Field(default=0, ge=0)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    tool_call_result_count: int = Field(default=0, ge=0)
    execution_mode: Literal["native_tool_calling", "deterministic_fallback", "none"] = "none"
    candidate_output_present: bool = False
    candidate_sufficient_evidence: bool | None = None
    model_claimed_sufficient: bool | None = None
    deterministic_evidence_sufficient: bool = False
    model_sufficiency_overridden: bool = False
    override_reason: str | None = None
    citations_before_validation: int = Field(default=0, ge=0)
    citations_after_validation: int = Field(default=0, ge=0)
    facts_before_validation: int = Field(default=0, ge=0)
    facts_after_validation: int = Field(default=0, ge=0)
    evidence_rejection_codes: list[str] = Field(default_factory=list)
    reformulation_count: int = Field(default=0, ge=0)
    abstention_branch: str | None = None
    deterministic_fact_recovery_attempted: bool = False
    deterministic_fact_recovery_used: bool = False
    recovered_fact_count: int = Field(default=0, ge=0)
    fact_recovery_rejection_codes: list[str] = Field(default_factory=list)
    fact_recovery_reason: str | None = None


class ProviderFallbackEvent(BaseModel):
    """Structured record of an automatic provider fallback triggered by an availability failure."""

    model_config = ConfigDict(extra="forbid")

    source_provider: str = Field(min_length=1)
    source_model: str = Field(min_length=1)
    target_provider: str = Field(min_length=1)
    target_model: str = Field(min_length=1)
    error_category: str = Field(min_length=1)
    http_calls_before_fallback: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    final_provider: str = Field(min_length=1)
    final_model: str = Field(min_length=1)


class ExecutionPolicy(BaseModel):
    """Request-scoped timeout and execution-budget limits (Layer 2)."""

    model_config = ConfigDict(extra="forbid")

    overall_timeout_seconds: float = Field(default=60.0, gt=0.0, allow_inf_nan=False)
    provider_timeout_seconds: float = Field(default=60.0, gt=0.0, allow_inf_nan=False)
    maximum_llm_calls: int = Field(default=8, gt=0)
    maximum_retrieval_attempts: int = Field(default=2, gt=0)
    maximum_tool_calls: int = Field(default=6, gt=0)
    maximum_repairs: int = Field(default=1, ge=0)
    maximum_transient_retries: int = Field(default=2, ge=0)


class ExecutionMetrics(BaseModel):
    """Operational telemetry collected for each query execution."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    route: str | None = None
    detected_purpose: str = ""
    steps_executed: list[str] = Field(default_factory=list)
    llm_call_count: int = Field(default=0, ge=0)
    retrieval_count: int = Field(default=0, ge=0)
    calculator_call_count: int = Field(default=0, ge=0)
    lookup_call_count: int = Field(default=0, ge=0)
    repair_count: int = Field(default=0, ge=0)
    provider_retry_count: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    provider: str = ""
    requested_model: str = ""
    model_id: str = ""
    retrieval_path: RetrievalPath = "none"
    native_tool_calling_used: bool = False
    deterministic_fallback_used: bool = False
    provider_fallback_used: bool = False
    fallback_events: list[ProviderFallbackEvent] = Field(default_factory=list)
    provider_http_calls: dict[str, int] = Field(default_factory=dict)
    provider_error_category: str | None = None
    execution_policy: ExecutionPolicy | None = None
    budget_used: dict[str, int] = Field(default_factory=dict)
    deadline_status: Literal["ok", "timeout"] = "ok"
    authorized_tools: list[str] = Field(default_factory=list)
    tool_records: list[ToolExecutionRecord] = Field(default_factory=list)
    guardrails_executed: list[str] = Field(default_factory=list)
    guardrail_rejection_codes: list[str] = Field(default_factory=list)
    research_diagnostics: ResearchDiagnostics | None = None


class FinalResponse(BaseModel):
    """Top-level evidence-grounded response returned to AgentOS or the Rich CLI."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    route: QueryRoute
    agent: str = Field(min_length=1)
    agents_used: list[str] = Field(min_length=1)
    rag_used: bool
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    tools_used: list[ToolName] = Field(default_factory=list)
    answer: str = Field(min_length=1)
    status: ResponseStatus
    execution_metrics: ExecutionMetrics

    @model_validator(mode="after")
    def _validate_response_consistency(self) -> FinalResponse:
        if not self.rag_used and self.retrieved_chunks:
            raise ValueError("retrieved_chunks must be empty when rag_used is False")
        return self


class EmbeddingModelIdentity(BaseModel):
    """Validated metadata identifying an embedding model and its encoding configuration."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(min_length=1)
    storage_model_id: str = Field(min_length=1)
    backend: EmbeddingBackend
    is_fixture: bool
    embedding_dimension: int = Field(gt=0)
    max_seq_length: int = Field(gt=0)
    max_content_tokens: int = Field(gt=0)
    normalize_embeddings: bool = True
    document_encoding_version: str = Field(default="doc-raw-v1", min_length=1)
    query_prefix: str = ""
    model_revision: str | None = None

    @model_validator(mode="after")
    def _validate_backend_isolation(self) -> EmbeddingModelIdentity:
        if self.is_fixture and self.backend != "offline_hash_fixture":
            raise ValueError("Fixture identity must use backend='offline_hash_fixture'")
        if not self.is_fixture and self.backend == "offline_hash_fixture":
            raise ValueError("offline_hash_fixture must set is_fixture=True")
        if self.max_content_tokens > self.max_seq_length:
            raise ValueError("max_content_tokens cannot exceed max_seq_length")
        return self


class RetrievalRequest(BaseModel):
    """Validated input contract for scoped vector, BM25, or hybrid RRF retrieval."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    retrieval_mode: Literal["vector", "bm25", "hybrid"] = "vector"
    document_ids: list[str] | None = None
    filenames: list[str] | None = None
    candidate_top_k: int = Field(default=10, gt=0)
    keyword_top_k: int | None = Field(default=None, gt=0)
    final_top_k: int = Field(default=4, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    allow_degraded_fallback: bool = False

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty or whitespace-only")
        return cleaned

    @model_validator(mode="after")
    def _validate_top_k(self) -> RetrievalRequest:
        eff_kw_k = self.candidate_top_k if self.keyword_top_k is None else self.keyword_top_k
        if self.retrieval_mode == "vector":
            max_pool = self.candidate_top_k
        elif self.retrieval_mode == "bm25":
            max_pool = eff_kw_k
        else:
            max_pool = max(self.candidate_top_k, eff_kw_k)
        if self.final_top_k > max_pool:
            raise ValueError(
                f"final_top_k ({self.final_top_k}) cannot exceed candidate_top_k ({max_pool})"
            )
        return self


class RetrievalResult(BaseModel):
    """Structured output returned by scoped vector, BM25, or hybrid RRF retrieval."""

    model_config = ConfigDict(extra="forbid")

    query: str
    status: RetrievalStatus
    retrieval_mode: Literal["vector", "bm25", "hybrid"] = "vector"
    requested_retrieval_mode: Literal["vector", "bm25", "hybrid"] | None = None
    embedding_model: str = Field(min_length=1)
    is_fixture_backend: bool = False
    resolved_document_ids: list[str] | None = None
    vector_candidate_top_k: int | None = Field(default=None, gt=0)
    keyword_candidate_top_k: int | None = Field(default=None, gt=0)
    rrf_k: int | None = Field(default=None, gt=0)
    vector_candidate_count: int = Field(default=0, ge=0)
    keyword_candidate_count: int = Field(default=0, ge=0)
    candidates: list[RetrievedChunk] = Field(default_factory=list)
    selected_chunks: list[RetrievedChunk] = Field(default_factory=list)
    candidate_count: int = Field(default=0, ge=0)
    selected_count: int = Field(default=0, ge=0)
    retrieval_latency_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    embedding_latency_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_counts(self) -> RetrievalResult:
        if self.candidate_count != len(self.candidates):
            raise ValueError("candidate_count must match len(candidates)")
        if self.selected_count != len(self.selected_chunks):
            raise ValueError("selected_count must match len(selected_chunks)")
        return self


class CandidateCitation(BaseModel):
    """Unverified citation candidate proposed before deterministic validation."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    document_id: str | None = None
    filename: str | None = None
    page_start: int | None = None


class ValidatedCitation(BaseModel):
    """Deterministically verified citation built strictly from trusted stored/retrieved data."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(pattern=r"^\[C\d+\]$")
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    chunk_index: int | None = Field(default=None, ge=0)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    section: str = ""
    score: float = Field(allow_inf_nan=False)
    score_type: ScoreType
    vector_score: float | None = Field(default=None, allow_inf_nan=False)
    bm25_score: float | None = Field(default=None, allow_inf_nan=False)
    vector_rank: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)
    fusion_score: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    quote: str = Field(min_length=1)
    full_text: str = Field(min_length=1)
    display_excerpt: str = Field(min_length=1)


class EvidenceValidationResult(BaseModel):
    """Deterministic validation outcome for proposed citations and extracted numerical facts."""

    model_config = ConfigDict(extra="forbid")

    status: EvidenceStatus
    valid_citations: list[ValidatedCitation] = Field(default_factory=list)
    valid_facts: list[ExtractedFact] = Field(default_factory=list)
    rejected_reasons: list[str] = Field(default_factory=list)
    missing_requirements: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)


FactRecoveryStatus = Literal["recovered", "rejected", "insufficient"]


class FactRecoveryResult(BaseModel):
    """Deterministic outcome of strict numerical-fact recovery from validated citations."""

    model_config = ConfigDict(extra="forbid")

    recovered_facts: list[ExtractedFact] = Field(default_factory=list)
    status: FactRecoveryStatus
    rejection_codes: list[str] = Field(default_factory=list)
    recovery_reason: str = Field(min_length=1)


class CalculationPlan(BaseModel):
    """Approved structured calculation plan referencing validated ExtractedFact names."""

    model_config = ConfigDict(extra="forbid")

    operation: CalculationOperation
    operand_names: list[str] = Field(min_length=2, max_length=2)
    expected_unit: str | None = None
    precision: int = Field(default=4, ge=0, le=12)


class GroundedCalculationResult(BaseModel):
    """Provenance-preserving output of a grounded calculation over validated numerical facts."""

    model_config = ConfigDict(extra="forbid")

    status: EvidenceStatus
    operation: CalculationOperation
    formula: str | None = None
    expression: str | None = None
    value: float | None = Field(default=None, allow_inf_nan=False)
    formatted: str | None = None
    result_unit: str = ""
    absolute_difference: float | None = Field(default=None, allow_inf_nan=False)
    absolute_difference_unit: str = ""
    operands: list[ExtractedFact] = Field(default_factory=list)
    citations: list[ValidatedCitation] = Field(default_factory=list)
    explanation: str = Field(min_length=1)
    error_code: str | None = None
    error_message: str | None = None


class CandidateResearchOutput(BaseModel):
    """Minimal model-facing structured output proposed by the Research Agent before validation."""

    model_config = ConfigDict(extra="forbid")

    sufficient_evidence: bool
    answer: str = Field(min_length=1)
    citations: list[CandidateCitation] = Field(default_factory=list)
    facts: list[ExtractedFact] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)


class HybridCalculationDecision(BaseModel):
    """Minimal model-facing calculation plan selected by the General Agent over validated facts."""

    model_config = ConfigDict(extra="forbid")

    can_calculate: bool
    operation: CalculationOperation | None = None
    operand_names: list[str] | None = None
    precision: int = Field(default=4, ge=0, le=12)
    explanation: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_plan(self) -> HybridCalculationDecision:
        if self.can_calculate:
            if self.operation is None:
                raise ValueError("can_calculate=True requires an approved operation")
            if self.operand_names is None or len(self.operand_names) != 2:
                raise ValueError("can_calculate=True requires exactly two operand_names")
        return self


class GeneralAnswerOutput(BaseModel):
    """Minimal model-facing output produced by the General Agent for general/arithmetic routes."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    calculation_expression: str | None = None


class ResearchHandoff(BaseModel):
    """Application-controlled structured handoff from Research Step to General Step."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    research_result: ResearchResult
    validation_result: EvidenceValidationResult
    retrieval_result: RetrievalResult
    allowed_document_ids: list[str] | None = None
    fallback_used: bool = False
    warnings: list[str] = Field(default_factory=list)
