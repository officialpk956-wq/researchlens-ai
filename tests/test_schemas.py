"""Foundation tests for shared Pydantic v2 contracts (src/schemas.py)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from src.schemas import (
    CalculatorInput,
    CalculatorOutput,
    DocumentChunk,
    DocumentLookupInput,
    DocumentLookupOutput,
    DocumentMetadata,
    ExecutionMetrics,
    ExtractedFact,
    FinalResponse,
    GeneralResult,
    QueryRoute,
    ResearchResult,
    RetrievedChunk,
    RoutingDecision,
)

SAMPLE_SHA = "a" * 64


def _sample_chunk(
    chunk_id: str = "doc1:0",
    text: str = "Baseline accuracy was 80%.",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=SAMPLE_SHA,
        filename="baseline.md",
        text=text,
        page_start=None,
        page_end=None,
        section="Experimental results",
        score=0.91,
        score_type="cosine",
        quote="Baseline accuracy was 80%.",
    )


@pytest.mark.parametrize(
    ("route", "requires_retrieval", "required_tools"),
    [
        (QueryRoute.GENERAL, False, []),
        (QueryRoute.DOCUMENT, True, ["search_documents"]),
        (QueryRoute.CALCULATION, False, ["calculator"]),
        (QueryRoute.DOCUMENT_LOOKUP, False, ["doc_lookup"]),
        (QueryRoute.HYBRID, True, ["search_documents", "calculator"]),
        (QueryRoute.CLARIFICATION, False, []),
    ],
)
def test_valid_routing_decisions(
    route: QueryRoute,
    requires_retrieval: bool,
    required_tools: list[str],
) -> None:
    decision = RoutingDecision(
        route=route,
        requires_retrieval=requires_retrieval,
        required_tools=required_tools,
        document_scope=["baseline.md"] if requires_retrieval else [],
        routing_reason="Deterministic test routing classification.",
    )
    assert decision.route == route
    assert decision.requires_retrieval is requires_retrieval
    assert list(decision.required_tools) == required_tools


@pytest.mark.parametrize(
    "payload",
    [
        # Document route without retrieval or search tool
        {
            "route": QueryRoute.DOCUMENT,
            "requires_retrieval": False,
            "required_tools": ["search_documents"],
            "routing_reason": "invalid",
        },
        {
            "route": QueryRoute.DOCUMENT,
            "requires_retrieval": True,
            "required_tools": [],
            "routing_reason": "invalid",
        },
        # Document route cannot invoke calculator (Research Agent permission boundary)
        {
            "route": QueryRoute.DOCUMENT,
            "requires_retrieval": True,
            "required_tools": ["search_documents", "calculator"],
            "routing_reason": "invalid",
        },
        # Hybrid route missing calculator or retrieval
        {
            "route": QueryRoute.HYBRID,
            "requires_retrieval": True,
            "required_tools": ["search_documents"],
            "routing_reason": "invalid",
        },
        {
            "route": QueryRoute.HYBRID,
            "requires_retrieval": False,
            "required_tools": ["search_documents", "calculator"],
            "routing_reason": "invalid",
        },
        # General route requesting retrieval (unnecessary RAG)
        {
            "route": QueryRoute.GENERAL,
            "requires_retrieval": True,
            "required_tools": [],
            "routing_reason": "invalid",
        },
        {
            "route": QueryRoute.GENERAL,
            "requires_retrieval": False,
            "required_tools": ["search_documents"],
            "routing_reason": "invalid",
        },
        # Calculation route missing calculator
        {
            "route": QueryRoute.CALCULATION,
            "requires_retrieval": False,
            "required_tools": [],
            "routing_reason": "invalid",
        },
        # Document lookup route missing doc_lookup
        {
            "route": QueryRoute.DOCUMENT_LOOKUP,
            "requires_retrieval": False,
            "required_tools": [],
            "routing_reason": "invalid",
        },
        # Clarification route cannot call tools
        {
            "route": QueryRoute.CLARIFICATION,
            "requires_retrieval": False,
            "required_tools": ["calculator"],
            "routing_reason": "invalid",
        },
        # Duplicate tools rejected
        {
            "route": QueryRoute.CALCULATION,
            "requires_retrieval": False,
            "required_tools": ["calculator", "calculator"],
            "routing_reason": "invalid",
        },
        # Unknown extra field rejected
        {
            "route": QueryRoute.GENERAL,
            "requires_retrieval": False,
            "required_tools": [],
            "routing_reason": "valid reason",
            "unexpected_field": 123,
        },
    ],
)
def test_invalid_routing_decision_combinations_rejected(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RoutingDecision.model_validate(payload)


def test_document_and_chunk_contracts() -> None:
    meta = DocumentMetadata(
        document_id=SAMPLE_SHA,
        filename="report.pdf",
        file_type="pdf",
        page_count=5,
        chunk_count=12,
        sha256=SAMPLE_SHA,
        ingested_at=datetime.now(UTC),
    )
    chunk = DocumentChunk(
        chunk_id=f"{SAMPLE_SHA}:0",
        document_id=SAMPLE_SHA,
        filename="report.pdf",
        chunk_index=0,
        text="Page one content.",
        page_start=1,
        page_end=2,
        section="Intro",
        token_count=4,
    )
    assert meta.chunk_count == 12
    assert chunk.page_end == 2

    with pytest.raises(ValidationError):
        DocumentChunk(
            chunk_id="c1",
            document_id=SAMPLE_SHA,
            filename="report.pdf",
            chunk_index=0,
            text="Bad page range",
            page_start=3,
            page_end=2,
        )

    with pytest.raises(ValidationError):
        DocumentChunk(
            chunk_id="c2",
            document_id=SAMPLE_SHA,
            filename="report.pdf",
            chunk_index=0,
            text="Half page range",
            page_start=1,
            page_end=None,
        )


def test_retrieved_chunk_and_research_result_grounding_invariants() -> None:
    chunk = _sample_chunk()
    fact = ExtractedFact(
        name="baseline_accuracy", value=80.0, unit="%", source_chunk=chunk.chunk_id
    )
    research = ResearchResult(
        query="What was the baseline accuracy?",
        sufficient_evidence=True,
        answer="The baseline accuracy was 80%.",
        retrieved_chunks=[chunk],
        extracted_facts=[fact],
        citations=[chunk.chunk_id],
    )
    assert research.extracted_facts[0].source_chunk == chunk.chunk_id

    # Quote must appear verbatim in text
    with pytest.raises(ValidationError, match="verbatim substring"):
        RetrievedChunk(
            chunk_id="doc1:1",
            document_id=SAMPLE_SHA,
            filename="baseline.md",
            text="Actual text only.",
            score=0.5,
            score_type="cosine",
            quote="Fabricated quote.",
        )

    # Cosine score out of valid bounds
    with pytest.raises(ValidationError, match="cosine score"):
        RetrievedChunk(
            chunk_id="doc1:2",
            document_id=SAMPLE_SHA,
            filename="baseline.md",
            text="Actual text only.",
            score=1.5,
            score_type="cosine",
        )

    # ExtractedFact pointing to non-existent chunk rejected
    with pytest.raises(ValidationError, match="not in retrieved_chunks"):
        ResearchResult(
            query="Q",
            sufficient_evidence=True,
            answer="Answer",
            retrieved_chunks=[chunk],
            extracted_facts=[
                ExtractedFact(name="acc", value=80, unit="%", source_chunk="missing:0")
            ],
        )

    # Abstention requires abstention_reason
    with pytest.raises(ValidationError, match="abstention_reason"):
        ResearchResult(
            query="What is the author's salary?",
            sufficient_evidence=False,
            answer="Insufficient evidence.",
            retrieved_chunks=[],
        )


def test_tool_general_and_final_response_contracts() -> None:
    calc_in = CalculatorInput(expression="  18 * 24 + 7  ")
    assert calc_in.expression == "18 * 24 + 7"
    calc_out = CalculatorOutput(expression=calc_in.expression, value=439.0, formatted="439")
    assert calc_out.value == 439.0

    lookup_in = DocumentLookupInput(operation="count")
    lookup_out = DocumentLookupOutput(operation=lookup_in.operation, count=4, filenames=[])
    assert lookup_out.count == 4

    general = GeneralResult(
        answer="439",
        tools_used=["calculator"],
        used_supplied_evidence=False,
        calculation_expression="18 * 24 + 7",
        calculation_result=439.0,
    )
    assert general.calculation_result == 439.0

    metrics = ExecutionMetrics(
        run_id="run-001",
        llm_call_count=0,
        retrieval_count=0,
        repair_count=0,
        latency_ms=4.2,
        model_id="",
        retrieval_path="none",
    )
    response = FinalResponse(
        query="Compute 18 * 24 + 7",
        route=QueryRoute.CALCULATION,
        agent="GeneralAgent",
        agents_used=["GeneralAgent"],
        rag_used=False,
        retrieved_chunks=[],
        tools_used=["calculator"],
        answer="439",
        status="answered",
        execution_metrics=metrics,
    )
    round_trip = FinalResponse.model_validate_json(response.model_dump_json())
    assert round_trip == response

    # rag_used=False with non-empty retrieved_chunks is rejected
    with pytest.raises(ValidationError, match="retrieved_chunks must be empty"):
        FinalResponse(
            query="Compute 18 * 24 + 7",
            route=QueryRoute.CALCULATION,
            agent="GeneralAgent",
            agents_used=["GeneralAgent"],
            rag_used=False,
            retrieved_chunks=[_sample_chunk()],
            tools_used=["calculator"],
            answer="439",
            status="answered",
            execution_metrics=metrics,
        )
