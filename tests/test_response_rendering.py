"""Unit and integration tests for Phase 4 transparent response assembly and hybrid rendering."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.calculations import execute_grounded_calculation
from src.evidence import (
    assemble_final_response,
    render_evidence_section,
    validate_citations,
    validate_extracted_facts,
)
from src.rag.chunking import load_hf_tokenizer
from src.rag.embeddings import BGEEmbeddingService
from src.rag.ingest import ingest
from src.rag.store import Store
from src.schemas import (
    CalculationPlan,
    CandidateCitation,
    ExecutionMetrics,
    ExtractedFact,
    ValidatedCitation,
)
from src.tools.search_documents import SearchDocumentsInput, search_documents

SAMPLE_DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


def _metrics(model_id: str = "deterministic") -> ExecutionMetrics:
    return ExecutionMetrics(
        run_id="run-test-001",
        llm_call_count=0,
        retrieval_count=1,
        repair_count=0,
        latency_ms=12.5,
        model_id=model_id,
        retrieval_path="vector",
    )


def test_render_general_and_metadata_responses_omit_evidence_section() -> None:
    gen = assemble_final_response(
        query="Explain bias vs variance briefly.",
        route="general",
        agent="GeneralAgent",
        agents_used=["GeneralAgent"],
        answer_body="Bias is systematic error; variance is sensitivity to training data.",
        tools_used=[],
        execution_metrics=_metrics(),
        rag_used=False,
    )
    assert gen.rag_used is False
    assert gen.retrieved_chunks == []
    assert "Evidence:" not in gen.answer
    # Must serialize to valid JSON
    parsed = json.loads(gen.model_dump_json())
    assert parsed["route"] == "general"

    meta = assemble_final_response(
        query="How many documents are indexed?",
        route="document_lookup",
        agent="GeneralAgent",
        agents_used=["GeneralAgent"],
        answer_body="4 documents are indexed (4 retrieval-ready, 0 awaiting embeddings).",
        tools_used=["doc_lookup"],
        execution_metrics=_metrics(),
        rag_used=False,
    )
    assert meta.rag_used is False
    assert meta.retrieved_chunks == []
    assert "Evidence:" not in meta.answer


def test_render_document_and_insufficient_evidence_and_truncation() -> None:
    long_text = (
        "Introduction context " * 15
        + "The baseline classifier achieved 80% accuracy on the held-out test set. "
        + "Trailing discussion " * 15
    )
    cit = ValidatedCitation(
        label="[C1]",
        chunk_id="doc1:0:abcd1234",
        document_id="doc1",
        filename="baseline.md",
        chunk_index=0,
        page_start=None,
        page_end=None,
        section="Experimental Results",
        score=0.8421,
        score_type="cosine",
        quote="The baseline classifier achieved 80% accuracy on the held-out test set.",
        full_text=long_text,
        display_excerpt=(
            "... The baseline classifier achieved 80% accuracy on the held-out test set."
            "... [truncated]"
        ),
    )

    doc_resp = assemble_final_response(
        query="What accuracy did the baseline model achieve?",
        route="document",
        agent="ResearchAgent",
        agents_used=["ResearchAgent"],
        answer_body="The baseline classifier achieved 80% accuracy on the held-out test set [C1].",
        tools_used=["search_documents"],
        execution_metrics=_metrics(),
        rag_used=True,
        citations=[cit],
    )
    assert doc_resp.rag_used is True
    assert len(doc_resp.retrieved_chunks) == 1
    # Full text preserved in RetrievedChunk even though display excerpt is truncated
    assert doc_resp.retrieved_chunks[0].text == long_text
    assert "[truncated]" in doc_resp.answer
    assert "Evidence:" in doc_resp.answer
    assert "[C1] baseline.md | section=Experimental Results" in doc_resp.answer
    # No fabricated PDF page number for Markdown
    assert "page=" not in doc_resp.answer

    # Insufficient evidence response
    insuff = assemble_final_response(
        query="What is the author's salary?",
        route="document",
        agent="ResearchAgent",
        agents_used=["ResearchAgent"],
        answer_body="Insufficient evidence in the indexed documents.",
        tools_used=["search_documents"],
        execution_metrics=_metrics(),
        rag_used=True,
        citations=[],
        status="insufficient_evidence",
    )
    assert insuff.status == "insufficient_evidence"
    assert insuff.rag_used is True
    assert insuff.retrieved_chunks == []
    assert "No supporting passages accepted." in insuff.answer
    assert render_evidence_section([]) == "Evidence:\nNo supporting passages accepted."


def test_component_level_hybrid_demonstration_with_real_cached_bge(tmp_path: Path) -> None:
    """Deterministic component-level hybrid flow using real cached BGE-small-en-v1.5 passages.

    Note: Structured candidate ExtractedFacts are manually supplied to isolate and verify
    the Phase 4 retrieval -> citation validation -> grounded calculation -> response assembly
    pipeline without invoking a live LLM (Phase 5 scope).
    """
    embedder = BGEEmbeddingService(local_files_only=True)
    tokenizer = load_hf_tokenizer("BAAI/bge-small-en-v1.5", local_files_only=True)
    store = Store(str(tmp_path / "hybrid_bge.duckdb"), load_embedding_model=False)
    try:
        results = ingest(store, SAMPLE_DOCS_DIR, tokenizer=tokenizer, generate_embeddings=False)
        assert len(results) == 4
        store.embed_pending_documents(embedder)

        query = (
            "According to the experimental reports, calculate the relative improvement "
            "in accuracy between the baseline and proposed models."
        )
        retrieval = search_documents(
            store,
            embedder,
            SearchDocumentsInput(query=query, top_k=4),
            max_top_k=4,
        )
        assert retrieval.status == "ok"
        assert retrieval.is_fixture_backend is False

        base_chunks = [c for c in retrieval.selected_chunks if c.filename == "baseline.md"]
        prop_chunks = [c for c in retrieval.selected_chunks if c.filename == "proposed.md"]
        assert base_chunks, "Expected baseline.md passage in real BGE top-4"
        assert prop_chunks, "Expected proposed.md passage in real BGE top-4"

        base_chunk = base_chunks[0]
        prop_chunk = prop_chunks[0]

        # Manually supplied structured candidate facts (deterministic component test, no LLM)
        candidate_facts = [
            ExtractedFact(
                name="baseline_accuracy",
                value=80,
                unit="%",
                source_chunk=base_chunk.chunk_id,
                quote="The baseline classifier achieved 80% accuracy on the held-out test set.",
                context="held-out test set",
                metric_direction="higher_is_better",
            ),
            ExtractedFact(
                name="proposed_accuracy",
                value=90,
                unit="%",
                source_chunk=prop_chunk.chunk_id,
                quote=(
                    "The proposed classifier achieved 90% accuracy on the same held-out test set."
                ),
                context="held-out test set",
                metric_direction="higher_is_better",
            ),
        ]

        # Also verify standalone validate_citations on the same passages
        cits, cit_rej = validate_citations(
            [
                CandidateCitation(chunk_id=base_chunk.chunk_id, quote=candidate_facts[0].quote),
                CandidateCitation(chunk_id=prop_chunk.chunk_id, quote=candidate_facts[1].quote),
            ],
            retrieval,
            store,
        )
        assert len(cits) == 2 and cit_rej == []

        validation = validate_extracted_facts(candidate_facts, retrieval, store)
        assert validation.status == "supported"
        assert len(validation.valid_facts) == 2
        assert len(validation.valid_citations) == 2

        calc = execute_grounded_calculation(
            CalculationPlan(
                operation="relative_percentage_change",
                operand_names=["baseline_accuracy", "proposed_accuracy"],
            ),
            validation.valid_facts,
            validation.valid_citations,
        )
        assert calc.status == "supported"
        assert calc.value == pytest.approx(12.5)
        assert calc.absolute_difference == pytest.approx(10.0)
        assert calc.absolute_difference_unit == "percentage points"

        final = assemble_final_response(
            query=query,
            route="hybrid",
            agent="ResearchAgent -> GeneralAgent",
            agents_used=["ResearchAgent", "GeneralAgent"],
            answer_body=calc.explanation,
            tools_used=["search_documents", "calculator"],
            execution_metrics=_metrics(model_id="BAAI/bge-small-en-v1.5"),
            rag_used=True,
            citations=calc.citations,
            calculation=calc,
            status="answered",
        )
        assert final.status == "answered"
        assert final.rag_used is True
        assert len(final.retrieved_chunks) == 2
        assert "Formula:" in final.answer
        assert "12.5 %" in final.answer
        assert "10 percentage points" in final.answer
        assert "[C1]" in final.answer and "[C2]" in final.answer
        assert "baseline.md" in final.answer and "proposed.md" in final.answer
        assert "Evidence:" in final.answer

        # Round-trip JSON check
        payload = json.loads(final.model_dump_json())
        assert payload["route"] == "hybrid"
        assert payload["status"] == "answered"
    finally:
        store.close()


def test_response_assembly_blocks_rejected_evidence_and_failed_calculations() -> None:
    """Response-level regression test for Defects A & B: rejected facts/calculations never leak."""
    from src.calculations import execute_grounded_calculation

    # Defect B scenario: ungrounded calculation (citations=[]) fails cleanly
    failed_calc = execute_grounded_calculation(
        CalculationPlan(
            operation="relative_percentage_change",
            operand_names=["baseline_accuracy", "proposed_accuracy"],
        ),
        [
            ExtractedFact(name="baseline_accuracy", value=72, unit="%", source_chunk="fake_a"),
            ExtractedFact(name="proposed_accuracy", value=81, unit="%", source_chunk="fake_b"),
        ],
        [],
    )
    assert failed_calc.status == "invalid_evidence"

    resp = assemble_final_response(
        query="Calculate relative improvement from 72% to 81% in the reports.",
        route="hybrid",
        agent="ResearchAgent -> GeneralAgent",
        agents_used=["ResearchAgent", "GeneralAgent"],
        answer_body="Insufficient verified evidence to perform a grounded calculation.",
        tools_used=["search_documents"],
        execution_metrics=_metrics(),
        rag_used=True,
        citations=failed_calc.citations,
        calculation=failed_calc,
        status="insufficient_evidence",
    )
    assert resp.status == "insufficient_evidence"
    assert resp.retrieved_chunks == []
    assert "Formula:" not in resp.answer
    assert "12.5" not in resp.answer
    assert "No supporting passages accepted." in resp.answer

    # Standalone general arithmetic remains usable without RAG
    arith_resp = assemble_final_response(
        query="Compute ((81 - 72) / 72) * 100",
        route="calculation",
        agent="GeneralAgent",
        agents_used=["GeneralAgent"],
        answer_body="12.5",
        tools_used=["calculator"],
        execution_metrics=_metrics(),
        rag_used=False,
    )
    assert arith_resp.rag_used is False
    assert arith_resp.retrieved_chunks == []
    assert "Evidence:" not in arith_resp.answer
    assert arith_resp.answer == "12.5"
