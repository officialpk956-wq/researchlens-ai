"""End-to-end integration test combining REAL cached BGE retrieval with native Agno Workflow.

NOTE:
- Retrieval, embeddings (BAAI/bge-small-en-v1.5, local_files_only=True), DuckDB cosine search,
  Agno Workflow/Router/Agent execution, Phase 4 evidence validation, grounded Decimal calculation,
  and response assembly are ALL REAL.
- Model-generated decisions (RoutingDecision, CandidateResearchOutput, HybridCalculationDecision)
  are simulated via ScriptedAgnoModel so this test runs deterministically offline without
  OpenRouter credentials. This is NOT live OpenRouter verification.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from agno.models.message import Message

from src.rag.chunking import load_hf_tokenizer
from src.rag.embeddings import BGEEmbeddingService
from src.rag.ingest import ingest
from src.rag.store import Store
from src.schemas import QueryRoute
from src.workflow import build_workflow, run_query
from tests.agno_test_helpers import (
    json_response,
    make_scripted_model_factory,
    tool_call_response,
)

SAMPLE_DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_docs"


def test_real_bge_retrieval_with_native_agno_hybrid_workflow(tmp_path: Path) -> None:
    """Real BGE-small-en-v1.5 + DuckDB + native Agno Workflow + deterministic model double."""
    store = Store(str(tmp_path / "real_bge_wf.duckdb"), load_embedding_model=False)
    tokenizer = load_hf_tokenizer("BAAI/bge-small-en-v1.5", local_files_only=True)
    embedder = BGEEmbeddingService(local_files_only=True)
    try:
        results = ingest(store, SAMPLE_DOCS_DIR, tokenizer=tokenizer, generate_embeddings=False)
        assert len(results) == 4
        store.embed_pending_documents(embedder)

        def _research_after_real_bge_search(messages: list[Message]):
            # Inspect the ACTUAL tool output returned by real BGE + DuckDB search_documents_tool
            tool_msgs = [m for m in messages if m.role == "tool"]
            assert tool_msgs, "Expected real search_documents_tool output in agent messages"
            raw_tool = str(tool_msgs[-1].content)
            try:
                payload = json.loads(raw_tool)
            except json.JSONDecodeError:
                payload = ast.literal_eval(raw_tool)
            assert payload["status"] == "ok"
            assert payload["is_fixture_backend"] is False
            chunks = payload["selected_chunks"]
            base_c = next(c for c in chunks if c["filename"] == "baseline.md")
            prop_c = next(c for c in chunks if c["filename"] == "proposed.md")
            base_q = "The baseline classifier achieved 80% accuracy on the held-out test set."
            prop_q = "The proposed classifier achieved 90% accuracy on the same held-out test set."
            return json_response(
                {
                    "sufficient_evidence": True,
                    "answer": "Baseline accuracy is 80% and proposed accuracy is 90%.",
                    "citations": [
                        {"chunk_id": base_c["chunk_id"], "quote": base_q},
                        {"chunk_id": prop_c["chunk_id"], "quote": prop_q},
                    ],
                    "facts": [
                        {
                            "name": "baseline_accuracy",
                            "value": 80,
                            "unit": "%",
                            "source_chunk": base_c["chunk_id"],
                            "quote": base_q,
                            "context": "held-out test set",
                            "metric_direction": "higher_is_better",
                        },
                        {
                            "name": "proposed_accuracy",
                            "value": 90,
                            "unit": "%",
                            "source_chunk": prop_c["chunk_id"],
                            "quote": prop_q,
                            "context": "held-out test set",
                            "metric_direction": "higher_is_better",
                        },
                    ],
                }
            )

        wf = build_workflow(
            store,
            embedder,
            model_factory=make_scripted_model_factory(
                [
                    [
                        json_response(
                            {
                                "route": "hybrid",
                                "requires_retrieval": True,
                                "required_tools": ["search_documents", "calculator"],
                                "document_scope": None,
                                "routing_reason": (
                                    "Requires retrieving baseline/proposed accuracies and "
                                    "computing relative improvement."
                                ),
                            }
                        )
                    ],
                    [
                        tool_call_response(
                            "search_documents_tool",
                            {
                                "query": (
                                    "baseline and proposed classifier accuracy on held-out test set"
                                ),
                                "top_k": 4,
                            },
                        ),
                        _research_after_real_bge_search,
                    ],
                    [
                        json_response(
                            {
                                "can_calculate": True,
                                "operation": "relative_percentage_change",
                                "operand_names": ["baseline_accuracy", "proposed_accuracy"],
                                "precision": 4,
                                "explanation": (
                                    "Compute relative accuracy improvement from baseline to "
                                    "proposed."
                                ),
                            }
                        )
                    ],
                ]
            ),
        )

        resp = run_query(
            wf,
            "According to the experimental reports, calculate the relative improvement "
            "in accuracy between the baseline and proposed models.",
        )

        assert resp.route == QueryRoute.HYBRID
        assert resp.status == "answered"
        assert resp.agents_used == ["ResearchAgent", "GeneralAgent"]
        assert resp.rag_used is True
        assert set(resp.tools_used) == {"search_documents", "calculator"}
        assert len(resp.retrieved_chunks) == 2
        assert {c.filename for c in resp.retrieved_chunks} == {"baseline.md", "proposed.md"}
        assert "12.5 %" in resp.answer
        assert "10 percentage points" in resp.answer
        assert "Formula:" in resp.answer
        assert "Evidence:" in resp.answer
        assert resp.execution_metrics.steps_executed == [
            "research_step",
            "general_step",
            "finalize_step",
        ]
        assert resp.execution_metrics.retrieval_count == 1
        assert resp.execution_metrics.calculator_call_count == 1
        assert resp.execution_metrics.llm_call_count == 4
        assert resp.execution_metrics.native_tool_calling_used is True
    finally:
        store.close()
