"""Integration tests for Phase 5 native Agno Workflow routing, fast paths, and document scope."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import OfflineHashEmbeddingService
from src.rag.ingest import ingest_file
from src.rag.store import Store
from src.schemas import QueryRoute
from src.workflow import build_workflow, detect_fast_path, run_query
from tests.agno_test_helpers import (
    first_chunk_id,
    json_response,
    make_scripted_model_factory,
    tool_call_response,
)


def _setup_corpus(tmp_path: Path) -> tuple[Store, OfflineHashEmbeddingService, dict[str, str]]:
    store = Store(str(tmp_path / "routing.duckdb"), load_embedding_model=False)
    embedder = OfflineHashEmbeddingService(embedding_dimension=384)
    tok = DeterministicTestTokenizer()

    files = {
        "a": (
            "baseline.md",
            (
                "# Baseline\n\n"
                "The baseline classifier achieved 80% accuracy on the held-out test set.\n"
            ),
        ),
        "b": (
            "proposed.md",
            (
                "# Proposed\n\n"
                "The proposed classifier achieved 90% accuracy on the same held-out test set.\n"
            ),
        ),
        "c": (
            "restricted.md",
            "# Restricted\n\nThe restricted model achieved 99% accuracy on secret benchmark Z.\n",
        ),
    }
    ids: dict[str, str] = {}
    for key, (name, text) in files.items():
        p = tmp_path / name
        p.write_text(text, encoding="utf-8")
        res = ingest_file(store, p, tokenizer=tok, generate_embeddings=False)
        assert res.document_id is not None
        ids[key] = res.document_id
    store.embed_pending_documents(embedder)
    return store, embedder, ids


@pytest.mark.parametrize(
    ("query", "expected_answer"),
    [
        ("18 * 24 + 7", "439"),
        ("Compute 18 * 24 + 7", "439"),
        ("Calculate 2400 * 0.15", "360"),
        ("(100 + 50) / 3", "50"),
    ],
)
def test_fast_path_pure_arithmetic_zero_llm_zero_rag(
    tmp_path: Path, query: str, expected_answer: str
) -> None:
    store, embedder, _ = _setup_corpus(tmp_path)
    try:
        # Empty model factory proves ZERO LLM calls are attempted
        wf = build_workflow(store, embedder, model_factory=make_scripted_model_factory([]))
        resp = run_query(wf, query)
        assert resp.route == QueryRoute.CALCULATION
        assert resp.status == "answered"
        assert resp.answer == expected_answer
        assert resp.rag_used is False
        assert resp.retrieved_chunks == []
        assert resp.tools_used == ["calculator"]
        assert resp.execution_metrics.llm_call_count == 0
        assert resp.execution_metrics.retrieval_count == 0
        assert resp.execution_metrics.calculator_call_count == 1
        assert resp.execution_metrics.steps_executed == ["calculator_step", "finalize_step"]
    finally:
        store.close()


def test_fast_path_invalid_arithmetic_and_non_fast_path_queries(tmp_path: Path) -> None:
    # Document-dependent queries MUST NOT trigger fast paths
    for non_fast in [
        "Calculate the improvement reported in the paper.",
        "What is 15% of the budget mentioned in the document?",
        "Compare the accuracy of the two models.",
        "Explain how the authors calculated the loss.",
        "How many samples were used in the experiment?",
    ]:
        assert detect_fast_path(non_fast) is None

    store, embedder, _ = _setup_corpus(tmp_path)
    try:
        wf = build_workflow(store, embedder, model_factory=make_scripted_model_factory([]))
        bad = run_query(wf, "10 / 0")
        assert bad.route == QueryRoute.CALCULATION
        assert bad.status == "error"
        assert "DIVISION_BY_ZERO" in bad.answer
        assert bad.execution_metrics.llm_call_count == 0
    finally:
        store.close()


def test_fast_path_document_inventory_respects_allowed_scope(tmp_path: Path) -> None:
    store, embedder, ids = _setup_corpus(tmp_path)
    try:
        wf = build_workflow(store, embedder, model_factory=make_scripted_model_factory([]))

        count_resp = run_query(wf, "How many documents are indexed?")
        assert count_resp.route == QueryRoute.DOCUMENT_LOOKUP
        assert count_resp.status == "answered"
        assert "3 document(s)" in count_resp.answer
        assert count_resp.rag_used is False
        assert count_resp.execution_metrics.llm_call_count == 0
        assert count_resp.execution_metrics.retrieval_count == 0
        assert count_resp.execution_metrics.lookup_call_count == 1

        # Restricted metadata lookup: only A and B permitted -> restricted.md MUST NOT appear
        scoped_list = run_query(
            wf,
            "List the indexed documents.",
            allowed_document_ids=[ids["a"], ids["b"]],
        )
        assert scoped_list.status == "answered"
        assert "baseline.md" in scoped_list.answer
        assert "proposed.md" in scoped_list.answer
        assert "restricted.md" not in scoped_list.answer
        assert scoped_list.execution_metrics.llm_call_count == 0
    finally:
        store.close()


def test_general_and_natural_language_calculation_routes(tmp_path: Path) -> None:
    store, embedder, _ = _setup_corpus(tmp_path)
    try:
        # GENERAL route
        wf_gen = build_workflow(
            store,
            embedder,
            model_factory=make_scripted_model_factory(
                [
                    [
                        json_response(
                            {
                                "route": "general",
                                "requires_retrieval": False,
                                "required_tools": [],
                                "document_scope": None,
                                "routing_reason": "General ML concept explanation.",
                            }
                        )
                    ],
                    [
                        json_response(
                            {
                                "answer": (
                                    "Gradient descent iteratively updates parameters opposite "
                                    "the loss gradient."
                                )
                            }
                        )
                    ],
                ]
            ),
        )
        gen = run_query(wf_gen, "Explain gradient descent briefly.")
        assert gen.route == QueryRoute.GENERAL
        assert gen.status == "answered"
        assert gen.rag_used is False
        assert gen.retrieved_chunks == []
        assert "Evidence:" not in gen.answer
        assert gen.agents_used == ["GeneralAgent"]
        assert gen.execution_metrics.llm_call_count == 2
        assert gen.execution_metrics.retrieval_count == 0
        assert gen.execution_metrics.steps_executed == ["general_step", "finalize_step"]

        # Natural-language CALCULATION route via GeneralAgent + native calculator tool call
        wf_calc = build_workflow(
            store,
            embedder,
            model_factory=make_scripted_model_factory(
                [
                    [
                        json_response(
                            {
                                "route": "calculation",
                                "requires_retrieval": False,
                                "required_tools": ["calculator"],
                                "document_scope": None,
                                "routing_reason": "Standalone natural-language arithmetic.",
                            }
                        )
                    ],
                    [
                        tool_call_response("tracked_calculator", {"expression": "2400 * 0.15"}),
                        json_response({"answer": "360", "calculation_expression": "2400 * 0.15"}),
                    ],
                ]
            ),
        )
        calc = run_query(wf_calc, "What is fifteen percent of two thousand four hundred?")
        assert calc.route == QueryRoute.CALCULATION
        assert calc.status == "answered"
        assert calc.answer == "360"
        assert calc.rag_used is False
        assert calc.tools_used == ["calculator"]
        assert calc.execution_metrics.native_tool_calling_used is True
        assert calc.execution_metrics.retrieval_count == 0
        assert calc.execution_metrics.llm_call_count == 3  # 1 coord + 2 general (tool + answer)
    finally:
        store.close()


def test_document_route_and_scope_matrix_all_ten_cases(tmp_path: Path) -> None:
    """Exercise all 10 required document scope cases from Phase 5 Section 8."""
    store, embedder, ids = _setup_corpus(tmp_path)
    try:
        # Retrieve baseline chunk ID for scripted citation
        base_chunk_id = first_chunk_id(store, ids["a"])
        prop_chunk_id = first_chunk_id(store, ids["b"])

        # Case 1 (no app scope, model scope=None) & Case 3 (model requests only A)
        for app_scope, model_scope, expected_doc in [
            (None, None, "baseline.md"),
            ([ids["a"], ids["b"]], None, "baseline.md"),
            ([ids["a"], ids["b"]], ["baseline.md"], "baseline.md"),
            # Case 4: App allows [A, B], model requests [B, C(unauthorized)] -> only B, never C
            ([ids["a"], ids["b"]], [ids["b"], ids["c"]], "proposed.md"),
        ]:
            target_cid = base_chunk_id if expected_doc == "baseline.md" else prop_chunk_id
            target_quote = (
                "The baseline classifier achieved 80% accuracy on the held-out test set."
                if expected_doc == "baseline.md"
                else "The proposed classifier achieved 90% accuracy on the same held-out test set."
            )
            wf = build_workflow(
                store,
                embedder,
                model_factory=make_scripted_model_factory(
                    [
                        [
                            json_response(
                                {
                                    "route": "document",
                                    "requires_retrieval": True,
                                    "required_tools": ["search_documents"],
                                    "document_scope": model_scope,
                                    "routing_reason": "Document factual question.",
                                }
                            )
                        ],
                        [
                            tool_call_response(
                                "search_documents_tool",
                                {"query": f"{expected_doc} accuracy", "top_k": 4},
                            ),
                            json_response(
                                {
                                    "sufficient_evidence": True,
                                    "answer": target_quote,
                                    "citations": [{"chunk_id": target_cid, "quote": target_quote}],
                                    "facts": [],
                                }
                            ),
                        ],
                    ]
                ),
            )
            resp = run_query(
                wf,
                f"What accuracy is reported in {expected_doc}?",
                allowed_document_ids=app_scope,
            )
            assert resp.route == QueryRoute.DOCUMENT
            assert resp.status == "answered"
            assert resp.rag_used is True
            assert any(c.filename == expected_doc for c in resp.retrieved_chunks)
            assert all(c.filename != "restricted.md" for c in resp.retrieved_chunks)
            assert "Evidence:" in resp.answer

        # Case 5 (empty app scope []), Case 6 (empty model scope []), Case 7 (unknown doc)
        for app_scope, model_scope in [
            ([], None),
            (None, []),
            (None, ["nonexistent_paper.pdf"]),
        ]:
            wf_blocked = build_workflow(
                store,
                embedder,
                model_factory=make_scripted_model_factory(
                    [
                        [
                            json_response(
                                {
                                    "route": "document",
                                    "requires_retrieval": True,
                                    "required_tools": ["search_documents"],
                                    "document_scope": model_scope,
                                    "routing_reason": "Document query.",
                                }
                            )
                        ]
                    ]
                ),
            )
            res = run_query(
                wf_blocked, "What accuracy was achieved?", allowed_document_ids=app_scope
            )
            assert res.status == "clarification_needed"
            assert res.rag_used is False
            assert res.execution_metrics.retrieval_count == 0
            assert res.execution_metrics.steps_executed == ["clarification_step", "finalize_step"]

        # Case 10: Hybrid request requiring excluded document -> blocked at scope check
        wf_hyb_excl = build_workflow(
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
                                "document_scope": [ids["c"]],
                                "routing_reason": "Hybrid query targeting restricted doc.",
                            }
                        )
                    ]
                ]
            ),
        )
        res_excl = run_query(
            wf_hyb_excl,
            "Calculate improvement in restricted.md",
            allowed_document_ids=[ids["a"], ids["b"]],
        )
        assert res_excl.status == "clarification_needed"
        assert res_excl.execution_metrics.retrieval_count == 0
    finally:
        store.close()

    # Case 8: Empty knowledge base -> controlled clarification, 0 retrieval
    empty_store = Store(str(tmp_path / "empty.duckdb"), load_embedding_model=False)
    try:
        wf_empty = build_workflow(
            empty_store,
            embedder,
            model_factory=make_scripted_model_factory(
                [
                    [
                        json_response(
                            {
                                "route": "document",
                                "requires_retrieval": True,
                                "required_tools": ["search_documents"],
                                "document_scope": None,
                                "routing_reason": "Document question.",
                            }
                        )
                    ]
                ]
            ),
        )
        res_empty = run_query(wf_empty, "What is in the reports?")
        assert res_empty.status == "clarification_needed"
        assert "No documents" in res_empty.answer
        assert res_empty.execution_metrics.retrieval_count == 0
    finally:
        empty_store.close()
