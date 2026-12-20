"""Offline diagnostic & regression tests for Phase 7B live failures (E05, E07, E10, timeouts)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from eval.offline_eval import (
    OfflineScriptedModel,
    _chunk_id_containing,
    _json_msg,
    _tool_msg,
)
from src.agents.provider import create_openrouter_model
from src.config import ROOT, Settings
from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import OfflineHashEmbeddingService
from src.rag.ingest import ingest
from src.rag.store import Store
from src.schemas import QueryRoute, RoutingDecision
from src.workflow import (
    build_workflow,
    is_underspecified_comparison_or_calculation,
    run_query,
)

BASE_QUOTE = "The baseline classifier achieved 80% accuracy on the held-out test set."
PROP_QUOTE = "The proposed classifier achieved 90% accuracy on the same held-out test set."
NFC_QUOTE = (
    "Unicode NFC normalization preserves Greek letters (`alpha`, `beta`, `Delta`), "
    "equations, scientific notation (`1.5e-4`), negative numbers (`-12.5`), "
    "and Markdown code indentation."
)


def _setup_store(tmp_path: Path) -> tuple[Store, OfflineHashEmbeddingService, Settings]:
    cfg = Settings(
        openrouter_api_key=SecretStr("sk-or-v1-testsecretkey9876543210abcdef"),
        openrouter_model="nvidia/nemotron-3.5-super-vl:free",
        database_path=tmp_path / "kb.duckdb",
        agno_database_path=tmp_path / "agno.db",
    )
    tok = DeterministicTestTokenizer()
    svc = OfflineHashEmbeddingService()
    store = Store(cfg.database_path, offline=True, settings=cfg)
    ingest(
        store, ROOT / "data" / "sample_docs", settings=cfg, tokenizer=tok, generate_embeddings=False
    )
    store.embed_pending_documents(svc)
    return store, svc, cfg


def _hybrid_route_msg() -> Any:
    return _json_msg(
        {
            "route": "hybrid",
            "requires_retrieval": True,
            "required_tools": ["search_documents", "calculator"],
            "document_scope": None,
            "routing_reason": "Compare baseline and proposed test accuracy.",
        }
    )


def _hybrid_plan_msg() -> Any:
    return _json_msg(
        {
            "can_calculate": True,
            "operation": "relative_percentage_change",
            "operand_names": ["baseline_test_accuracy", "proposed_test_accuracy"],
            "precision": 4,
            "explanation": "Compute relative improvement from baseline to proposed accuracy.",
        }
    )


def test_e05_multi_search_short_quotes_omitted_fact_quotes_and_rejections(tmp_path: Path) -> None:
    store, svc, cfg = _setup_store(tmp_path)
    try:
        base_cid = _chunk_id_containing(store, "baseline.md", "80% accuracy")
        prop_cid = _chunk_id_containing(store, "proposed.md", "90% accuracy")
        e05_query = (
            "According to the experimental reports, calculate the relative accuracy "
            "improvement from the baseline model to the proposed model."
        )

        # Case 1: TWO separate tool searches (baseline.md then proposed.md) + valid facts.
        # Previously, search #2 overwrote ctx.latest_retrieval and rejected baseline.md!
        script_multi = OfflineScriptedModel(
            [
                _hybrid_route_msg(),
                _tool_msg(
                    "search_documents",
                    {"query": "baseline accuracy held-out test set", "filenames": ["baseline.md"]},
                    call_id="c1",
                ),
                _tool_msg(
                    "search_documents",
                    {"query": "proposed accuracy held-out test set", "filenames": ["proposed.md"]},
                    call_id="c2",
                ),
                _json_msg(
                    {
                        "sufficient_evidence": True,
                        "answer": "Baseline achieved 80% and proposed achieved 90% test accuracy.",
                        "citations": [
                            {"chunk_id": base_cid, "quote": BASE_QUOTE},
                            {"chunk_id": prop_cid, "quote": PROP_QUOTE},
                        ],
                        "facts": [
                            {
                                "name": "baseline_test_accuracy",
                                "value": 80,
                                "unit": "%",
                                "source_chunk": base_cid,
                                "quote": BASE_QUOTE,
                            },
                            {
                                "name": "proposed_test_accuracy",
                                "value": 90,
                                "unit": "%",
                                "source_chunk": prop_cid,
                                "quote": PROP_QUOTE,
                            },
                        ],
                        "missing_information": [],
                        "conflicts": [],
                    }
                ),
                _hybrid_plan_msg(),
            ]
        )
        wf = build_workflow(store, svc, model_factory=lambda: script_multi, settings=cfg)
        r1 = run_query(wf, e05_query)
        assert r1.status == "answered"
        assert r1.agents_used == ["ResearchAgent", "GeneralAgent"]
        assert r1.tools_used == ["search_documents", "calculator"]
        assert "12.5%" in r1.answer
        assert "10 percentage points" in r1.answer
        assert {c.filename for c in r1.retrieved_chunks} == {"baseline.md", "proposed.md"}
        diag1 = r1.execution_metrics.research_diagnostics
        assert diag1 is not None
        assert diag1.reformulation_count == 1
        assert diag1.facts_after_validation == 2
        assert diag1.abstention_branch is None
        assert "research_diagnostics" not in r1.answer

        # Case 2: Short numerical quotes ("80%", "90%") + omitted fact.quote inheriting citation
        script_short = OfflineScriptedModel(
            [
                _hybrid_route_msg(),
                _tool_msg(
                    "search_documents",
                    {"query": "baseline accuracy", "filenames": ["baseline.md"]},
                    call_id="c1",
                ),
                _tool_msg(
                    "search_documents",
                    {"query": "proposed accuracy", "filenames": ["proposed.md"]},
                    call_id="c2",
                ),
                _json_msg(
                    {
                        "sufficient_evidence": True,
                        "answer": "Baseline achieved 80% and proposed achieved 90% test accuracy.",
                        "citations": [
                            {"chunk_id": base_cid, "quote": "80%"},
                            {"chunk_id": prop_cid, "quote": "90%"},
                        ],
                        "facts": [
                            {
                                "name": "baseline_test_accuracy",
                                "value": 80,
                                "unit": "%",
                                "source_chunk": base_cid,
                            },
                            {
                                "name": "proposed_test_accuracy",
                                "value": 90,
                                "unit": "%",
                                "source_chunk": prop_cid,
                            },
                        ],
                        "missing_information": [],
                        "conflicts": [],
                    }
                ),
                _hybrid_plan_msg(),
            ]
        )
        wf2 = build_workflow(store, svc, model_factory=lambda: script_short, settings=cfg)
        r2 = run_query(wf2, e05_query)
        assert r2.status == "answered"
        assert "12.5%" in r2.answer

        # Case 3a: Valid baseline + proposed citations with omitted facts (facts=[]) ->
        # strict deterministic fact recovery extracts both operands and reaches GeneralAgent.
        script_no_facts_recovered = OfflineScriptedModel(
            [
                _hybrid_route_msg(),
                _tool_msg("search_documents", {"query": "baseline proposed accuracy"}),
                _json_msg(
                    {
                        "sufficient_evidence": True,
                        "answer": "Baseline achieved 80% and proposed achieved 90% accuracy.",
                        "citations": [
                            {"chunk_id": base_cid, "quote": BASE_QUOTE},
                            {"chunk_id": prop_cid, "quote": PROP_QUOTE},
                        ],
                        "facts": [],
                        "missing_information": [],
                        "conflicts": [],
                    }
                ),
                _json_msg(
                    {
                        "can_calculate": True,
                        "operation": "relative_percentage_change",
                        "operand_names": ["baseline_accuracy", "proposed_accuracy"],
                        "precision": 4,
                        "explanation": "Relative accuracy improvement baseline->proposed.",
                    }
                ),
            ]
        )
        wf3a = build_workflow(
            store, svc, model_factory=lambda: script_no_facts_recovered, settings=cfg
        )
        r3a = run_query(wf3a, e05_query)
        assert r3a.status == "answered"
        assert "12.5%" in r3a.answer
        assert "calculator" in r3a.tools_used
        assert r3a.execution_metrics.research_diagnostics is not None
        assert r3a.execution_metrics.research_diagnostics.deterministic_fact_recovery_used is True

        # Case 3b: Only one numerical citation with facts=[] -> hybrid still abstains safely
        script_one_cit_no_facts = OfflineScriptedModel(
            [
                _hybrid_route_msg(),
                _tool_msg("search_documents", {"query": "baseline proposed accuracy"}),
                _json_msg(
                    {
                        "sufficient_evidence": True,
                        "answer": "Baseline achieved 80% accuracy.",
                        "citations": [
                            {"chunk_id": base_cid, "quote": BASE_QUOTE},
                        ],
                        "facts": [],
                        "missing_information": [],
                        "conflicts": [],
                    }
                ),
            ]
        )
        wf3 = build_workflow(
            store, svc, model_factory=lambda: script_one_cit_no_facts, settings=cfg
        )
        r3 = run_query(wf3, e05_query)
        assert r3.status == "insufficient_evidence"
        assert "calculator" not in r3.tools_used
        assert r3.execution_metrics.research_diagnostics is not None
        assert r3.execution_metrics.research_diagnostics.abstention_branch == (
            "hybrid_insufficient_facts"
        )
        assert (
            r3.execution_metrics.research_diagnostics.deterministic_fact_recovery_attempted is True
        )
        assert r3.execution_metrics.research_diagnostics.deterministic_fact_recovery_used is False

        # Case 4: Wrong metric identity (precision instead of accuracy) -> strictly rejected
        script_wrong_metric = OfflineScriptedModel(
            [
                _hybrid_route_msg(),
                _tool_msg("search_documents", {"query": "baseline proposed accuracy"}),
                _json_msg(
                    {
                        "sufficient_evidence": True,
                        "answer": "Baseline precision was 80% and proposed precision was 90%.",
                        "citations": [],
                        "facts": [
                            {
                                "name": "baseline_test_precision",
                                "value": 80,
                                "unit": "%",
                                "source_chunk": base_cid,
                                "quote": BASE_QUOTE,
                            },
                            {
                                "name": "proposed_test_precision",
                                "value": 90,
                                "unit": "%",
                                "source_chunk": prop_cid,
                                "quote": PROP_QUOTE,
                            },
                        ],
                        "missing_information": [],
                        "conflicts": [],
                    }
                ),
            ]
        )
        wf4 = build_workflow(store, svc, model_factory=lambda: script_wrong_metric, settings=cfg)
        r4 = run_query(wf4, e05_query)
        assert r4.status == "insufficient_evidence"
        assert "calculator" not in r4.tools_used
        d4 = r4.execution_metrics.research_diagnostics
        assert d4 is not None
        assert d4.abstention_branch == "fact_validation_failed"
        assert "METRIC_OR_QUALIFIER_MISMATCH" in d4.evidence_rejection_codes

        # Case 5: Tool results present but model claims sufficient_evidence=False
        script_model_abstain = OfflineScriptedModel(
            [
                _hybrid_route_msg(),
                _tool_msg("search_documents", {"query": "baseline proposed accuracy"}),
                _json_msg(
                    {
                        "sufficient_evidence": False,
                        "answer": "Could not verify both operands.",
                        "citations": [],
                        "facts": [],
                        "missing_information": ["Missing operands."],
                        "conflicts": [],
                    }
                ),
            ]
        )
        wf5 = build_workflow(store, svc, model_factory=lambda: script_model_abstain, settings=cfg)
        r5 = run_query(wf5, e05_query)
        assert r5.status == "insufficient_evidence"
        d5 = r5.execution_metrics.research_diagnostics
        assert d5 is not None
        assert d5.retrieval_candidate_count > 0
        assert d5.candidate_sufficient_evidence is False
        assert d5.abstention_branch == "model_claimed_insufficient"
    finally:
        store.close()


def test_e10_non_numerical_paraphrase_succeeds_with_empty_or_string_facts(tmp_path: Path) -> None:
    store, svc, cfg = _setup_store(tmp_path)
    try:
        nfc_cid = _chunk_id_containing(store, "notes.md", "Unicode NFC normalization")
        e10_query = (
            "How does text cleaning in our notes avoid corrupting "
            "Greek characters and math symbols?"
        )

        # Subcase A: facts=[] + valid verbatim non-numerical citation
        # Subcase B: non-numerical string fact in facts + valid verbatim citation (E10 bug!)
        for facts_payload in (
            [],
            [
                {
                    "name": "normalization_method",
                    "value": "Unicode NFC",
                    "unit": "",
                    "source_chunk": nfc_cid,
                    "quote": NFC_QUOTE,
                }
            ],
        ):
            script = OfflineScriptedModel(
                [
                    _json_msg(
                        {
                            "route": "document",
                            "requires_retrieval": True,
                            "required_tools": ["search_documents"],
                            "document_scope": ["notes.md"],
                            "routing_reason": "Lookup normalization notes.",
                        }
                    ),
                    _tool_msg(
                        "search_documents",
                        {
                            "query": "Unicode NFC normalization Greek letters",
                            "filenames": ["notes.md"],
                        },
                    ),
                    _json_msg(
                        {
                            "sufficient_evidence": True,
                            "answer": (
                                "Document preprocessing uses Unicode NFC normalization, which "
                                "preserves Greek letters, equations, and scientific notation."
                            ),
                            "citations": [{"chunk_id": nfc_cid, "quote": NFC_QUOTE}],
                            "facts": facts_payload,
                            "missing_information": [],
                            "conflicts": [],
                        }
                    ),
                ]
            )
            wf = build_workflow(store, svc, model_factory=lambda s=script: s, settings=cfg)
            resp = run_query(wf, e10_query)
            assert resp.status == "answered"
            assert len(resp.retrieved_chunks) == 1
            assert resp.retrieved_chunks[0].filename == "notes.md"
            assert "NFC" in resp.answer
            assert "Evidence:" in resp.answer
            assert "notes.md" in resp.answer
            assert "section=" in resp.answer
            assert "cosine=" in resp.answer
            diag = resp.execution_metrics.research_diagnostics
            assert diag is not None
            assert diag.citations_after_validation == 1
            assert diag.abstention_branch is None
    finally:
        store.close()


@pytest.mark.parametrize(
    ("query", "expected_ambiguous"),
    [
        ("Compare the results and compute the improvement.", True),
        ("Compare them.", True),
        ("Compute the percentage change from the report.", True),
        ("Calculate the relative accuracy improvement from baseline to proposed.", False),
        ("Compare baseline and proposed test accuracy.", False),
        (
            "According to the experimental reports, calculate the relative accuracy "
            "improvement from the baseline model to the proposed model.",
            False,
        ),
    ],
)
def test_e07_general_ambiguous_comparison_clarification_guard(
    tmp_path: Path,
    query: str,
    expected_ambiguous: bool,
) -> None:
    decision = RoutingDecision(
        route=QueryRoute.HYBRID,
        requires_retrieval=True,
        required_tools=["search_documents", "calculator"],
        document_scope=None,
        routing_reason="Model selected hybrid.",
    )
    is_ambig, _ = is_underspecified_comparison_or_calculation(query, decision)
    assert is_ambig is expected_ambiguous

    # End-to-end check: ambiguous query routes to clarification with 0 retrieval calls
    if expected_ambiguous:
        store, svc, cfg = _setup_store(tmp_path)
        try:
            script = OfflineScriptedModel(
                [
                    _json_msg(
                        {
                            "route": "hybrid",
                            "requires_retrieval": True,
                            "required_tools": ["search_documents", "calculator"],
                            "document_scope": None,
                            "routing_reason": "Model wrongly selected hybrid.",
                        }
                    )
                ]
            )
            wf = build_workflow(store, svc, model_factory=lambda s=script: s, settings=cfg)
            resp = run_query(wf, query)
            assert resp.route == QueryRoute.CLARIFICATION
            assert resp.status == "clarification_needed"
            assert resp.rag_used is False
            assert resp.execution_metrics.retrieval_count == 0
        finally:
            store.close()


def test_timeout_default_is_60s_and_timeout_preserves_retrieved_evidence(tmp_path: Path) -> None:
    assert Settings().request_timeout == 60

    store, svc, cfg = _setup_store(tmp_path)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-1",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": cfg.openrouter_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "route": "document",
                                        "requires_retrieval": True,
                                        "required_tools": ["search_documents"],
                                        "document_scope": ["baseline.md"],
                                        "routing_reason": "Lookup baseline accuracy.",
                                    }
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        if calls == 2:
            # ResearchAgent calls search_documents_tool cleanly, then synthesis times out
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-2",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": cfg.openrouter_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "tc_1",
                                        "type": "function",
                                        "function": {
                                            "name": "search_documents",
                                            "arguments": json.dumps(
                                                {"query": "baseline accuracy held-out test set"}
                                            ),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            )
        raise httpx.ReadTimeout("Simulated synthesis timeout")

    try:
        with httpx.Client(transport=httpx.MockTransport(handler)) as hc:
            wf = build_workflow(
                store,
                svc,
                model_factory=lambda: create_openrouter_model(cfg, http_client=hc),
                settings=cfg,
                max_transient_retries=0,
                sleep_fn=lambda _: None,
            )
            resp = run_query(wf, "What accuracy did the baseline report achieve?")
            assert resp.status == "error"
            assert resp.execution_metrics.provider_error_category == "timeout"
            assert len(resp.retrieved_chunks) > 0
            assert all(c.filename == "baseline.md" for c in resp.retrieved_chunks)
            assert "Evidence:" in resp.answer
            assert "baseline.md" in resp.answer
    finally:
        store.close()


def test_e2e_eval_case_ids_filtering() -> None:
    from eval.end_to_end_eval import run_end_to_end_evaluation

    cfg = Settings(openrouter_api_key=None, openrouter_model="nvidia/nemotron-3.5-super-vl:free")
    report = run_end_to_end_evaluation(
        model_id="nvidia/nemotron-3.5-super-vl:free",
        embedding_backend="fixture",
        max_requests=15,
        settings=cfg,
        case_ids=["E05", "E07", "E10"],
    )
    assert report["execution_status"] == "blocked_missing_api_key"
    assert report["summary"]["total"] == 3
    assert [c["id"] for c in report["cases"]] == ["E05", "E07", "E10"]

    with pytest.raises(ValueError, match="Unknown E2E case IDs"):
        run_end_to_end_evaluation(
            model_id="nvidia/nemotron-3.5-super-vl:free",
            embedding_backend="fixture",
            max_requests=15,
            settings=cfg,
            case_ids=["E05", "NOPE"],
        )
