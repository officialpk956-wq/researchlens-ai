"""Phase 7B mock HTTP tests for provider failures, budgets, redaction, and eval runners."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from eval.end_to_end_eval import run_end_to_end_evaluation
from eval.model_selection_eval import run_model_selection
from eval.offline_eval import OfflineScriptedModel, _json_msg
from src.agents.provider import InferenceBudget, create_openrouter_model
from src.config import ROOT, Settings
from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import OfflineHashEmbeddingService
from src.rag.ingest import ingest
from src.rag.store import Store
from src.workflow import build_workflow, run_query

_DUMMY_KEY = "sk-or-v1-testsecretkey9876543210abcdef"


def _chat_completion_json(
    content: str, *, model: str = "nvidia/nemotron-3.5-super-vl:free"
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }


def _make_store_and_settings(tmp_path: Path) -> tuple[Store, OfflineHashEmbeddingService, Settings]:
    cfg = Settings(
        openrouter_api_key=SecretStr(_DUMMY_KEY),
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


@pytest.mark.parametrize(
    ("status_code", "body_msg", "expected_cat", "expected_http_calls", "expected_retries"),
    [
        (401, f"Unauthorized key {_DUMMY_KEY}", "authentication_error", 1, 0),
        (402, "Insufficient credits", "insufficient_credits", 1, 0),
        (429, "Rate limit exceeded", "rate_limited", 2, 1),
        (503, "Service unavailable", "provider_server_error", 2, 1),
    ],
)
def test_mock_transport_http_errors_retry_ownership_and_redaction(
    tmp_path: Path,
    status_code: int,
    body_msg: str,
    expected_cat: str,
    expected_http_calls: int,
    expected_retries: int,
) -> None:
    store, svc, cfg = _make_store_and_settings(tmp_path)
    runs_log = tmp_path / "runs.jsonl"
    transport_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal transport_calls
        transport_calls += 1
        return httpx.Response(status_code, json={"error": {"message": body_msg}})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        wf = build_workflow(
            store,
            svc,
            model_factory=lambda: create_openrouter_model(cfg, http_client=http_client),
            settings=cfg,
            max_transient_retries=1,
            sleep_fn=lambda _: None,
            runs_log_path=runs_log,
        )
        resp = run_query(wf, "Explain bias vs variance briefly.")
        assert resp.status == "error"
        assert resp.execution_metrics.provider_error_category == expected_cat
        assert resp.execution_metrics.provider_retry_count == expected_retries
        assert transport_calls == expected_http_calls
        assert resp.execution_metrics.llm_call_count == transport_calls
        # Key must NEVER appear in answer, JSON payload, or persisted run log
        assert _DUMMY_KEY not in resp.answer
        assert _DUMMY_KEY not in resp.model_dump_json()
        if runs_log.exists():
            assert _DUMMY_KEY not in runs_log.read_text(encoding="utf-8")
    finally:
        http_client.close()
        store.close()


def test_mock_transport_timeout_invalid_json_missing_tool_fallback_and_budget(
    tmp_path: Path,
) -> None:
    store, svc, cfg = _make_store_and_settings(tmp_path)
    try:
        # 1. Timeout -> bounded retry (1 initial + 1 retry = 2 transport calls)
        timeout_calls = 0

        def timeout_handler(request: httpx.Request) -> httpx.Response:
            nonlocal timeout_calls
            timeout_calls += 1
            raise httpx.ReadTimeout("Simulated read timeout")

        with httpx.Client(transport=httpx.MockTransport(timeout_handler)) as hc:
            wf = build_workflow(
                store,
                svc,
                model_factory=lambda: create_openrouter_model(cfg, http_client=hc),
                settings=cfg,
                max_transient_retries=1,
                sleep_fn=lambda _: None,
            )
            r_to = run_query(wf, "Explain bias vs variance briefly.")
            assert r_to.status == "error"
            assert r_to.execution_metrics.provider_error_category == "timeout"
            assert timeout_calls == 2
            assert r_to.execution_metrics.llm_call_count == 2

        # 2. Invalid JSON -> bounded repair (1 initial malformed + 1 repair = 2 calls)
        repair_calls = 0

        def repair_handler(request: httpx.Request) -> httpx.Response:
            nonlocal repair_calls
            repair_calls += 1
            if repair_calls == 1:
                return httpx.Response(200, json=_chat_completion_json("NOT VALID JSON {{{"))
            if repair_calls == 2:
                return httpx.Response(
                    200,
                    json=_chat_completion_json(
                        json.dumps(
                            {
                                "route": "general",
                                "requires_retrieval": False,
                                "required_tools": [],
                                "document_scope": None,
                                "routing_reason": "General explanation.",
                            }
                        )
                    ),
                )
            return httpx.Response(
                200,
                json=_chat_completion_json(json.dumps({"answer": "Bias vs variance explained."})),
            )

        with httpx.Client(transport=httpx.MockTransport(repair_handler)) as hc:
            wf = build_workflow(
                store,
                svc,
                model_factory=lambda: create_openrouter_model(cfg, http_client=hc),
                settings=cfg,
                max_transient_retries=0,
                sleep_fn=lambda _: None,
            )
            r_rep = run_query(wf, "Explain bias vs variance briefly.")
            assert r_rep.status == "answered"
            assert r_rep.execution_metrics.repair_count == 1
            assert repair_calls == 3
            assert r_rep.execution_metrics.llm_call_count == 3

        # 3. Missing native retrieval tool call -> controlled deterministic retrieval fallback
        base_chunk_id = store.db.execute(
            "SELECT c.chunk_id FROM chunks c JOIN documents d ON d.document_id = c.document_id "
            "WHERE d.filename = 'baseline.md' AND c.text LIKE '%80% accuracy%' LIMIT 1"
        ).fetchone()[0]
        fb_calls = 0

        def fallback_handler(request: httpx.Request) -> httpx.Response:
            nonlocal fb_calls
            fb_calls += 1
            if fb_calls == 1:
                # Coordinator routes to document
                return httpx.Response(
                    200,
                    json=_chat_completion_json(
                        json.dumps(
                            {
                                "route": "document",
                                "requires_retrieval": True,
                                "required_tools": ["search_documents"],
                                "document_scope": ["baseline.md"],
                                "routing_reason": "Lookup baseline accuracy.",
                            }
                        )
                    ),
                )
            if fb_calls == 2:
                # ResearchAgent answers WITHOUT calling search_documents_tool!
                return httpx.Response(
                    200,
                    json=_chat_completion_json(
                        json.dumps(
                            {
                                "sufficient_evidence": True,
                                "answer": "Ungrounded guess 99%.",
                                "citations": [],
                                "facts": [],
                                "missing_information": [],
                                "conflicts": [],
                            }
                        )
                    ),
                )
            # Deterministic retrieval ran; fallback synthesis receives retrieved chunk
            return httpx.Response(
                200,
                json=_chat_completion_json(
                    json.dumps(
                        {
                            "sufficient_evidence": True,
                            "answer": "The baseline classifier achieved 80% accuracy.",
                            "citations": [
                                {
                                    "chunk_id": base_chunk_id,
                                    "quote": (
                                        "The baseline classifier achieved 80% accuracy "
                                        "on the held-out test set."
                                    ),
                                }
                            ],
                            "facts": [],
                            "missing_information": [],
                            "conflicts": [],
                        }
                    )
                ),
            )

        with httpx.Client(transport=httpx.MockTransport(fallback_handler)) as hc:
            wf = build_workflow(
                store,
                svc,
                model_factory=lambda: create_openrouter_model(cfg, http_client=hc),
                settings=cfg,
                max_transient_retries=0,
                sleep_fn=lambda _: None,
            )
            r_fb = run_query(wf, "What accuracy did the baseline report achieve?")
            assert r_fb.status == "answered"
            assert r_fb.execution_metrics.deterministic_fallback_used is True
            assert r_fb.execution_metrics.retrieval_count == 1
            assert r_fb.execution_metrics.retrieval_path == "vector"
            assert "80%" in r_fb.answer
            assert "99%" not in r_fb.answer
            assert fb_calls == 3

        # 4. Exhausted InferenceBudget stops live HTTP calls strictly at the cap
        budget = InferenceBudget(max_requests=1, label="test_cap")
        cap_calls = 0

        def cap_handler(request: httpx.Request) -> httpx.Response:
            nonlocal cap_calls
            cap_calls += 1
            return httpx.Response(
                200,
                json=_chat_completion_json(
                    json.dumps(
                        {
                            "route": "general",
                            "requires_retrieval": False,
                            "required_tools": [],
                            "document_scope": None,
                            "routing_reason": "General explanation.",
                        }
                    )
                ),
            )

        with httpx.Client(transport=httpx.MockTransport(cap_handler)) as hc:
            wf = build_workflow(
                store,
                svc,
                model_factory=lambda: create_openrouter_model(cfg, http_client=hc),
                settings=cfg,
                max_transient_retries=1,
                sleep_fn=lambda _: None,
                inference_budget=budget,
            )
            r_cap = run_query(wf, "Explain bias vs variance briefly.")
            assert r_cap.status == "error"
            assert r_cap.execution_metrics.provider_error_category == "budget_exhausted"
            assert cap_calls == 1
            assert budget.used == 1
            assert budget.exhausted is True
    finally:
        store.close()


def test_model_selection_and_e2e_runners_free_only_blocked_and_budget_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Paid models are strictly rejected
    with pytest.raises(ValueError, match="free-only"):
        run_model_selection(candidate_ids=["openai/gpt-4o"], embedding_backend="fixture")
    with pytest.raises(ValueError, match="free-only"):
        run_end_to_end_evaluation(model_id="openai/gpt-4o", embedding_backend="fixture")

    # 2. Missing API key returns clean blocked report with TBD live fields and 0 HTTP calls
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    no_key_cfg = Settings(_env_file=None, groq_api_key=None, openrouter_api_key=None)
    blocked_ms = run_model_selection(embedding_backend="fixture", settings=no_key_cfg)
    assert blocked_ms["execution_status"] == "blocked_missing_api_key"
    assert blocked_ms["fast_path_evaluation"]["passed"] == 3
    assert blocked_ms["fast_path_evaluation"]["total"] == 3
    assert blocked_ms["fast_path_evaluation"]["llm_calls"] == 0
    assert blocked_ms["budget"]["used_requests"] == 0
    assert all(c["routing_accuracy"] == "TBD" for c in blocked_ms["candidates"])

    blocked_e2e = run_end_to_end_evaluation(embedding_backend="fixture", settings=no_key_cfg)
    assert blocked_e2e["execution_status"] == "blocked_missing_api_key"
    assert blocked_e2e["budget"]["used_requests"] == 0
    assert blocked_e2e["summary"]["passed"] == "TBD"

    # 3. Budget stop and unavailable candidate visibility in model-selection runner
    def mock_factory(model_id: str) -> OfflineScriptedModel:
        return OfflineScriptedModel(
            [
                _json_msg(
                    {
                        "route": "general",
                        "requires_retrieval": False,
                        "required_tools": [],
                        "document_scope": None,
                        "routing_reason": "Test route.",
                    }
                )
            ]
        )

    capped = run_model_selection(
        candidate_ids=["nvidia/nemotron-3.5-super-vl:free", "openrouter/free"],
        embedding_backend="fixture",
        max_requests=2,
        per_candidate_cap=2,
        model_factory_for_id=mock_factory,
        sleep_fn=lambda _: None,
    )
    assert capped["execution_status"] == "completed"
    assert capped["budget"]["used_requests"] == 2
    assert capped["budget"]["exhausted"] is True
    assert len(capped["candidates"]) == 2
    assert capped["candidates"][0]["routing_accuracy"]["denominator"] == 15
    assert capped["candidates"][1]["routing_accuracy"]["denominator"] == 15


def _daily_quota_429_response() -> httpx.Response:
    return httpx.Response(
        429,
        json={
            "error": {
                "message": "Rate limit exceeded: free-models-per-day.",
                "code": 429,
                "metadata": {
                    "limit_source": "openrouter_free_tier_daily",
                    "headers": {
                        "X-RateLimit-Limit": "50",
                        "X-RateLimit-Remaining": "0",
                    },
                },
            }
        },
    )


def test_daily_quota_exhausted_no_retry_stops_candidates_and_preserves_zero_llm_cases(
    tmp_path: Path,
) -> None:
    store, svc, cfg = _make_store_and_settings(tmp_path)
    try:
        # 1. Provider adapter: daily quota 429 gets 0 retries (vs transient 429 which retries).
        daily_calls = 0

        def daily_handler(request: httpx.Request) -> httpx.Response:
            nonlocal daily_calls
            daily_calls += 1
            return _daily_quota_429_response()

        with httpx.Client(transport=httpx.MockTransport(daily_handler)) as hc:
            wf = build_workflow(
                store,
                svc,
                model_factory=lambda: create_openrouter_model(cfg, http_client=hc),
                settings=cfg,
                max_transient_retries=2,
                sleep_fn=lambda _: None,
            )
            r_daily = run_query(wf, "Explain bias vs variance briefly.")
            assert r_daily.status == "error"
            assert r_daily.execution_metrics.provider_error_category == "daily_quota_exhausted"
            assert r_daily.execution_metrics.provider_retry_count == 0
            assert daily_calls == 1
            assert r_daily.execution_metrics.llm_call_count == 1

        # 2. Model selection: candidate 1 completes RT01, hits daily quota on RT02 ->
        #    stops immediately, preserves RT01, and candidate 2 issues 0 HTTP calls.
        ms_calls = 0

        def ms_handler(request: httpx.Request) -> httpx.Response:
            nonlocal ms_calls
            ms_calls += 1
            if ms_calls == 1:
                return httpx.Response(
                    200,
                    json=_chat_completion_json(
                        json.dumps(
                            {
                                "route": "general",
                                "requires_retrieval": False,
                                "required_tools": [],
                                "document_scope": None,
                                "routing_reason": "General ML explanation.",
                            }
                        ),
                        model="z-ai/glm-5.3:free",
                    ),
                )
            return _daily_quota_429_response()

        with httpx.Client(transport=httpx.MockTransport(ms_handler)) as hc:
            ms_report = run_model_selection(
                candidate_ids=["z-ai/glm-5.3:free", "google/gemma-4-31b-it:free"],
                embedding_backend="fixture",
                max_requests=60,
                per_candidate_cap=30,
                settings=cfg,
                model_factory_for_id=lambda mid: create_openrouter_model(
                    cfg.model_copy(update={"openrouter_model": mid}),
                    http_client=hc,
                ),
                sleep_fn=lambda _: None,
            )

        assert ms_calls == 2  # 1 completed RT01 + 1 daily-quota 429 on RT02; zero further calls!
        c1, c2 = ms_report["candidates"]
        assert c1["availability"] == "partial_daily_quota"
        assert c1["routing_accuracy"] == {"numerator": 1, "denominator": 15, "rate": 0.0667}
        assert c1["completed_routing_accuracy"] == {"numerator": 1, "denominator": 1, "rate": 1.0}
        assert c1["http_inference_requests"] == 2
        assert len(c1["routing_results"]) == 15
        assert len(c1["tool_probe_results"]) == 4

        assert c2["availability"] == "unevaluated_daily_quota"
        assert c2["http_inference_requests"] == 0
        assert c2["routing_accuracy"] == {"numerator": 0, "denominator": 15, "rate": 0.0}
        assert c2["completed_routing_accuracy"] == {"numerator": 0, "denominator": 0, "rate": None}
        assert len(c2["routing_results"]) == 15
        assert len(c2["tool_probe_results"]) == 4

        # 3. E2E runner: E01 hits daily quota (0 retries), E02 & E03 zero-LLM still PASS,
        #    and E04-E10 issue 0 HTTP calls (all 10 planned cases visible).
        e2e_calls = 0

        def e2e_handler(request: httpx.Request) -> httpx.Response:
            nonlocal e2e_calls
            e2e_calls += 1
            return _daily_quota_429_response()

        with httpx.Client(transport=httpx.MockTransport(e2e_handler)) as hc:
            e2e_report = run_end_to_end_evaluation(
                model_id="nvidia/nemotron-3.5-super-vl:free",
                embedding_backend="fixture",
                max_requests=45,
                settings=cfg,
                model_factory=lambda: create_openrouter_model(cfg, http_client=hc),
                sleep_fn=lambda _: None,
            )

        assert e2e_calls == 1  # E01 failed once with 0 retries; E04-E10 made 0 HTTP calls!
        assert e2e_report["budget"]["used_requests"] == 1
        assert e2e_report["summary"]["passed"] == 2
        assert e2e_report["summary"]["total"] == 10
        by_id = {c["id"]: c for c in e2e_report["cases"]}
        assert by_id["E01"]["provider_error_category"] == "daily_quota_exhausted"
        assert by_id["E01"]["llm_call_count"] == 1
        assert by_id["E02"]["passed"] is True and by_id["E02"]["llm_call_count"] == 0
        assert by_id["E03"]["passed"] is True and by_id["E03"]["llm_call_count"] == 0
        for cid in ("E04", "E05", "E06", "E07", "E08", "E09", "E10"):
            assert by_id[cid]["provider_error_category"] == "daily_quota_exhausted"
            assert by_id[cid]["llm_call_count"] == 0
    finally:
        store.close()


def test_openrouter_free_router_does_not_infer_underlying_model_identity(tmp_path: Path) -> None:
    store, svc, cfg = _make_store_and_settings(tmp_path)
    router_cfg = cfg.model_copy(update={"openrouter_model": "openrouter/free"})
    try:

        def handler(request: httpx.Request) -> httpx.Response:
            # Provider echoes openrouter/free instead of concrete underlying model ID
            return httpx.Response(
                200,
                json=_chat_completion_json(
                    json.dumps(
                        {
                            "route": "general",
                            "requires_retrieval": False,
                            "required_tools": [],
                            "document_scope": None,
                            "routing_reason": "General explanation.",
                        }
                    ),
                    model="openrouter/free",
                ),
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as hc:
            wf = build_workflow(
                store,
                svc,
                model_factory=lambda: create_openrouter_model(router_cfg, http_client=hc),
                settings=router_cfg,
                max_transient_retries=0,
                sleep_fn=lambda _: None,
            )
            r = run_query(wf, "Explain bias vs variance briefly.")
            assert r.execution_metrics.requested_model == "openrouter/free"
            assert r.execution_metrics.model_id == ""
    finally:
        store.close()
