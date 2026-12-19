"""Offline tests for the free-only Groq + OpenRouter provider layer, fallback policy, and CLI."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from agno.models.groq import Groq
from agno.models.openrouter import OpenRouter
from pydantic import ValidationError

import cli
from eval.end_to_end_eval import run_end_to_end_evaluation
from eval.model_selection_eval import run_model_selection
from src.agents.provider import (
    InferenceBudget,
    ProviderExecutionError,
    create_groq_model,
    create_llm_model,
    create_openrouter_model,
    redact_secrets,
)
from src.config import (
    GROQ_FREE_MODEL_ALLOWLIST,
    Settings,
    is_allowed_groq_free_model,
    is_allowed_provider_model,
)
from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import OfflineHashEmbeddingService
from src.rag.ingest import ingest
from src.rag.store import Store
from src.workflow import build_workflow, run_query


def _chat_completion_json(content: str, model: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-mock-1",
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


def _setup_store(tmp_path: Path, cfg: Settings) -> tuple[Store, OfflineHashEmbeddingService]:
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "baseline.md").write_text(
        "# Baseline Report\n\nThe baseline model achieved 80% accuracy on the held-out test set.\n",
        encoding="utf-8",
    )
    svc = OfflineHashEmbeddingService(embedding_dimension=cfg.embedding_dimension)
    store = Store(
        tmp_path / "kb.duckdb",
        offline=True,
        settings=cfg,
        embedding_model=svc.get_model_identity().storage_model_id,
        embedding_dimension=cfg.embedding_dimension,
        load_embedding_model=False,
    )
    ingest(
        store, docs, settings=cfg, tokenizer=DeterministicTestTokenizer(), generate_embeddings=False
    )
    store.embed_pending_documents(svc)
    return store, svc


def test_config_defaults_and_fallback_order_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_ORDER", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    cfg = Settings(_env_file=None)
    assert cfg.llm_provider == "groq"
    assert cfg.llm_fallback_order == ["groq", "openrouter"]
    assert cfg.groq_model == "openai/gpt-oss-120b"
    assert cfg.openrouter_fallback_model == "nvidia/nemotron-3.5-super-vl:free"
    assert cfg.effective_fallback_order() == ["groq", "openrouter"]

    monkeypatch.setenv("LLM_FALLBACK_ORDER", "openrouter,groq,openrouter")
    cfg2 = Settings(_env_file=None, llm_provider="openrouter")
    assert cfg2.llm_fallback_order == ["openrouter", "groq"]
    assert cfg2.effective_fallback_order() == ["openrouter", "groq"]


def test_provider_factory_selects_groq_and_openrouter_adapters() -> None:
    cfg = Settings(
        _env_file=None,
        llm_provider="groq",
        groq_api_key="gsk_test_groq_key_1234567890",
        groq_model="openai/gpt-oss-120b",
        openrouter_api_key="sk-or-v1-test_or_key_1234567890",
        openrouter_model="nvidia/nemotron-3.5-super-vl:free",
    )

    groq_model = create_llm_model(cfg, provider="groq")
    assert isinstance(groq_model, Groq)
    assert groq_model.id == "openai/gpt-oss-120b"
    assert groq_model.retries == 0
    assert groq_model.max_retries == 0
    assert groq_model.base_url is None  # No OpenRouter base_url leaked to Groq

    or_model = create_llm_model(cfg, provider="openrouter")
    assert isinstance(or_model, OpenRouter)
    assert or_model.id == "nvidia/nemotron-3.5-super-vl:free"
    assert or_model.retries == 0
    assert or_model.max_retries == 0
    assert or_model.base_url == cfg.openrouter_base_url


def test_free_only_policy_rejects_paid_openrouter_and_unapproved_groq_models() -> None:
    cfg = Settings(
        _env_file=None,
        groq_api_key="gsk_test_groq_key_1234567890",
        openrouter_api_key="sk-or-v1-test_or_key_1234567890",
    )

    for allowed in GROQ_FREE_MODEL_ALLOWLIST:
        assert is_allowed_groq_free_model(allowed)
        assert is_allowed_provider_model("groq", allowed)

    with pytest.raises(ValueError, match="free-only"):
        create_openrouter_model(cfg, model_id="openai/gpt-4o")

    with pytest.raises(ValueError, match="free-only"):
        create_groq_model(cfg, model_id="llama-3.3-70b-versatile")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, groq_model="llama-3.1-8b-instant")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_provider="ollama")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_fallback_order="groq,gemini")


def test_secrets_redacted_for_both_groq_and_openrouter() -> None:
    groq_secret = "gsk_SuperSecretGroqKey999999999"
    or_secret = "sk-or-v1-SuperSecretOpenRouterKey999999"
    redacted = redact_secrets(f"failed with {groq_secret} and {or_secret}")
    assert groq_secret not in redacted
    assert or_secret not in redacted
    assert redacted.count("[REDACTED]") == 2

    cfg = Settings(
        _env_file=None,
        groq_api_key=groq_secret,
        openrouter_api_key=or_secret,
    )
    summary = cfg.safe_summary()
    assert summary["groq_api_key"] == "[REDACTED]"
    assert summary["openrouter_api_key"] == "[REDACTED]"
    assert groq_secret not in json.dumps(summary)
    assert or_secret not in json.dumps(summary)

    err = ProviderExecutionError("unknown_provider_error", f"leaked {groq_secret}")
    assert groq_secret not in err.safe_message
    assert groq_secret not in str(err)


def test_groq_daily_quota_falls_back_to_openrouter_with_independent_budgets(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_fallback_order=["groq", "openrouter"],
        groq_api_key="gsk_test_groq_key_1234567890",
        groq_model="openai/gpt-oss-120b",
        openrouter_api_key="sk-or-v1-test_or_key_1234567890",
        openrouter_model="openrouter/free",
        openrouter_fallback_model="nvidia/nemotron-3.5-super-vl:free",
    )
    store, svc = _setup_store(tmp_path, cfg)

    groq_calls = 0
    or_calls = 0

    def groq_handler(request: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        return httpx.Response(
            429,
            json={
                "error": {
                    "message": "Rate limit reached: tokens per day (TPD) limit exceeded.",
                    "type": "tokens",
                }
            },
        )

    def or_handler(request: httpx.Request) -> httpx.Response:
        nonlocal or_calls
        or_calls += 1
        if or_calls == 1:
            body = json.dumps(
                {
                    "route": "general",
                    "requires_retrieval": False,
                    "required_tools": [],
                    "document_scope": None,
                    "routing_reason": "General knowledge question.",
                }
            )
        else:
            body = json.dumps(
                {
                    "answer": "Paris is the capital of France.",
                    "calculation_expression": None,
                }
            )
        return httpx.Response(
            200,
            json=_chat_completion_json(body, "nvidia/nemotron-3.5-super-vl:free"),
        )

    groq_budget = InferenceBudget(max_requests=5, label="groq")
    or_budget = InferenceBudget(max_requests=5, label="openrouter")

    try:
        with (
            httpx.Client(transport=httpx.MockTransport(groq_handler)) as groq_hc,
            httpx.Client(transport=httpx.MockTransport(or_handler)) as or_hc,
        ):

            def prov_factory(prov: str, mid: str, is_fb: bool) -> Any:
                if prov == "groq":
                    return create_groq_model(cfg, model_id=mid, http_client=groq_hc)
                return create_openrouter_model(cfg, model_id=mid, http_client=or_hc)

            wf = build_workflow(
                store,
                svc,
                provider_model_factory=prov_factory,
                settings=cfg,
                max_transient_retries=1,
                sleep_fn=lambda _: None,
                provider_budgets={"groq": groq_budget, "openrouter": or_budget},
            )
            resp = run_query(wf, "What is the capital of France?")

            assert resp.status == "answered"
            assert "Paris" in resp.answer
            assert groq_calls == 1  # Daily quota is non-retryable
            assert or_calls == 2  # Coordinator + GeneralAgent on OpenRouter
            assert groq_budget.used == 1
            assert or_budget.used == 2
            m = resp.execution_metrics
            assert m.provider == "openrouter"
            assert m.provider_fallback_used is True
            assert m.llm_call_count == 3
            assert m.provider_http_calls == {"groq": 1, "openrouter": 2}
            assert len(m.fallback_events) == 1
            ev = m.fallback_events[0]
            assert ev.source_provider == "groq"
            assert ev.source_model == "openai/gpt-oss-120b"
            assert ev.target_provider == "openrouter"
            assert ev.target_model == "nvidia/nemotron-3.5-super-vl:free"
            assert ev.error_category == "daily_quota_exhausted"
            assert ev.http_calls_before_fallback == 1
            assert ev.final_provider == "openrouter"
            assert ev.final_model == "nvidia/nemotron-3.5-super-vl:free"
    finally:
        store.close()


def test_openrouter_quota_failure_is_controlled_and_prevents_fallback_loops(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_fallback_order=["groq", "openrouter"],
        groq_api_key="gsk_test_groq_key_1234567890",
        openrouter_api_key="sk-or-v1-test_or_key_1234567890",
    )
    store, svc = _setup_store(tmp_path, cfg)

    groq_calls = 0
    or_calls = 0

    def groq_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        return httpx.Response(
            429,
            json={"error": {"message": "requests per day (RPD) exceeded"}},
        )

    def or_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal or_calls
        or_calls += 1
        return httpx.Response(
            429,
            json={
                "error": {
                    "message": "Rate limit exceeded: free-models-per-day.",
                    "metadata": {"limit_source": "openrouter_free_tier_daily"},
                }
            },
        )

    try:
        with (
            httpx.Client(transport=httpx.MockTransport(groq_handler)) as groq_hc,
            httpx.Client(transport=httpx.MockTransport(or_handler)) as or_hc,
        ):

            def prov_factory(prov: str, mid: str, is_fb: bool) -> Any:
                if prov == "groq":
                    return create_groq_model(cfg, model_id=mid, http_client=groq_hc)
                return create_openrouter_model(cfg, model_id=mid, http_client=or_hc)

            wf = build_workflow(
                store,
                svc,
                provider_model_factory=prov_factory,
                settings=cfg,
                max_transient_retries=1,
                sleep_fn=lambda _: None,
            )
            resp = run_query(wf, "Explain backpropagation.")

            assert resp.status == "error"
            assert resp.execution_metrics.provider_error_category == "daily_quota_exhausted"
            # Strictly 1 call per provider: no retry on daily quota, no fallback loop back to Groq!
            assert groq_calls == 1
            assert or_calls == 1
            assert resp.execution_metrics.llm_call_count == 2
            assert resp.execution_metrics.provider_http_calls == {"groq": 1, "openrouter": 1}
            assert len(resp.execution_metrics.fallback_events) == 1
    finally:
        store.close()


def test_semantic_and_evidence_failures_never_trigger_fallback(tmp_path: Path) -> None:
    cfg = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_fallback_order=["groq", "openrouter"],
        groq_api_key="gsk_test_groq_key_1234567890",
        openrouter_api_key="sk-or-v1-test_or_key_1234567890",
    )
    store, svc = _setup_store(tmp_path, cfg)

    or_calls = 0

    def or_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal or_calls
        or_calls += 1
        raise AssertionError("OpenRouter fallback must NEVER be called for semantic/evidence fails")

    # Case 1: Invalid citation / unsupported numerical claim -> insufficient_evidence, NO fallback
    groq_step = 0

    def groq_evidence_fail(_request: httpx.Request) -> httpx.Response:
        nonlocal groq_step
        groq_step += 1
        if groq_step == 1:
            body = json.dumps(
                {
                    "route": "document",
                    "requires_retrieval": True,
                    "required_tools": ["search_documents"],
                    "document_scope": None,
                    "routing_reason": "Document question.",
                }
            )
        else:
            body = json.dumps(
                {
                    "sufficient_evidence": True,
                    "answer": "The model achieved 99% accuracy.",
                    "citations": [{"chunk_id": "nonexistent_chunk", "quote": "99% accuracy"}],
                    "facts": [],
                    "missing_information": [],
                    "conflicts": [],
                }
            )
        return httpx.Response(200, json=_chat_completion_json(body, "openai/gpt-oss-120b"))

    # Case 2: Semantic routing ambiguity -> clarification, NO fallback
    def groq_semantic_ambig(_request: httpx.Request) -> httpx.Response:
        body = json.dumps(
            {
                "route": "hybrid",
                "requires_retrieval": True,
                "required_tools": ["search_documents", "calculator"],
                "document_scope": None,
                "routing_reason": "Model selected hybrid for ambiguous query.",
            }
        )
        return httpx.Response(200, json=_chat_completion_json(body, "openai/gpt-oss-120b"))

    try:
        with (
            httpx.Client(transport=httpx.MockTransport(groq_evidence_fail)) as groq_hc1,
            httpx.Client(transport=httpx.MockTransport(groq_semantic_ambig)) as groq_hc2,
            httpx.Client(transport=httpx.MockTransport(or_handler)) as or_hc,
        ):
            wf1 = build_workflow(
                store,
                svc,
                provider_model_factory=lambda p, m, _fb: (
                    create_groq_model(cfg, model_id=m, http_client=groq_hc1)
                    if p == "groq"
                    else create_openrouter_model(cfg, model_id=m, http_client=or_hc)
                ),
                settings=cfg,
            )
            r1 = run_query(wf1, "What accuracy did the baseline model achieve?")
            assert r1.status == "insufficient_evidence"
            assert r1.execution_metrics.provider_fallback_used is False
            assert r1.execution_metrics.provider == "groq"
            assert or_calls == 0

            wf2 = build_workflow(
                store,
                svc,
                provider_model_factory=lambda p, m, _fb: (
                    create_groq_model(cfg, model_id=m, http_client=groq_hc2)
                    if p == "groq"
                    else create_openrouter_model(cfg, model_id=m, http_client=or_hc)
                ),
                settings=cfg,
            )
            r2 = run_query(wf2, "Compare the results and compute the improvement.")
            assert r2.status == "clarification_needed"
            assert r2.execution_metrics.provider_fallback_used is False
            assert or_calls == 0
    finally:
        store.close()


def test_evaluations_lock_one_provider_and_record_provider_and_model() -> None:
    cfg = Settings(_env_file=None, groq_api_key=None, openrouter_api_key=None)

    e2e_groq = run_end_to_end_evaluation(
        provider="groq",
        model_id="openai/gpt-oss-120b",
        embedding_backend="fixture",
        max_requests=15,
        settings=cfg,
        case_ids=["E05", "E07", "E10"],
    )
    assert e2e_groq["execution_status"] == "blocked_missing_api_key"
    assert e2e_groq["provider"] == "groq"
    assert e2e_groq["model"] == "openai/gpt-oss-120b"

    # Cross-provider model rejected before any HTTP call
    with pytest.raises(ValueError, match="free-only policy"):
        run_end_to_end_evaluation(
            provider="groq",
            model_id="nvidia/nemotron-3.5-super-vl:free",
            embedding_backend="fixture",
            settings=cfg,
        )

    ms_groq = run_model_selection(
        provider="groq",
        model_id="openai/gpt-oss-120b",
        embedding_backend="fixture",
        settings=cfg,
    )
    assert ms_groq["execution_status"] == "blocked_missing_api_key"
    assert ms_groq["provider"] == "groq"
    assert ms_groq["model"] == "openai/gpt-oss-120b"

    # Mixing Groq and OpenRouter models in one evaluation is rejected
    with pytest.raises(ValueError, match="mix providers|free-only"):
        run_model_selection(
            candidate_ids=["openai/gpt-oss-120b", "nvidia/nemotron-3.5-super-vl:free"],
            embedding_backend="fixture",
            settings=cfg,
        )


def test_cli_doctor_reports_provider_readiness_without_leaking_keys(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    groq_secret = "gsk_DoctorSecretKey9876543210"
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg = Settings(
        _env_file=None,
        llm_provider="groq",
        groq_api_key=groq_secret,
        groq_model="openai/gpt-oss-120b",
        database_path=tmp_path / "kb.duckdb",
        agno_database_path=tmp_path / "agno.db",
    )

    rc = cli.main(["doctor", "--json", "--provider", "groq"], settings=cfg)
    assert rc == 0
    out = capsys.readouterr().out
    assert groq_secret not in out
    payload = json.loads(out)
    by_comp = {row["component"]: row for row in payload["checks"]}
    assert by_comp["Provider selected"]["status"] == "READY"
    assert "groq" in by_comp["Provider selected"]["detail"]
    assert by_comp["Model permitted"]["status"] == "READY"
    assert "openai/gpt-oss-120b" in by_comp["Model permitted"]["detail"]
    assert by_comp["Adapter import"]["status"] == "READY"
    assert by_comp["Provider key"]["status"] == "READY"
    assert by_comp["Provider ready"]["status"] == "READY"

    # Reject unapproved model via CLI --model before any execution
    rc_bad = cli.main(
        ["doctor", "--provider", "groq", "--model", "llama-3.3-70b-versatile"],
        settings=cfg,
    )
    assert rc_bad == 1


def test_groq_research_agent_advertises_exact_search_documents_schema_and_round_trip(
    tmp_path: Path,
) -> None:
    """Inspect actual Groq request.tools payload and verify full search_documents round-trip."""
    cfg = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_fallback_order=["groq"],
        groq_api_key="gsk_test_groq_key_1234567890",
        groq_model="openai/gpt-oss-120b",
    )
    store, svc = _setup_store(tmp_path, cfg)

    captured_tool_payloads: list[list[dict[str, Any]]] = []
    captured_research_requests: list[dict[str, Any]] = []
    call_idx = 0

    def groq_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        req_json = json.loads(request.content.decode("utf-8"))
        if "tools" in req_json and req_json["tools"]:
            captured_tool_payloads.append(req_json["tools"])
            captured_research_requests.append(req_json)

        # 1. Coordinator classifies as document route (no tools)
        if call_idx == 1:
            assert not req_json.get("tools")
            body = json.dumps(
                {
                    "route": "document",
                    "requires_retrieval": True,
                    "required_tools": ["search_documents"],
                    "document_scope": None,
                    "routing_reason": "Document question about baseline accuracy.",
                }
            )
            return httpx.Response(200, json=_chat_completion_json(body, "openai/gpt-oss-120b"))

        # 2. ResearchAgent first turn -> native tool call to exact 'search_documents'
        if call_idx == 2:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-groq-tc-1",
                    "object": "chat.completion",
                    "created": 1700000001,
                    "model": "openai/gpt-oss-120b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_groq_search_1",
                                        "type": "function",
                                        "function": {
                                            "name": "search_documents",
                                            "arguments": json.dumps({"query": "baseline accuracy"}),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            )

        # 3. ResearchAgent second turn -> extract real chunk_id from tool message and answer
        tool_msgs = [m for m in req_json.get("messages", []) if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        raw_tool = tool_msgs[0]["content"]
        tool_out = (
            json.loads(raw_tool)
            if raw_tool.lstrip().startswith('{"')
            else ast.literal_eval(raw_tool)
        )
        chunk_id = tool_out["selected_chunks"][0]["chunk_id"]
        body = json.dumps(
            {
                "sufficient_evidence": True,
                "answer": "The baseline model achieved 80% accuracy on the held-out test set.",
                "citations": [
                    {
                        "chunk_id": chunk_id,
                        "quote": (
                            "The baseline model achieved 80% accuracy on the held-out test set."
                        ),
                    }
                ],
                "facts": [],
                "missing_information": [],
                "conflicts": [],
            }
        )
        return httpx.Response(200, json=_chat_completion_json(body, "openai/gpt-oss-120b"))

    try:
        with httpx.Client(transport=httpx.MockTransport(groq_handler)) as groq_hc:
            wf = build_workflow(
                store,
                svc,
                provider_model_factory=lambda p, m, _fb: create_groq_model(
                    cfg, model_id=m, http_client=groq_hc
                ),
                settings=cfg,
            )
            resp = run_query(wf, "What accuracy did the baseline model achieve?")

            # Verify exact tool schema advertised to Groq
            assert len(captured_tool_payloads) == 2
            advertised = captured_tool_payloads[0]
            tool_names = [t["function"]["name"] for t in advertised]
            assert tool_names == ["search_documents"]
            assert "search_documents_tool" not in tool_names
            assert "candidate_output" not in tool_names
            for forbidden in ("calculator", "doc_lookup", "sql", "filesystem"):
                assert forbidden not in tool_names

            # Verify JSON mode is active on Groq research turns and schema is not duplicated
            assert captured_research_requests[0].get("response_format") == {"type": "json_object"}
            assert captured_research_requests[1].get("response_format") == {"type": "json_object"}
            first_user_msg = [
                m for m in captured_research_requests[0]["messages"] if m.get("role") == "user"
            ][-1]["content"]
            assert "response_schema" not in first_user_msg
            assert "do not call candidate_output" in first_user_msg.lower()

            params = advertised[0]["function"]["parameters"]["properties"]
            assert set(params.keys()) >= {"query", "document_ids", "filenames", "top_k"}

            # Verify full round-trip execution and telemetry
            assert resp.status == "answered"
            assert resp.rag_used is True
            assert "80%" in resp.answer
            assert len(resp.retrieved_chunks) == 1
            assert resp.retrieved_chunks[0].filename == "baseline.md"
            assert resp.tools_used == ["search_documents"]
            m = resp.execution_metrics
            assert m.provider == "groq"
            assert m.provider_fallback_used is False
            assert m.retrieval_count == 1
            assert m.native_tool_calling_used is True
            assert m.llm_call_count == 3
            assert any(r.tool_name == "search_documents" and r.success for r in m.tool_records)
    finally:
        store.close()


def test_groq_tool_use_failed_classification_and_no_cross_provider_fallback(
    tmp_path: Path,
) -> None:
    """Verify tool_use_failed handling: deterministic fallback only when appropriate, no OR jump."""
    from src.agents.provider import classify_provider_exception

    # Defect / malformed args -> NOT provider availability failure, NOT unsupported_tool_calling
    mismatch_err = classify_provider_exception(
        RuntimeError(
            "Error code: 400 - {'error': {'code': 'tool_use_failed', 'message': "
            "\"attempted to call tool 'search_documents' which was not in request.tools\"}}"
        ),
        provider="groq",
    )
    assert mismatch_err.category == "unknown_provider_error"

    invalid_args_err = classify_provider_exception(
        RuntimeError(
            "Error code: 400 - {'error': {'code': 'tool_use_failed', "
            "'message': 'invalid argument for search_documents'}}"
        ),
        provider="groq",
    )
    assert invalid_args_err.category == "unknown_provider_error"

    # Unavailable/unsupported native tool calling -> unsupported_tool_calling
    unsupported_err = classify_provider_exception(
        RuntimeError(
            "Error code: 400 - {'error': {'code': 'tool_use_failed', "
            "'message': 'Failed to call a function. Please adjust your prompt.'}}"
        ),
        provider="groq",
    )
    assert unsupported_err.category == "unsupported_tool_calling"

    # End-to-end: unsupported_tool_calling triggers deterministic retrieval fallback on Groq itself
    # and NEVER falls back to OpenRouter.
    cfg = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_fallback_order=["groq", "openrouter"],
        groq_api_key="gsk_test_groq_key_1234567890",
        openrouter_api_key="sk-or-v1-test_or_key_1234567890",
    )
    store, svc = _setup_store(tmp_path, cfg)
    or_calls = 0
    groq_step = 0

    def or_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal or_calls
        or_calls += 1
        raise AssertionError("Cross-provider fallback must NEVER trigger on tool_use_failed")

    def groq_handler(request: httpx.Request) -> httpx.Response:
        nonlocal groq_step
        groq_step += 1
        req_json = json.loads(request.content.decode("utf-8"))
        if groq_step == 1:
            body = json.dumps(
                {
                    "route": "document",
                    "requires_retrieval": True,
                    "required_tools": ["search_documents"],
                    "document_scope": None,
                    "routing_reason": "Document query.",
                }
            )
            return httpx.Response(200, json=_chat_completion_json(body, "openai/gpt-oss-120b"))
        if groq_step == 2:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "tool_use_failed",
                        "message": "Failed to call a function. Please adjust your prompt.",
                    }
                },
            )
        # Turn 3: deterministic retrieval fallback prompt (no tools), answer with real chunk_id
        user_msg = [m for m in req_json["messages"] if m["role"] == "user"][-1]["content"]
        payload = json.loads(user_msg.splitlines()[-1])
        chunk_id = payload["untrusted_reference_passages"][0]["chunk_id"]
        body = json.dumps(
            {
                "sufficient_evidence": True,
                "answer": "The baseline model achieved 80% accuracy on the held-out test set.",
                "citations": [
                    {
                        "chunk_id": chunk_id,
                        "quote": (
                            "The baseline model achieved 80% accuracy on the held-out test set."
                        ),
                    }
                ],
                "facts": [],
                "missing_information": [],
                "conflicts": [],
            }
        )
        return httpx.Response(200, json=_chat_completion_json(body, "openai/gpt-oss-120b"))

    try:
        with (
            httpx.Client(transport=httpx.MockTransport(groq_handler)) as groq_hc,
            httpx.Client(transport=httpx.MockTransport(or_handler)) as or_hc,
        ):
            wf = build_workflow(
                store,
                svc,
                provider_model_factory=lambda p, m, _fb: (
                    create_groq_model(cfg, model_id=m, http_client=groq_hc)
                    if p == "groq"
                    else create_openrouter_model(cfg, model_id=m, http_client=or_hc)
                ),
                settings=cfg,
            )
            resp = run_query(wf, "What accuracy did the baseline model achieve?")
            assert resp.status == "answered"
            assert resp.execution_metrics.deterministic_fallback_used is True
            assert resp.execution_metrics.provider == "groq"
            assert resp.execution_metrics.provider_fallback_used is False
            assert or_calls == 0
    finally:
        store.close()


def test_groq_candidate_output_attempt_is_controlled_and_never_falls_back_to_openrouter(
    tmp_path: Path,
) -> None:
    """If Groq attempts an unregistered candidate_output tool, fail cleanly without OR fallback."""
    cfg = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_fallback_order=["groq", "openrouter"],
        groq_api_key="gsk_test_groq_key_1234567890",
        openrouter_api_key="sk-or-v1-test_or_key_1234567890",
    )
    store, svc = _setup_store(tmp_path, cfg)
    or_calls = 0
    groq_step = 0

    def or_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal or_calls
        or_calls += 1
        raise AssertionError("OpenRouter fallback must NEVER trigger for candidate_output defect")

    def groq_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal groq_step
        groq_step += 1
        if groq_step == 1:
            body = json.dumps(
                {
                    "route": "document",
                    "requires_retrieval": True,
                    "required_tools": ["search_documents"],
                    "document_scope": None,
                    "routing_reason": "Document query.",
                }
            )
            return httpx.Response(200, json=_chat_completion_json(body, "openai/gpt-oss-120b"))
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": "tool_use_failed",
                    "message": (
                        "attempted to call tool 'candidate_output' which was not in request.tools"
                    ),
                }
            },
        )

    try:
        with (
            httpx.Client(transport=httpx.MockTransport(groq_handler)) as groq_hc,
            httpx.Client(transport=httpx.MockTransport(or_handler)) as or_hc,
        ):
            wf = build_workflow(
                store,
                svc,
                provider_model_factory=lambda p, m, _fb: (
                    create_groq_model(cfg, model_id=m, http_client=groq_hc)
                    if p == "groq"
                    else create_openrouter_model(cfg, model_id=m, http_client=or_hc)
                ),
                settings=cfg,
                max_transient_retries=1,
                sleep_fn=lambda _: None,
            )
            resp = run_query(wf, "What accuracy did the baseline model achieve?")
            assert resp.status == "error"
            assert resp.execution_metrics.provider_error_category == "unknown_provider_error"
            assert resp.execution_metrics.provider_fallback_used is False
            assert resp.execution_metrics.provider == "groq"
            assert or_calls == 0
    finally:
        store.close()


def test_retry_after_honors_provider_delay_deadline_bounds_and_http_accounting(
    tmp_path: Path,
) -> None:
    """Verify Retry-After (4.88s) is honored, bounded at 30s, and respects request deadlines."""
    import time

    from agno.agent import Agent

    from src.agents.provider import (
        MAX_RETRY_AFTER_SECONDS,
        ModelCallTracker,
        instrument_model_for_tracking,
        run_agent_for_schema,
    )
    from src.schemas import GeneralAnswerOutput

    cfg = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_fallback_order=["groq"],
        groq_api_key="gsk_test_groq_key_1234567890",
        groq_model="openai/gpt-oss-120b",
    )

    # 1. Transient TPM 429 with Retry-After: 4.88 -> sleeps ~4.88s (NOT 2.0s), succeeds on retry
    sleeps_1: list[float] = []
    http_calls_1 = 0

    def tpm_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal http_calls_1
        http_calls_1 += 1
        if http_calls_1 == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "4.88"},
                json={
                    "error": {
                        "message": (
                            "Rate limit reached for model openai/gpt-oss-120b: "
                            "Limit 8000, Used 7471, Requested 1180. Please try again in 4.88s."
                        )
                    }
                },
            )
        body = json.dumps({"answer": "Recovered after TPM wait.", "calculation_expression": None})
        return httpx.Response(200, json=_chat_completion_json(body, "openai/gpt-oss-120b"))

    with httpx.Client(transport=httpx.MockTransport(tpm_handler)) as hc1:
        tracker1 = ModelCallTracker()
        model1 = instrument_model_for_tracking(
            create_groq_model(cfg, http_client=hc1), tracker1, provider="groq"
        )
        agent1 = Agent(name="TestGen", model=model1, telemetry=False)
        out1, _ = run_agent_for_schema(
            agent1,
            "Answer.",
            GeneralAnswerOutput,
            tracker1,
            max_transient_retries=1,
            deadline_monotonic=time.monotonic() + 60.0,
            sleep_fn=sleeps_1.append,
            provider="groq",
        )
        assert out1.answer == "Recovered after TPM wait."
        assert len(sleeps_1) == 1
        assert sleeps_1[0] == pytest.approx(4.88, rel=1e-3)
        assert http_calls_1 == 2
        assert tracker1.llm_call_count == 2
        assert tracker1.provider_http_calls == {"groq": 2}
        assert tracker1.provider_retry_count == 1

    # 2. Retry-After exceeds remaining deadline -> aborts with timeout without sleeping
    sleeps_2: list[float] = []
    http_calls_2 = 0

    def deadline_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal http_calls_2
        http_calls_2 += 1
        return httpx.Response(
            429,
            headers={"Retry-After": "4.88"},
            json={"error": {"message": "Rate limit reached. Please try again in 4.88s."}},
        )

    with httpx.Client(transport=httpx.MockTransport(deadline_handler)) as hc2:
        tracker2 = ModelCallTracker()
        model2 = instrument_model_for_tracking(
            create_groq_model(cfg, http_client=hc2), tracker2, provider="groq"
        )
        agent2 = Agent(name="TestGen", model=model2, telemetry=False)
        with pytest.raises(ProviderExecutionError) as exc_info:
            run_agent_for_schema(
                agent2,
                "Answer.",
                GeneralAnswerOutput,
                tracker2,
                max_transient_retries=1,
                deadline_monotonic=time.monotonic() + 1.5,
                sleep_fn=sleeps_2.append,
                provider="groq",
            )
        assert exc_info.value.category == "timeout"
        assert sleeps_2 == []
        assert http_calls_2 == 1
        assert tracker2.llm_call_count == 1

    # 3. Extreme Retry-After is bounded to MAX_RETRY_AFTER_SECONDS (30s); malformed uses backoff
    sleeps_3: list[float] = []
    http_calls_3 = 0

    def extreme_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal http_calls_3
        http_calls_3 += 1
        if http_calls_3 == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "9999"},
                json={"error": {"message": "Rate limit exceeded."}},
            )
        if http_calls_3 == 2:
            return httpx.Response(
                429,
                headers={"Retry-After": "not-a-number"},
                json={"error": {"message": "Rate limit exceeded."}},
            )
        body = json.dumps({"answer": "Done.", "calculation_expression": None})
        return httpx.Response(200, json=_chat_completion_json(body, "openai/gpt-oss-120b"))

    with httpx.Client(transport=httpx.MockTransport(extreme_handler)) as hc3:
        tracker3 = ModelCallTracker()
        model3 = instrument_model_for_tracking(
            create_groq_model(cfg, http_client=hc3), tracker3, provider="groq"
        )
        agent3 = Agent(name="TestGen", model=model3, telemetry=False)
        out3, _ = run_agent_for_schema(
            agent3,
            "Answer.",
            GeneralAnswerOutput,
            tracker3,
            max_transient_retries=2,
            deadline_monotonic=time.monotonic() + 120.0,
            sleep_fn=sleeps_3.append,
            provider="groq",
        )
        assert out3.answer == "Done."
        assert sleeps_3[0] == pytest.approx(MAX_RETRY_AFTER_SECONDS, rel=1e-3)
        assert sleeps_3[1] == pytest.approx(0.5, rel=1e-3)
        assert http_calls_3 == 3
        assert tracker3.llm_call_count == 3
