"""Offline tests for the ResearchLens AI Streamlit UI, services, and view-models."""

from __future__ import annotations

import importlib
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from src.config import Settings, is_allowed_provider_model
from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import OfflineHashEmbeddingService
from src.rag.ingest import ingest_file
from src.rag.store import Store
from src.schemas import (
    ExecutionMetrics,
    ExecutionPolicy,
    FinalResponse,
    QueryRoute,
    ResearchDiagnostics,
    RetrievedChunk,
    ToolExecutionRecord,
)
from src.ui import components, rendering, services, state, styles
from tests.agno_test_helpers import (
    first_chunk_id,
    json_response,
    make_scripted_model_factory,
    tool_call_response,
)


def _offline_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        groq_api_key=None,
        openrouter_api_key=None,
        database_path=tmp_path / "ui_test.duckdb",
        agno_database_path=tmp_path / "ui_agno.db",
    )


def test_01_streamlit_modules_import_without_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """All UI modules and streamlit_app import cleanly with provider keys disabled."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    app_mod = importlib.import_module("streamlit_app")
    assert hasattr(app_mod, "main")
    assert hasattr(components, "render_header")
    assert hasattr(styles, "CUSTOM_CSS")


def test_02_ui_service_delegates_to_production_runtime(tmp_path: Path) -> None:
    """execute_research_query delegates directly to ResearchLensRuntime + run_query."""
    cfg = _offline_settings(tmp_path)
    embedder = OfflineHashEmbeddingService(embedding_dimension=384)
    with patch("src.ui.services.run_query", wraps=services.run_query) as spy_run:
        resp = services.execute_research_query(
            "Compute 18 * 24 + 7",
            settings=cfg,
            provider="groq",
            model_id="openai/gpt-oss-120b",
            embedding_backend="fixture",
            embedding_service=embedder,
        )
    assert spy_run.call_count == 1
    assert resp.route == QueryRoute.CALCULATION
    assert resp.status == "answered"
    assert resp.answer == "439"
    assert resp.execution_metrics.llm_call_count == 0


def test_03_provider_selector_exposes_only_permitted_free_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provider selector exposes only free-only models and rejects paid/unapproved IDs."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg = _offline_settings(tmp_path)

    for prov in ("groq", "openrouter"):
        models = services.allowed_models_for_provider(prov, cfg)
        assert models
        assert all(is_allowed_provider_model(prov, m) for m in models)

    bad = services.check_provider_readiness(cfg, "openrouter", "openai/gpt-4o")
    assert bad.status == "Model not permitted"
    missing = services.check_provider_readiness(cfg, "groq", "openai/gpt-oss-120b")
    assert missing.status == "Key missing"
    unavail = services.check_provider_readiness(cfg, "anthropic", "claude-3")
    assert unavail.status == "Provider unavailable"

    with pytest.raises(ValueError, match="not permitted"):
        services.build_request_settings(cfg, provider="openrouter", model_id="openai/gpt-4o")

    # Request-scoped settings do not mutate base Settings
    req_cfg = services.build_request_settings(
        cfg, provider="openrouter", model_id="nvidia/nemotron-3.5-super-vl:free"
    )
    assert req_cfg.llm_provider == "openrouter"
    assert cfg.llm_provider == "groq"


def test_04_and_05_secrets_and_absolute_paths_are_redacted() -> None:
    """API keys, auth headers, and machine-specific absolute paths are never rendered."""
    raw = (
        "Failed calling gsk_ABCDEF1234567890SECRET and sk-or-v1-1234567890abcdef "
        "with Authorization: Bearer secret_token_xyz at C:\\Users\\alice\\repo\\file.py "
        "and D:\\Assignment\\knowledge.duckdb"
    )
    sanitized = rendering.sanitize_ui_text(raw)
    assert "gsk_ABCDEF" not in sanitized
    assert "sk-or-v1-" not in sanitized
    assert "secret_token_xyz" not in sanitized
    assert "C:\\Users\\alice" not in sanitized
    assert "D:\\Assignment" not in sanitized
    assert "[LOCAL_PATH]" in sanitized


def test_06_general_response_renders_without_evidence() -> None:
    """Successful general response renders cleanly with zero evidence/citations."""
    resp = FinalResponse(
        query="Explain the bias-variance trade-off.",
        route=QueryRoute.GENERAL,
        agent="GeneralAgent",
        agents_used=["GeneralAgent"],
        rag_used=False,
        retrieved_chunks=[],
        tools_used=[],
        answer="Bias is systematic error; variance is sensitivity to training fluctuations.",
        status="answered",
        execution_metrics=ExecutionMetrics(
            run_id="r-gen",
            route="general",
            detected_purpose="answer_general_knowledge",
            llm_call_count=2,
            provider="groq",
            requested_model="openai/gpt-oss-120b",
            model_id="openai/gpt-oss-120b",
            guardrails_executed=["pre:query_validation"],
        ),
    )
    view = rendering.build_answer_view(resp)
    assert view.status_display.code == "answered"
    assert view.rag_used is False
    assert view.citations == []
    assert view.calculation is None
    assert view.four_layers[2].status == "Not required"


def test_07_and_08_document_and_hybrid_responses_render_citations_and_calculator() -> None:
    """Document response renders validated citations; hybrid renders calculator + citations."""
    c1 = RetrievedChunk(
        chunk_id="base-c1",
        document_id="doc-b",
        filename="baseline.md",
        chunk_index=0,
        text="The baseline classifier achieved 80% accuracy on the held-out test set.",
        section="Experimental Results",
        score=0.6468,
        score_type="cosine",
    )
    c2 = RetrievedChunk(
        chunk_id="prop-c2",
        document_id="doc-p",
        filename="proposed.md",
        chunk_index=0,
        text="The proposed classifier achieved 90% accuracy on the same held-out test set.",
        section="Experimental Results",
        score=0.6305,
        score_type="cosine",
    )
    hybrid_resp = FinalResponse(
        query="Calculate relative accuracy improvement from baseline to proposed.",
        route=QueryRoute.HYBRID,
        agent="GeneralAgent",
        agents_used=["ResearchAgent", "GeneralAgent"],
        rag_used=True,
        retrieved_chunks=[c1, c2],
        tools_used=["search_documents", "calculator"],
        answer=(
            "From 80% to 90%: 12.5% relative improvement (10 percentage points).\n\n"
            "Formula: ((proposed_accuracy - baseline_accuracy) / baseline_accuracy) * 100\n"
            "Inputs: baseline_accuracy=80%, proposed_accuracy=90%\n"
            "Result: 12.5 %\n"
            "Absolute difference: 10 percentage points\n"
            "Citations: [C1] [C2]\n\n"
            "Evidence:\n"
            "[C1] baseline.md | chunk=base-c1\n"
            '  "The baseline classifier achieved 80% accuracy on the held-out test set."\n'
            "[C2] proposed.md | chunk=prop-c2\n"
            '  "The proposed classifier achieved 90% accuracy on the same held-out test set."'
        ),
        status="answered",
        execution_metrics=ExecutionMetrics(
            run_id="r-hyb",
            route="hybrid",
            detected_purpose="retrieve_evidence_and_compute_grounded_metric",
            steps_executed=["router", "research", "general", "finalize"],
            llm_call_count=3,
            retrieval_count=1,
            calculator_call_count=1,
            provider="groq",
            requested_model="openai/gpt-oss-120b",
            model_id="openai/gpt-oss-120b",
            retrieval_path="vector",
            execution_policy=ExecutionPolicy(),
            budget_used={"llm_calls": 3, "tool_calls": 2},
            deadline_status="ok",
            authorized_tools=["calculator", "search_documents"],
            tool_records=[
                ToolExecutionRecord(
                    tool_name="search_documents", success=True, latency_ms=12.0, summary="ok"
                ),
                ToolExecutionRecord(
                    tool_name="calculator", success=True, latency_ms=1.0, summary="12.5 %"
                ),
            ],
            guardrails_executed=["pre:query_validation", "post:grounded_calculation_provenance"],
        ),
    )
    view = rendering.build_answer_view(hybrid_resp)
    assert view.status_display.code == "answered"
    assert len(view.citations) == 2
    assert view.citations[0].filename == "baseline.md"
    assert view.citations[0].quote == (
        "The baseline classifier achieved 80% accuracy on the held-out test set."
    )
    assert view.calculation is not None
    assert view.calculation.result == "12.5 %"
    assert view.calculation.absolute_difference == "10 percentage points"
    assert view.calculation.tool_status == "Executed"
    # Execution details contain all four-layer metrics (Test 11)
    details = view.execution_details
    for key in (
        "detected_purpose",
        "selected_route",
        "steps_executed",
        "execution_policy",
        "budget_used",
        "deadline_status",
        "authorized_tools",
        "tool_records",
        "retrieval_path",
        "provider_http_calls",
        "provider_retry_count",
        "repair_count",
        "fallback_events",
        "guardrails_executed",
        "guardrail_rejection_codes",
        "deterministic_fallback_used",
        "research_diagnostics",
    ):
        assert key in details


@pytest.mark.parametrize(
    ("status", "err_cat", "deadline", "rej", "diag_rej", "expected_code"),
    [
        ("clarification_needed", None, "ok", [], [], "clarification_needed"),
        ("insufficient_evidence", None, "ok", [], [], "insufficient_evidence"),
        ("insufficient_evidence", None, "ok", [], ["NON_VERBATIM_QUOTE"], "invalid_evidence"),
        ("error", "timeout", "timeout", [], [], "timeout"),
        ("error", "authentication_error", "ok", [], [], "provider_auth_error"),
        ("error", "daily_quota_exhausted", "ok", [], [], "provider_quota_or_rate_limit"),
        ("error", "model_unavailable", "ok", [], [], "provider_unavailable"),
        ("error", "budget_exhausted", "ok", [], [], "request_budget_exhausted"),
        ("error", "internal_error", "ok", [], [], "internal_error"),
    ],
)
def test_09_and_10_statuses_and_controlled_errors(
    status: str,
    err_cat: str | None,
    deadline: str,
    rej: list[str],
    diag_rej: list[str],
    expected_code: str,
) -> None:
    """Clarification, insufficient/invalid evidence, timeout, and provider errors map cleanly."""
    resp = FinalResponse(
        query="Test query",
        route=QueryRoute.DOCUMENT,
        agent="ResearchAgent",
        agents_used=["ResearchAgent"],
        rag_used=False,
        retrieved_chunks=[],
        tools_used=[],
        answer="Controlled response.",
        status=status,  # type: ignore[arg-type]
        execution_metrics=ExecutionMetrics(
            run_id="r-err",
            route="document",
            provider_error_category=err_cat,
            deadline_status=deadline,  # type: ignore[arg-type]
            guardrail_rejection_codes=rej,
            research_diagnostics=(
                ResearchDiagnostics(evidence_rejection_codes=diag_rej) if diag_rej else None
            ),
        ),
    )
    sd = rendering.classify_ui_status(resp)
    assert sd.code == expected_code


def test_12_13_and_14_upload_validation_temp_cleanup_and_sha256_dedup(tmp_path: Path) -> None:
    """Upload validation rejects bad types/sizes, cleans temp dirs, and preserves SHA-256 dedup."""
    ok, err = services.validate_uploaded_file("evil.exe", 100)
    assert not ok and "Unsupported file type" in (err or "")
    ok, err = services.validate_uploaded_file("huge.pdf", services.MAX_UPLOAD_BYTES_DEFAULT + 1)
    assert not ok and "size limit" in (err or "")
    ok, err = services.validate_uploaded_file("empty.md", 0)
    assert not ok and "empty" in (err or "")
    ok, err = services.validate_uploaded_file("../../notes.md", 42)
    assert ok and err is None

    cfg = _offline_settings(tmp_path)
    tok = DeterministicTestTokenizer()
    embedder = OfflineHashEmbeddingService(embedding_dimension=384)

    created_dirs: list[Path] = []
    orig_tempdir = tempfile.TemporaryDirectory

    class _TrackedTempDir:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._td = orig_tempdir(*args, **kwargs)  # type: ignore[arg-type]

        def __enter__(self) -> str:
            p = self._td.__enter__()
            created_dirs.append(Path(p))
            return p

        def __exit__(self, *args: object) -> None:
            self._td.__exit__(*args)

    content = b"# Report\n\nBaseline accuracy was 80% on the held-out test set.\n"
    with patch("src.ui.services.tempfile.TemporaryDirectory", _TrackedTempDir):
        first = services.ingest_uploaded_files(
            [("report.md", content), ("bad.exe", b"binary")],
            settings=cfg,
            embedding_backend="fixture",
            tokenizer=tok,
            embedding_service=embedder,
        )
        # Re-upload identical content under a new filename -> SHA-256 duplicate skipped
        second = services.ingest_uploaded_files(
            [("report_copy.md", content)],
            settings=cfg,
            embedding_backend="fixture",
            tokenizer=tok,
            embedding_service=embedder,
        )

    assert len(created_dirs) == 2
    assert all(not d.exists() for d in created_dirs)

    by_name = {r.filename: r for r in first}
    assert by_name["bad.exe"].status == "failed"
    assert by_name["report.md"].status == "indexed"
    assert by_name["report.md"].readiness == "indexed"
    assert second[0].status == "skipped_duplicate"

    inv = services.list_indexed_documents(settings=cfg)
    assert inv.total_count == 1
    assert inv.ready_count == 1
    assert inv.awaiting_embeddings_count == 0


def test_15_and_17_duplicate_click_lock_and_no_secrets_in_session_state() -> None:
    """Repeated clicks do not queue duplicate requests and session state stores no API keys."""
    s: dict[str, object] = {}
    state.init_session_state(s)
    state.assert_no_secrets_in_state(s)

    req1 = state.queue_query(s, "Compute 18 * 24 + 7")
    req2 = state.queue_query(s, "Compute 18 * 24 + 7")
    assert req1 is not None
    assert req2 is None  # duplicate click rejected while in flight

    done = state.complete_request(
        s, request_id=req1, user_query="Compute 18 * 24 + 7", response_payload={"ok": True}
    )
    assert done is True
    assert s["is_running"] is False
    state.assert_no_secrets_in_state(s)

    s_bad = dict(s)
    s_bad["groq_api_key"] = "gsk_should_never_be_stored"
    with pytest.raises(AssertionError, match="Forbidden secret key"):
        state.assert_no_secrets_in_state(s_bad)


def test_16_fast_paths_and_retrieval_remain_unchanged(tmp_path: Path) -> None:
    """Calculator fast path, inventory fast path, and document retrieval work via UI service."""
    cfg = _offline_settings(tmp_path)
    tok = DeterministicTestTokenizer()
    embedder = OfflineHashEmbeddingService(embedding_dimension=384)
    with Store(cfg.database_path, settings=cfg, load_embedding_model=False) as store:
        p = tmp_path / "baseline.md"
        p.write_text("# Baseline\n\nBaseline accuracy was 80% on the test set.\n", encoding="utf-8")
        res = ingest_file(store, p, settings=cfg, tokenizer=tok, generate_embeddings=False)
        assert res.document_id is not None
        store.embed_pending_documents(embedder)
        cid = first_chunk_id(store, res.document_id)

    # Pure calculation fast path (0 LLM)
    r_calc = services.execute_research_query(
        "Compute 18 * 24 + 7",
        settings=cfg,
        embedding_backend="fixture",
        embedding_service=embedder,
    )
    assert r_calc.answer == "439"
    assert r_calc.execution_metrics.llm_call_count == 0

    # Document inventory fast path (0 LLM)
    r_inv = services.execute_research_query(
        "How many documents are indexed?",
        settings=cfg,
        embedding_backend="fixture",
        embedding_service=embedder,
    )
    assert r_inv.route == QueryRoute.DOCUMENT_LOOKUP
    assert "1" in r_inv.answer
    assert r_inv.execution_metrics.llm_call_count == 0

    # Document RAG through scripted model (0 live calls)
    r_doc = services.execute_research_query(
        "What was the baseline accuracy?",
        settings=cfg,
        embedding_backend="fixture",
        embedding_service=embedder,
        model_factory=make_scripted_model_factory(
            [
                [
                    json_response(
                        {
                            "route": "document",
                            "requires_retrieval": True,
                            "required_tools": ["search_documents"],
                            "document_scope": None,
                            "routing_reason": "Document lookup.",
                        }
                    )
                ],
                [
                    tool_call_response("search_documents", {"query": "baseline accuracy"}),
                    json_response(
                        {
                            "sufficient_evidence": True,
                            "answer": "Baseline accuracy was 80% on the test set.",
                            "citations": [
                                {
                                    "chunk_id": cid,
                                    "quote": "Baseline accuracy was 80% on the test set.",
                                }
                            ],
                            "facts": [],
                        }
                    ),
                ],
            ]
        ),
    )
    assert r_doc.status == "answered"
    assert r_doc.rag_used is True
    view = rendering.build_answer_view(r_doc)
    assert len(view.citations) == 1
    assert view.citations[0].filename == "baseline.md"


def test_18_streamlit_app_renders_in_headless_app_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """streamlit_app.py boots cleanly in Streamlit's headless AppTest with zero provider calls."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "headless.duckdb"))
    monkeypatch.setenv("AGNO_DATABASE_PATH", str(tmp_path / "headless_agno.db"))
    monkeypatch.setenv("RESEARCHLENS_UI_BACKEND", "fixture")
    monkeypatch.setenv("RESEARCHLENS_UI_LOCAL_FILES_ONLY", "1")
    from src.config import get_settings

    get_settings.cache_clear()
    try:
        app_file = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        at = AppTest.from_file(str(app_file), default_timeout=20)
        at.run()
        assert not at.exception
        state.assert_no_secrets_in_state(at.session_state)
    finally:
        get_settings.cache_clear()
