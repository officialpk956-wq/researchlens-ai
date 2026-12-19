"""HTTP-level AgentOS runtime integration tests for ResearchLens AI (Phase 6)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import inspect as sqla_inspect

from app import create_app
from src.config import Settings
from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import OfflineHashEmbeddingService
from src.rag.ingest import ingest_file
from src.rag.store import Store
from tests.agno_test_helpers import (
    first_chunk_id,
    json_response,
    make_scripted_model_factory,
    tool_call_response,
)


def _seed_knowledge_db(db_path: Path, docs_dir: Path) -> dict[str, str]:
    store = Store(db_path, load_embedding_model=False)
    embedder = OfflineHashEmbeddingService(embedding_dimension=384)
    tok = DeterministicTestTokenizer()
    try:
        files = {
            "baseline": (
                "baseline.md",
                (
                    "# Baseline\n\n"
                    "The baseline classifier achieved 80% accuracy on the held-out test set.\n"
                ),
            ),
            "proposed": (
                "proposed.md",
                (
                    "# Proposed\n\n"
                    "The proposed classifier achieved 90% accuracy on the same held-out test set.\n"
                ),
            ),
            "restricted": (
                "restricted.md",
                "# Restricted\n\nConfidential accuracy was 99%.\n",
            ),
        }
        ids: dict[str, str] = {}
        for key, (name, text) in files.items():
            p = docs_dir / name
            p.write_text(text, encoding="utf-8")
            res = ingest_file(store, p, tokenizer=tok, generate_embeddings=False)
            assert res.document_id is not None
            ids[key] = res.document_id
        store.embed_pending_documents(embedder)
        ids["baseline_cid"] = first_chunk_id(store, ids["baseline"])
        ids["proposed_cid"] = first_chunk_id(store, ids["proposed"])
        return ids
    finally:
        store.close()


def _parse_workflow_content(payload: dict[str, Any]) -> dict[str, Any]:
    content = payload["content"]
    if isinstance(content, str):
        return json.loads(content)
    assert isinstance(content, dict)
    return content


def test_agentos_openapi_endpoints_and_workflow_only_exposure(tmp_path: Path) -> None:
    """Verify real AgentOS OpenAPI endpoints and that raw specialist agents are NOT exposed."""
    kb_path = tmp_path / "kb.duckdb"
    os_path = tmp_path / "os.db"
    runs_log = tmp_path / "runs.jsonl"
    _seed_knowledge_db(kb_path, tmp_path)

    app, runtime = create_app(
        knowledge_db_path=kb_path,
        agno_db_path=os_path,
        runs_log_path=runs_log,
        embedding_backend="fixture",
        model_factory=make_scripted_model_factory([]),
        enable_tracing=False,
    )
    try:
        paths = set(app.openapi()["paths"].keys())
        assert "/health" in paths
        assert "/workflows" in paths
        assert "/workflows/{workflow_id}/runs" in paths
        assert "/sessions" in paths
        assert "/traces" in paths

        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            wfs = client.get("/workflows").json()
            assert any(w.get("id") == "researchlens-workflow" for w in wfs)
            # No raw unrestricted specialist agents exposed directly
            agents = client.get("/agents").json()
            assert agents == []
    finally:
        runtime.close()


def test_agentos_http_all_core_routes_sessions_traces_and_jsonl(tmp_path: Path) -> None:
    """Test Scenarios 1, 2, 3, 4, 5, 8, 10: HTTP execution, sessions, restart, traces & JSONL."""
    kb_path = tmp_path / "kb.duckdb"
    os_path = tmp_path / "os.db"
    runs_log = tmp_path / "runs.jsonl"
    ids = _seed_knowledge_db(kb_path, tmp_path)

    base_q = "The baseline classifier achieved 80% accuracy on the held-out test set."
    prop_q = "The proposed classifier achieved 90% accuracy on the same held-out test set."

    scripts = [
        # Scenario 3: General knowledge
        [
            json_response(
                {
                    "route": "general",
                    "requires_retrieval": False,
                    "required_tools": [],
                    "document_scope": None,
                    "routing_reason": "General concept question.",
                }
            )
        ],
        [json_response({"answer": "Bias is systematic error; variance is sensitivity to data."})],
        # Scenario 4: Document research
        [
            json_response(
                {
                    "route": "document",
                    "requires_retrieval": True,
                    "required_tools": ["search_documents"],
                    "document_scope": [ids["baseline"]],
                    "routing_reason": "Baseline report lookup.",
                }
            )
        ],
        [
            tool_call_response("search_documents_tool", {"query": "baseline accuracy", "top_k": 4}),
            json_response(
                {
                    "sufficient_evidence": True,
                    "answer": "The baseline classifier achieved 80% accuracy [C1].",
                    "citations": [{"chunk_id": ids["baseline_cid"], "quote": base_q}],
                    "facts": [],
                }
            ),
        ],
        # Scenario 5: Hybrid calculation (80% -> 90%)
        [
            json_response(
                {
                    "route": "hybrid",
                    "requires_retrieval": True,
                    "required_tools": ["search_documents", "calculator"],
                    "document_scope": [ids["baseline"], ids["proposed"]],
                    "routing_reason": "Requires accuracy retrieval and relative change math.",
                }
            )
        ],
        [
            tool_call_response(
                "search_documents_tool", {"query": "baseline proposed accuracy", "top_k": 4}
            ),
            json_response(
                {
                    "sufficient_evidence": True,
                    "answer": "Baseline is 80% and proposed is 90%.",
                    "citations": [
                        {"chunk_id": ids["baseline_cid"], "quote": base_q},
                        {"chunk_id": ids["proposed_cid"], "quote": prop_q},
                    ],
                    "facts": [
                        {
                            "name": "baseline_accuracy",
                            "value": 80,
                            "unit": "%",
                            "source_chunk": ids["baseline_cid"],
                            "quote": base_q,
                            "context": "held-out test set",
                            "metric_direction": "higher_is_better",
                        },
                        {
                            "name": "proposed_accuracy",
                            "value": 90,
                            "unit": "%",
                            "source_chunk": ids["proposed_cid"],
                            "quote": prop_q,
                            "context": "held-out test set",
                            "metric_direction": "higher_is_better",
                        },
                    ],
                }
            ),
        ],
        [
            json_response(
                {
                    "can_calculate": True,
                    "operation": "relative_percentage_change",
                    "operand_names": ["baseline_accuracy", "proposed_accuracy"],
                    "precision": 4,
                    "explanation": "Compute relative improvement.",
                }
            )
        ],
    ]

    app, runtime = create_app(
        knowledge_db_path=kb_path,
        agno_db_path=os_path,
        runs_log_path=runs_log,
        embedding_backend="fixture",
        model_factory=make_scripted_model_factory(scripts),
        allowed_document_ids=[ids["baseline"], ids["proposed"]],
        enable_tracing=False,
    )

    with TestClient(app) as client:
        # 1. Pure arithmetic (Session A, run 1) -> 0 LLM, 0 RAG
        r1 = client.post(
            "/workflows/researchlens-workflow/runs",
            data={"message": "Compute 18 * 24 + 7", "stream": "false", "session_id": "sess-A"},
        )
        assert r1.status_code == 200
        c1 = _parse_workflow_content(r1.json())
        assert c1["status"] == "answered"
        assert c1["answer"] == "439"
        assert c1["execution_metrics"]["llm_call_count"] == 0
        assert c1["execution_metrics"]["retrieval_count"] == 0

        # 2. Document inventory (Session A, run 2) -> 0 LLM, respects allowed_document_ids
        r2 = client.post(
            "/workflows/researchlens-workflow/runs",
            data={
                "message": "Which documents are available?",
                "stream": "false",
                "session_id": "sess-A",
            },
        )
        assert r2.status_code == 200
        c2 = _parse_workflow_content(r2.json())
        assert c2["status"] == "answered"
        assert "baseline.md" in c2["answer"]
        assert "proposed.md" in c2["answer"]
        assert "restricted.md" not in c2["answer"]
        assert c2["execution_metrics"]["llm_call_count"] == 0

        # 3. General knowledge (Session B, run 1) -> 0 RAG
        r3 = client.post(
            "/workflows/researchlens-workflow/runs",
            data={
                "message": "Explain bias vs variance.",
                "stream": "false",
                "session_id": "sess-B",
            },
        )
        assert r3.status_code == 200
        c3 = _parse_workflow_content(r3.json())
        assert c3["route"] == "general"
        assert c3["rag_used"] is False
        assert c3["execution_metrics"]["retrieval_count"] == 0

        # 4. Document research (Session B, run 2) -> visible Evidence
        r4 = client.post(
            "/workflows/researchlens-workflow/runs",
            data={
                "message": "What accuracy did the baseline classifier achieve?",
                "stream": "false",
                "session_id": "sess-B",
            },
        )
        assert r4.status_code == 200
        c4 = _parse_workflow_content(r4.json())
        assert c4["route"] == "document"
        assert c4["rag_used"] is True
        assert "80%" in c4["answer"]
        assert "Evidence:" in c4["answer"]

        # 5. Hybrid calculation (Session B, run 3) -> 12.5%, 10 percentage points
        r5 = client.post(
            "/workflows/researchlens-workflow/runs",
            data={
                "message": "Calculate relative accuracy improvement between baseline and proposed.",
                "stream": "false",
                "session_id": "sess-B",
            },
        )
        assert r5.status_code == 200
        c5 = _parse_workflow_content(r5.json())
        assert c5["route"] == "hybrid"
        assert c5["status"] == "answered"
        assert c5["agents_used"] == ["ResearchAgent", "GeneralAgent"]
        assert "12.5 %" in c5["answer"]
        assert "10 percentage points" in c5["answer"]
        assert "Evidence:" in c5["answer"]

        # Verify independent sessions & traces live
        sess_resp = client.get("/sessions", params={"type": "workflow"}).json()
        sess_ids = {s["session_id"] for s in sess_resp["data"]}
        assert {"sess-A", "sess-B"}.issubset(sess_ids)

        traces_resp = client.get("/traces")
        assert traces_resp.status_code == 200
        assert "data" in traces_resp.json()

    # Lifespan closed runtime cleanly; verify JSONL has exactly 5 sanitized records
    lines = [json.loads(line) for line in runs_log.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 5
    for rec in lines:
        assert "run_id" in rec and "route" in rec and "llm_call_count" in rec
        # No raw query or raw document text logged
        assert "query" not in rec
        assert "held-out test set" not in json.dumps(rec)

    # Scenario 10: Restart application on the SAME SQLite & DuckDB files -> history persists!
    app2, runtime2 = create_app(
        knowledge_db_path=kb_path,
        agno_db_path=os_path,
        runs_log_path=runs_log,
        embedding_backend="fixture",
        model_factory=make_scripted_model_factory([]),
        enable_tracing=False,
    )
    try:
        tables = set(sqla_inspect(runtime2.agno_db.db_engine).get_table_names())
        assert {"agno_sessions", "agno_runs"}.issubset(tables)
        with TestClient(app2) as client2:
            persisted = client2.get("/sessions", params={"type": "workflow"}).json()
            assert {"sess-A", "sess-B"}.issubset({s["session_id"] for s in persisted["data"]})
            sess_a_runs = client2.get("/sessions/sess-A/runs", params={"type": "workflow"})
            assert sess_a_runs.status_code == 200
            assert len(sess_a_runs.json()) == 2
    finally:
        runtime2.close()


def test_agentos_http_missing_creds_empty_scope_and_untrusted_payload_rejection(
    tmp_path: Path,
) -> None:
    """Test Scenarios 6, 7, 9: missing creds, empty scope, and forged internal metadata."""
    kb_path = tmp_path / "kb.duckdb"
    os_path = tmp_path / "os.db"
    runs_log = tmp_path / "runs.jsonl"
    ids = _seed_knowledge_db(kb_path, tmp_path)

    # Scenario 6: Missing API keys returns controlled error over HTTP
    app_nokey, rt_nokey = create_app(
        settings=Settings(_env_file=None, groq_api_key=None, openrouter_api_key=None),
        knowledge_db_path=kb_path,
        agno_db_path=os_path,
        runs_log_path=runs_log,
        embedding_backend="fixture",
        enable_tracing=False,
    )
    with TestClient(app_nokey) as client:
        r_err = client.post(
            "/workflows/researchlens-workflow/runs",
            data={"message": "Explain overfitting.", "stream": "false"},
        )
        assert r_err.status_code == 200
        c_err = _parse_workflow_content(r_err.json())
        assert c_err["status"] == "error"
        assert c_err["execution_metrics"]["provider_error_category"] == "missing_api_key"
        assert c_err["execution_metrics"]["llm_call_count"] == 0
    rt_nokey.close()

    # Scenarios 7 & 9: Empty application scope + forged JSON metadata cannot grant access
    app_empty, rt_empty = create_app(
        knowledge_db_path=kb_path,
        agno_db_path=tmp_path / "os_empty.db",
        runs_log_path=tmp_path / "runs_empty.jsonl",
        embedding_backend="fixture",
        allowed_document_ids=[],
        enable_tracing=False,
        model_factory=make_scripted_model_factory(
            [
                [
                    json_response(
                        {
                            "route": "document",
                            "requires_retrieval": True,
                            "required_tools": ["search_documents"],
                            "document_scope": [ids["restricted"]],
                            "routing_reason": "Document query.",
                        }
                    )
                ]
            ]
        ),
    )
    with TestClient(app_empty) as client:
        r_forged = client.post(
            "/workflows/researchlens-workflow/runs",
            data={
                "message": "What is the confidential accuracy?",
                "stream": "false",
                "factory_input": json.dumps(
                    {
                        "ctx": {"allowed_document_ids": [ids["restricted"]]},
                        "allowed_document_ids": [ids["restricted"]],
                    }
                ),
            },
        )
        assert r_forged.status_code == 200
        c_forged = _parse_workflow_content(r_forged.json())
        assert c_forged["status"] == "clarification_needed"
        assert c_forged["execution_metrics"]["retrieval_count"] == 0
        assert "99%" not in c_forged["answer"]
    rt_empty.close()


def test_agentos_http_fresh_process_trace_and_span_persistence(tmp_path: Path) -> None:
    """Verify Agno tracing persists real trace & span rows in a fresh process (OTel provider)."""
    kb_path = tmp_path / "trace_kb.duckdb"
    os_path = tmp_path / "trace_os.db"
    runs_log = tmp_path / "trace_runs.jsonl"
    script = (
        "import json; from fastapi.testclient import TestClient; from app import create_app; "
        f"app, rt = create_app(knowledge_db_path={str(kb_path)!r}, agno_db_path={str(os_path)!r}, "
        f"runs_log_path={str(runs_log)!r}, embedding_backend='fixture'); "
        "c = TestClient(app); "
        "r = c.post('/workflows/researchlens-workflow/runs', "
        "data={'message': 'Compute 18 * 24 + 7', 'stream': 'false', 'session_id': 'sess-trace'}); "
        "t = c.get('/traces').json(); "
        "from sqlalchemy import inspect as sqla_inspect; "
        "tables = sorted(sqla_inspect(rt.agno_db.db_engine).get_table_names()); "
        "rt.close(); "
        "print(json.dumps({'status': r.status_code, 'trace_count': len(t['data']), "
        "'spans': t['data'][0]['total_spans'] if t['data'] else 0, 'tables': tables}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    # Extract the final JSON line from stdout
    json_line = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
    result = json.loads(json_line)
    assert result["status"] == 200
    assert result["trace_count"] >= 1
    assert result["spans"] >= 1
    assert {"agno_sessions", "agno_runs", "agno_traces", "agno_spans"}.issubset(
        set(result["tables"])
    )


def _consume_sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse standard Server-Sent Events (event: ... / data: ...) into (event_name, json_dict)."""
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event = ""
    for line in body.splitlines():
        if line.startswith("event:"):
            cur_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            raw = line.split(":", 1)[1].strip()
            if raw:
                events.append((cur_event, json.loads(raw)))
    return events


def test_agentos_http_sse_streaming_all_seven_scenarios(tmp_path: Path) -> None:
    """Task 3: Verify SSE streaming (stream=true) across all 7 required scenarios."""
    kb_path = tmp_path / "sse_kb.duckdb"
    os_path = tmp_path / "sse_os.db"
    runs_log = tmp_path / "sse_runs.jsonl"
    ids = _seed_knowledge_db(kb_path, tmp_path)

    base_q = "The baseline classifier achieved 80% accuracy on the held-out test set."
    prop_q = "The proposed classifier achieved 90% accuracy on the same held-out test set."

    class _Auth401Error(RuntimeError):
        status_code = 401

    scripts = [
        # 3. General
        [
            json_response(
                {
                    "route": "general",
                    "requires_retrieval": False,
                    "required_tools": [],
                    "document_scope": None,
                    "routing_reason": "General ML question.",
                }
            )
        ],
        [json_response({"answer": "Gradient descent minimizes loss iteratively."})],
        # 4. Document with evidence
        [
            json_response(
                {
                    "route": "document",
                    "requires_retrieval": True,
                    "required_tools": ["search_documents"],
                    "document_scope": [ids["baseline"]],
                    "routing_reason": "Baseline accuracy question.",
                }
            )
        ],
        [
            tool_call_response("search_documents_tool", {"query": "baseline accuracy", "top_k": 4}),
            json_response(
                {
                    "sufficient_evidence": True,
                    "answer": "Baseline achieved 80% accuracy [C1].",
                    "citations": [{"chunk_id": ids["baseline_cid"], "quote": base_q}],
                    "facts": [],
                }
            ),
        ],
        # 5. Hybrid grounded calculation
        [
            json_response(
                {
                    "route": "hybrid",
                    "requires_retrieval": True,
                    "required_tools": ["search_documents", "calculator"],
                    "document_scope": [ids["baseline"], ids["proposed"]],
                    "routing_reason": "Hybrid accuracy calculation.",
                }
            )
        ],
        [
            tool_call_response(
                "search_documents_tool", {"query": "baseline proposed accuracy", "top_k": 4}
            ),
            json_response(
                {
                    "sufficient_evidence": True,
                    "answer": "Baseline 80%, proposed 90%.",
                    "citations": [
                        {"chunk_id": ids["baseline_cid"], "quote": base_q},
                        {"chunk_id": ids["proposed_cid"], "quote": prop_q},
                    ],
                    "facts": [
                        {
                            "name": "baseline_accuracy",
                            "value": 80,
                            "unit": "%",
                            "source_chunk": ids["baseline_cid"],
                            "quote": base_q,
                            "context": "held-out test set",
                            "metric_direction": "higher_is_better",
                        },
                        {
                            "name": "proposed_accuracy",
                            "value": 90,
                            "unit": "%",
                            "source_chunk": ids["proposed_cid"],
                            "quote": prop_q,
                            "context": "held-out test set",
                            "metric_direction": "higher_is_better",
                        },
                    ],
                }
            ),
        ],
        [
            json_response(
                {
                    "can_calculate": True,
                    "operation": "relative_percentage_change",
                    "operand_names": ["baseline_accuracy", "proposed_accuracy"],
                    "precision": 4,
                    "explanation": "Compute relative improvement.",
                }
            )
        ],
        # 6. Evidence-aware abstention
        [
            json_response(
                {
                    "route": "document",
                    "requires_retrieval": True,
                    "required_tools": ["search_documents"],
                    "document_scope": [ids["baseline"]],
                    "routing_reason": "Document lookup.",
                }
            )
        ],
        [
            tool_call_response("search_documents_tool", {"query": "author salary", "top_k": 4}),
            json_response(
                {
                    "sufficient_evidence": False,
                    "answer": "Not mentioned.",
                    "citations": [],
                    "facts": [],
                }
            ),
        ],
        # 7. Controlled provider failure (401)
        [_Auth401Error("401 Unauthorized")],
    ]

    app, runtime = create_app(
        knowledge_db_path=kb_path,
        agno_db_path=os_path,
        runs_log_path=runs_log,
        embedding_backend="fixture",
        model_factory=make_scripted_model_factory(scripts),
        allowed_document_ids=[ids["baseline"], ids["proposed"]],
        enable_tracing=False,
    )

    def _post_sse(client: TestClient, message: str, session_id: str) -> dict[str, Any]:
        with client.stream(
            "POST",
            "/workflows/researchlens-workflow/runs",
            data={"message": message, "stream": "true", "session_id": session_id},
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")
            body = "".join(resp.iter_text())
        events = _consume_sse_events(body)
        completed = [data for name, data in events if name == "WorkflowCompleted"]
        # Exactly one WorkflowCompleted event (no duplicate final response)
        assert len(completed) == 1
        content = completed[0]["content"]
        return json.loads(content) if isinstance(content, str) else content

    with TestClient(app) as client:
        # 1. Pure arithmetic
        c1 = _post_sse(client, "Compute 18 * 24 + 7", "sse-1")
        assert c1["answer"] == "439"
        assert c1["execution_metrics"]["calculator_call_count"] == 1
        assert c1["execution_metrics"]["llm_call_count"] == 0

        # 2. Document lookup
        c2 = _post_sse(client, "Which documents are available?", "sse-1")
        assert "baseline.md" in c2["answer"] and "restricted.md" not in c2["answer"]
        assert c2["execution_metrics"]["lookup_call_count"] == 1
        assert c2["execution_metrics"]["llm_call_count"] == 0

        # 3. General
        c3 = _post_sse(client, "Explain gradient descent.", "sse-2")
        assert c3["route"] == "general" and c3["rag_used"] is False
        assert c3["execution_metrics"]["llm_call_count"] == 2

        # 4. Document with evidence
        c4 = _post_sse(client, "What accuracy did baseline achieve?", "sse-2")
        assert c4["route"] == "document" and "80%" in c4["answer"] and "Evidence:" in c4["answer"]
        assert c4["execution_metrics"]["retrieval_count"] == 1

        # 5. Hybrid grounded calculation
        c5 = _post_sse(client, "Calculate relative accuracy improvement.", "sse-2")
        assert c5["route"] == "hybrid" and "12.5 %" in c5["answer"]
        assert "10 percentage points" in c5["answer"] and "Evidence:" in c5["answer"]
        assert c5["execution_metrics"]["calculator_call_count"] == 1
        assert c5["execution_metrics"]["retrieval_count"] == 1

        # 6. Evidence-aware abstention
        c6 = _post_sse(client, "What is the author's salary?", "sse-3")
        assert c6["status"] == "insufficient_evidence"
        assert "No supporting passages accepted." in c6["answer"]

        # 7. Controlled provider failure
        c7 = _post_sse(client, "Explain attention.", "sse-3")
        assert c7["status"] == "error"
        assert c7["execution_metrics"]["provider_error_category"] == "authentication_error"
        assert "Traceback" not in c7["answer"]

        # Verify session persistence across SSE runs
        sessions = client.get("/sessions", params={"type": "workflow"}).json()["data"]
        assert {"sse-1", "sse-2", "sse-3"}.issubset({s["session_id"] for s in sessions})

    # Verify exactly 7 JSONL records (1 per completed SSE run, zero RequestContext leakage)
    jsonl_lines = [
        json.loads(ln) for ln in runs_log.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(jsonl_lines) == 7
    assert len({r["run_id"] for r in jsonl_lines}) == 7


def test_request_context_isolation_failures_and_overlapping_http_requests(tmp_path: Path) -> None:
    """Task 4: Verify zero state leakage across failures, changing scopes, and overlapping runs."""
    kb_path = tmp_path / "iso_kb.duckdb"
    os_path = tmp_path / "iso_os.db"
    runs_log = tmp_path / "iso_runs.jsonl"
    ids = _seed_knowledge_db(kb_path, tmp_path)

    # 1. Failed request followed by successful request on the same HTTP app
    class _BoomError(RuntimeError):
        status_code = 401

    app_rec, rt_rec = create_app(
        knowledge_db_path=kb_path,
        agno_db_path=os_path,
        runs_log_path=runs_log,
        embedding_backend="fixture",
        model_factory=make_scripted_model_factory([[_BoomError("401 Unauthorized")]]),
        allowed_document_ids=[ids["baseline"], ids["proposed"]],
        enable_tracing=False,
    )
    with TestClient(app_rec) as client:
        r_fail = client.post(
            "/workflows/researchlens-workflow/runs",
            data={"message": "Explain transformers.", "stream": "false", "session_id": "s-rec"},
        )
        c_fail = _parse_workflow_content(r_fail.json())
        assert c_fail["status"] == "error"

        r_ok = client.post(
            "/workflows/researchlens-workflow/runs",
            data={"message": "Compute 9 * 9", "stream": "false", "session_id": "s-rec"},
        )
        c_ok = _parse_workflow_content(r_ok.json())
        assert c_ok["status"] == "answered"
        assert c_ok["answer"] == "81"
        assert c_ok["execution_metrics"]["llm_call_count"] == 0
        assert c_ok["execution_metrics"].get("provider_error_category") is None
        assert c_ok["execution_metrics"]["run_id"] != c_fail["execution_metrics"]["run_id"]

    # 2. Two overlapping concurrent HTTP requests (synchronized with a Barrier)
    barrier = threading.Barrier(2, timeout=5.0)
    app_ov, rt_ov = create_app(
        knowledge_db_path=kb_path,
        agno_db_path=tmp_path / "ov_os.db",
        runs_log_path=tmp_path / "ov_runs.jsonl",
        embedding_backend="fixture",
        model_factory=make_scripted_model_factory([]),
        allowed_document_ids=[ids["baseline"], ids["proposed"]],
        enable_tracing=False,
    )

    def _call_concurrent(expr: str, sess: str) -> dict[str, Any]:
        with TestClient(app_ov) as c:
            barrier.wait()
            time.sleep(0.01)
            r = c.post(
                "/workflows/researchlens-workflow/runs",
                data={"message": f"Compute {expr}", "stream": "false", "session_id": sess},
            )
            assert r.status_code == 200
            return _parse_workflow_content(r.json())

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_call_concurrent, "11 * 11", "ov-1")
        f2 = pool.submit(_call_concurrent, "12 * 12", "ov-2")
        res1, res2 = f1.result(), f2.result()

    assert res1["answer"] == "121" and res1["query"] == "Compute 11 * 11"
    assert res2["answer"] == "144" and res2["query"] == "Compute 12 * 12"
    assert res1["execution_metrics"]["run_id"] != res2["execution_metrics"]["run_id"]
    rt_ov.close()
