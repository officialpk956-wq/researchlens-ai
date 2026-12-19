# Phase 6: AgentOS Runtime, Rich CLI, Session Management & Local Observability

## 1. Application Architecture

ResearchLens AI exposes a single authoritative native **Agno 3.3.4 `Workflow`** (`researchlens-workflow`) through two thin interfaces sharing `ResearchLensRuntime` (`src/runtime.py`):
1. **Agno AgentOS HTTP Runtime (`app.py`)** — FastAPI ASGI server on `http://127.0.0.1:7777` with local SQLite session persistence and local tracing.
2. **Rich Command-Line Interface (`cli.py`)** — reviewer-friendly terminal interface requiring zero external accounts or API keys for offline operations.

```mermaid
flowchart LR
    CLI["Rich CLI\n(cli.py)"] --> RT["ResearchLensRuntime\n(src/runtime.py)"]
    HTTP["Agno AgentOS HTTP\n(app.py -> 127.0.0.1:7777)"] --> RT
    CP["Agno Control Plane\n(Browser UI, Optional)"] -.->|"Connects to localhost:7777"| HTTP
    RT --> WF["Native Agno Workflow\n(researchlens-workflow)"]
    WF --> DDB["DuckDB\n(knowledge.duckdb:\ndocuments, chunks, embeddings)"]
    WF --> SQL["SQLite\n(agno_sessions.db:\nagno_sessions, agno_runs,\nagno_traces, agno_spans)"]
    WF --> LOG["Sanitized JSONL\n(runtime/runs.jsonl)"]
    RT --> EMB["LazyEmbeddingService\n(BAAI/bge-small-en-v1.5)"]
```

---

## 2. Verified Agno 3.3.4 APIs & Workflow-Only Exposure

Verified via Python introspection and FastAPI `TestClient` against `agno==3.3.4`:
- `AgentOS(id, name, description, workflows=[runtime.workflow], db=runtime.agno_db, tracing=True, telemetry=False, lifespan=lifespan)`
- `setup_tracing(db=runtime.agno_db, batch_processing=False)`
- `SqliteDb(db_file=..., id="researchlens-os-db")`
- Verified HTTP endpoints from generated OpenAPI schema:
  - `GET /health`
  - `GET /config`
  - `GET /workflows`, `GET /workflows/{workflow_id}`
  - `POST /workflows/{workflow_id}/runs` (`application/x-www-form-urlencoded`: `message`, `stream=false`, `session_id`)
  - `GET /sessions?type=workflow`, `GET /sessions/{session_id}/runs?type=workflow`
  - `GET /traces`, `GET /traces/{trace_id}`

**Security decision — Workflow-only exposure:** Only `researchlens-workflow` is registered in `AgentOS(workflows=[...])` (`GET /agents` returns `[]`). Raw specialist agents are intentionally **not** exposed independently so callers cannot bypass Router scope enforcement, Phase 4 evidence validation, or grounded calculation provenance.

---

## 3. Server-Side `RequestContext` Integration

Direct AgentOS HTTP requests (`POST /workflows/researchlens-workflow/runs`) execute the workflow without calling `run_query()`. To support both HTTP and CLI cleanly without trusting user JSON or serializing Python objects into SQLite:
- `src/workflow.py` stores the active `RequestContext` in a `contextvars.ContextVar` (`_ACTIVE_REQUEST_CTX`).
- On direct HTTP requests, `_get_ctx()` creates a fresh server-owned `RequestContext` initialized strictly from `step_input.get_input_as_string()`, `workflow_session.session_id`, and application-configured `default_allowed_document_ids`.
- User-supplied `additional_data` / `factory_input` fields (such as forged `ctx` or `allowed_document_ids`) are **completely ignored**.
- `finalize_executor` always resets `_ACTIVE_REQUEST_CTX.set(None)` in a `finally` block so sequential HTTP requests never leak state.

---

## 4. Database Lifecycle, Multi-Process Policy & Session Management

- **Separation of concerns:** DuckDB (`knowledge.duckdb`) stores documents, chunks, and `FLOAT[384]` embeddings; SQLite (`agno_sessions.db`) stores Agno sessions, runs, traces, and spans.
- **Lazy embedding loading:** `LazyEmbeddingService` defers PyTorch/BGE initialization until an actual embedding or retrieval call occurs — `doctor`, `documents`, fast-path arithmetic, and inventory queries never load BGE weights.
- **DuckDB single-writer policy:** DuckDB permits one writer process per file. If `app.py` / `cli.py serve` is running and a second CLI process attempts to write to the same DuckDB file, `open_knowledge_store()` catches the lock error and raises a friendly `DatabaseBusyError` directing the user to stop the server before offline ingestion or query the running HTTP API.
- **Sessions vs Memory:** SQLite `agno_sessions` / `agno_runs` persist execution history across restarts for inspection (verified in `tests/test_agentos_http.py`). Reasoning remains **stateless** across turns — no conversation memory is injected and prior evidence never leaks into later queries.
- **Shutdown cleanup:** FastAPI `lifespan` and `ResearchLensRuntime.__exit__` close DuckDB and dispose SQLite engines cleanly.

---

## 5. Local Execution Tracing & Sanitized JSONL Metrics

- **Agno local tracing:** `setup_tracing(db=agno_db, batch_processing=False)` + `AgentOS(..., tracing=True, telemetry=False)` writes `agno_traces` and `agno_spans` locally into SQLite (`GET /traces` verified via HTTP). External product telemetry remains disabled (`telemetry=False`).
- **JSONL run summary (`src/observability.py`):** Every completed workflow run appends exactly one thread-safe, secret-redacted JSON line to `runtime/runs.jsonl` (gitignored). It records `run_id`, `session_id`, `timestamp`, `route`, `status`, `agents_used`, `workflow_steps`, `tools_used`, `llm_call_count`, `retrieval_count`, `calculator_call_count`, `lookup_call_count`, `repair_count`, `provider_retry_count`, `requested_model`, `actual_model`, `retrieval_path`, `total_latency_ms`, and `error_category`. Raw user queries, raw document text, and API keys are never written.

Example sanitized JSONL line:
```json
{"run_id":"run-a1b2c3d4e5f6","session_id":"sess-A","timestamp":"2026-12-19T08:45:00+00:00","route":"calculation","status":"answered","agents_used":["CalculatorTool"],"workflow_steps":["calculator_step","finalize_step"],"tools_used":["calculator"],"llm_call_count":0,"retrieval_count":0,"calculator_call_count":1,"lookup_call_count":0,"repair_count":0,"provider_retry_count":0,"requested_model":"","actual_model":"","retrieval_path":"none","total_latency_ms":1.42,"error_category":null}
```

---

## 6. Rich CLI Command Reference (`cli.py`)

| Command | Description | Requires OpenRouter Key? |
| --- | --- | --- |
| `python cli.py --help` | Show CLI commands and options | No |
| `python cli.py doctor [--json]` | Inspect Python, Agno, DuckDB, Torch, BGE cache, DB docs, model & key status | No |
| `python cli.py ingest data/sample_docs [--local-files-only] [--no-embeddings]` | Ingest PDF/MD/TXT files into DuckDB with BGE embeddings | No |
| `python cli.py documents [--json] [--document <name>]` | List indexed documents and readiness without loading BGE or LLM | No |
| `python cli.py ask "Compute 18 * 24 + 7" [--json] [--show-trace]` | Run a query through the native Agno Workflow (`--document` scopes retrieval) | Only for non-fast-path LLM routes |
| `python cli.py chat` | Interactive stateless REPL (`documents`, `help`, `exit`/`quit`, `Ctrl+C`) | Only for non-fast-path LLM routes |
| `python cli.py evaluate offline` | Run 9/9 offline contract regression checks (`offline_test.py`) | No |
| `python cli.py evaluate retrieval [--backend bge\|fixture] [--local-files-only]` | Run 25-query retrieval evaluation | No |
| `python cli.py serve [--host 127.0.0.1] [--port 7777]` | Start local Agno AgentOS HTTP server | Startup: No (LLM routes: Yes) |

**Exit codes:** `0` = success / answered / clarification / insufficient_evidence; `1` = runtime, ingestion, or provider error (no traceback unless `--debug`); `2` = invalid CLI usage.

---

## 7. AgentOS Control Plane Connection Instructions

1. Start the local AgentOS runtime:
   ```cmd
   .venv\Scripts\python.exe cli.py serve --host 127.0.0.1 --port 7777 --local-files-only
   ```
2. Verify local health in a terminal or browser: `http://127.0.0.1:7777/health` and `http://127.0.0.1:7777/workflows`.
3. To connect the hosted Agno AgentOS Control Plane (`https://os.agno.com`, requires an Agno account):
   - Add a local OS endpoint pointing to `http://127.0.0.1:7777`.
   - Select workflow **`ResearchLens Multi-Agent Workflow`** (`researchlens-workflow`).
   - Submit queries, inspect sessions under **Sessions**, and review spans under **Traces**.
4. **Verification status:** Local HTTP endpoints (`/health`, `/workflows`, `/workflows/{workflow_id}/runs`, `/sessions`, `/traces`) are **verified via automated FastAPI `TestClient` tests** (`tests/test_agentos_http.py`). External **Control Plane browser UI verification remains pending** (and the Rich CLI requires no Agno account).

---

## 8. Known Limitations

- **Live OpenRouter inference:** Remains **BLOCKED/PENDING** until a valid `OPENROUTER_API_KEY` is configured; all HTTP and CLI LLM-route tests in Phase 6 use deterministic `ScriptedAgnoModel` fixtures while fast paths, DuckDB persistence, SQLite sessions, traces, and BGE retrieval run against real local backends.
- **No conversation memory:** Multi-turn chat shares a `session_id` for history inspection only; each query executes independently.
- **Upstream Agno 3.3.4 OpenAPI warning:** `Duplicate Operation ID get_config` originates from upstream `agno/os/routers/components/components.py` and is left unsuppressed.

---

## 9. Phase 6 Corrective Engineering Pass

An independent audit of commit `7524115` identified one confirmed evaluation-path mismatch and two verification gaps:

### 1. Production-Workflow Offline Evaluator (`eval/offline_eval.py`)
- **Before:** `cli.py evaluate offline` invoked `offline_test.py` → `colab_runner.run()` → legacy `Coordinator`, bypassing the production Agno Workflow.
- **After:** `cli.py evaluate offline [--json]` now executes `eval/offline_eval.py`, which runs 10 deterministic cases (`W01`–`W10`) through the real native Agno Workflow (`src.workflow.build_workflow` + `run_query`) against an isolated temporary DuckDB database, real calculator/doc_lookup/evidence validation/grounded calculation, and `OfflineScriptedModel` + `OfflineHashEmbeddingService` (`external_http_inference_calls = 0`, zero OpenRouter calls). `tests/test_offline_eval.py` patches `Coordinator.ask` to fail if ever called, proving zero silent fallback. Legacy `offline_test.py` remains intact for backward-compatible contract coverage.

### 2. Independent Offline Test Investigation
- Re-executed `pytest -q -p no:cacheprovider tests/test_agentos_http.py tests/test_cli.py` with `OPENROUTER_API_KEY=""`, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1`: **9 passed, 0 failed**. No application logic, test ordering, DuckDB lock, or network defect was reproduced locally.

### 3. Agno 3.3.4 SSE Streaming (`stream=true`) & `RequestContext` Isolation
- Verified `POST /workflows/researchlens-workflow/runs` with `stream=true` (`text/event-stream; charset=utf-8`) across all 7 required scenarios (arithmetic, inventory, general, document with evidence, hybrid 80→90, abstention, controlled 401 failure) in `tests/test_agentos_http.py`: each run emits standard SSE events ending in exactly one `WorkflowCompleted` event, writes exactly one sanitized JSONL line, persists session history, and executes zero duplicate tool calls.
- Hardened `router_selector` in `src/workflow.py` with `managed_by_caller: bool`: direct AgentOS HTTP requests (`managed_by_caller=False`) always allocate a fresh server-owned `RequestContext` at router entry (even if a prior request crashed before `finalize_step`). Verified zero leakage across failed-then-successful HTTP requests and synchronized overlapping concurrent HTTP requests (`ThreadPoolExecutor` + `Barrier`).

