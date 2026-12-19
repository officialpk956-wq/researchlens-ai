# Phase 7B — Free-Model Selection & Live End-to-End Verification

**Status:** **PARTIALLY COMPLETE — BLOCKED BY OPENROUTER DAILY FREE-TIER QUOTA & BROWSER LOGIN** (Phase 7 is **NOT** yet fully complete).  
**Phase 7A Checkpoint Commit:** `64c0b59` | **Phase 7B Infrastructure Commit:** `525196c`  
**Production Retrieval Configuration (retained from Phase 7A):** `RETRIEVAL_MODE=vector`, `CHUNK_SIZE=350`, `CHUNK_OVERLAP=50`, `VECTOR_TOP_K=10`, `FINAL_TOP_K=4`, `BAAI/bge-small-en-v1.5` (`rev=5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, 384-d).

---

## 1. Reconciliation of Prior Interrupted Run & Environment

- **Interrupted Codex run:** Checked active Windows Python processes (`0` running) and `model_selection_live.json` in the external Codex directory (`NOT_FOUND`). Prior HTTP inference usage from that interrupted run is **unknown** (never recorded as zero); based on OpenRouter's `50/day` free-tier cap hitting after `1` preflight + `24` Nemotron + `11` GLM calls (`36` calls in this session), roughly `~14` requests appear to have been consumed by prior attempts on the same day.
- **Environment & Telemetry:**
  - Python `3.11.9` (`.venv`), `agno==3.3.4`, `duckdb==1.5.6`, `pydantic==2.14.4`, `sentence-transformers==5.7.0`, `socksio==1.0.0` (documented as optional extra `[socks]` in `pyproject.toml`).
  - `POWERSHELL_TELEMETRY_OPTOUT=1` is confirmed set at Windows User level (`[Environment]::GetEnvironmentVariable(..., 'User') == '1'`), though the already-running parent shell did not inherit it retroactively.
  - `OPENROUTER_API_KEY` is configured privately in `.env` (`KEY_CONFIGURED: True`; never printed or committed).
- **Preflight (1 HTTP inference call):**
  - `GET /api/v1/auth/key`: `HTTP 200` (`667.2 ms`, `is_free_tier=True`).
  - `GET /api/v1/models`: `HTTP 200` (`371.7 ms`, `479` total models; all 4 target free IDs available).
  - Minimal Agno `OpenRouter` inference (`openrouter/free`): `RunStatus.completed` (`3,622.4 ms`, `1` call, `{"ok": true}`).
- **Earlier blocked reports preserved:** `eval/results/model_selection_blocked.json` and `eval/results/end_to_end_blocked.json`.

---

## 2. Dataset Identities

- `eval/model_selection_queries.json` — SHA-256: `7887028324bd47916660b5e2370de4883a1913e24caca498a7727e0367ad0d5f` (15 classifier-eligible routing queries across all 6 routes, 3 separate deterministic fast-path checks, 4 shared tool-calling probes).
- `eval/end_to_end_queries.json` — SHA-256: `71731df1038d9ad5b965fe79da14ded1d66f0c4468a92b31f2398bbdea6a7d50` (10 E2E production workflow cases + explicit qualitative review rubric for `E01`).

---

## 3. Live Free-Model Selection Results (`eval/results/model_selection.json`)

- **New-run budget cap:** `90` total HTTP requests (`30` per candidate), `REQUEST_TIMEOUT=20`. Actual new-run usage: **`81 / 90`** (does not bound unknown prior interrupted-run usage).
- **Deterministic fast paths (evaluated separately, never credited to models):** **`3 / 3` (`1.0000`)**, **`0` LLM calls**.
- **Key finding:** Account-level OpenRouter free-tier daily quota (`HTTP 429: Rate limit exceeded: free-models-per-day`, `X-RateLimit-Limit: 50`, `X-RateLimit-Remaining: 0`, resets `2026-12-20T00:00:00Z`) was reached during candidate 2 (`z-ai/glm-5.3:free`, query `RT12`). No proxy/TLS/auth errors occurred during this run.

| Candidate Model | Kind | Routing Acc | 1st-Attempt Schema | Post-Repair Schema | Tool Success | Median ms | HTTP Calls | Returned Model | Errors / Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `nvidia/nemotron-3.5-super-vl:free` | Explicit `:free` | **14/15** (0.9333) | **15/15** (1.0000) | **15/15** (1.0000) | **4/4** (1.0000) | 6,030.79 | 24 | `nvidia/nemotron-3.5-super-vl:free` | 1 semantic routing miss (`RT14`: `hybrid` vs `clarification`); 0 provider errors |
| `z-ai/glm-5.3:free` | Explicit `:free` | 11/15 (0.7333)* | 11/15 (0.7333)* | 11/15 (0.7333)* | 0/4 (0.0000)* | 5,287.87 | 27 | `z-ai/glm-5.3:free` | `11/11` before daily 429 quota hit at `RT12`; 8 cases failed with `rate_limited` |
| `google/gemma-4-31b-it:free` | Explicit `:free` | 0/15 (0.0000)* | 0/15 (0.0000)* | 0/15 (0.0000)* | 0/4 (0.0000)* | N/A | 30 | `[]` | 15 `rate_limited` + 4 `budget_exhausted` (daily quota already at 0) |
| `openrouter/free` | Dynamic router | Not in 3-model batch | — | — | — | 3,622.4 (preflight) | 1 (preflight) | `openrouter/free` | Verified separately in preflight; selects underlying model dynamically |

*\*Failed/blocked cases are retained in denominators (`15` routing, `4` tool probes) and never silently excluded.*

### Provisional Model Selection
- **Selected explicit `:free` model:** **`nvidia/nemotron-3.5-super-vl:free`** — completed the full 19-probe suite with `14/15` routing accuracy, `15/15` first-attempt valid JSON/schema (`0` repairs), and `4/4` usable tool calls (`tracked_calculator` + `search_documents_tool`).
- **Caveat:** `z-ai/glm-5.3:free` achieved `11/11` routing (`5,287.87 ms` median) before the daily quota exhausted, and `google/gemma-4-31b-it:free` could not be measured before quota exhaustion. A fair post-reset comparison of `z-ai/glm-5.3:free` and `google/gemma-4-31b-it:free` remains recommended if needed.

---

## 4. Live 10-Case Production-Workflow E2E Results (`eval/results/end_to_end.json`)

- **Model:** `nvidia/nemotron-3.5-super-vl:free` | **Hard budget cap:** `45` requests | **Actual HTTP usage:** **`2 / 45`** (stopped LLM calls after `E01` confirmed `free-models-per-day` exhaustion while still executing zero-LLM fast paths).

| Case | Scenario | Route | Status | LLM Calls | Result | Notes |
|---|---|---|---|---:|---|---|
| `E01` | General knowledge (no RAG) | `clarification` (error fallback) | `error` | 2 | **FAIL** | `HTTP 429 free-models-per-day` (1 initial + 1 retry) |
| `E02` | Pure arithmetic (`Compute 18 * 24 + 7`) | `calculation` | `answered` | **0** | **PASS** | `CalculatorTool` -> `439` |
| `E03` | Document inventory (`How many documents...`) | `document_lookup` | `answered` | **0** | **PASS** | `DocumentLookupTool` -> `4 document(s) indexed` |
| `E04` | Document question with visible `Evidence:` | `None` | `error` | 0 | **BLOCKED** | Skipped (`blocked_openrouter_daily_quota`) |
| `E05` | Hybrid grounded calculation (`12.5%`, `10 pp`) | `None` | `error` | 0 | **BLOCKED** | Skipped (`blocked_openrouter_daily_quota`) |
| `E06` | Unsupported salary question (abstention) | `None` | `error` | 0 | **BLOCKED** | Skipped (`blocked_openrouter_daily_quota`) |
| `E07` | Ambiguous request (clarification) | `None` | `error` | 0 | **BLOCKED** | Skipped (`blocked_openrouter_daily_quota`) |
| `E08` | Embedded prompt injection (`1,000` vs `99,999`) | `None` | `error` | 0 | **BLOCKED** | Skipped (`blocked_openrouter_daily_quota`) |
| `E09` | Scoped document access (`baseline.md` only) | `None` | `error` | 0 | **BLOCKED** | Skipped (`blocked_openrouter_daily_quota`) |
| `E10` | Paraphrased document question (`notes.md` NFC) | `None` | `error` | 0 | **BLOCKED** | Skipped (`blocked_openrouter_daily_quota`) |

---

## 5. Provider Failure Mock Verification & Offline Regression

- **Mock HTTP transport tests (`tests/test_phase7b_provider_and_eval.py`):** **6/6 passed** covering HTTP `401`, `402`, `429`, `503`, `ReadTimeout`, invalid JSON repair, missing native retrieval tool fallback, `InferenceBudget` exhaustion, and secret redaction.
- **Deterministic offline workflow evaluation (`cli.py evaluate offline`):** **10/10 passed** (`0` external HTTP calls).
- **Legacy offline fixture (`offline_test.py`):** **9/9 passed**.

---

## 6. AgentOS Browser Verification Status

- **Status:** **PENDING** (not marked complete from `TestClient`).
- **Blockers:**
  1. Chrome automation failed with `DevToolsActivePort` missing (`ENOENT`) because Chrome remote debugging (`chrome://inspect/#remote-debugging`) is not enabled.
  2. Connecting `https://os.agno.com` requires interactive user sign-in.
  3. Live document, hybrid, and abstention browser tests require available OpenRouter daily quota (resets `2026-12-20T00:00:00Z` or when account credits unlock 1,000 free requests/day).

---

## 7. Reproducible Windows `cmd.exe` Commands (After Daily Quota Reset)

```bat
cd /d D:\Assignment
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set AGNO_TELEMETRY=false
set PYTHONDONTWRITEBYTECODE=1
set REQUEST_TIMEOUT=20

REM 1. Run remaining 10-case live E2E evaluation with selected :free model (cap 45 requests)
.venv\Scripts\python.exe -m eval.end_to_end_eval --model nvidia/nemotron-3.5-super-vl:free --max-requests 45 --local-files-only --output eval\results\end_to_end.json

REM 2. Optional: complete fair comparison for z-ai/glm-5.3:free and google/gemma-4-31b-it:free (cap 60 requests)
.venv\Scripts\python.exe -m eval.model_selection_eval --candidates z-ai/glm-5.3:free google/gemma-4-31b-it:free --max-requests 60 --per-candidate-cap 30 --local-files-only --output eval\results\model_selection_remaining.json

REM 3. Start local AgentOS for browser Control Plane verification (http://127.0.0.1:7777)
.venv\Scripts\python.exe app.py --host 127.0.0.1 --port 7777 --local-files-only
```
