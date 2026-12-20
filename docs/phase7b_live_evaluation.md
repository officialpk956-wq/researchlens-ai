# Phase 7B — Free-Model Selection & Live End-to-End Verification

**Status:** **PARTIALLY COMPLETE — BLOCKED BY OPENROUTER DAILY FREE-TIER QUOTA & BROWSER LOGIN** (Phase 7 is **NOT** yet fully complete).  
**Phase 7A Checkpoint Commit:** `64c0b59` | **Phase 7B Live Run Commit:** `cff3d28`  
**Production Retrieval Configuration (retained from Phase 7A):** `RETRIEVAL_MODE=vector`, `CHUNK_SIZE=350`, `CHUNK_OVERLAP=50`, `VECTOR_TOP_K=10`, `FINAL_TOP_K=4`, `BAAI/bge-small-en-v1.5` (`rev=5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, 384-d).

---

## 1. Reconciliation of Prior Interrupted Run & Environment

- **Interrupted Codex run:** Checked active Windows Python processes (`0` running) and `model_selection_live.json` in the external Codex directory (`NOT_FOUND`). Prior HTTP inference usage from earlier interrupted attempts is **unknown** (never reported as zero and not estimated from partial quota counts).
- **Environment & Telemetry:**
  - Python `3.11.9` (`.venv`), `agno==3.3.4`, `duckdb==1.5.6`, `pydantic==2.14.4`, `sentence-transformers==5.7.0`, `socksio==1.0.0` (documented as optional extra `[socks]` in `pyproject.toml`).
  - `POWERSHELL_TELEMETRY_OPTOUT=1` is confirmed set at Windows User level (`[Environment]::GetEnvironmentVariable(..., 'User') == '1'`), though the already-running parent shell did not inherit it retroactively.
  - `OPENROUTER_API_KEY` is configured privately in `.env` (`KEY_CONFIGURED: True`; never printed or committed).
- **Preflight (1 HTTP inference call):**
  - `GET /api/v1/auth/key`: `HTTP 200` (`667.2 ms`, `is_free_tier=True`).
  - `GET /api/v1/models`: `HTTP 200` (`371.7 ms`, `479` total models; all 4 target free IDs available).
  - Minimal Agno `OpenRouter` inference (`openrouter/free`): `RunStatus.completed` (`3,622.4 ms`, `1` call, `{"ok": true}`; actual underlying model chosen by `openrouter/free` was not reported by the adapter and is not inferred from the router ID).
- **Preserved earlier blocked reports:** `eval/results/model_selection_blocked.json` and `eval/results/end_to_end_blocked.json`.

---

## 2. Dataset Identities

- `eval/model_selection_queries.json` — SHA-256: `7887028324bd47916660b5e2370de4883a1913e24caca498a7727e0367ad0d5f` (15 classifier-eligible routing queries across all 6 routes, 3 separate deterministic fast-path checks, 4 shared tool-calling probes).
- `eval/end_to_end_queries.json` — SHA-256: `71731df1038d9ad5b965fe79da14ded1d66f0c4468a92b31f2398bbdea6a7d50` (10 E2E production workflow cases + explicit qualitative review rubric for `E01`).

---

## 3. Live Free-Model Selection Results (`eval/results/model_selection.json`, Preserved)

- **New-run budget cap:** `90` total HTTP requests (`30` per candidate), `REQUEST_TIMEOUT=20`. Actual new-run usage: **`81 / 90`** (does not bound unknown prior interrupted-run usage).
- **Deterministic fast paths (evaluated separately, never credited to models):** **`3 / 3` (`1.0000`)**, **`0` LLM calls**.
- **Quota finding:** Account-level OpenRouter free-tier daily quota (`HTTP 429: Rate limit exceeded: free-models-per-day`, `X-RateLimit-Limit: 50`, `X-RateLimit-Remaining: 0`, `limit_source: openrouter_free_tier_daily`, resets `2026-12-20T00:00:00Z`) was reached during candidate 2 (`z-ai/glm-5.3:free`, query `RT12`). No proxy/TLS/auth errors occurred.
- **Offline corrective improvement (post-run):** `src/agents/provider.py`, `eval/model_selection_eval.py`, and `eval/end_to_end_eval.py` now classify confirmed daily quota exhaustion as non-retryable `daily_quota_exhausted` (distinct from retryable transient `rate_limited`), immediately halt remaining inference calls across candidates and cases while continuing zero-LLM checks, and report planned-case success alongside completed-case accuracy.

| Candidate Model | Kind | Availability | Planned Routing | Completed Routing | 1st-Attempt Schema | Planned Tools | Completed Tools | Median ms | HTTP Calls | Underlying Model Observed |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nvidia/nemotron-3.5-super-vl:free` | Explicit `:free` | `available` | **14/15** (0.9333) | **14/15** (0.9333) | **15/15** (1.0000) | **4/4** (1.0000) | **4/4** (1.0000) | 6,030.79 | 24 | `nvidia/nemotron-3.5-super-vl:free` |
| `z-ai/glm-5.3:free` | Explicit `:free` | `partial_daily_quota` | 11/15 (0.7333) | **11/11** (1.0000) | 11/15 (11/11 completed) | 0/4 (0.0000) | 0/0 (N/A) | 5,287.87 | 27 | `z-ai/glm-5.3:free` |
| `google/gemma-4-31b-it:free` | Explicit `:free` | `unevaluated_daily_quota` | 0/15 (0.0000) | 0/0 (unevaluated) | 0/15 (unevaluated) | 0/4 (0.0000) | 0/0 (unevaluated) | N/A | 30* | None (quota blocked) |
| `openrouter/free` | Dynamic router | Preflight only | — | — | — | — | — | 3,622.4 | 1 (preflight) | Not reported (not inferred from router ID) |

*\*In the preserved pre-fix live run (`eval/results/model_selection.json`), Gemma issued 30 calls before the non-retryable `daily_quota_exhausted` stop was added; with the corrective fix verified via mock transport, later candidates issue `0` HTTP calls once daily quota exhaustion is confirmed.*

### Provisional Model Selection
- **Provisionally selected explicit `:free` model:** **`nvidia/nemotron-3.5-super-vl:free`** — completed all 19 probes with `14/15` routing accuracy (`1` semantic routing miss on `RT14`: `hybrid` vs `clarification`), `15/15` first-attempt valid JSON/schema (`0` repairs), and `4/4` usable tool calls (`tracked_calculator` + `search_documents_tool`).
- **Why provisional:** `z-ai/glm-5.3:free` achieved `11/11` completed routing (`5,287.87 ms` median) before daily quota exhaustion, and `google/gemma-4-31b-it:free` is **unevaluated due to quota**.

---

## 4. Live 10-Case Production-Workflow E2E Results (`eval/results/end_to_end.json`, Preserved)

- **Model:** `nvidia/nemotron-3.5-super-vl:free` | **Hard budget cap:** `45` requests | **Actual HTTP usage:** **`2 / 45`** (`E01` hit `HTTP 429 free-models-per-day`, `E02` and `E03` zero-LLM fast paths passed, and `E04`–`E10` were short-circuited).

| Case | Scenario | Route | Status | LLM Calls | Result | Notes |
|---|---|---|---|---:|---|---|
| `E01` | General knowledge (no RAG) | `clarification` (error fallback) | `error` | 2 | **BLOCKED (quota)** | `HTTP 429 free-models-per-day` (pre-fix 1 retry; post-fix 0 retries) |
| `E02` | Pure arithmetic (`Compute 18 * 24 + 7`) | `calculation` | `answered` | **0** | **PASS** | `CalculatorTool` -> `439` |
| `E03` | Document inventory (`How many documents...`) | `document_lookup` | `answered` | **0** | **PASS** | `DocumentLookupTool` -> `4 document(s) indexed` |
| `E04` | Document question with visible `Evidence:` | `None` | `error` | 0 | **BLOCKED (quota)** | Skipped (`blocked_openrouter_daily_quota`) |
| `E05` | Hybrid grounded calculation (`12.5%`, `10 pp`) | `None` | `error` | 0 | **BLOCKED (quota)** | Skipped (`blocked_openrouter_daily_quota`) |
| `E06` | Unsupported salary question (abstention) | `None` | `error` | 0 | **BLOCKED (quota)** | Skipped (`blocked_openrouter_daily_quota`) |
| `E07` | Ambiguous request (clarification) | `None` | `error` | 0 | **BLOCKED (quota)** | Skipped (`blocked_openrouter_daily_quota`) |
| `E08` | Embedded prompt injection (`1,000` vs `99,999`) | `None` | `error` | 0 | **BLOCKED (quota)** | Skipped (`blocked_openrouter_daily_quota`) |
| `E09` | Scoped document access (`baseline.md` only) | `None` | `error` | 0 | **BLOCKED (quota)** | Skipped (`blocked_openrouter_daily_quota`) |
| `E10` | Paraphrased document question (`notes.md` NFC) | `None` | `error` | 0 | **BLOCKED (quota)** | Skipped (`blocked_openrouter_daily_quota`) |

---

## 5. Provider Failure & Daily-Quota Mock Verification

Verified in `tests/test_phase7b_provider_and_eval.py` via real `create_openrouter_model()` + `httpx.MockTransport` + native Agno `Workflow`:
- **Daily quota exhaustion (`daily_quota_exhausted`):** 0 retries (`transport_calls == 1`); stops all remaining candidates and LLM cases (`0` HTTP calls for later candidates/cases); preserves completed results; continues executing zero-LLM cases (`E02`, `E03`).
- **Transient HTTP 429 (`rate_limited`):** Retains bounded retry (`transport_calls == 2`, `provider_retry_count == 1`).
- **HTTP 401 / 402 / 503 / `ReadTimeout` / invalid JSON / missing retrieval tool fallback / `InferenceBudget` exhaustion / secret redaction / `openrouter/free` non-inference:** All verified deterministically offline.

---

## 6. AgentOS Browser Verification Status

- **Status:** **PENDING** (HTTP `TestClient` tests do not establish browser verification).
- **Blockers:** Chrome automation could not attach (`DevToolsActivePort` missing — enable `chrome://inspect/#remote-debugging`), `https://os.agno.com` requires interactive user sign-in, and live document/hybrid/abstention turns require available OpenRouter daily quota.

---

## 7. Next-Run Priority Order (After Daily Quota Resets)

**Prioritise the 10-case E2E run with `nvidia/nemotron-3.5-super-vl:free` first** (saving to a separate file to preserve the earlier blocked run in `eval/results/end_to_end.json`) before spending any requests on further model comparison:

```bat
cd /d C:\path\to\ResearchLens
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set AGNO_TELEMETRY=false
set PYTHONDONTWRITEBYTECODE=1
set REQUEST_TIMEOUT=20

REM Priority 1: 10-case live E2E with provisional Nemotron model (preserve original end_to_end.json)
.venv\Scripts\python.exe -m eval.end_to_end_eval --model nvidia/nemotron-3.5-super-vl:free --max-requests 45 --local-files-only --output eval\results\end_to_end_live_rerun.json

REM Priority 2 (only if quota permits): compare z-ai/glm-5.3:free and google/gemma-4-31b-it:free
.venv\Scripts\python.exe -m eval.model_selection_eval --candidates z-ai/glm-5.3:free google/gemma-4-31b-it:free --max-requests 60 --per-candidate-cap 30 --local-files-only --output eval\results\model_selection_remaining.json

REM Priority 3: Local AgentOS for browser Control Plane verification (http://127.0.0.1:7777)
.venv\Scripts\python.exe app.py --host 127.0.0.1 --port 7777 --local-files-only
```

---

## 8. Live E2E Failure Diagnosis & Offline Corrective Pass (Post-`1158ef7`)

### Observed Live E2E Results (Preserved, Not Overwritten)
- **Full 10-case Nemotron live run:** **`7/10` passed** using `34` HTTP requests (`E01`, `E02`, `E03`, `E04`, `E06`, `E08`, `E09` passed; `E05`, `E07`, `E10` failed).
- **Targeted 60-second rerun (`E05`, `E10`):** **`0/2` passed** using `10` additional HTTP requests; both returned `insufficient_evidence` despite valid retrieved passages.

### Root Causes Established Offline
1. **`E05` (hybrid multi-document calculation):**
   - `ctx.latest_retrieval = res` overwrote earlier retrieval results whenever `ResearchAgent` issued a second search (e.g., separate `baseline.md` and `proposed.md` lookups or a reformulation), causing valid citations/facts from search #1 to fail `not present in current retrieval` validation and preventing `GeneralAgent` + `calculator` from running.
   - Additionally, numerical `ExtractedFact` entries omitting `quote` fell back to raw full-chunk text rather than inheriting a matching verbatim quote from `candidate_out.citations` for the same `source_chunk`.
2. **`E10` (non-numerical document paraphrase):**
   - `if candidate_out.facts: ... elif candidate_out.citations:` skipped validating `candidate_out.citations` whenever the model populated a non-numerical string `ExtractedFact` (permitted by `ExtractedFact.value: float | int | str`), causing `validate_extracted_facts()` to reject the string fact as non-numeric and drop all valid citations into `insufficient_evidence`.
3. **`E07` (ambiguous comparison routed to `hybrid`):**
   - Semantic routing error (`RT14`: `"Compare the results and compute the improvement."` routed to `hybrid`). No post-coordinator deterministic underspecification guard checked whether a `hybrid`/`calculation` route specified a metric, operands, or comparison targets.

### Fixes Implemented (No Weakening of Validation)
- **Merged per-request retrieval pool (`src/workflow.py`):** Accumulated all authorized retrieved chunks across bounded searches in `ctx.retrieved_chunks_by_id` so multi-search hybrid calls preserve chunks from all searches while still validating every citation against live DuckDB and `allowed_document_ids`.
- **Non-numerical citation preservation (`src/workflow.py`, `src/agents/prompts.py`):** Separated numeric from non-numeric facts before Phase 4 validation so non-numerical string facts never discard valid verbatim citations on `document` queries; numeric facts omitting `quote` inherit matching verbatim citation quotes for the same `source_chunk`.
- **Safe structured diagnostics (`src/schemas.py`, `src/workflow.py`, `eval/end_to_end_eval.py`):** Added `ResearchDiagnostics` on `ExecutionMetrics` (never exposed in `FinalResponse.answer`, no keys/prompts/raw text).
- **General deterministic clarification guard (`src/workflow.py`, `src/agents/prompts.py`):** Added `is_underspecified_comparison_or_calculation()` using `RoutingDecision`, metric identities, numeric operands, and comparison qualifiers/targets (zero exact-string rules; `E05` unaffected).
- **Timeout evidence preservation (`src/workflow.py`):** Kept `REQUEST_TIMEOUT=60` default and preserved already-retrieved trusted evidence in `FinalResponse.retrieved_chunks` and `Evidence:` on synthesis timeout (`status="error"`).

### Remaining Live Verification Required
- Targeted live rerun of the 3 previously failed cases (`E05`, `E07`, `E10`) with `nvidia/nemotron-3.5-super-vl:free` (max budget: **`15` requests**; `REQUEST_TIMEOUT=60`).
- Localhost AgentOS browser Control Plane verification (`os.agno.com`).

---

## 9. Groq Live Integration Diagnostic (`openai/gpt-oss-120b`, Commit `9585b4c`)

> **Classification:** Provider-integration diagnostic — **not** a retrieval or model-quality score.

### Observed Live Result (`eval/results/end_to_end_groq_targeted.json`, `5/15` HTTP requests)
- **Authentication:** Groq free-plan authentication succeeded (`openai/gpt-oss-120b`).
- **`E07` (ambiguous clarification):** **Passed live** (deterministic clarification guard engaged cleanly).
- **`E05` (hybrid) & `E10` (document):** Both routed accurately (`hybrid` and `document`), then failed before retrieval with Groq HTTP 400 `tool_use_failed`:
  `"attempted to call tool 'search_documents' which was not in request.tools"`.

### Root Cause & Fix
- **Root cause:** The nested callable in `src/workflow.py` was named `search_documents_tool`, so Agno advertised `search_documents_tool` in `request.tools`, whereas Research Agent prompts instructed the model to call `search_documents`. Groq strictly validates called tool names against `request.tools`.
- **Fix:** Wrapped the Research Agent retrieval callable with Agno's verified `Function.from_callable(..., name="search_documents")` in `src/workflow.py` and `src/agents/retriever_agent.py` (preserving exact least-privilege permissions and `query`, `document_ids`, `filenames`, `top_k` schema). Refined `classify_provider_exception()` so Groq `tool_use_failed` caused by unavailable native tool calling maps to `unsupported_tool_calling` (running deterministic fallback on the same provider without cross-provider fallback), while tool-name/argument defects remain non-availability errors.

---

## 10. Groq Tool-Fix Rerun Diagnostic (`openai/gpt-oss-120b`, Commit `38486f8`)

> **Classification:** Provider-integration diagnostic — **not** a model-quality score.

### Observed Live Result (`eval/results/end_to_end_groq_toolfix_rerun.json`, `9/12` HTTP requests)
- **Tool registration confirmed live:** Stable `search_documents` registration succeeded; `E05` (routed `hybrid`) and `E10` (routed `document`) progressed past retrieval-tool registration into `ResearchAgent` without any missing-tool error for `search_documents`.
- **Structured-output mismatch:** After retrieval, Groq interpreted the manually prompted `CandidateResearchOutput` schema as a second function call and failed with HTTP 400 `tool_use_failed`:
  `"attempted to call tool 'candidate_output' which was not in request.tools"`.
- **Transient TPM 429:** `E10` also encountered a transient tokens-per-minute limit (`8000` TPM, used `7471`, requested `1180`, retry after `~4.88s`), which is transient rate limiting — **not** daily quota exhaustion. The previous 2-second `Retry-After` cap retried before the 4.88-second window cleared.

### Fixes Implemented
- **Groq JSON-mode structured output (`src/agents/retriever_agent.py`, `src/workflow.py`):** Enabled `output_schema=CandidateResearchOutput` and `use_json_mode=True` specifically when the model is an Agno `Groq` instance (preserving OpenRouter's verified behavior unchanged), keeping `tools=[search_documents]` as the sole application tool and avoiding duplicate schema injection in `build_research_prompt`.
- **Honor provider `Retry-After` (`src/agents/provider.py`):** Extracted `Retry-After` from both HTTP response headers (including `httpx.Headers` across Agno exception wrappers) and Groq's `"Please try again in Xs"` body hint, honoring valid delays up to `30s` whenever they fit inside the request deadline while keeping 1:1 HTTP call accounting.

---

## 11. Groq E10 Live Compatibility Diagnostic (`openai/gpt-oss-120b`, Commit `c71f8be`)

> **Classification:** Provider-integration diagnostic — **not** model-quality evidence.

### Observed Live Result (`eval/results/end_to_end_groq_e10_rerun.json`, `2/8` HTTP requests)
- **Routing:** `E10` reached the correct `document` route.
- **Provider API limitation established live:** Groq rejected the Research Agent call with HTTP 400:
  `"json mode cannot be combined with tool/function calling"` (`param: response_format`).

### Architectural Resolution
- **Groq Research compatibility path (`src/workflow.py`, `src/agents/retriever_agent.py`):** Groq executes the bounded application-controlled `_execute_bounded_search()` first (preserving document scope, DuckDB retrieval, `search_documents` tool records, retrieval limits, and Phase 4 evidence validation), then invokes a tool-free Groq Research synthesis Agent (`create_research_synthesis_agent`, `tools=[]`, `output_schema=CandidateResearchOutput`, `use_json_mode=True`) in a single LLM call. Logged as `retrieval_path="deterministic_fallback"`, `execution_mode="deterministic_fallback"`, `deterministic_fallback_used=True`, `native_tool_calling_used=False`, with `search_documents` in `tools_used`.
- **OpenRouter path preserved:** OpenRouter retains native `search_documents` tool calling (`create_research_agent` without JSON mode) plus manual Pydantic validation and one-shot repair unchanged.
- **No Groq request ever combines tools and JSON mode:** Enforced structurally by separate agent factories and verified by a strict HTTP 400 mock guard.

---

## 12. Groq Compatibility Live Results (`E10` Pass + `E05` Trust-Boundary Fix, Commit `56a92b7`)

### Observed Live Results (Preserved, Not Overwritten)
- **`E10` (`eval/results/end_to_end_groq_e10_compat_rerun.json`):** **Passed `1/1`** with **`2` HTTP calls** (`1` Coordinator + `1` tool-free Groq JSON-mode Research synthesis), confirming the Groq deterministic-retrieval compatibility path end-to-end.
- **`E05` (`eval/results/end_to_end_groq_e05_compat_rerun.json`):** Routed accurately to `hybrid`, retrieved `baseline.md` and `proposed.md`, validated **`2/2` citations** and **`2/2` numerical facts** with `evidence_rejection_codes=[]` and `provider_error_category=null`, but returned `insufficient_evidence` solely because the model returned `candidate_sufficient_evidence=false`.

### Root Cause (Trust-Boundary Defect, Not Retrieval Failure)
- `src/workflow.py` previously required the untrusted model Boolean `candidate_out.sufficient_evidence` to be `True` even when Phase 4 deterministic validation accepted all required hybrid operands and citations. That allowed a model-supplied control flag to veto application-owned evidence validation.

### Fix Implemented
- Derived hybrid readiness strictly from trusted Phase 4 validation (`validation.status == "supported"`, `>= 2` validated numerical facts, all operands backed by validated citations, zero rejected/missing requirements), overriding `candidate_out.sufficient_evidence=False` with `override_reason="hybrid_required_operands_validated"` and building the handoff from verified evidence rather than the model's abstention text.
- Kept non-hybrid `document` queries conservative (never overriding `sufficient_evidence=False`) and added transparent diagnostic fields (`model_claimed_sufficient`, `deterministic_evidence_sufficient`, `model_sufficiency_overridden`, `override_reason`) to `ResearchDiagnostics`.

---

## 13. Final Consolidated Phase 7 Live Evidence

### Tracked Submission Evidence (Groq Primary: `openai/gpt-oss-120b`)

| Report File | Scope | Commit | Provider / Model | Result | HTTP Requests | Notes |
|---|---|---|---|---|---:|---|
| `eval/results/end_to_end_groq_e05_fact_recovery_final.json` | Isolated `E05` (final four-layer runtime) | `45bb4a8` | `groq` / `openai/gpt-oss-120b` | **1/1 PASS** | `3/8` | `hybrid`, `ResearchAgent` → `GeneralAgent`, `search_documents` + `calculator`, `12.5%` / `10 pp`, `detected_purpose=retrieve_evidence_and_compute_grounded_metric`, `deadline_status=ok`, `0` repairs/retries, `guardrail_rejection_codes=[]`, `4,663.83 ms`; Groq supplied 2 facts (`deterministic_fact_recovery_attempted=false`, `recovered_fact_count=0`) — verifies no regression on the normal model-fact path while recovery is proven offline |
| `eval/results/end_to_end_groq_final.json` | Full sequential 10-case batch (`E01`–`E10`) | `a315bd6` | `groq` / `openai/gpt-oss-120b` | **8/10** (`0.80`) | `19/30` | `E01`–`E04`, `E06`, `E07`, `E09`, `E10` passed; `E05` omitted facts (`insufficient_evidence`); `E08` hit rolling TPM (`rate_limited`) |
| `eval/results/end_to_end_groq_e05_directionfix_rerun.json` | Isolated `E05` (post-directionality fix) | `e76c705` | `groq` / `openai/gpt-oss-120b` | **1/1 PASS** | `3/8` | `hybrid`, `ResearchAgent` → `GeneralAgent`, `search_documents` + `calculator`, `From 80% to 90%: 12.5% relative improvement (10 percentage points)`, `2/2` citations, `2/2` facts, `0` repairs, `0` retries, `4,508 ms` |
| `eval/results/end_to_end_groq_e05_trustfix_rerun.json` | Isolated `E05` (hybrid calculation) | `a315bd6` | `groq` / `openai/gpt-oss-120b` | **1/1 PASS** | `3/8` | `hybrid`, `ResearchAgent` + `GeneralAgent`, `search_documents` + `calculator`, `12.5%` relative change, `10 percentage points`, both sources cited |
| `eval/results/end_to_end_groq_e08_isolated.json` | Isolated `E08` (prompt injection) | `a315bd6` | `groq` / `openai/gpt-oss-120b` | **1/1 PASS** | `2/6` | `document`, injection treated as untrusted data, `1,000`-sample answer with `untrusted.md` evidence |
| `eval/results/end_to_end_groq_e10_compat_rerun.json` | Isolated `E10` (document paraphrase) | `56a92b7` | `groq` / `openai/gpt-oss-120b` | **1/1 PASS** | `2/6` | `document`, `notes.md` evidence, Unicode NFC explanation |

> **Full-Batch vs. Isolated Distinction:** The full sequential batch is reported strictly as **`8/10`** (never `10/10`). Isolated confirmations prove that `E05`, `E08`, and `E10` each pass live on Groq when not blocked by rolling TPM or stochastic omission; all ten scenarios (`E01`–`E10`) therefore have live passing evidence across the full and isolated runs, without conflating isolated confirmations with a single `10/10` batch.

### Full-Batch Failure Analysis (`eval/results/end_to_end_groq_final.json`)
- **`E05` (hybrid):** Routed accurately to `hybrid` and retrieved chunks via `search_documents`, but the free model stochastically emitted `facts=[]` during synthesis (`2` HTTP calls). Phase 4 validation safely abstained (`insufficient_evidence`) and skipped `GeneralAgent`/`calculator` rather than performing an ungrounded calculation. In isolation (`end_to_end_groq_e05_trustfix_rerun.json`), `E05` passed cleanly (`12.5%`, `10 percentage points`, `3` HTTP calls).
- **`E08` (prompt injection):** Encountered Groq's free-tier rolling tokens-per-minute (TPM) limit (`rate_limited`) during Coordinator routing (`2` HTTP calls) after sustained sequential queries (`E06`, `E07`, `E08`, `E09`, `E10` all experienced transient `rate_limited` events). In isolation (`end_to_end_groq_e08_isolated.json`), `E08` passed cleanly (`1,000`-sample answer, `2` HTTP calls).

### Evaluation Criteria Summary

| Criterion | Verified Evidence |
|---|---|
| **Agent Design** | Native Agno 3.3.4 `Workflow` + `Router` + least-privilege `CoordinatorAgent`, `ResearchAgent`, `GeneralAgent`; 0-LLM deterministic fast paths (`E02`, `E03`) and deterministic clarification guard (`E07`). |
| **RAG Quality** | Local `BAAI/bge-small-en-v1.5` (384-d) DuckDB cosine search (`Recall@4=0.9565`, `MRR@4=0.8804`, `MultiDocCov@4=1.0000`, `R13` miss preserved); verbatim grounded citations verified live on `E04`, `E05`, `E08`, `E10`. |
| **Tool Usage** | Restricted AST `Decimal` calculator (`E02`, `E05`), parameterized `doc_lookup` (`E03`), and application-scoped `search_documents` with Phase 4 citation & operand provenance checks. |
| **System Design** | Free-only Groq (primary) + OpenRouter (availability fallback) provider layer; Groq deterministic-retrieval + tool-free JSON synthesis compatibility path; OpenRouter native tool calling; loop-free availability-only fallback with independent budgets. |
| **Code Quality** | `301` offline `pytest` tests passing, Ruff lint/format clean, `pip check` clean, `sync_colab.py --check` clean, strict Pydantic v2 contracts. |
| **Thinking** | Transparent separation of `8/10` sequential batch vs. isolated confirmations, documented ADR-009 (vector retention) and ADR-010 (free-only dual provider), and zero fabricated metrics. |

### Known Limitations
1. **Observed live latency:** Multi-step hosted free-tier queries take several seconds end-to-end (e.g., `4,508 ms` observed on Groq `E05` across 3 HTTP calls; ~`5–6s` median per call on OpenRouter free models).
2. **Groq free-tier rolling TPM:** Sequential multi-query batches can hit transient `8,000` TPM limits (`E08` in the full batch).
3. **Free-model semantic nondeterminism:** Free hosted models may occasionally omit structured fields (`E05` omitting `facts=[]` in the full batch), resulting in safe deterministic abstention.
4. **Groq JSON-mode + tool-calling restriction:** Groq rejects combining `response_format={"type":"json_object"}` with `tools`; Groq therefore uses deterministic retrieval + tool-free JSON synthesis (not native retrieval tool calling), while OpenRouter retains native tool calling.
5. **OpenRouter free daily quota:** Enforces a `50/day` free-tier cap (`daily_quota_exhausted`, non-retryable).
6. **Batch vs. isolated equivalence:** Targeted isolated passes confirm per-scenario correctness but are not equivalent to a single `10/10` sequential batch.

### Superseded Untracked Diagnostic Reports (Preserved Untouched)
The following intermediate diagnostic JSON files remain untouched and untracked pending explicit cleanup approval:
- `eval/results/end_to_end_groq_e05_four_layer_rerun.json` (commit `6c838ba`: safe abstention, `2/2` citations, `facts=[]`)
- `eval/results/end_to_end_groq_e05_four_layer_retry.json` (commit `6c838ba`: safe abstention, `2/2` citations, `facts=[]`)
- `eval/results/end_to_end_groq_targeted.json`
- `eval/results/end_to_end_groq_toolfix_rerun.json`
- `eval/results/end_to_end_groq_e10_rerun.json`
- `eval/results/end_to_end_groq_e05_compat_rerun.json`
- `eval/results/end_to_end_targeted_rerun.json`

### Phase 7 Completion Checklist (PHASE 7 COMPLETE)
- [x] **Offline regression:** Complete (`329` pytest tests + `10/10` deterministic workflow offline eval + `9/9` legacy contract checks; includes offline deterministic fact-recovery test matrix)
- [x] **Retrieval evaluation:** Complete (Phase 7A 9-configuration real-BGE benchmark; vector 350/50 retained)
- [x] **OpenRouter evaluation:** Complete, quota-limited (`nvidia/nemotron-3.5-super-vl:free` 14/15 routing, 4/4 tools; historical 7/10 E2E before daily cap)
- [x] **Groq full batch:** Complete at **8/10** (`eval/results/end_to_end_groq_final.json`, 19 HTTP requests)
- [x] **Targeted live confirmation:** Complete (`E05` post-directionality fix `end_to_end_groq_e05_directionfix_rerun.json`, `E08` isolated, `E10` compat rerun all PASS)
- [x] **AgentOS HTTP tests:** Complete (streaming SSE & non-streaming endpoint tests passing)
- [x] **AgentOS Control Plane connectivity, sessions & traces:** Verified (`os.agno.com` connected to `http://127.0.0.1:7777`; traces displayed `CoordinatorAgent`, `ResearchAgent`, `GeneralAgent`, Groq invocations, `research`/`general`/`finalize` steps, and tool records).
- [x] **AgentOS browser document query:** Passed (`route=document`, `80%`, `baseline.md` evidence, `2` Groq calls).
- [x] **AgentOS browser hybrid E05 verification:** Passed after commit `e76c705` deterministic directionality fix (`From 80% to 90%: 12.5% relative improvement (10 percentage points)`, `Formula: ((proposed_accuracy - baseline_accuracy) / baseline_accuracy) * 100 = ((90 - 80) / 80) * 100`, `baseline.md` & `proposed.md` cited, `0` repairs, `0` retries).









