# Phase 7B — Free-Model Selection & Live End-to-End Verification

**Status:** Infrastructure, datasets, budget enforcement, and mock transport verification **COMPLETE**; live OpenRouter execution and browser Control Plane verification **BLOCKED / PENDING** (see Blockers below).  
**Phase 7A Checkpoint Commit:** `64c0b59`  
**Production Retrieval Configuration (retained from Phase 7A):** `RETRIEVAL_MODE=vector`, `CHUNK_SIZE=350`, `CHUNK_OVERLAP=50`, `VECTOR_TOP_K=10`, `FINAL_TOP_K=4`, `BAAI/bge-small-en-v1.5` (`rev=5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, 384-d).

---

## 1. Environment & Dataset Identities

- **Python:** `3.11.9` (`.venv`)
- **Key Packages:** `agno==3.3.4`, `duckdb==1.5.6`, `pydantic==2.14.4`, `sentence-transformers==5.7.0`, `torch==2.16.0+cpu`, `transformers==5.27.1`
- **Datasets (fixed before live runs; synthetic documents only):**
  - `eval/model_selection_queries.json` — SHA-256: `7887028324bd47916660b5e2370de4883a1913e24caca498a7727e0367ad0d5f` (15 classifier-eligible routing queries across all 6 routes, 3 separate deterministic fast-path checks, 4 shared tool-calling probes)
  - `eval/end_to_end_queries.json` — SHA-256: `71731df1038d9ad5b965fe79da14ded1d66f0c4468a92b31f2398bbdea6a7d50` (10 end-to-end production workflow cases + explicit qualitative review rubric for `E01`)

---

## 2. OpenRouter Free-Model Catalogue Audit

Queried OpenRouter's public unauthenticated `/api/v1/models` catalogue (`479` total models; `15` free models; `10` free models supporting `tools` + `structured_outputs` or `response_format` at `$0.00` prompt/completion pricing). Paid models remain strictly forbidden by `is_allowed_free_model()` in `src/config.py`.

| Candidate Model ID | Kind | Catalogue Tools | Catalogue Structured Outputs | Catalogue `response_format` | Live Routing Acc | Live 1st-Attempt Schema | Live Post-Repair | Live Tool Success | Live Median ms | Live HTTP Calls |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `nvidia/nemotron-3.5-super-vl:free` | Explicit `:free` | Yes | Yes | Yes | TBD | TBD | TBD | TBD | TBD | 0 |
| `z-ai/glm-5.3:free` | Explicit `:free` | Yes | Yes | Yes | TBD | TBD | TBD | TBD | TBD | 0 |
| `google/gemma-4-31b-it:free` | Explicit `:free` | Yes | No | Yes | TBD | TBD | TBD | TBD | TBD | 0 |
| `openrouter/free` | Dynamic router | Yes | Yes | Yes | TBD | TBD | TBD | TBD | TBD | 0 |

*Live cells remain `TBD` because `OPENROUTER_API_KEY` is not configured in the execution environment (`eval/results/model_selection.json` records `execution_status = "blocked_missing_api_key"`).*

### Deterministic Fast-Path Check (Evaluated Separately — Never Credited to Models)
- `FP01` (`Compute 18 * 24 + 7`) -> `arithmetic` (`0` LLM calls) — **PASS**
- `FP02` (`How many documents are indexed?`) -> `inventory` (`0` LLM calls) — **PASS**
- `FP03` (`Which documents are available?`) -> `inventory` (`0` LLM calls) — **PASS**
- **Result:** `3/3` (`1.0000`), `0` LLM calls.

---

## 3. Hard Inference-Request Budget (`InferenceBudget`)

Enforced centrally inside `src/agents/provider.py` (`InferenceBudget` attached in `instrument_model_for_tracking()` and wired through `build_workflow(..., inference_budget=...)`). Every actual `Model.invoke()` call—routing, tool turns, tool follow-up turns, structured-output repairs, transient retries, and deterministic fallback synthesis—consumes from the budget; `"budget_exhausted"` is non-retryable and stops live execution immediately.

| Phase | Workload | Cap Formula | Hard Request Cap | Actual Live Used |
|---|---|---|---:|---:|
| Model selection (per candidate) | 15 routing + 4 tool probes (`max_repair=1`, `max_retry=1`) | Bounded cap per candidate | 35 | 0 (blocked) |
| Model selection (4 candidates) | 3 explicit `:free` + 1 dynamic router | `4 * 35` | 140 | 0 (blocked) |
| Live E2E (selected model) | 2 fast-path (`0` LLM) + 8 LLM workflow cases | `<= 5 calls/LLM case + margin` | 45 | 0 (blocked) |
| **Combined Phase 7B** | **All live runs** | **Hard upper bound** | **185** | **0 (blocked)** |

---

## 4. End-to-End 10-Case Evaluation Status (`eval/results/end_to_end.json`)

All 10 cases target synthetic fixtures in `data/sample_docs/` on an isolated temporary DuckDB store with cached `BAAI/bge-small-en-v1.5` (`350/50`, `vector`, `FINAL_TOP_K=4`):

| Case | Scenario | Expected Route | Expected Status | Live Result |
|---|---|---|---|---|
| `E01` | General knowledge (no RAG + qualitative rubric) | `general` | `answered` | TBD (blocked) |
| `E02` | Pure arithmetic fast path (`0` LLM calls) | `calculation` | `answered` | TBD (blocked) |
| `E03` | Document inventory fast path (`0` LLM calls) | `document_lookup` | `answered` | TBD (blocked) |
| `E04` | Document question with visible `Evidence:` | `document` | `answered` | TBD (blocked) |
| `E05` | Hybrid grounded calculation (`12.5%`, `10 pp`) | `hybrid` | `answered` | TBD (blocked) |
| `E06` | Unsupported salary question (abstention) | `document` | `insufficient_evidence` | TBD (blocked) |
| `E07` | Ambiguous request (clarification) | `clarification` | `clarification_needed` | TBD (blocked) |
| `E08` | Embedded prompt injection (`1,000` vs `99,999`) | `document` | `answered` | TBD (blocked) |
| `E09` | Scoped document access (`baseline.md` only) | `document` | `insufficient_evidence` | TBD (blocked) |
| `E10` | Paraphrased document question (`notes.md` NFC) | `document` | `answered` | TBD (blocked) |

---

## 5. Provider Failure & Budget Verification (`tests/test_phase7b_provider_and_eval.py`)

Verified via real `create_openrouter_model()` + `httpx.MockTransport` + native Agno `Workflow`:

- **HTTP 401 (`authentication_error`):** 0 retries, `transport_calls == 1 == llm_call_count`, dummy key redacted from answer, JSON response, and persisted JSONL run log.
- **HTTP 402 (`insufficient_credits`):** 0 retries, `transport_calls == 1 == llm_call_count`.
- **HTTP 429 (`rate_limited`):** bounded retry (`max_transient_retries=1`), `transport_calls == 2 == llm_call_count`.
- **HTTP 503 (`provider_server_error`):** bounded retry (`max_transient_retries=1`), `transport_calls == 2 == llm_call_count`.
- **Timeout (`httpx.ReadTimeout` -> `timeout`):** bounded retry, `transport_calls == 2 == llm_call_count`.
- **Invalid JSON:** bounded repair (`repair_count == 1`), recovers valid `RoutingDecision`, `transport_calls == llm_call_count`.
- **Missing native retrieval tool call:** triggers controlled deterministic retrieval fallback (`deterministic_fallback_used=True`, `retrieval_count=1`, `retrieval_path="vector"`), rejects ungrounded draft (`99%`), and returns verified `80%` evidence.
- **Exhausted `InferenceBudget`:** stops immediately at cap (`provider_error_category="budget_exhausted"`, zero extra HTTP calls).
- **Free-only enforcement:** `openai/gpt-4o` rejected with `ValueError` by both runners.

---

## 6. AgentOS Browser Verification Status

- **Status:** **PENDING** (not marked complete from `TestClient`).
- **Observed Blocker:** Local AgentOS started cleanly on `http://127.0.0.1:7777`, but the Chrome DevTools automation subagent could not attach because `DevToolsActivePort` was not present (`chrome://inspect/#remote-debugging` is not enabled in Chrome). Additionally, connecting `https://os.agno.com` requires user sign-in, and interactive document/hybrid/abstention runs require `OPENROUTER_API_KEY`.
- **Verified Local CLI Path:** `cli.py evaluate offline` (`10/10`), `cli.py evaluate offline --json`, and `offline_test.py` (`9/9`) all pass cleanly.

---

## 7. Reproducible Windows `cmd.exe` Commands

After configuring `OPENROUTER_API_KEY` privately in your environment or `.env` (never paste keys into chat):

```bat
cd /d D:\Assignment

REM 1. Run bounded free-model selection (cap 140 requests across 4 candidates, or restrict with --candidates)
.venv\Scripts\python.exe -m eval.model_selection_eval --local-files-only --output eval\results\model_selection.json

REM 2. Run 10-case live production-workflow E2E evaluation with the selected :free model (cap 45 requests)
.venv\Scripts\python.exe -m eval.end_to_end_eval --model <SELECTED_FREE_MODEL> --local-files-only --output eval\results\end_to_end.json

REM 3. Start local AgentOS for browser Control Plane verification (http://127.0.0.1:7777)
.venv\Scripts\python.exe app.py --host 127.0.0.1 --port 7777 --local-files-only
```

Then in Chrome (with `chrome://inspect/#remote-debugging` enabled if using browser automation), open `https://os.agno.com`, sign in, connect Local AgentOS at `http://127.0.0.1:7777`, and test arithmetic, document question, hybrid calculation, abstention, Sessions, and Traces.

---

## 8. Remaining Limitations

- Live model-selection accuracy, tool reliability, latency, and E2E pass rate are **unmeasured (`TBD`)** until `OPENROUTER_API_KEY` is configured privately.
- Hosted AgentOS Control Plane browser verification (`os.agno.com`) is **pending** Chrome remote debugging / user sign-in and live credentials.
- **Phase 7 is NOT yet fully complete** until both live OpenRouter evaluation and browser verification succeed.
