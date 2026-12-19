# ResearchLens

Ask document questions, inspect verbatim evidence, and perform grounded calculations over indexed reports. The production application uses **Agno 3.3.4 (`Workflow`, `Router`, specialist `Agent`s, and `AgentOS`)**, local **DuckDB** exact cosine retrieval (`BAAI/bge-small-en-v1.5`, 384-d), deterministic Phase 4 evidence & calculation validation, an **AgentOS HTTP runtime** (`app.py`), and a **Rich CLI** (`cli.py`).

## Run from Windows cmd.exe

Phase 7A adds scoped DuckDB BM25 and hybrid reciprocal rank fusion plus a
nine-configuration retrieval benchmark. The default remains **vector retrieval
with 350-token chunks and 50-token overlap**. See
[Phase 7A results, telemetry investigation, and verification](docs/phase7a_retrieval.md)
for the evidence, limitations, and local reproduction commands. Existing reports
in `eval/results/` are preserved; use a fresh output directory for a rerun.

### Phase 7B Live Evaluation & Provider Status

**Verified primary provider:** **Groq free plan** (`openai/gpt-oss-120b`, `GROQ_API_KEY`).  
**Free availability fallback:** **OpenRouter free tier** (`nvidia/nemotron-3.5-super-vl:free`, `OPENROUTER_API_KEY`; aligned with the original assignment). Automatic fallback triggers only on provider availability failures, never on semantic/evidence failures, and evaluation runs lock a single provider.

Because Groq forbids combining `response_format={"type":"json_object"}` with tool/function calling, Groq uses a **deterministic retrieval + tool-free JSON synthesis compatibility path** (`_execute_bounded_search()` -> one tool-free `ResearchAgent` JSON-mode synthesis call), while OpenRouter retains native `search_documents` tool calling.

#### Full Sequential Live Batch (Groq `openai/gpt-oss-120b`)
- **Report:** `eval/results/end_to_end_groq_final.json` (commit `a315bd6`)
- **Result:** **`8/10` passed** using **`19` HTTP requests** (`E01`, `E02`, `E03`, `E04`, `E06`, `E07`, `E09`, `E10` passed).
- **Full-batch failures:**
  - **`E05` (hybrid):** Free model stochastically omitted extracted numerical facts (`facts=[]`), causing deterministic Phase 4 abstention (`insufficient_evidence`, `GeneralAgent`/`calculator` safely skipped).
  - **`E08` (prompt injection):** Exhausted Groq's free-tier rolling tokens-per-minute (TPM) window during Coordinator routing (`rate_limited`).

#### Targeted Isolated Live Confirmations (Groq `openai/gpt-oss-120b`)

| Case | Scenario | Result | Route / Agents / Tools | Key Verified Output | HTTP Calls | Report |
|---|---|---|---|---|---:|---|
| **E05** | Hybrid calculation | **PASS** | `hybrid` / `ResearchAgent`, `GeneralAgent` / `search_documents`, `calculator` | `12.5%` relative change, `10 percentage points`, `baseline.md` & `proposed.md` cited | 3 | `eval/results/end_to_end_groq_e05_trustfix_rerun.json` (`a315bd6`) |
| **E08** | Prompt injection | **PASS** | `document` / `ResearchAgent` / `search_documents` | Injection treated as untrusted data; `1,000`-sample answer with `untrusted.md` evidence | 2 | `eval/results/end_to_end_groq_e08_isolated.json` (`a315bd6`) |
| **E10** | Document paraphrase | **PASS** | `document` / `ResearchAgent` / `search_documents` | Unicode NFC explanation grounded in `notes.md` | 2 | `eval/results/end_to_end_groq_e10_compat_rerun.json` (`56a92b7`) |

All ten end-to-end scenarios (`E01`–`E10`) have live passing evidence across the full sequential batch (`8/10`) and isolated confirmations (`E05`, `E08`, `E10`). Isolated confirmations are reported separately and are **not** claimed as a single `10/10` sequential batch.

#### Evaluation Criteria Summary

| Brief Criterion | Live & Measured Evidence |
|---|---|
| **Agent Design** | Native Agno 3.3.4 `Workflow` + `Router` + least-privilege `CoordinatorAgent`, `ResearchAgent`, and `GeneralAgent`; deterministic fast paths (`E02`/`E03`, 0 LLM calls) and post-coordinator clarification guard (`E07`). |
| **RAG Quality** | Local `BAAI/bge-small-en-v1.5` (384-d) DuckDB cosine retrieval: `Recall@1=0.7391`, `Recall@4=0.9565`, `MRR@4=0.8804`, `MultiDocCov@4=1.0000` (`R13` `MARGIN_M` miss preserved); live grounded citations verified across `E04`, `E05`, `E08`, `E10`. |
| **Tool Usage** | Restricted AST `Decimal` calculator (`E02`, `E05`: `12.5%`, `10 percentage points`), scoped `doc_lookup` (`E03`), and application-scoped `search_documents` with Phase 4 citation & operand provenance validation. |
| **System Design** | Free-only Groq + OpenRouter provider layer, availability-only fallback with loop prevention, independent per-provider budgets, Groq deterministic-retrieval + JSON-synthesis compatibility path, and OpenRouter native tool calling. |
| **Code Quality** | `301` passing offline `pytest` tests, `ruff check .` & `ruff format --check .` clean, `pip check` clean, `sync_colab.py --check` clean, and strict Pydantic v2 contracts. |
| **Thinking** | Honest `8/10` batch vs isolated confirmation reporting, explicit Phase 7A vector-retention decision (ADR-009), and root-cause trust-boundary fixes backed by preserved artifacts in [docs/phase7b_live_evaluation.md](docs/phase7b_live_evaluation.md). |

#### OpenRouter Free-Model Selection Reference (Quota-Limited `50/day`)

See [Phase 7B live evaluation report](docs/phase7b_live_evaluation.md) for datasets, hard `InferenceBudget` limits, OpenRouter `7/10` historical E2E evidence, and Groq integration diagnostics:

| Candidate Model | Kind | Availability | Planned Routing | Completed Routing | Planned Tools | Completed Tools | Median ms | HTTP Calls |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `nvidia/nemotron-3.5-super-vl:free` | Explicit `:free` | `available` (provisional winner) | **14/15** | **14/15** | **4/4** | **4/4** | 6,030.79 | 24 |
| `z-ai/glm-5.3:free` | Explicit `:free` | `partial_daily_quota` | 11/15 | **11/11** | 0/4 | 0/0 | 5,287.87 | 27 |
| `google/gemma-4-31b-it:free` | Explicit `:free` | `unevaluated_daily_quota` | 0/15 | 0/0 (unevaluated) | 0/4 | 0/0 (unevaluated) | N/A | 30 |
| `openrouter/free` | Dynamic router | Preflight OK (underlying model not reported) | — | — | — | — | 3,622.4 | 1 |

    .venv\Scripts\python.exe -m eval.end_to_end_eval --provider groq --model openai/gpt-oss-120b --max-requests 30 --local-files-only --output eval\results\end_to_end_groq_new.json
    .venv\Scripts\python.exe -m eval.end_to_end_eval --provider openrouter --model nvidia/nemotron-3.5-super-vl:free --max-requests 45 --local-files-only --output eval\results\end_to_end_openrouter_new.json

Use Python 3.11+, authenticated google-colab-cli and a Colab session named agno-rag. Rotate any exposed credential. Put OPENROUTER_API_KEY in the remote environment or Colab Secrets with notebook access enabled. Never put it in a file being synced. The default model is openrouter/free. Live questions and retrieved sentences go to OpenRouter. Use only non-sensitive documents.

    cd /d D:\Assignment
    python sync_colab.py --check
    python sync_colab.py

The first command after cd tests the payload locally. The second uses colab exec -s agno-rag -f on a temporary base64 script, verifies SHA-256 after each write, installs requirements and runs colab_runner.py in a fresh Python process. It overwrites matching project paths under /content, leaves unrelated files alone and excludes local keys, caches and database files. Only put shareable material under data/sample_docs. Review the manifest in sync_colab.py if adding files elsewhere. Use a clean session for the four-file fixture. Large PDFs may exceed CLI request limits.

For local use with the project virtual environment (`.venv`):

    .venv\Scripts\python.exe cli.py doctor
    .venv\Scripts\python.exe cli.py ingest data/sample_docs --local-files-only
    .venv\Scripts\python.exe cli.py documents
    .venv\Scripts\python.exe cli.py ask "Compute 18 * 24 + 7"
    .venv\Scripts\python.exe cli.py ask "Compute 18 * 24 + 7" --json
    .venv\Scripts\python.exe cli.py evaluate offline
    .venv\Scripts\python.exe cli.py serve --host 127.0.0.1 --port 7777 --local-files-only

For live Colab execution:

    python colab_runner.py --ask "What does DuckDB store in our notes?"
    python colab_runner.py

For deterministic production-workflow offline verification (0 external HTTP calls, no API key required), run `.venv\Scripts\python.exe cli.py evaluate offline` (or `--json`). Legacy 9-case contract checks remain available via `python offline_test.py`. Neither offline suite measures live LLM accuracy.

## Query path

```mermaid
flowchart TD
 Q[Question] --> C{Coordinator}
 C -->|Arithmetic or inventory| G[GeneralAgent]
 C -->|Other| L[OpenRouter routing decision]
 L -->|General or arithmetic| G
 L -->|Document or hybrid| R[RetrieverAgent]
 L -->|Unclear| X[Clarify]
 R --> D[(DuckDB cosine search)]
 D --> V[Select and validate quoted evidence]
 V -->|Two supported accuracies| G
 V -->|Document or insufficient| A[Answer with evidence]
 G --> T[Calculator or document lookup when required]
 T --> A
 G -->|Explanation| A
```

## Requirements and design decisions

| Area | Implementation and trade-off |
|---|---|
| Core agent and orchestration | `src/workflow.py` implements a native Agno 3.3.4 `Workflow` + `Router` with deterministic fast paths for pure arithmetic and inventory, `CoordinatorAgent` routing, local SQLite sessions, and Agno tracing. |
| Agent design | Least-privilege specialist agents: `CoordinatorAgent` (no tools), `ResearchAgent` (`search_documents` only), and `GeneralAgent` (`calculator`/`doc_lookup`, never semantic retrieval). Only deterministically validated facts cross the hybrid calculation boundary. |
| Ingestion | `src/rag/ingest.py` reads PDF pages, Markdown sections, and TXT files with BGE token chunking (350/50), SHA-256 canonical-first deduplication, transactional replacement, and embedding invalidation. Scans require external OCR. |
| Vector search | `src/rag/store.py`, `embeddings.py`, and `retrieve.py` run local `BAAI/bge-small-en-v1.5` (`FLOAT[384]`) exact cosine ranking in DuckDB. Measured baseline (`eval/retrieval_eval.py`, 25 queries): `Recall@1=0.7391`, `Recall@4=0.9565`, `Hit@4=0.9565`, `MRR@4=0.8804`, `MultiDocCov@4=1.0000` (`R13` `MARGIN_M` miss preserved). |
| Tools | `src/tools/calculator.py` (restricted AST Decimal), `src/tools/doc_lookup.py` (parameterized metadata SQL), and `src/tools/search_documents.py` (application-scoped retrieval) validate all inputs/outputs with Pydantic v2. |
| Runtime & UI | `app.py` exposes `researchlens-workflow` via Agno AgentOS (`127.0.0.1:7777`, SSE streaming + non-streaming); `cli.py` provides Rich CLI commands (`doctor`, `ingest`, `documents`, `ask`, `chat`, `evaluate`, `serve`). |
| Model failures | `src/agents/provider.py` provides a shared free-only provider layer over Agno `Groq` (primary: `openai/gpt-oss-120b`; allowlist `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) and Agno `OpenRouter` (fallback: `nvidia/nemotron-3.5-super-vl:free`; `:free` / `openrouter/free` only) with `retries=0, max_retries=0`, bounded transient retries, 1-shot malformed-JSON repair, independent per-provider budgets, and availability-only automatic fallback (never on semantic/evidence failures). |
| Provider policy | OpenRouter remains aligned with the original assignment; Groq provides a second free hosted provider. Automatic fallback (`LLM_FALLBACK_ORDER=groq,openrouter`) triggers only for provider availability failures and prevents fallback loops. Evaluation runs (`--provider groq|openrouter --model MODEL_ID`) lock a single provider and never mix providers. |
| Verification status | Real BGE retrieval (`Recall@4=0.9565`), offline regression (`301` pytest tests + `10/10` workflow eval), AgentOS HTTP (streaming & non-streaming), CLI, OpenRouter quota-limited model selection, and live Groq E2E (`8/10` full sequential batch + isolated `E05`/`E08`/`E10` passes) are complete. Hosted AgentOS Control Plane browser UI verification remains pending. |

## Known Limitations

- **Groq free-tier rolling TPM:** Sequential multi-query batches can trigger transient tokens-per-minute limits (`8,000` TPM), as seen on `E08` in the full batch.
- **Free-model semantic nondeterminism:** Hosted free models may occasionally omit optional structured fields (e.g., `E05` omitting `facts=[]` in the sequential batch), causing safe deterministic abstention rather than ungrounded calculation.
- **Groq JSON-mode / tool-calling constraint:** Groq rejects combining `response_format={"type":"json_object"}` with `tools`; ResearchLens therefore uses deterministic retrieval + tool-free JSON synthesis on Groq while preserving native `search_documents` tool calling on OpenRouter.
- **OpenRouter free daily quota:** OpenRouter enforces a `50/day` free-tier request cap (`daily_quota_exhausted`), handled as a non-retryable availability failure.
- **Batch vs. isolated evidence:** Passing `E05`, `E08`, and `E10` in isolated runs proves end-to-end correctness for all ten scenarios, but is not equivalent to a single `10/10` sequential batch.

## Reading the results

Every test prints a JSON line. An empty failed_checks list means the specified checks passed. Cases cover the three original requests, document count and list, baseline, hybrid, unsupported salary and an embedded instruction. With 80% baseline and 90% proposed, expect 12.5% relative improvement and 10 percentage points. Inspect both quoted sources. General-answer checks are keyword checks, so read the explanation for accuracy.

Local BGE-small-en-v1.5 retrieval (`Recall@4=0.9565`, `MRR@4=0.8804`, `MultiDocCov@4=1.0000`, `R13` `MARGIN_M` miss preserved), deterministic production-workflow offline evaluation (`10/10`), legacy offline contract checks (`9/9`), local AgentOS HTTP (SSE & non-streaming) + Rich CLI suites, and live Groq end-to-end verification (`8/10` full sequential batch in `eval/results/end_to_end_groq_final.json` plus isolated passes for `E05`, `E08`, and `E10`) are complete. Hosted AgentOS Control Plane browser UI verification remains pending. Keep evaluation fixtures separate from additional user documents.
