# ResearchLens

Ask document questions, inspect verbatim evidence, and perform grounded calculations over indexed reports. The production application uses **Agno 3.3.4 (`Workflow`, `Router`, specialist `Agent`s, and `AgentOS`)**, local **DuckDB** exact cosine retrieval (`BAAI/bge-small-en-v1.5`, 384-d), deterministic Phase 4 evidence & calculation validation, an **AgentOS HTTP runtime** (`app.py`), and a **Rich CLI** (`cli.py`).

## Run from Windows cmd.exe

Phase 7A adds scoped DuckDB BM25 and hybrid reciprocal rank fusion plus a
nine-configuration retrieval benchmark. The default remains **vector retrieval
with 350-token chunks and 50-token overlap**. See
[Phase 7A results, telemetry investigation, and verification](docs/phase7a_retrieval.md)
for the evidence, limitations, and local reproduction commands. Existing reports
in `eval/results/` are preserved; use a fresh output directory for a rerun.

### Phase 7B Free-Model Selection Status

See [Phase 7B live evaluation report](docs/phase7b_live_evaluation.md) for datasets, hard `InferenceBudget` limits, live results, daily quota blocker (`50/day` free tier), mock HTTP failure verification, and pending browser verification. Live runs read `OPENROUTER_API_KEY` from the environment or `.env`:

| Candidate Model | Kind | Availability | Planned Routing | Completed Routing | Planned Tools | Completed Tools | Median ms | HTTP Calls |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `nvidia/nemotron-3.5-super-vl:free` | Explicit `:free` | `available` (provisional winner) | **14/15** | **14/15** | **4/4** | **4/4** | 6,030.79 | 24 |
| `z-ai/glm-5.3:free` | Explicit `:free` | `partial_daily_quota` | 11/15 | **11/11** | 0/4 | 0/0 | 5,287.87 | 27 |
| `google/gemma-4-31b-it:free` | Explicit `:free` | `unevaluated_daily_quota` | 0/15 | 0/0 (unevaluated) | 0/4 | 0/0 (unevaluated) | N/A | 30 |
| `openrouter/free` | Dynamic router | Preflight OK (underlying model not reported) | — | — | — | — | 3,622.4 | 1 |

    .venv\Scripts\python.exe -m eval.end_to_end_eval --model nvidia/nemotron-3.5-super-vl:free --max-requests 45 --local-files-only --output eval\results\end_to_end_live_rerun.json
    .venv\Scripts\python.exe -m eval.model_selection_eval --candidates nvidia/nemotron-3.5-super-vl:free z-ai/glm-5.3:free google/gemma-4-31b-it:free --max-requests 90 --per-candidate-cap 30 --local-files-only --output eval\results\model_selection.json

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
| Verification status | Real BGE retrieval, deterministic production-workflow offline evaluation (10/10), AgentOS HTTP (streaming & non-streaming), free-only Groq+OpenRouter provider/fallback mock tests, and CLI tests are verified locally. Live Groq/OpenRouter reruns and hosted Control Plane browser UI verification remain pending. |

## Reading the results

Every test prints a JSON line. An empty failed_checks list means the specified checks passed. Cases cover the three original requests, document count and list, baseline, hybrid, unsupported salary and an embedded instruction. With 80% baseline and 90% proposed, expect 12.5% relative improvement and 10 percentage points. Inspect both quoted sources. General-answer checks are keyword checks, so read the explanation for accuracy. Require LIVE 9 / 9 passed and VERIFIED_ALL_QUERIES from the sync command.

Local BGE-small-en-v1.5 retrieval (`Recall@4=0.9565`, `MRR@4=0.8804`, `MultiDocCov@4=1.0000`, `R13` `MARGIN_M` miss preserved), deterministic production-workflow offline evaluation (`10/10`), legacy offline contract checks (`9/9`), and local AgentOS HTTP (SSE & non-streaming) + Rich CLI suites are verified. Live OpenRouter inference and hosted AgentOS Control Plane browser UI verification remain pending. Keep evaluation fixtures separate from additional user documents.
