# Phase 1 Repository Audit — ResearchLens

**Repository:** `D:\Assignment`  
**Audit Date:** 2026-12-19  
**Baseline Checkpoint Commit:** `2c3f194` (`chore: checkpoint pre-phase1 baseline repository state`)  
**Scope:** Complete inspection of all pre-existing source, test, evaluation, data, sync, and documentation files before Phase 1 foundation changes. No live LLM calls were executed and no credentials or secret values are included in this report.

---

## 1. Current Implementation Status

The pre-existing repository (`2c3f194`) is a compact Phase 0 prototype ("ResearchLens") implemented in pure Python (~350 LOC across `src/`).

### Existing Working Functionality (Preserved)
- **AST-based safe calculator** (`src/tools/calculator.py:1-35`): Evaluates basic arithmetic (`+`, `-`, `*`, `/`, `**`, unary `+/-`) via `ast.parse(..., mode="eval")` without `eval()` or `exec()`, rejects function calls, attribute access, booleans, non-finite numbers, exponents `> 12`, and magnitudes `> 1e15`.
- **Parameterized document metadata lookup** (`src/tools/doc_lookup.py:1-16`): Uses fixed read-only SQL (`SELECT filename FROM documents ORDER BY filename`) with Pydantic input/output models (`Lookup`, `Inventory`).
- **DuckDB vector storage & ingestion plumbing** (`src/rag/store.py:1-39`, `src/rag/ingest.py:1-55`): Creates `documents` and `chunks` tables with `FLOAT[384]` vectors, computes SHA-256 document digests, loads `.md`, `.txt`, and `.pdf` (via `pypdf`), and ranks chunks with `array_cosine_similarity`.
- **Offline fixture test harness** (`offline_test.py:1-29`, `colab_runner.py:10-66`): Validates deterministic calculator rejections and runs all 9 queries in `eval/queries.json` against in-memory DuckDB with scripted replies.
- **Google Colab sync mechanism** (`sync_colab.py:1-81`): Packages whitelisted repository files via base64 encoding + SHA-256 verification into a temporary payload executed via `colab exec -s agno-rag --timeout 900 -f <script>`, redacts `OPENROUTER_API_KEY` from stdout, and blocks accidental packaging of `sk-or-v1-*` tokens.

### Missing Mandatory Requirements
1. **Agno Framework & Native Orchestration**: No `agno` dependency, `Agent`, `Workflow`, `Router`, `Step`, `StepInput`, `StepOutput`, or `OpenRouter` model integration.
2. **Agno AgentOS Control Plane & Rich CLI**: Neither AgentOS nor a Rich CLI exists (`colab_runner.py` only offers a minimal `argparse --ask` JSON dump).
3. **Operational Storage & Tracing**: No `SqliteDb` session persistence or OpenTelemetry/Agno tracing (`src/telemetry/` is an empty directory).
4. **Centralized Validated Configuration**: `src/config.py` has 3 unvalidated module globals; parameters are hardcoded across modules.
5. **Shared Pydantic Contracts**: No `src/schemas.py`; ad-hoc models are scattered across 5 modules and core inter-component payloads are raw `dict`s.
6. **Reproducible Project Packaging & Automated Test Suite**: No `pyproject.toml`, `.env.example`, `tests/` pytest suite, or Ruff lint configuration.

---

## 2. Detailed Audit Findings

Findings are classified as:
- **P0 — Critical**: Blocks mandatory case-study requirements, security, or architectural soundness.
- **P1 — Important**: Causes brittleness, data integrity bugs, or major gaps in testing/compatibility.
- **P2 — Improvement**: Code hygiene, error handling polish, or documentation completeness.

### P0 — Critical Findings

#### [P0-1] Absence of Agno Orchestration, AgentOS, and Tracing
- **File(s):** `src/client.py:1-30`, `src/agents/coordinator.py:13-65`, `src/agents/general_agent.py:10-28`, `src/agents/retriever_agent.py:20-41`, `README.md:3`
- **Problem:** Orchestration relies on a custom `urllib.request` client (`Client.ask`) and a hand-coded `if/elif` dispatch loop in `Coordinator.ask()`. No Agno `Workflow`, `Router`, `Step`, `AgentOS`, `SqliteDb`, or tracing exists.
- **Impact:** Directly fails mandatory requirements for native Agno orchestration, AgentOS Control Plane UI, session persistence, and execution tracing.
- **Recommended Correction:** Verify native Agno APIs in Phase 1 (Task F), then migrate specialists, routing workflow, SQLite persistence, OpenTelemetry tracing, and AgentOS in Phases 2–4.
- **Planned Phase:** Phase 1 (PoC verification) -> Phases 2–4 (full migration).

#### [P0-2] Artificial Agent Separation and Leaked Orchestration Responsibilities
- **File(s):** `src/agents/coordinator.py:40-56`, `src/agents/general_agent.py:14-28`, `src/agents/retriever_agent.py:20-53`
- **Problem:** `Coordinator.ask()` directly invokes `accuracy_facts(chunks)` (line 44), joins retrieved quotes into final answers (line 52), and formats `\nEvidence:` blocks (lines 53–56). `GeneralAgent` has no real agent reasoning/tool-selection capability—`run()` is a hardcoded `if/elif` switch, and `improvement()` hardcodes a single formula `(b - a) / a * 100` for two literal keys (`"baseline"`, `"proposed"`).
- **Impact:** Fails the requirement for genuine specialist separation without artificial wrappers; hybrid queries fail on any mathematical document question outside the single baseline/proposed percentage template.
- **Recommended Correction:** Strictly scope Coordinator to intent classification (`RoutingDecision`), Research Agent to retrieval/evidence selection/generalized `ExtractedFact` extraction (`ResearchResult`), and General Agent to general Q&A, calculator, doc lookup, and general hybrid computation over supplied `ResearchResult` facts.
- **Planned Phase:** Phases 2–3.

#### [P0-3] Fragile OpenRouter Client and Unhandled HTTP Error Diagnostics
- **File(s):** `src/client.py:10-30`, `src/config.py:6,9-19`
- **Problem:** `Client.ask()` builds raw `urllib.request.Request` calls with `"Bearer " + key()` (no whitespace stripping on key values, no `User-Agent`/`HTTP-Referer`/`X-Title` headers), reads `MODEL` once at import time (`src/config.py:6`), and does not catch `HTTPError`/`URLError`. Historical live runs failed 6/9 LLM-dependent queries with HTTP 401 Unauthorized without distinguishing invalid/revoked/malformed keys from transient free-tier rate limits (`429`).
- **Impact:** Live inference fails opaquely on credential issues or free-tier throttling; dynamic config overrides after import are ignored.
- **Recommended Correction:** Strip and validate credentials via Pydantic `SecretStr` in `src/config.py` (Phase 1); replace `src/client.py` with Agno's `OpenRouter` model and structured error/retry handling in Phase 2.
- **Planned Phase:** Phase 1 (config & secret hygiene) -> Phase 2 (Agno OpenRouter integration).

#### [P0-4] Unvalidated Configuration and Scattered Hardcoded Parameters
- **File(s):** `src/config.py:1-19`, `src/rag/store.py:11,16,26,28,32,35`, `src/rag/ingest.py:25-26`, `src/client.py:18,23`
- **Problem:** `src/config.py` defines only `ROOT`, `BASE`, and `MODEL` with no validation. Embedding model (`"BAAI/bge-small-en-v1.5"`), vector dimension (`384`), chunk size (`350`), chunk stride (`300`), `top_k` (`4`), output repair attempts (`2`), and request timeout (`60`) are hardcoded in downstream modules. Paid-model enforcement only triggers inside `Client.ask()` at call time.
- **Impact:** Misconfigurations (such as `chunk_overlap >= chunk_size`, wrong embedding dimensions, negative top-k, or accidental paid model IDs) are not caught at startup, and tuning requires modifying multiple files.
- **Recommended Correction:** Implement validated Pydantic Settings in `src/config.py` with all 18 configurable settings, strict free-only model validation, cross-field checks, and secret redaction while preserving backward-compatible aliases (`ROOT`, `BASE`, `MODEL`, `key()`).
- **Planned Phase:** Phase 1 (Task D).

#### [P0-5] Overfitted Prompt-Injection Filter for Untrusted Documents
- **File(s):** `src/agents/retriever_agent.py:14-17,29-34`, `data/sample_docs/untrusted.md:1-4`
- **Problem:** `safe_sentences()` relies on a narrow regex (`r"ignore (all |any )?(previous|prior)|system prompt"`, line 17) tailored specifically to the wording in `untrusted.md` (as acknowledged in `README.md:59`). Paraphrased injections (`"disregard earlier rules"`, `"report 99,999 instead"`, XML/JSON escape payloads) pass straight through.
- **Impact:** Untrusted document content can hijack evidence selection or pollute answers in real-world uploads.
- **Recommended Correction:** Treat all document chunks strictly as untrusted data inside delimited prompt sections, enforce strict Pydantic `ResearchResult` verification (every quote verified verbatim against chunk text, every fact linked to a `chunk_id`), keep Research Agent completely toolless (no calculator/SQL), and add broader adversarial injection tests.
- **Planned Phase:** Phases 2–3.

---

### P1 — Important Findings

#### [P1-1] Brittle Fast-Path Routing Regexes and Hardcoded Hybrid Fact Extraction
- **File(s):** `src/agents/coordinator.py:19-32`, `src/agents/retriever_agent.py:44-53`
- **Problem:**
  - `Coordinator.decide()` (line 24) matches document lookup only for exact phrasings like `"how many indexed documents"` / `"which documents are available"`, missing natural variants (`"list all files"`, `"what PDFs are loaded?"`).
  - `accuracy_facts()` (lines 44–53) only parses `"baseline"` and `"proposed"` percentage patterns and fails if a sentence mentions two numbers or any other metric name.
- **Impact:** Works on `eval/queries.json` fixtures but fails on slightly rephrased user queries.
- **Recommended Correction:** Keep fast paths strictly for unambiguous arithmetic and inventory patterns with clean fallback to the Coordinator Agent (`RoutingDecision`), and replace `accuracy_facts()` with generalized Research Agent `ExtractedFact` outputs.
- **Planned Phase:** Phases 2–3.

#### [P1-2] Retrieval & Ingestion Data Integrity Issues
- **File(s):** `src/rag/ingest.py:14-55`, `src/rag/store.py:13-39`
- **Problem:**
  - **Append-only stale duplicates** (`ingest.py:37-49`): Deduplication keys solely on file SHA-256. Editing an existing filename inserts a new document row without removing the older version of the same filename, causing duplicate filenames in `doc_lookup` and stale chunks in retrieval.
  - **Incomplete metadata schema** (`store.py:13-16`): `documents` stores only `(id, filename)` (no `file_type`, `page_count`, `chunk_count`, `ingested_at`); `chunks` stores a single `page` column rather than `page_start`/`page_end`, `chunk_index`, and `token_count`.
  - **Unnormalized offline vectors & potential NaN cosine** (`store.py:24-30`): Offline hashed term-frequency vectors are not normalized, and a query with zero matching terms produces a zero vector for which cosine similarity can evaluate to `NaN`.
  - **No `document_scope` filtering or two-stage retrieval limits** (`store.py:32-39`): Hardcodes `top_k=4` with no `VECTOR_TOP_K` -> `FINAL_TOP_K` pipeline and no preparation for DuckDB FTS BM25 + RRF (`k=60`).
- **Impact:** Re-ingesting modified documents silently corrupts results; offline edge-case queries can trigger `NaN` score validation failures; metadata lookup cannot inspect document details.
- **Recommended Correction:** Replace-by-filename transactional ingestion, expanded metadata columns matching `DocumentMetadata`/`DocumentChunk`, safe zero-vector handling, and `Settings`-driven retrieval with Phase 3 FTS BM25 + RRF support.
- **Planned Phase:** Phase 2 (storage/ingestion) & Phase 3 (hybrid retrieval).

#### [P1-3] Fragmented Schemas and Untyped Internal Dictionaries
- **File(s):** `src/agents/coordinator.py:8-10,64-65`, `src/agents/general_agent.py:6-7`, `src/agents/retriever_agent.py:5-11,40`, `src/tools/calculator.py:7-12`, `src/tools/doc_lookup.py:5-11`, `src/rag/store.py:39`
- **Problem:** Eight minimal Pydantic models are scattered across five files while core return values (`Coordinator.ask`, `Store.search`, `RetrieverAgent.run`) use untyped `dict`s with inconsistent keys (`id` vs `chunk_id`, `tools` vs `tools_used`, `page` vs `page_start`/`page_end`).
- **Impact:** Weak contract guarantees across agent handoffs and UI/CLI layers; high risk of key typos during refactoring.
- **Recommended Correction:** Define all 14 canonical Pydantic v2 contracts in `src/schemas.py` in Phase 1 and migrate consumers incrementally in Phases 2–3.
- **Planned Phase:** Phase 1 (Task E) -> Phases 2–3 (migration).

#### [P1-4] Trailing-Space Formatting Bug in Document Count Output
- **File(s):** `src/agents/general_agent.py:18-20`
- **Problem:** `f"{result.count} documents " + ", ".join(result.filenames)` returns `"4 documents "` (with a trailing space) when `operation="count"` returns `filenames=[]`. This was masked in `colab_runner.py:15` only because `verify()` calls `.strip()`.
- **Impact:** Direct callers and strict exact-match assertions see malformed output with trailing whitespace.
- **Recommended Correction:** Format `count` and `list` operations distinctly when migrating `doc_lookup` and `GeneralAgent` in Phase 2.
- **Planned Phase:** Phase 2.

#### [P1-5] Insufficient Test Coverage and Uninformative Retrieval Corpus Size
- **File(s):** `offline_test.py:1-29`, `eval/queries.json:1-11`, `data/sample_docs/*.md`
- **Problem:** No `pytest` test suite exists. `offline_test.py` uses substring-hardcoded fixture replies (`"bias"`, `"relative"`, `"DuckDB"`). Moreover, `data/sample_docs/` contains only 4 tiny files (~404 bytes total, 4 chunks total) while `top_k=4`, meaning every retrieval returns 100% of indexed chunks regardless of vector ranking quality. Neither PDF nor TXT ingestion is tested.
- **Impact:** Regressions in config, routing contracts, PDF/TXT parsing, chunking overlap, and retrieval ranking go undetected.
- **Recommended Correction:** Build `tests/` pytest foundation suite in Phase 1 (Task G), then expand the corpus (multi-page PDF, TXT, Markdown) and retrieval ranking evaluation in Phases 2–3.
- **Planned Phase:** Phase 1 (Task G) -> Phases 2–3.

#### [P1-6] Packaging, Environment Isolation, and Colab Sync Considerations
- **File(s):** `requirements.txt:1-4`, `.gitignore:1-5`, `sync_colab.py:12-16,62`, `colab_runner.py:39`
- **Problem:**
  - No `pyproject.toml`, `.env.example`, dev/prod dependency split, or isolated Python 3.11 `.venv` (while host default Python is 3.14 where `colab.exe` lives).
  - Pre-existing `.gitignore` had `.env*` without `!.env.example` and omitted SQLite (`*.db`, `*.sqlite*`) and test/lint caches (`.pytest_cache/`, `.ruff_cache/`).
  - `colab_runner.py:39` reuses persistent `ROOT / "knowledge.duckdb"` across live Colab runs without clearing stale data when sample files change.
  - `sync_colab.py` manifest (lines 12–16) syncs a fixed whitelist of root files plus `src/*.py`, `eval/*.json|*.py`, and `data/sample_docs/*`; it is well-designed (base64 + SHA-256 + `--timeout 900` + key redaction) and must be preserved, while ensuring `requirements.txt` stays compatible with Colab's preinstalled Python/PyTorch stack.
- **Impact:** Non-reproducible local environments; risk of breaking Colab's Python 3.14 `colab-cli` or Colab runtime dependencies if packages are installed globally or pinned incompatibly.
- **Recommended Correction:** Configure isolated Python 3.11 `D:\Assignment\.venv`, add `pyproject.toml`, `.env.example`, updated `.gitignore`, and Colab-compatible `requirements.txt` in Phase 1 while leaving system Python 3.14 and `sync_colab.py` intact.
- **Planned Phase:** Phase 1 (Task C) -> Phase 2 (Colab runner cleanup).

---

### P2 — Improvement Findings

#### [P2-1] Calculator Edge-Case Normalization and AST Depth Guard
- **File(s):** `src/tools/calculator.py:19-35`
- **Problem:** Although the AST evaluator safely avoids `eval()`/`exec()`, malformed syntax raises raw `SyntaxError`, division by zero raises `ZeroDivisionError`, and there is no AST node-count limit to defend against deeply nested parentheses expressions.
- **Impact:** Tool error handling must catch inconsistent exception types instead of a clean `ValueError`.
- **Recommended Correction:** Add an AST node-count cap and wrap syntax/arithmetic errors consistently when migrating to `CalculatorInput`/`CalculatorOutput`.
- **Planned Phase:** Phase 2.

#### [P2-2] Missing Rich CLI and Empty Telemetry Directory
- **File(s):** `colab_runner.py:68-72`, `src/telemetry/`
- **Problem:** `src/telemetry/` is empty (untracked by Git) and there is no Rich CLI entrypoint.
- **Impact:** Leaves dead directory structure and unmet Rich CLI requirement.
- **Recommended Correction:** Populate telemetry/tracing wiring and build the Rich CLI in Phases 3–4.
- **Planned Phase:** Phases 3–4.

#### [P2-3] Bare Exception Swallowing and Unstructured Console Prints
- **File(s):** `src/config.py:15-16`, `src/rag/ingest.py:43`, `colab_runner.py:55-59`
- **Problem:** Bare `except Exception: pass` in Colab secret resolution hides unexpected Colab permission errors; `ingest.py` uses `print()` instead of `logging`; `colab_runner.py` prints raw tracebacks on unexpected errors.
- **Impact:** Reduced observability and potential accidental leakage of internal details in tracebacks.
- **Recommended Correction:** Use structured `logging` and safe exception formatting across modules.
- **Planned Phase:** Phase 1 (`src/config.py`) & Phases 2–4.

#### [P2-4] Missing Package Initializers and Linter Configuration
- **File(s):** `src/`, `src/agents/`, `src/rag/`, `src/tools/`
- **Problem:** Subdirectories lack `__init__.py` files and the repository has no Ruff configuration or formatting baseline.
- **Impact:** Inconsistent import discovery and code style across environments.
- **Recommended Correction:** Add package `__init__.py` files and configure Ruff + pytest inside `pyproject.toml`.
- **Planned Phase:** Phase 1.

#### [P2-5] Documentation Gaps Against Target Architecture
- **File(s):** `README.md:1-59`
- **Problem:** While `README.md` transparently notes that the prototype does not use Agno/AgentOS and that live runs are unverified, it lacks ADRs, lists only the optional CLI as the interface, and does not document the historical 3/9 live / 401 failure diagnosis or target Agno migration roadmap.
- **Impact:** Evaluators lack documented architectural rationale and current status clarity.
- **Recommended Correction:** Publish `docs/phase1_audit.md` and `docs/decisions.md` in Phase 1; overhaul `README.md` with final diagrams and live evaluation results in Phase 4.
- **Planned Phase:** Phase 1 (audit + ADRs) -> Phase 4 (final README).

---

## 3. Final Phase 1 Corrective Verification Findings

Following the initial Phase 1 audit and foundation implementation, a corrective verification sweep resolved and documented four final items prior to Phase 1 sign-off:

### 3.1 Repository-Wide Ruff Compliance
- Resolved all 32 pre-existing Ruff violations (`22 E501`, `8 I001`, `1 B007` in `src/client.py`, `1 B905` in `src/rag/store.py`) across all 10 legacy files (`colab_runner.py`, `offline_test.py`, `sync_colab.py`, `src/client.py`, `src/agents/*`, `src/rag/store.py`, `src/tools/*`) without suppressing rules, excluding source files, increasing `line-length = 100`, or altering runtime behavior.
- Verified repository-wide compliance: `python -m ruff check .` passes with **0 errors** and `python -m ruff format --check .` passes with **29 files already formatted**.

### 3.2 Embedding & Core Dependency Verification
- Verified live Python imports inside `D:\Assignment\.venv` (Python `3.11.9`) without downloading any Hugging Face model weights:
  - `torch==2.16.0+cpu`
  - `sentence_transformers==5.7.0`
  - `transformers==5.27.1`
  - `numpy==2.4.6`
  - `duckdb==1.5.6`
  - `agno==3.3.4`
  - `pydantic==2.14.4`
  - `pydantic_settings==2.16.4`
- Verified CPU tensor execution via `torch.matmul` on `torch.float32` CPU tensors (`[[4.0, 4.0], [10.0, 8.0]]`).

### 3.3 Reproducible Dependency Locking Strategy
- `uv` is not installed on the host Windows environment, so `uv.lock` could not be generated without installing extra host tooling.
- Generated `requirements.lock` (UTF-8 without BOM, 97 pinned transitive packages via `pip freeze`) from the verified `D:\Assignment\.venv` and validated it via `pip install --dry-run -r requirements.lock`.
- `pyproject.toml` and `requirements.txt` share identical production version ranges (`agno[os,sqlite,openai]>=3.3,<4`, `duckdb>=1.3.2,<2`, `pydantic>=2.8,<3`, `pydantic-settings>=2.4,<3`, `pypdf>=5,<8`, `rich>=13.7,<15`, `sentence-transformers>=3,<6`). Google Colab (`sync_colab.py`) continues using `requirements.txt` so Colab's preinstalled Linux/CUDA PyTorch stack is preserved.

### 3.4 AgentOS `Duplicate Operation ID get_config` Warning Investigation
- **Observed Warning:** `fastapi/openapi/utils.py:295: UserWarning: Duplicate Operation ID get_config for function get_config_version at .../agno/os/routers/components/components.py`.
- **Root Cause (Upstream Framework Defect in `agno==3.3.4`):**
  1. `agno/os/router.py:107-113` defines `GET /config` with `operation_id="get_config"`.
  2. `agno/os/routers/components/components.py:1405-1414` defines `GET /components/{component_id}/configs/{version}` (`get_config_version`) with the exact same hardcoded `operation_id="get_config"`.
- **Attribution:** Caused entirely by `agno==3.3.4`'s built-in routers, not by ResearchLens configuration or workflow registration.
- **Impact:** Zero impact on HTTP request routing, AgentOS execution, SQLite persistence, or tracing because the URL paths are distinct. Only affects automated OpenAPI SDK code generation from `/openapi.json` if an external client generator requires globally unique `operationId`s.
- **Resolution:** Third-party package code is left unmodified and the warning is not suppressed; monitor upstream Agno `3.3.x+` releases for the fix.

