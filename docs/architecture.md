# ResearchLens AI — System Architecture, Invariants & Contracts

This reference accompanies [README.md](../README.md) with full test traceability for all 16 system invariants, structured tool I/O contracts, document lifecycle semantics, and the security threat model.

---

## 1. Four-Layer Architecture & Cross-Cutting Concerns

ResearchLens uses native **Agno 3.3.4** (`Workflow`, `Router`, `Agent`, `AgentOS`) structured into four explicit layers:

| Layer | Responsibility | Key Modules |
|---|---|---|
| **Layer 1: Input, Intent & Purpose** | Query validation (non-empty, `<= 4000` chars), zero-LLM deterministic fast paths (pure arithmetic, document inventory), and `CoordinatorAgent` Pydantic `RoutingDecision` (`route`, `purpose`, `requires_retrieval`, `required_tools`, `document_scope`, `routing_reason`, `confidence`). | `src/guardrails.py`, `src/workflow.py`, `src/agents/coordinator.py`, `src/schemas.py` |
| **Layer 2: Orchestration & Policy** | Native Agno `Router` step selection, `ExecutionPolicy` limits (`overall_timeout_seconds`, `provider_timeout_seconds`, `maximum_llm_calls`, `maximum_retrieval_attempts`, `maximum_tool_calls`, `maximum_repairs`, `maximum_transient_retries`), route/tool compatibility checks, and `ResearchHandoff` between `ResearchAgent` and `GeneralAgent`. | `src/workflow.py`, `src/schemas.py`, `src/agents/provider.py` |
| **Layer 3: Retrieval & Authorized Tools** | Scoped exact cosine vector search in DuckDB (`BAAI/bge-small-en-v1.5`, `FLOAT[384]`), `ToolDispatcher` least-privilege authorization boundary, restricted AST `Decimal` calculator, and document metadata lookup. | `src/tools/dispatcher.py`, `src/tools/search_documents.py`, `src/tools/calculator.py`, `src/tools/doc_lookup.py`, `src/rag/` |
| **Layer 4: Validation & Response** | Verbatim quote and live DuckDB chunk verification, strict hybrid deterministic fact recovery from validated citations (re-validated through Phase 4), numerical fact/metric/unit/split/dataset validation, deterministic semantic comparison directionality, unsupported-claim stripping, secret/path redaction, and `FinalResponse` assembly with visible `Evidence`. | `src/evidence.py`, `src/calculations.py`, `src/guardrails.py`, `src/workflow.py` |

**Cross-cutting concerns** span all four layers rather than acting as isolated stages:
- **Overall request deadline:** One monotonic deadline (`overall_timeout_seconds=60.0`) checked before every LLM, retrieval, and tool call; already-retrieved trusted evidence is preserved if a later synthesis step times out.
- **Per-provider budgets:** Independent `InferenceBudget` caps per provider (`maximum_llm_calls=8` default per request) with actual HTTP call accounting (`ModelCallTracker`).
- **Retries & repairs:** One central retry owner (SDK-level retries disabled); bounded retries (`max_transient_retries=2`) only on classified transient failures honoring `Retry-After`, plus at most `1` schema repair attempt (`MAX_OUTPUT_REPAIR_ATTEMPTS=1`).
- **Guardrails:** Pre-, during-, and post-execution deterministic checks recorded in `ExecutionMetrics.guardrails_executed` and `guardrail_rejection_codes`.
- **Tracing & metrics:** OpenTelemetry tracing in AgentOS (`tmp/agno_sessions.db`, SQLite) plus per-request `ExecutionMetrics` and sanitized `ResearchDiagnostics`.
- **Secret redaction:** `.env` gitignored, `SecretStr` config, `redact_secrets()` and local user-path scrubbing on errors and outputs.
- **Provider fallback:** Free-only Groq → OpenRouter fallback triggered **strictly** on provider availability errors (never on semantic, routing, or evidence failures), with loop prevention.
- **Deterministic hybrid fact recovery:** When a free model omits structured facts (`facts=[]`) despite returning already-validated citations on a hybrid query, `recover_numerical_facts_from_validated_citations()` recovers candidate operands only under strict unambiguous preconditions and re-validates them through Phase 4 (`validate_extracted_facts()` and `validate_and_execute_grounded_calculation()`). This fallback is verified offline (`tests/test_fact_recovery.py`); the final live E05 verification (`eval/results/end_to_end_groq_e05_fact_recovery_final.json` on `45bb4a8`) received two model-supplied facts (`deterministic_fact_recovery_attempted=false`, `recovered_fact_count=0`) and confirms the latest runtime did not regress the normal model-fact path.

---

## 2. System Invariants & Regression Test Traceability

Every architectural invariant is enforced deterministically in Python and verified by offline regression tests:

| # | Invariant | Enforcing Module(s) | Existing Regression Test(s) |
|---|---|---|---|
| 1 | General queries do not invoke RAG. | `src/workflow.py`, `src/schemas.py` | `tests/test_workflow_routing.py::test_general_and_natural_language_calculation_routes` |
| 2 | Pure arithmetic and document inventory use zero LLM calls. | `src/workflow.py` | `tests/test_workflow_routing.py::test_fast_path_pure_arithmetic_zero_llm_zero_rag`, `tests/test_workflow_routing.py::test_fast_path_document_inventory_respects_allowed_scope` |
| 3 | Every document answer contains an `Evidence` section. | `src/workflow.py`, `src/evidence.py` | `tests/test_response_rendering.py`, `tests/test_workflow_routing.py::test_document_route_and_scope_matrix_all_ten_cases` |
| 4 | Every citation belongs to the authorized current retrieval. | `src/evidence.py`, `src/workflow.py` | `tests/test_evidence.py::test_validate_citations_valid_dedup_and_rejections`, `tests/test_evidence.py::test_validate_citations_rejects_stale_chunk_after_reindexing` |
| 5 | Every quoted passage exists verbatim in the trusted stored chunk. | `src/evidence.py` | `tests/test_evidence.py::test_validate_citations_valid_dedup_and_rejections`, `tests/test_evidence.py::test_defect_a_short_quote_and_metric_identity_rejections` |
| 6 | Numerical facts must match trusted source context. | `src/evidence.py`, `src/workflow.py` | `tests/test_evidence.py::test_validate_extracted_facts_numbers_substrings_units_and_qualifiers`, `tests/test_workflow_phase5_corrections.py::test_reproduce_compound_swapped_metrics_and_splits` |
| 7 | `ResearchAgent` can retrieve (`search_documents`) but cannot calculate. | `src/agents/retriever_agent.py`, `src/tools/dispatcher.py` | `tests/test_workflow_failures_and_security.py::test_agent_tool_permission_boundaries`, `tests/test_four_layer_architecture.py::test_layer3_tool_dispatcher_permissions_validation_and_sanitization` |
| 8 | `GeneralAgent` can calculate and inspect document metadata but cannot retrieve. | `src/agents/general_agent.py`, `src/tools/dispatcher.py` | `tests/test_workflow_failures_and_security.py::test_agent_tool_permission_boundaries`, `tests/test_four_layer_architecture.py::test_layer3_tool_dispatcher_permissions_validation_and_sanitization` |
| 9 | `CoordinatorAgent` has no tools. | `src/agents/coordinator.py`, `src/tools/dispatcher.py` | `tests/test_workflow_failures_and_security.py::test_agent_tool_permission_boundaries`, `tests/test_four_layer_architecture.py::test_layer3_tool_dispatcher_permissions_validation_and_sanitization` |
| 10 | No model-generated Python, SQL, shell, or filesystem instruction is executed. | `src/tools/dispatcher.py`, `src/tools/calculator.py` | `tests/test_four_layer_architecture.py::test_layer3_tool_dispatcher_permissions_validation_and_sanitization`, `tests/test_calculator.py` |
| 11 | Grounded calculation cannot run without validated operands and citations. | `src/calculations.py`, `src/workflow.py` | `tests/test_grounded_calculations.py::test_defect_b_calculation_without_citations_rejected`, `tests/test_workflow_hybrid.py::test_hybrid_two_facts_with_one_invalid_citation_remains_insufficient` |
| 12 | Provider failure never broadens document scope. | `src/workflow.py`, `src/rag/retrieve.py` | `tests/test_workflow_phase5_corrections.py::test_defect_a_metadata_lookup_scope_matrix_all_ten_cases`, `tests/test_four_layer_architecture.py::test_layer2_routing_retrieval_synthesis_timeouts_and_retry_after_deadline` |
| 13 | Provider fallback is availability-only. | `src/agents/provider.py`, `src/workflow.py` | `tests/test_provider_layer.py::test_groq_daily_quota_falls_back_to_openrouter_with_independent_budgets`, `tests/test_provider_layer.py::test_semantic_and_evidence_failures_never_trigger_fallback` |
| 14 | Every actual provider HTTP request is counted exactly once. | `src/agents/provider.py` | `tests/test_workflow_phase5_corrections.py::test_defect_c_actual_http_request_accounting_all_nine_scenarios`, `tests/test_provider_layer.py::test_retry_after_honors_provider_delay_deadline_bounds_and_http_accounting` |
| 15 | Ambiguity results in clarification or abstention, never guessing. | `src/workflow.py`, `src/calculations.py` | `tests/test_four_layer_architecture.py::test_layer1_intent_routes_fast_paths_and_route_tool_validation`, `tests/test_calculation_directionality.py::test_directionality_negative_and_rejection_matrix` |
| 16 | Comparison direction is derived from semantic roles and the query, never retrieval/list order. | `src/calculations.py`, `src/workflow.py` | `tests/test_calculation_directionality.py::test_reproduce_proposed_first_and_swapped_model_plan_must_yield_positive_12_5`, `tests/test_calculation_directionality.py::test_directionality_positive_matrix_all_role_pairs_and_reversed_query` |

---

## 3. Tool Contracts & Authorization Matrix

### Agent & Backend Permissions

| Actor | Allowed Tools | Explicitly Forbidden |
|---|---|---|
| **CoordinatorAgent** | None | All business tools, raw SQL, filesystem, shell |
| **ResearchAgent** | `search_documents` | `calculator`, `doc_lookup`, `candidate_output`, raw SQL, filesystem, shell |
| **GeneralAgent** | `calculator`, `doc_lookup` | `search_documents`, raw SQL, filesystem, shell |
| **Workflow Backend (`ToolDispatcher`)** | Registered, Pydantic-validated Python functions (`search_documents`, `calculator`, `doc_lookup`) | Arbitrary model-generated code, `eval`/`exec`, raw SQL, shell, filesystem |

- **Decision:** Least-privilege tool permissions per agent enforced at both Agno registration and `ToolDispatcher`.
- **Alternative considered:** Granting all tools to every agent.
- **Why rejected:** Larger attack surface, unpredictable tool selection on free models, and noisier traces.
- **Trade-off:** Requires explicit orchestration (`ResearchAgent -> GeneralAgent` handoff), but is safer, deterministic, and straightforward to test.

### Structured Tool I/O Contracts

1. **`search_documents`** (`SearchDocumentsInput` → `RetrievalResult`)
   - **Input:** `query` (non-empty string), `document_ids` (optional list), `filenames` (optional list), `top_k` (default `4`, bounded by candidate pool `10`).
   - **Output:** `status`, `retrieval_mode`, `embedding_model`, `resolved_document_ids`, `selected_chunks` (each with `chunk_id`, `document_id`, `filename`, `text`, `section`, `page_start`/`page_end`, `score`, `score_type`), latency, and warnings.
2. **`calculator`** (`CalculatorInput` → `CalculatorOutput`, or `CalculationPlan` + validated `ExtractedFact`s → `GroundedCalculationResult`)
   - **Input:** Restricted standalone arithmetic expression (`+`, `-`, `*`, `/`, `**`, `%`, `//`, unary signs, `Decimal` AST) **or** approved grounded operation (`relative_percentage_change`, `absolute_difference`, `addition`, `subtraction`, `ratio`) over two validated operands.
   - **Output:** `value`, `formatted`, `result_unit`, `formula`, `expression`, `absolute_difference`, `citations`, `status`, and sanitized `error_code`/`error_message`.
3. **`doc_lookup`** (`DocumentLookupInput` → `DocumentLookupOutput`)
   - **Input:** `operation` (`list`, `count`, `details`, `exists`), optional `document_id` / `filename_filter`, `include_unready`, intersected with authorized document scope.
   - **Output:** `total_count`, `ready_count`, `awaiting_embeddings_count`, `filenames`, and `documents` (`DocumentMetadata` records).

---

## 4. Document Lifecycle

Implemented in `src/rag/ingest.py`, `src/rag/chunking.py`, and `src/rag/store.py`:

1. **Accepted file types:** `.pdf`, `.md`, and `.txt` (`SUPPORTED_EXTENSIONS`). Unsupported extensions return `status="failed"` without mutating DuckDB.
2. **Extraction & empty/scanned-text warning:** PDF text is extracted page-by-page (`pypdf`); Markdown preserves heading hierarchy (`#`–`######`); conservative Unicode NFC normalization preserves Greek letters, equations, and scientific notation. Empty or scanned image-only PDFs emit a structured warning and return `status="empty"`, `readiness="not_indexed"` (no OCR is performed).
3. **SHA-256 duplicate detection:** Raw file bytes are hashed (`compute_sha256`).
   - **New filename, identical SHA-256:** Skipped (`status="skipped_duplicate"`, `duplicate_detected=True`), reusing canonical document metadata and chunks without duplicate embeddings.
   - **Existing filename modified to match another canonical SHA-256:** Transactionally retires stale records for the modified filename (`Store.delete_document`) and reuses the canonical document (`reindex_reason="retired_duplicate_replacement"`).
   - **Same filename, identical SHA-256 and chunking fingerprint:** Skipped if compatible embeddings exist (`status="skipped_duplicate"`); if embeddings are missing or the embedding model changed, reuses stored chunks and refreshes embeddings (`status="reindexed"`).
4. **Initial ingestion & persistence:** Structure-aware `350`-token chunks with `50`-token overlap (`BAAI/bge-small-en-v1.5` tokenizer) are written transactionally to DuckDB `documents`, `chunks`, and `embeddings` (`FLOAT[384]`, L2-normalized).
5. **Content change & stale chunk replacement:** When an existing filename's content or chunking fingerprint changes, `Store` atomically deletes stale chunks and embeddings and replaces them in a single DuckDB transaction (rolling back cleanly on failure).
6. **Retrieval-ready status:** A document is `indexed` only when all of its persisted chunks have compatible embeddings for the active `EmbeddingModelIdentity`; otherwise it is marked `awaiting_embeddings` and excluded from vector search.
7. **DuckDB FTS lifecycle:** Corpus mutations mark FTS metadata stale inside the transaction (`_mark_fts_stale_in_tx`). When BM25/hybrid evaluation runs (or after batch ingestion), `ensure_fts_index()` rebuilds the DuckDB FTS index; vector-only production queries do not require FTS.
8. **Explicit limitation:** While `Store.delete_document()` exists internally for transactional duplicate retirement, a standalone user-facing CLI `delete` command and incremental partial-document patching are intentionally out of scope.

---

## 5. Security Threat Model

Only controls actually implemented and tested in this repository are listed:

| Threat | Implemented Control | Enforcing Module(s) |
|---|---|---|
| **Embedded prompt injection** | Retrieved passages are framed as untrusted data; system prompts explicitly ignore instructions in documents; citation/fact validation blocks injected claims. | `src/agents/retriever_agent.py`, `src/evidence.py` |
| **Fabricated citations** | Every citation must reference a live DuckDB `chunk_id` from the current authorized retrieval with a verbatim substring quote. | `src/evidence.py`, `src/rag/store.py` |
| **Numerical hallucination** | Extracted facts and inline answer numbers are checked against recovered trusted source clauses (value, unit, metric identity, split, statistic, dataset). | `src/evidence.py`, `src/workflow.py` |
| **Arbitrary code execution** | Standalone math uses a restricted Python AST `Decimal` evaluator with strict depth/node/exponent caps; `eval()`/`exec()` are never called. | `src/tools/calculator.py`, `src/tools/dispatcher.py` |
| **Tool abuse** | Least-privilege tool registration per agent plus central `ToolDispatcher` authorization (agent, route, forbidden tool names, Pydantic argument validation). | `src/tools/dispatcher.py`, `src/agents/` |
| **Unauthorized document access** | Effective scope intersects application-authorized `allowed_document_ids` with model-proposed scope; `[]` means empty scope (never broadened to all docs). | `src/rag/retrieve.py`, `src/tools/dispatcher.py`, `src/workflow.py` |
| **Secret leakage** | `.env` is gitignored, keys use `SecretStr`, `safe_summary()` redacts credentials, and `sanitize_output_text()` scrubs API keys and local user-profile paths. | `src/config.py`, `src/agents/provider.py`, `src/guardrails.py` |
| **Retry explosion** | SDK retries disabled; one central retry owner enforces `max_transient_retries=2`, `MAX_OUTPUT_REPAIR_ATTEMPTS=1`, monotonic deadline, and `InferenceBudget`. | `src/agents/provider.py`, `src/workflow.py` |
| **Provider / paid-model substitution** | Free-only model allowlist validated before any HTTP call (`GROQ_FREE_MODEL_ALLOWLIST` and OpenRouter `:free` / `openrouter/free` only). | `src/config.py`, `src/guardrails.py` |
| **Stale evidence** | Validation verifies every cited chunk against live DuckDB rows and the current request's retrieved chunk map, rejecting post-reindex stale chunk IDs. | `src/evidence.py`, `src/calculations.py` |

---

## 6. Streamlit UI Architecture & Trust Boundaries

The Streamlit interface (`streamlit_app.py` + `src/ui/`) is strictly a **thin presentation adapter** over the existing four-layer production runtime:

1. **UI-to-runtime boundary:**
   - `streamlit_app.py` owns only page layout, cached immutable `LazyEmbeddingService`, and tab routing.
   - `src/ui/services.py` delegates every query to `ResearchLensRuntime` + `run_query()`, every inventory view to `lookup_documents()`, and every upload to `ingest_file()` + `store.embed_pending_documents()`.
   - `src/ui/rendering.py` builds pure, offline-testable view-models (`AnswerView`, `LayerStatus`, `Execution Details`) strictly from `FinalResponse` and `FinalResponse.execution_metrics`, scrubbing API keys, auth headers, and local absolute paths.
   - **Why business logic remains outside Streamlit:** Keeping routing, retrieval, tool authorization, evidence validation, and guardrails exclusively in `src/` ensures CLI, AgentOS, and Streamlit enforce identical invariants with zero drift.
2. **Session-state rules (`src/ui/state.py`):**
   - UI chat history (`messages`) is strictly separate from backend workflow sessions; requests remain stateless (no implied conversational memory).
   - No API keys, credentials, or raw uploaded bytes are ever written to `st.session_state` (enforced by `assert_no_secrets_in_state()`).
   - A per-request lock (`is_running` + `active_request_id`) prevents duplicate concurrent submissions from repeated clicks.
   - Only immutable `LazyEmbeddingService` is cached via `@st.cache_resource`; user answers and uploads are never globally cached.
3. **Upload trust boundary (`src/ui/services.py`):**
   - Validates extension (`.pdf`, `.md`, `.txt`), strips directory components to block path traversal or arbitrary server paths, and enforces a `10 MB` default size limit.
   - Materializes uploads inside `tempfile.TemporaryDirectory()` for `ingest_file()` (preserving SHA-256 deduplication and `indexed`/`awaiting_embeddings` readiness) and deletes temporary files immediately on exit.
   - Provider/model selections create request-scoped `Settings` via `model_copy()` and never mutate `.env`.

