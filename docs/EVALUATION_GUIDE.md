# ResearchLens AI Evaluation Guide

## 1. How to Review This Project

This guide maps the ResearchLens AI implementation directly to the assignment's four primary engineering criteria:

1. **Agent Design** — clear multi-agent reasoning, routing, and orchestration rather than shallow prompt chaining.
2. **RAG Quality** — selective, scope-aware, evidence-grounded retrieval rather than noisy or unconditional lookup.
3. **Tool Usage** — structured, least-privilege, authorized Python tool execution with provenance checks.
4. **System Design** — modular, testable, bounded, and clean four-layer architecture across CLI, AgentOS, and Streamlit.

**Recommended 10-minute reviewer path:**
1. Inspect this guide's summary table and Mermaid diagram (Sections 1 and 5).
2. Read the workflow and authorization boundaries in [src/workflow.py](../src/workflow.py) and [src/tools/dispatcher.py](../src/tools/dispatcher.py).
3. Inspect the deterministic trust boundaries in [src/evidence.py](../src/evidence.py) and [src/calculations.py](../src/calculations.py).
4. Review the tracked evaluation evidence in [eval/results/retrieval_comparison.json](../eval/results/retrieval_comparison.json), [eval/results/end_to_end_groq_final.json](../eval/results/end_to_end_groq_final.json), and [eval/results/end_to_end_groq_e05_fact_recovery_final.json](../eval/results/end_to_end_groq_e05_fact_recovery_final.json).
5. Run the offline verification commands in Section 9 (zero API keys required).

**Evidence discipline:** This guide distinguishes between:
- **Implementation claims** (what production modules enforce),
- **Offline test evidence** (`348` automated pytest cases using isolated DuckDB stores and scripted/mock provider transports), and
- **Measured live results** (tracked JSON reports on Groq `openai/gpt-oss-120b` and OpenRouter free-tier models, including observed failures and quotas).

| Criterion | Core implementation | Primary evidence |
| --- | --- | --- |
| Agent Design | Native Agno 3.3.4 `Workflow` + `Router` with `CoordinatorAgent`, `ResearchAgent`, `GeneralAgent`, Pydantic `RoutingDecision`, `ResearchHandoff`, and 0-LLM fast paths | [src/workflow.py](../src/workflow.py), [src/agents/](../src/agents/coordinator.py), [tests/test_workflow_routing.py](../tests/test_workflow_routing.py), [tests/test_workflow_hybrid.py](../tests/test_workflow_hybrid.py) |
| RAG Quality | PDF/MD/TXT ingestion, SHA-256 deduplication, 350/50 token chunking, `BAAI/bge-small-en-v1.5` (384-d) in DuckDB exact cosine search, scope intersection, verbatim citation validation | [src/rag/ingest.py](../src/rag/ingest.py), [src/rag/retrieve.py](../src/rag/retrieve.py), [src/evidence.py](../src/evidence.py), [eval/retrieval_eval.py](../eval/retrieval_eval.py), [eval/results/retrieval_comparison.json](../eval/results/retrieval_comparison.json) |
| Tool Usage | Central `ToolDispatcher` authorization boundary, Pydantic v2 tool contracts (`search_documents`, `calculator`, `doc_lookup`), restricted AST/`Decimal` math, semantic comparison directionality | [src/tools/dispatcher.py](../src/tools/dispatcher.py), [src/tools/calculator.py](../src/tools/calculator.py), [src/calculations.py](../src/calculations.py), [tests/test_grounded_calculations.py](../tests/test_grounded_calculations.py), [tests/test_calculation_directionality.py](../tests/test_calculation_directionality.py) |
| System Design | Four-layer execution model, single monotonic deadline, `ExecutionPolicy`, per-provider budgets, availability-only fallback, thin Streamlit/CLI/AgentOS adapters | [src/runtime.py](../src/runtime.py), [src/schemas.py](../src/schemas.py), [src/guardrails.py](../src/guardrails.py), [src/agents/provider.py](../src/agents/provider.py), [tests/test_four_layer_architecture.py](../tests/test_four_layer_architecture.py), [tests/test_streamlit_ui.py](../tests/test_streamlit_ui.py) |

---

## 2. Agent Design

ResearchLens treats "reasoning" as observable, inspectable control flow—structured routes, validated handoffs, tool records, and deterministic verification—without exposing private chain-of-thought.

### Specialist Roles & Native Agno Orchestration
- **CoordinatorAgent** ([src/agents/coordinator.py](../src/agents/coordinator.py)): Classifies natural-language queries into a strict Pydantic `RoutingDecision` (`route`, `purpose`, `requires_retrieval`, `required_tools`, `document_scope`, `routing_reason`, `confidence`). Holds **zero** business tools.
- **ResearchAgent** ([src/agents/retriever_agent.py](../src/agents/retriever_agent.py)): Retrieves authorized document passages and proposes structured `CandidateResearchOutput` (candidate citations and extracted numerical facts). Permitted tool: `search_documents` only (OpenRouter native tool calling; Groq uses bounded deterministic retrieval followed by tool-free JSON synthesis due to Groq's API restriction).
- **GeneralAgent** ([src/agents/general_agent.py](../src/agents/general_agent.py)): Answers general-knowledge questions, performs natural-language arithmetic planning, and—on hybrid routes—receives a validated `ResearchHandoff` to propose a `HybridCalculationDecision`. Permitted tools: `calculator` and `doc_lookup` only; never has document retrieval.
- **Agno `Workflow` & `Router`** ([src/workflow.py](../src/workflow.py)): Uses native Agno 3.3.4 `Workflow(steps=[Router(...), finalize_step])`. Every request runs with an isolated `RequestContext` rather than shared global mutable state.

### Supported Routes & Zero-LLM Fast Paths
`RoutingDecision` (`src/schemas.py`, `extra="forbid"`) enforces route-to-tool invariants across six routes:
- `general` — no retrieval, no tools (`GeneralAgent`).
- `document` — `requires_retrieval=True`, `search_documents` only (`ResearchAgent`).
- `calculation` — no retrieval, `calculator` only (deterministic fast path or `GeneralAgent`).
- `document_lookup` — no retrieval, `doc_lookup` only (deterministic fast path or metadata executor).
- `hybrid` — `requires_retrieval=True`, `search_documents` + `calculator` (`ResearchAgent` → validated `ResearchHandoff` → `GeneralAgent` + grounded calculator).
- `clarification` — no retrieval, no tools (deterministic clarification step for underspecified queries).

Two deterministic fast paths execute **before** invoking `CoordinatorAgent`, using **0 LLM calls** and **0 retrieval calls**:
1. Pure arithmetic expressions (e.g., `Compute 18 * 24 + 7`) → `CalculatorTool` via `ToolDispatcher`.
2. Document inventory queries (e.g., `How many documents are indexed?`) → `DocumentLookupTool` via `ToolDispatcher` within authorized scope.

### Why This Is Not Shallow Prompt Chaining

| Shallow prompt chaining | ResearchLens implementation |
| --- | --- |
| Same model/prompt repeated | Distinct agent responsibilities (`CoordinatorAgent`, `ResearchAgent`, `GeneralAgent`) |
| Text passed without validation | Pydantic contracts (`RoutingDecision`, `CandidateResearchOutput`, `ResearchHandoff`, `HybridCalculationDecision`) |
| Every query follows one chain | Route-specific Agno `Router` dispatch plus 0-LLM fast paths |
| Agents can call any tool | Least-privilege tool authorization enforced at Agno registration and `ToolDispatcher` |
| Model output trusted directly | Application verifies quotes, facts, units, splits, direction, and executes math deterministically |

### Design Decision Record
- **Decision:** Separate Coordinator, Research, and General agents orchestrated by a native Agno `Workflow`/`Router` with deterministic validation between steps.
- **Alternative considered:** A single monolithic agent with all tools, or a hand-rolled sequential prompt chain.
- **Why rejected:** A monolithic agent expands the tool attack surface and blurs trace attribution; a raw prompt chain passes unverified text across steps and runs retrieval on queries that do not need it.
- **Trade-off:** Explicit typed handoffs (`ResearchHandoff`) add schema code, but yield testable invariants, clear traces, and controlled abstention.
- **Relevant source files:** [src/workflow.py](../src/workflow.py), [src/schemas.py](../src/schemas.py), [src/agents/coordinator.py](../src/agents/coordinator.py), [src/agents/retriever_agent.py](../src/agents/retriever_agent.py), [src/agents/general_agent.py](../src/agents/general_agent.py).
- **Relevant tests:** [tests/test_workflow_routing.py](../tests/test_workflow_routing.py), [tests/test_workflow_hybrid.py](../tests/test_workflow_hybrid.py), [tests/test_workflow_failures_and_security.py](../tests/test_workflow_failures_and_security.py), [tests/test_four_layer_architecture.py](../tests/test_four_layer_architecture.py).
- **Measured trace example:** Live `E05` on commit `45bb4a8` ([end_to_end_groq_e05_fact_recovery_final.json](../eval/results/end_to_end_groq_e05_fact_recovery_final.json)): `route=hybrid`, `detected_purpose=retrieve_evidence_and_compute_grounded_metric`, `agents_used=[ResearchAgent, GeneralAgent]`, `tools_used=[search_documents, calculator]`, `llm_call_count=3`, `latency_ms=4663.83`, `status=answered`.
- **Remaining limitation:** Free-tier LLMs can still exhibit semantic nondeterminism during routing or optional field extraction (e.g., `E05` omitting `facts=[]` in the sequential batch, mitigated offline by strict deterministic fact recovery in [src/calculations.py](../src/calculations.py)).

---

## 3. RAG Quality

### Complete Retrieval & Grounding Pipeline
1. **File validation & extraction** ([src/rag/ingest.py](../src/rag/ingest.py)): Accepts `.pdf`, `.md`, and `.txt`. Extracts PDF text page-by-page (`pypdf`) and Markdown with heading hierarchy. Empty or image-only PDFs emit a warning and return `status="empty"`, `readiness="not_indexed"`.
2. **SHA-256 deduplication & transactional replacement** ([src/rag/ingest.py](../src/rag/ingest.py), [src/rag/store.py](../src/rag/store.py)): Hashes raw bytes; skips duplicate aliases (`skipped_duplicate`), transactionally retires stale records if a modified file matches another canonical SHA-256, and atomically replaces stale chunks/embeddings on content change.
3. **Normalization & token-aware chunking** ([src/rag/chunking.py](../src/rag/chunking.py)): Applies conservative Unicode NFC normalization (preserving Greek letters, equations, and scientific notation) and structure-aware `350`-token chunking with `50`-token overlap using the `BAAI/bge-small-en-v1.5` tokenizer.
4. **Embeddings & DuckDB persistence** ([src/rag/embeddings.py](../src/rag/embeddings.py), [src/rag/store.py](../src/rag/store.py)): Generates 384-dimensional L2-normalized `BAAI/bge-small-en-v1.5` embeddings stored as `FLOAT[384]` in local DuckDB. Documents reach `indexed` readiness only when every chunk has a compatible embedding.
5. **Scoped exact retrieval & BM25/RRF experiments** ([src/rag/retrieve.py](../src/rag/retrieve.py)): Computes effective scope by intersecting application-authorized `allowed_document_ids` with any model-proposed filter (`[]` remains empty, never broadened). Runs exact `array_cosine_similarity` (`candidate_top_k=10`, `final_top_k=4`). BM25 (DuckDB FTS) and Reciprocal Rank Fusion (`rrf_k=60`) remain implemented for reproducible experiments.
6. **Current-retrieval & verbatim-quote validation** ([src/evidence.py](../src/evidence.py)): Every citation must reference a chunk present in both the current request's `RetrievalResult` and live DuckDB rows, within authorized scope, with a verbatim quote. Trusted surrounding clauses are recovered from stored chunk text so short quotes cannot strip metric or split context.
7. **Evidence rendering & safe abstention**: Accepted passages are rendered in an explicit `Evidence` section showing filename, section, chunk ID, relevance score, and verbatim quote. When supporting evidence is missing or rejected, the system abstains (`insufficient_evidence`).

### Selective Retrieval Discipline
- `general` queries never call RAG (`rag_used=False`).
- Pure arithmetic (`calculation`) uses `0` LLM calls and `0` retrieval calls.
- Document inventory (`document_lookup`) queries DuckDB metadata deterministically without embedding search.
- Only `document` and `hybrid` routes execute `search_documents`, capped by `MAX_RETRIEVAL_ATTEMPTS=2` (1 initial search + at most 1 reformulation).

### Verified Retrieval Metrics (Local `BAAI/bge-small-en-v1.5`, Zero LLM Calls)
Measured over the tracked benchmark ([eval/retrieval_queries.json](../eval/retrieval_queries.json), [eval/results/retrieval_comparison.json](../eval/results/retrieval_comparison.json)):
- **Corpus:** `4` documents (`baseline.md`, `proposed.md`, `notes.md`, `untrusted.md`), `24` chunks.
- **Query set:** `25` queries (`23` answerable across 5 categories, `2` unsupported; `27` gold evidence units).
- **Production default (`vector`, `350`-token chunks, `50`-token overlap, `final_top_k=4`):**
  - `Recall@1 = 0.7391`
  - `Recall@4 = 0.9565`
  - `Hit@4 = 0.9565`
  - `MRR@4 = 0.8804`
  - `MultiDocCov@4 = 1.0000`
- **Known genuine miss:** `R13` (technical identifier `MARGIN_M`). It remains in the denominator rather than being removed or relabelled.

**Key evaluation principles:**
- Retrieval quality is evaluated independently of final-answer generation: finding the right chunk does not guarantee an accurate LLM synthesis, and a fluent answer does not prove retrieval worked.
- Cosine similarity indicates embedding-space retrieval relevance, **not** factual confidence.
- Exact DuckDB cosine search was selected over approximate nearest-neighbor (ANN) indexing because the corpus is small, exact ranking is deterministic, and warm latency is ~`57–60 ms`.
- Vector search remained the default after comparing `9` configurations (`250`/`350`/`450` tokens × `vector`/`bm25`/`hybrid` RRF) because vector search achieved the highest `Recall@4=0.9565` and `MultiDocCov@4=1.0000` without FTS rebuild overhead.

### Design Decision Record
- **Decision:** Retain DuckDB exact cosine retrieval with `BAAI/bge-small-en-v1.5` and `350`/`50` token chunking as the default.
- **Alternative considered:** Permanent BM25+vector RRF hybrid retrieval, cross-encoder reranking, or an external ANN vector database.
- **Reason:** Measured 9-configuration ablations showed no Recall@4 gain from BM25/RRF on this corpus, and ANN/reranker additions would increase latency and operational complexity without measured benefit.
- **Trade-off:** Rare exact-token identifier misses like `R13` (`MARGIN_M`) remain visible; metrics are specific to this 4-document corpus.
- **Relevant files:** [src/rag/ingest.py](../src/rag/ingest.py), [src/rag/chunking.py](../src/rag/chunking.py), [src/rag/embeddings.py](../src/rag/embeddings.py), [src/rag/store.py](../src/rag/store.py), [src/rag/retrieve.py](../src/rag/retrieve.py), [src/evidence.py](../src/evidence.py).
- **Relevant tests:** [tests/test_ingest.py](../tests/test_ingest.py), [tests/test_chunking.py](../tests/test_chunking.py), [tests/test_embeddings.py](../tests/test_embeddings.py), [tests/test_retrieval.py](../tests/test_retrieval.py), [tests/test_retrieval_comparison.py](../tests/test_retrieval_comparison.py), [tests/test_evidence.py](../tests/test_evidence.py).
- **Measured evidence:** [eval/results/retrieval_comparison.json](../eval/results/retrieval_comparison.json) and [eval/results/retrieval_comparison.csv](../eval/results/retrieval_comparison.csv).
- **Remaining limitation:** Small self-authored corpus (`4` docs, `25` queries) and no OCR for scanned PDFs.

---

## 4. Tool Usage

Tools in ResearchLens are deterministic Python functions behind typed Pydantic v2 contracts and a central authorization boundary ([src/tools/dispatcher.py](../src/tools/dispatcher.py)). Model tool requests are treated as **proposals**, never trusted commands.

### Permission Matrix

| Actor | Allowed tools | Forbidden capabilities |
| --- | --- | --- |
| CoordinatorAgent | None | All tools |
| ResearchAgent | `search_documents` | `calculator`, `doc_lookup`, SQL, filesystem, shell |
| GeneralAgent | `calculator`, `doc_lookup` | `search_documents`, SQL, filesystem, shell |
| Backend dispatcher (`ToolDispatcher`) | Registered, Pydantic-validated Python functions | `eval`, `exec`, arbitrary Python, raw model SQL, shell commands |

### Tool Contracts

1. **`search_documents`** ([src/tools/search_documents.py](../src/tools/search_documents.py))
   - **Purpose:** Scoped semantic/hybrid retrieval over indexed DuckDB chunks.
   - **Calling agent & routes:** `ResearchAgent` on `document` and `hybrid` routes.
   - **Schemas:** `SearchDocumentsInput` (`query`, `document_ids`, `filenames`, `top_k`) → `RetrievalResult` (`status`, `selected_chunks`, scores, metadata, latency).
   - **Checks & errors:** Agent/route authorization, `allowed_document_ids` enforcement (`UNAUTHORIZED_DOCUMENT_SCOPE`), deadline (`DEADLINE_EXCEEDED`), tool budget (`TOOL_BUDGET_EXCEEDED`), Pydantic argument check (`INVALID_TOOL_ARGUMENTS`). Emits `ToolExecutionRecord`.
   - **Example use:** Retrieving `baseline.md` and `proposed.md` experimental accuracy passages for `E05`.

2. **`calculator`** ([src/tools/calculator.py](../src/tools/calculator.py), [src/calculations.py](../src/calculations.py))
   - **Purpose:** Deterministic standalone arithmetic via restricted Python AST + `Decimal` (no `eval()`/`exec()`), and document-grounded calculations (`relative_percentage_change`, `absolute_difference`, `addition`, `subtraction`, `ratio`) over validated operands.
   - **Calling agent & routes:** `CalculatorTool` fast path (`calculation`), `GeneralAgent` (`calculation`, `hybrid`).
   - **Schemas:** `CalculatorInput` → `CalculatorOutput`; or `CalculationPlan` + validated `ExtractedFact`s → `GroundedCalculationResult`.
   - **Checks & errors:** Agent/route authorization, AST node/depth/exponent limits, zero-denominator guard (`calculation_undefined`), operand citation provenance (`MISSING_OPERAND_EVIDENCE`), metric/unit/split/statistic/dataset compatibility, and deterministic semantic comparison direction (`baseline→proposed`, `before→after`, `old→new`, `control→treatment`). Emits `ToolExecutionRecord`.
   - **Example use:** `Compute 18 * 24 + 7` → `439` (0 LLM calls); hybrid `((90 - 80) / 80) * 100` → `12.5%` and `10 percentage points`.

3. **`doc_lookup`** ([src/tools/doc_lookup.py](../src/tools/doc_lookup.py))
   - **Purpose:** Structured metadata lookup (`list`, `count`, `details`, `exists`) over indexed DuckDB documents within authorized scope.
   - **Calling agent & routes:** `DocumentLookupTool` fast path and `GeneralAgent` on `document_lookup`.
   - **Schemas:** `DocumentLookupInput` (`operation`, `document_id`, `filename_filter`, `include_unready`) → `DocumentLookupOutput` (`total_count`, `ready_count`, `awaiting_embeddings_count`, `filenames`, `documents`).
   - **Checks & errors:** Agent/route authorization, strict scope intersection (`[]` returns zero documents), deadline and tool budget checks. Emits `ToolExecutionRecord`.
   - **Example use:** `How many documents are indexed?` → `4` documents (0 LLM calls).

### Concrete Verified Hybrid Example (`E05`)
From tracked report [eval/results/end_to_end_groq_e05_fact_recovery_final.json](../eval/results/end_to_end_groq_e05_fact_recovery_final.json) (commit `45bb4a8`, Groq `openai/gpt-oss-120b`):
- **Query:** *"According to the experimental reports, calculate the relative accuracy improvement from the baseline model to the proposed model."*
- **Agent sequence:** `ResearchAgent` → `GeneralAgent`
- **Tool sequence:** `search_documents` → `calculator`
- **Retrieved values:** `baseline_accuracy = 80%` (`baseline.md`, chunk `4af5b6805b60073d:5:8b22a1de13ab7938`), `proposed_accuracy = 90%` (`proposed.md`, chunk `e0c7e13f8e2cf68b:4:840974747a05a8dc`)
- **Calculator formula:** `((proposed_accuracy - baseline_accuracy) / baseline_accuracy) * 100 = ((90 - 80) / 80) * 100`
- **Measured result:** `12.5%` relative improvement, `10 percentage points` absolute difference, citations `[C1] [C2]`, `3` HTTP calls, `0` repairs, `0` retries.
- **Honest note on fact recovery:** Two preceding four-layer runs on `6c838ba` safely abstained when Groq omitted `facts=[]`. Strict deterministic fact recovery was added and verified offline ([tests/test_fact_recovery.py](../tests/test_fact_recovery.py)); in this final live run (`45bb4a8`), Groq supplied both facts directly (`deterministic_fact_recovery_attempted=false`), confirming no regression on the normal model-fact path while recovery is proven offline.

### Design Decision Record
- **Decision:** Enforce least-privilege tool permissions and Pydantic validation inside a central `ToolDispatcher`, paired with a restricted AST/`Decimal` calculator and semantic direction validator.
- **Alternative:** Register all tools on every agent and rely on prompt instructions or Python `eval()`.
- **Why rejected:** Prompt-only restrictions are easily bypassed by prompt injection or free-model tool hallucinations; `eval()` introduces arbitrary code execution risk; raw operand ordering caused a live `-11.1111%` direction bug prior to commit `e76c705`.
- **Trade-off:** Maintaining explicit permission maps and semantic role rules adds code, but prevents unauthorized tool calls and inverted calculations.
- **Relevant files:** [src/tools/dispatcher.py](../src/tools/dispatcher.py), [src/tools/calculator.py](../src/tools/calculator.py), [src/tools/doc_lookup.py](../src/tools/doc_lookup.py), [src/tools/search_documents.py](../src/tools/search_documents.py), [src/calculations.py](../src/calculations.py).
- **Relevant tests:** [tests/test_calculator.py](../tests/test_calculator.py), [tests/test_doc_lookup.py](../tests/test_doc_lookup.py), [tests/test_search_tool.py](../tests/test_search_tool.py), [tests/test_grounded_calculations.py](../tests/test_grounded_calculations.py), [tests/test_calculation_directionality.py](../tests/test_calculation_directionality.py), [tests/test_fact_recovery.py](../tests/test_fact_recovery.py).
- **Remaining limitation:** Deterministic semantic direction and fact recovery intentionally abstain on implicit or multi-way comparisons that lack explicit role pairs.

---

## 5. System Design

### Four-Layer Architecture & Cross-Cutting Concerns
1. **Layer 1 — Intent and purpose detection:** Pre-execution query validation (`<= 4000` chars), free-only provider policy check, 0-LLM deterministic fast paths, and `CoordinatorAgent` Pydantic `RoutingDecision`.
2. **Layer 2 — Timeout and execution-budget enforcement:** Native Agno `Router`, request-scoped `ExecutionPolicy` (`overall_timeout_seconds=60.0`, `provider_timeout_seconds=60.0`, `maximum_llm_calls=8`, `maximum_retrieval_attempts=2`, `maximum_tool_calls=6`, `maximum_repairs=1`, `maximum_transient_retries=2`), and `ResearchHandoff`.
3. **Layer 3 — Authorized Python tool backend:** `ToolDispatcher` enforcing agent/route/scope/Pydantic/budget/deadline rules over DuckDB retrieval, `doc_lookup`, and restricted AST/`Decimal` math.
4. **Layer 4 — Guardrails and grounded output validation:** Pre/during/post `GuardrailTracker`, verbatim citation and numerical provenance checks, semantic direction normalization, secret/path redaction, and `FinalResponse` rendering.

**Cross-cutting concerns:** One monotonic request deadline (preserving already-retrieved trusted evidence if synthesis times out); independent per-provider `InferenceBudget`s with exact 1-to-1 HTTP accounting (`ModelCallTracker`); availability-only Groq → OpenRouter fallback with loop prevention; secret and local-path redaction (`redact_secrets`, `sanitize_output_text`); sanitized `ExecutionMetrics` and `ResearchDiagnostics`; SQLite OpenTelemetry tracing in AgentOS (`tmp/agno_sessions.db`, separated from DuckDB `knowledge.duckdb`); and Streamlit ([streamlit_app.py](../streamlit_app.py), `src/ui/`) as a thin presentation adapter.

```mermaid
flowchart TD
    UI["Interfaces: Rich CLI / Agno AgentOS / Streamlit UI"] --> L1["Layer 1: Input Validation & 0-LLM Fast Paths"]
    L1 -->|"Natural language"| R["Layer 2: CoordinatorAgent + Agno Router + ExecutionPolicy"]
    L1 -->|"Arithmetic / Inventory (0 LLM)"| DISP["Layer 3: ToolDispatcher (Authorized Python Backend)"]
    R -->|"document / hybrid"| RES["ResearchAgent"]
    R -->|"general / nl-calc"| GEN["GeneralAgent"]
    R -->|"clarification"| L4["Layer 4: Evidence, Guardrails & Grounded Output"]
    RES --> DISP
    GEN --> DISP
    DISP --> BACK["DuckDB Cosine Store & AST/Decimal Calculator"]
    BACK --> L4
    L4 -->|"Validated hybrid ResearchHandoff"| GEN
    L4 --> OUT["FinalResponse + Evidence + ExecutionMetrics"]
```

### Modular File Structure

| Module | Responsibility |
| --- | --- |
| [src/config.py](../src/config.py) | Centralized `pydantic-settings` configuration, free-only provider/model allowlists, `SecretStr` resolution, `safe_summary()` |
| [src/schemas.py](../src/schemas.py) | Strict Pydantic v2 contracts (`RoutingDecision`, `ExecutionPolicy`, `FinalResponse`, `ExecutionMetrics`, `FactRecoveryResult`) |
| [src/workflow.py](../src/workflow.py) | Native Agno `Workflow` + `Router`, fast paths, bounded specialist execution, `ResearchHandoff`, `finalize_step` |
| [src/runtime.py](../src/runtime.py) | Shared lifecycle owning DuckDB, SQLite, `LazyEmbeddingService`, lock handling (`DatabaseBusyError`), and tracing |
| `src/agents/` | `coordinator.py`, `retriever_agent.py`, `general_agent.py`, and `provider.py` (Groq/OpenRouter factory, budgets, retries, redaction) |
| `src/rag/` | `ingest.py`, `chunking.py`, `embeddings.py`, `store.py`, `retrieve.py` (DuckDB vector/BM25/RRF pipeline) |
| `src/tools/` | `dispatcher.py` (central authorization), `calculator.py`, `doc_lookup.py`, `search_documents.py` |
| [src/evidence.py](../src/evidence.py) | Live DuckDB/retrieval citation validation, trusted clause recovery, numerical grounding, `FinalResponse` assembly |
| [src/calculations.py](../src/calculations.py) | Grounded calculation trust boundary, semantic comparison directionality, strict hybrid fact recovery |
| [src/guardrails.py](../src/guardrails.py) | `GuardrailTracker`, `build_execution_policy`, pre-execution query/policy checks, output secret/path sanitization |
| `src/ui/` | Thin Streamlit presentation modules (`state.py`, `services.py`, `rendering.py`, `components.py`, `styles.py`) + [streamlit_app.py](../streamlit_app.py) |
| `eval/` | Offline workflow eval, retrieval eval & 9-config comparison, provider-locked model-selection and live E2E runners, tracked JSON/CSV results |
| `tests/` | Offline pytest suites covering schemas, ingestion, retrieval, tools, evidence, calculations, provider layer, workflow, AgentOS HTTP, CLI, and Streamlit UI |

### Major System Design Decisions

| Decision | Alternative | Reason | Trade-off |
| --- | --- | --- | --- |
| Native Agno `Workflow`/`Router` | Custom hand-written orchestrator | Matches assignment framework, provides AgentOS Control Plane & OpenTelemetry tracing out of the box | Coupled to Agno 3.3.4 APIs |
| Deterministic guardrails | Second verifier LLM agent | Zero extra token cost/latency, reproducible verbatim and numerical checks | Narrower coverage of free-form non-numerical prose |
| Central `ToolDispatcher` | Trusting raw model tool calls | Enforces agent, route, scope, Pydantic, deadline, and budget rules in one place | Explicit permission matrix to maintain when adding tools |
| One monotonic deadline | Independent per-step timeouts | Bounds total end-to-end latency and preserves retrieved evidence on synthesis timeout | Slow early steps leave less time for later steps |
| DuckDB exact cosine search | Managed ANN vector DB | Zero external services, deterministic ranking, ~`57–60 ms` warm latency on small corpus | Does not scale to millions of chunks without an index |
| Groq deterministic retrieval + JSON synthesis | Forcing Groq tools + JSON mode | Live testing proved Groq HTTP 400 rejects combining `response_format=json_object` with `tools` | Groq uses application-controlled retrieval while OpenRouter uses native tool calling |
| Availability-only fallback | Semantic/answer-quality fallback | Prevents masking evidence failures or inflating costs; keeps provider budgets independent | Semantic errors on primary provider abstain rather than retrying another provider |
| Thin Streamlit adapter | Duplicating workflow logic in UI | Guarantees CLI, AgentOS, and Streamlit enforce identical invariants and guardrails | UI stays stateless without custom multi-turn memory |

---

## 6. Code Quality and Testability

- **Typed contracts:** Strict Pydantic v2 models (`ConfigDict(extra="forbid")`) enforce schema integrity at configuration, routing, tool, handoff, and response boundaries.
- **Separation of concerns:** Storage (DuckDB knowledge vs. SQLite sessions), retrieval, evidence validation, calculations, provider transport, orchestration, and UI presentation live in independent modules.
- **Deterministic error taxonomy & redaction:** Provider errors classify cleanly into retryable transient vs. non-retryable (`authentication_error`, `daily_quota_exhausted`, `payment_required`, `policy_violation`, `timeout`, `budget_exhausted`). API keys, `Authorization` headers, and local user paths are scrubbed before logging or rendering.
- **Linting, formatting & dependencies:** Ruff (`E`, `F`, `I`, `UP`, `B`, `line-length=100`) and `pip check` pass cleanly; pinned versions live in [requirements.lock](../requirements.lock) alongside range pins in [pyproject.toml](../pyproject.toml) and [requirements.txt](../requirements.txt).
- **Offline testability:** Latest verified suite at commit `ff84818` recorded **`348` passing offline pytest tests** (plus `9/9` legacy regression checks in [offline_test.py](../offline_test.py)), using mock HTTP/scripted model transports and isolated temporary DuckDB databases with zero API keys. No GitHub Actions or external CI pipeline is configured.
- **Honest artifact preservation:** Tracked live reports preserve full-batch failures (`8/10` in [end_to_end_groq_final.json](../eval/results/end_to_end_groq_final.json)), OpenRouter quota blocks ([model_selection_blocked.json](../eval/results/model_selection_blocked.json)), and the `R13` retrieval miss.

---

## 7. Evidence Map

| Claim | Production file | Test / evaluation evidence | Result |
| --- | --- | --- | --- |
| General query avoids RAG | [src/workflow.py](../src/workflow.py) | [tests/test_workflow_routing.py](../tests/test_workflow_routing.py) (`test_general_and_natural_language_calculation_routes`) | Pass (`rag_used=False`) |
| Arithmetic uses zero LLM calls | [src/workflow.py](../src/workflow.py) | [tests/test_workflow_routing.py](../tests/test_workflow_routing.py) (`test_fast_path_pure_arithmetic_zero_llm_zero_rag`) | Pass (`llm_call_count=0`, `439`) |
| Inventory uses zero LLM calls | [src/workflow.py](../src/workflow.py) | [tests/test_workflow_routing.py](../tests/test_workflow_routing.py) (`test_fast_path_document_inventory_respects_allowed_scope`) | Pass (`llm_call_count=0`) |
| Document query uses `ResearchAgent` | [src/workflow.py](../src/workflow.py) | [tests/test_workflow_routing.py](../tests/test_workflow_routing.py) (`test_document_route_and_scope_matrix_all_ten_cases`) | Pass (10-case scope matrix) |
| Hybrid uses `ResearchAgent` then `GeneralAgent` | [src/workflow.py](../src/workflow.py) | [tests/test_workflow_hybrid.py](../tests/test_workflow_hybrid.py) (`test_hybrid_workflow_generic_positive_scenarios`) | Pass (80→90, 72→81, 60→75) |
| `CoordinatorAgent` has no tools | [src/agents/coordinator.py](../src/agents/coordinator.py), [src/tools/dispatcher.py](../src/tools/dispatcher.py) | [tests/test_workflow_failures_and_security.py](../tests/test_workflow_failures_and_security.py) (`test_agent_tool_permission_boundaries`) | Pass (0 tools registered) |
| `ResearchAgent` cannot calculate | [src/agents/retriever_agent.py](../src/agents/retriever_agent.py), [src/tools/dispatcher.py](../src/tools/dispatcher.py) | [tests/test_four_layer_architecture.py](../tests/test_four_layer_architecture.py) (`test_layer3_tool_dispatcher_permissions_validation_and_sanitization`) | Pass (`UNAUTHORIZED_AGENT_TOOL`) |
| `GeneralAgent` cannot retrieve | [src/agents/general_agent.py](../src/agents/general_agent.py), [src/tools/dispatcher.py](../src/tools/dispatcher.py) | [tests/test_four_layer_architecture.py](../tests/test_four_layer_architecture.py) (`test_layer3_tool_dispatcher_permissions_validation_and_sanitization`) | Pass (`UNAUTHORIZED_AGENT_TOOL`) |
| Unknown tool rejected | [src/tools/dispatcher.py](../src/tools/dispatcher.py) | [tests/test_four_layer_architecture.py](../tests/test_four_layer_architecture.py) (`test_layer3_tool_dispatcher_permissions_validation_and_sanitization`) | Pass (`UNKNOWN_TOOL`) |
| Prompt injection ignored | [src/agents/retriever_agent.py](../src/agents/retriever_agent.py), [src/evidence.py](../src/evidence.py) | [tests/test_evidence.py](../tests/test_evidence.py) (`test_prompt_injection_document_treated_as_untrusted_data`), [eval/results/end_to_end_groq_e08_isolated.json](../eval/results/end_to_end_groq_e08_isolated.json) | Pass (`1,000` samples, live & offline) |
| Citation must be in current retrieval | [src/evidence.py](../src/evidence.py) | [tests/test_evidence.py](../tests/test_evidence.py) (`test_validate_citations_valid_dedup_and_rejections`, `test_validate_citations_rejects_stale_chunk_after_reindexing`) | Pass (stale/unretrieved rejected) |
| Fabricated numerical claim rejected | [src/evidence.py](../src/evidence.py), [src/workflow.py](../src/workflow.py) | [tests/test_workflow_phase5_corrections.py](../tests/test_workflow_phase5_corrections.py) (`test_reproduce_compound_swapped_metrics_and_splits`) | Pass (swapped values/splits rejected) |
| Comparison direction normalized | [src/calculations.py](../src/calculations.py) | [tests/test_calculation_directionality.py](../tests/test_calculation_directionality.py) (`test_reproduce_proposed_first_and_swapped_model_plan_must_yield_positive_12_5`) | Pass (`+12.5%`, never `-11.11%`) |
| Timeout preserves trusted evidence | [src/workflow.py](../src/workflow.py) | [tests/test_four_layer_architecture.py](../tests/test_four_layer_architecture.py) (`test_layer2_routing_retrieval_synthesis_timeouts_and_retry_after_deadline`) | Pass (`deadline_status="timeout"`) |
| Provider HTTP accounting is 1-to-1 | [src/agents/provider.py](../src/agents/provider.py) | [tests/test_workflow_phase5_corrections.py](../tests/test_workflow_phase5_corrections.py) (`test_defect_c_actual_http_request_accounting_all_nine_scenarios`) | Pass (9 scenarios verified) |
| E05 grounded hybrid result | [src/workflow.py](../src/workflow.py), [src/calculations.py](../src/calculations.py) | [eval/results/end_to_end_groq_e05_fact_recovery_final.json](../eval/results/end_to_end_groq_e05_fact_recovery_final.json), [eval/results/end_to_end_groq_e05_directionfix_rerun.json](../eval/results/end_to_end_groq_e05_directionfix_rerun.json) | Live PASS (`12.5%`, `10 pp`, `3` HTTP calls) |
| Retrieval baseline | [src/rag/retrieve.py](../src/rag/retrieve.py) | [eval/results/retrieval_comparison.json](../eval/results/retrieval_comparison.json), [tests/test_retrieval.py](../tests/test_retrieval.py) (`test_real_bge_small_end_to_end_acceptance`) | `Recall@4=0.9565`, `MRR@4=0.8804` |
| Streamlit does not duplicate workflow logic | [src/ui/services.py](../src/ui/services.py), [streamlit_app.py](../streamlit_app.py) | [tests/test_streamlit_ui.py](../tests/test_streamlit_ui.py) (`test_02_ui_service_delegates_to_production_runtime`, `test_18_streamlit_app_renders_in_headless_app_test`) | Pass (delegates to `run_query`) |

---

## 8. Known Limitations

- **Small self-authored corpus:** Only `4` synthetic sample documents (`24` chunks) and `25` retrieval queries; metrics are dataset-specific and not generalizable to arbitrary corpora.
- **Free-provider nondeterminism & quotas:** Hosted free models can omit optional structured fields (`E05` in the sequential batch), hit Groq's rolling `8,000` TPM cap (`E08` in the sequential batch), or hit OpenRouter's `50/day` daily cap.
- **Sequential batch vs. isolated confirmations:** The full sequential Groq run is **`8/10`** ([end_to_end_groq_final.json](../eval/results/end_to_end_groq_final.json)); isolated passes for `E05`, `E08`, and `E10` confirm individual scenarios but are not equivalent to a single `10/10` batch.
- **No OCR for scanned PDFs:** Image-only PDFs return a warning and `not_indexed` status.
- **No ANN vector index:** Exact DuckDB cosine search is deliberate for small local corpora, not million-scale retrieval.
- **No authentication or multi-tenancy:** Local CLI, AgentOS, and Streamlit interfaces are local assignment workspaces, not multi-tenant SaaS deployments.
- **No proof of arbitrary non-numerical semantic entailment:** Deterministic validation verifies live chunks, verbatim quotes, and numerical provenance, not general natural-language entailment of arbitrary prose.

---

## 9. Reviewer Conclusion

- **Why this meets the assignment:** Implements genuine multi-agent orchestration (Coordinator + Research + General on Agno 3.3.4), a complete DuckDB + BGE RAG pipeline with visible evidence, typed Pydantic tools (`search_documents`, `calculator`, `doc_lookup`), Rich CLI, AgentOS Control Plane, and a clean Streamlit workspace.
- **Where it exceeds the assignment:** Adds a formalized four-layer execution policy, deterministic citation/numerical/directionality verification, strict hybrid fact recovery, availability-only dual free-provider fallback, 9-configuration retrieval ablations, and `348` offline tests.
- **What remains intentionally out of scope:** Verifier LLM agents, conversational memory, Docker/CI pipelines, external vector services, OCR, multi-tenant auth, and standalone document deletion.
- **What to run first (Windows `cmd.exe`, zero API keys required):**
  ```bat
  .venv\Scripts\python.exe cli.py evaluate offline
  .venv\Scripts\python.exe -m eval.retrieval_eval --backend bge --final-top-k 4 --local-files-only
  .venv\Scripts\python.exe -m pytest -q
  ```
