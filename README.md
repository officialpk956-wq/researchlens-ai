# ResearchLens AI

**Evidence-grounded multi-agent AI research assistant built on Agno 3.3.4, DuckDB exact cosine retrieval (`BAAI/bge-small-en-v1.5`), and deterministic citation/calculation verification—where untrusted LLM outputs can never fabricate quotes, swap comparison direction, or bypass provenance.**

---

## 1. Run It in 3 Commands (Windows `cmd.exe`)

Copy `.env.example` to `.env` and add free hosted keys (`GROQ_API_KEY` primary; `OPENROUTER_API_KEY` free availability fallback; never commit `.env`). Offline arithmetic, document inventory, retrieval, and all `348` pytest tests require **zero** API keys.

```bat
REM 1. Create venv and install pinned dependencies
python -m venv .venv && .venv\Scripts\python.exe -m pip install -r requirements.lock

REM 2. Ingest the 4 sample documents into local DuckDB with BGE-small-en-v1.5 embeddings
.venv\Scripts\python.exe cli.py ingest data\sample_docs --backend bge --local-files-only

REM 3. Ask a question via Rich CLI, launch Streamlit UI, or launch Agno AgentOS Control Plane
.venv\Scripts\python.exe cli.py ask "Compute 18 * 24 + 7"
.venv\Scripts\python.exe cli.py ui --provider groq --model openai/gpt-oss-120b --local-files-only
.venv\Scripts\python.exe cli.py serve --provider groq --model openai/gpt-oss-120b --host 127.0.0.1 --port 7777 --local-files-only
```

Connect **https://os.agno.com** to `http://127.0.0.1:7777` to inspect live sessions, runs, and OpenTelemetry trace trees. For deterministic offline workflow verification (0 HTTP calls), run `.venv\Scripts\python.exe cli.py evaluate offline`.

### Streamlit Local Research Workspace
ResearchLens includes a thin, localhost-bound Streamlit UI (`streamlit_app.py` + `src/ui/`) over the exact same four-layer Agno runtime—duplicating zero routing, retrieval, calculation, provider fallback, or guardrail logic.

> *Screenshot placeholder:* Save a local screenshot at `docs/assets/streamlit_workspace.png` after launching the UI and embed it here (`![ResearchLens AI Streamlit Workspace](docs/assets/streamlit_workspace.png)`).

- **Launch (Windows `cmd.exe`, localhost `127.0.0.1:8501`, no public tunneling):**
  ```bat
  .venv\Scripts\python.exe cli.py ui --provider groq --model openai/gpt-oss-120b --local-files-only
  ```
  Or directly: `.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1`
- **Features:** ChatGPT-style stateless workspace with 7 sample-query buttons, free-only Groq/OpenRouter selector (readiness status without exposing keys, availability-only fallback notice), `.pdf`/`.md`/`.txt` upload & SHA-256 deduplicated ingestion tab (10 MB cap, temp files deleted immediately), expandable `Evidence and citations`, deterministic calculation summary, four-layer status strip, and sanitized `Execution details`.
- **Privacy & limitations:** API keys are read only from local `.env` and never stored in browser session state; requests are stateless (no hidden conversational memory); no fake token streaming; standalone CLI/UI document deletion is intentionally omitted. The UI trust boundary is summarized in [the PRD](docs/ResearchLens_PRD.md#fr-11-interfaces).

---

## 2. Four-Layer Architecture & Request Flow

ResearchLens preserves native **Agno 3.3.4** (`Workflow`, `Router`, `Agent`, `AgentOS`) organized into four explicit layers:

- **Layer 1 — Input, Intent & Purpose:** Query validation (`<= 4000` chars), zero-LLM deterministic fast paths (pure arithmetic, document inventory), and `CoordinatorAgent` producing a Pydantic `RoutingDecision` (`route`, `purpose`, `requires_retrieval`, `required_tools`, `document_scope`, `routing_reason`, `confidence`).
- **Layer 2 — Orchestration & Policy:** Native Agno `Router` step selection, `ExecutionPolicy` limits, route/tool compatibility enforcement, and application-controlled `ResearchHandoff`.
- **Layer 3 — Retrieval & Authorized Tools:** Scoped DuckDB exact cosine search, central `ToolDispatcher` authorization, restricted AST `Decimal` calculator, and `doc_lookup`.
- **Layer 4 — Validation & Response:** Verbatim citation/chunk validation, numerical fact/metric/unit/split/direction verification, secret/path redaction, and `FinalResponse` rendering with visible `Evidence`.

**Cross-cutting concerns** apply across all layers rather than as isolated stages: one monotonic overall request deadline (`60s`), independent per-provider budgets, single-owner bounded retries/repairs, pre/during/post guardrails, OpenTelemetry tracing + `ExecutionMetrics`, secret redaction, and availability-only provider fallback.

```mermaid
flowchart TD
    Q["User Query (Rich CLI / AgentOS)"] --> PRE["Layer 1: Input Validation & Deterministic Fast Paths"]
    PRE -->|"Pure arithmetic / inventory (0 LLM)"| TOOLS["Layer 3: DuckDB / Calculator / doc_lookup"]
    PRE -->|"Natural-language query"| COORD["Layer 1-2: CoordinatorAgent + Agno Router"]
    COORD -->|"document / hybrid"| RES["ResearchAgent (search_documents only)"]
    COORD -->|"general / nl-calc"| GEN["GeneralAgent (calculator & doc_lookup)"]
    COORD -->|"clarification"| VAL["Layer 4: Evidence, Guardrail & Output Validation"]
    RES --> TOOLS
    GEN --> TOOLS
    TOOLS --> VAL
    VAL -->|"hybrid (>=2 validated operands)"| GEN
    VAL --> FIN["FinalResponse: Answer, Visible Evidence, or Abstention"]
```

---

## 3. Complete Request Lifecycle (Real Hybrid `E05` Example)

1. **Validate query & scope:** Confirm non-empty string (`<= 4000` chars), free-only provider policy, and authorized document scope.
2. **Check deterministic fast paths:** Pure arithmetic and document inventory execute directly with `0` LLM calls; natural-language queries proceed to routing.
3. **Classify intent:** `CoordinatorAgent` returns a Pydantic-validated `RoutingDecision`.
4. **Select workflow steps:** Native Agno `Router` dispatches to the permitted specialist step(s).
5. **Retrieve evidence:** `ResearchAgent` executes scoped DuckDB cosine search (`search_documents`) when `requires_retrieval=True`.
6. **Reason or plan calculation:** `GeneralAgent` handles general knowledge or proposes a structured `HybridCalculationDecision` over validated facts.
7. **Authorize & execute tools:** `ToolDispatcher` verifies registration, agent/route permissions, scope, Pydantic inputs, budget, and deadline before running Python tools.
8. **Validate evidence & math:** Deterministic code verifies verbatim quotes, live DuckDB chunks, metric/unit/split compatibility, and semantic comparison direction.
9. **Assemble `FinalResponse`:** Expose `route`, `agent`/`agents_used`, `rag_used`, `retrieved_chunks`, `tools_used`, `answer`, `status`, and `execution_metrics`.
10. **Persist trace:** Agno `AgentOS` stores the session and OpenTelemetry trace tree in `tmp/agno_sessions.db`.

**Concrete measured example (`E05`, Groq `openai/gpt-oss-120b`, live CLI & AgentOS pass, `3` HTTP calls, `4,508 ms`):**
- **Query:** *"According to the experimental reports, calculate the relative accuracy improvement from the baseline model to the proposed model."*
- **Execution:** `route=hybrid` → `ResearchAgent` → `search_documents` → validated `baseline_accuracy=80%` (`baseline.md`) and `proposed_accuracy=90%` (`proposed.md`) → `GeneralAgent` → `calculator` (`((90 - 80) / 80) × 100`).
- **Measured output:** `From 80% to 90%: 12.5% relative improvement (10 percentage points).` with `[C1] baseline.md` (`cosine=0.6468`) and `[C2] proposed.md` (`cosine=0.6305`) in `Evidence`.

---

## 4. Deterministic vs. Probabilistic Boundary

> **The model proposes; the application verifies and executes.**

| Probabilistic LLM Responsibilities | Deterministic Application Responsibilities |
|---|---|
| Interpret natural-language intent | Enforce route, agent, and tool permissions (`ToolDispatcher`) |
| Reformulate a retrieval query (bounded) | Compute effective document scope (never broadened) |
| Extract candidate numerical facts | Execute scoped DuckDB exact cosine retrieval |
| Suggest a calculation plan | Validate all Pydantic v2 schemas (`extra="forbid"`) |
| Draft a natural-language answer | Verify verbatim quotes and live DuckDB `chunk_id`s |
| Emit structured JSON output | Verify facts, metrics, units, splits, statistics, and datasets |
| — | Normalize semantic calculation direction (`from X to Y`) |
| — | Execute restricted AST `Decimal` calculations (no `eval`) |
| — | Strip or abstain on unsupported numerical claims |
| — | Enforce monotonic deadline, per-provider budgets, and retries |
| — | Render the final `Evidence` section and redact secrets/paths |

---

## 5. System Invariants

All 16 invariants are enforced deterministically and backed by offline regression tests across `tests/test_four_layer_architecture.py`, the workflow suites, provider tests, evidence tests, and grounded-calculation tests:

1. General queries do not invoke RAG.
2. Pure arithmetic and document inventory use zero LLM calls.
3. Every document answer contains an `Evidence` section.
4. Every citation belongs to the authorized current retrieval.
5. Every quoted passage exists verbatim in the trusted stored chunk.
6. Numerical facts must match trusted source context.
7. `ResearchAgent` can retrieve but cannot calculate.
8. `GeneralAgent` can calculate and inspect document metadata but cannot retrieve.
9. `CoordinatorAgent` has no tools.
10. No model-generated Python, SQL, shell, or filesystem instruction is executed.
11. Grounded calculation cannot run without validated operands and citations.
12. Provider failure never broadens document scope.
13. Provider fallback is availability-only.
14. Every actual provider HTTP request is counted exactly once.
15. Ambiguity results in clarification or abstention, never guessing.
16. Comparison direction is derived from semantic roles and the query, never retrieval/list order.

---

## 6. Tool Authorization Matrix & Contracts

| Actor | Allowed Tools | Explicitly Forbidden |
|---|---|---|
| **CoordinatorAgent** | None | All business tools, raw SQL, filesystem, shell |
| **ResearchAgent** | `search_documents` | `calculator`, `doc_lookup`, `candidate_output`, raw SQL, filesystem, shell |
| **GeneralAgent** | `calculator`, `doc_lookup` | `search_documents`, raw SQL, filesystem, shell |
| **Workflow Backend** | Registered, Pydantic-validated Python functions | Arbitrary model-generated execution (`eval`/`exec`/SQL/shell) |

- **Decision:** Least-privilege tools per agent. **Alternative:** Give every agent all tools. **Why rejected:** Larger attack surface, unpredictable free-model tool selection, and weaker traces. **Trade-off:** More explicit orchestration (`ResearchHandoff`), but safer and easier to test.
- **Structured I/O:** `search_documents` (`query`, `document_ids`, `filenames`, `top_k` → `RetrievalResult` chunks with ID/doc/filename/text/section/score); `calculator` (validated grounded plan or restricted AST expression → value, unit, formula, absolute difference, citations/status); `doc_lookup` (metadata operation + authorized scope → counts and `DocumentMetadata`). The authorization and acceptance rules are defined in [the PRD](docs/ResearchLens_PRD.md#fr-06-structured-tool-execution).

---

## 7. Groundedness Definition & Failure Taxonomy

### What "Grounded" Means Here
A document-based answer is grounded **only** when all nine conditions hold: (1) supporting chunks came from the current authorized retrieval; (2) each citation references a live DuckDB chunk; (3) the quote exists verbatim in trusted chunk text; (4) document and section metadata are retained; (5) numerical values and units match the trusted clause; (6) metric, split, statistic, and dataset qualifiers are compatible; (7) calculation operands have validated provenance; (8) comparison direction matches the user's semantic request; and (9) the final response includes an `Evidence` section. **Explicit limitation:** deterministic validation does **not** prove arbitrary semantic entailment of all non-numerical prose.

- **Deterministic fact recovery (hybrid fallback):** **Decision:** recover candidate numerical facts deterministically from already-validated citations when a free model omits `facts` (`facts=[]`), then re-validate every recovered fact through the existing Phase 4 trust boundary. **Alternative:** retry the LLM or accept repeated abstention. **Why:** free models can omit structured facts even when returning valid citations; strict recovery improves availability without adding an LLM call or weakening provenance. **Trade-off:** supports only explicitly represented, unambiguous numerical relations and otherwise abstains.

### Failure Taxonomy (All User-Facing Provider Errors Are Sanitized)

| Failure Mode | Deterministic Handling |
|---|---|
| Invalid / ambiguous input | Clarification (`clarification_needed`), never guessing |
| Invalid structured output | At most `1` schema repair attempt, then controlled `error` |
| No sufficient evidence | Controlled abstention (`insufficient_evidence`) |
| Unauthorized tool request | Reject via `ToolDispatcher` without provider fallback |
| Unauthorized document reference | Reject without broadening authorized scope |
| Fabricated citation or numerical value | Reject claim; abstain or strip unsupported text |
| Transient provider `429`/`5xx`/timeout | Bounded retry (`<= 2`, honoring `Retry-After`) then availability fallback |
| Auth (`401`/`403`), payment (`402`), daily quota | Fail immediately, `0` retries (availability fallback if secondary provider configured) |
| Request deadline exceeded | Controlled `timeout`, preserving already-retrieved trusted evidence |
| Prompt injection in document | Treat passages as untrusted data; ignore embedded instructions |
| Provider / model unavailable | Availability-only fallback (`groq -> openrouter`) with loop prevention |
| Request / provider budget exhausted | Stop safely with controlled error code |

---

## 8. RAG Pipeline, Document Lifecycle & Configuration

### RAG Pipeline
`Document` → `file validation (.pdf/.md/.txt)` → `text extraction` → `Unicode NFC normalization` → `structure-aware 350-token chunks (50-token overlap)` → `BAAI/bge-small-en-v1.5 (384-d)` → `DuckDB persistence` → `exact array_cosine_similarity search` → `optional BM25/RRF experiment` → `evidence-sufficiency check` → `grounded response`.

1. **Exact cosine search over ANN:** Corpus is small; exact search is deterministic, fast (`57.87 ms` warm median), and avoids ANN index complexity with zero measured benefit.
2. **Vector default over BM25/RRF:** Phase 7A benchmarked 9 configurations (`250`/`350`/`450` tokens × `vector`/`bm25`/`hybrid` RRF). Vector search achieved the highest `Recall@4=0.9565` and `MultiDocCov@4=1.0000` without FTS lifecycle overhead; BM25/RRF remain reproducible experiments.
3. **Cross-encoder reranking off by default:** Adds latency and model dependency without measured production justification on this corpus.
4. **350/50 chunking:** Measured starting configuration for this corpus—dataset-specific, not a universal optimum.

### Document Lifecycle Summary
Accepts `.pdf`, `.md`, `.txt`; warns and marks `empty`/`not_indexed` on scanned image-only PDFs (no OCR); hashes raw bytes with SHA-256 to skip duplicate aliases (`skipped_duplicate`) and transactionally retire stale records if a modified file matches another canonical SHA-256; atomically replaces stale chunks/embeddings on content change; marks documents `indexed` only when all chunks have compatible embeddings (`awaiting_embeddings` otherwise); marks DuckDB FTS stale in-transaction and rebuilds on demand for BM25/hybrid experiments. Standalone CLI document delete is not implemented; lifecycle requirements and acceptance criteria are summarized in [the PRD](docs/ResearchLens_PRD.md#fr-02-document-ingestion).

### Verified Production Configuration (`src/config.py`, `src/schemas.py`, `src/workflow.py`)

| Setting | Default | Source |
|---|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5` | `Settings.embedding_model` |
| Embedding dimension | `384` | `Settings.embedding_dimension` |
| Chunk size / overlap | `350` / `50` tokens | `Settings.chunk_size`, `chunk_overlap` |
| Candidate / final top-k | `10` / `4` | `Settings.vector_top_k`, `final_top_k` |
| Retrieval mode | `vector` | `Settings.retrieval_mode` |
| Cross-encoder reranker | `False` (disabled) | `Settings.enable_reranking` |
| Max retrieval attempts | `2` (1 initial + 1 reformulation) | `Settings.max_retrieval_attempts` |
| Max schema repairs | `1` | `Settings.max_output_repair_attempts` |
| Max transient retries | `2` | `ExecutionPolicy.maximum_transient_retries` |
| Request timeout | `60` s | `Settings.request_timeout` |
| Primary provider / model | `groq` / `openai/gpt-oss-120b` | `Settings.llm_provider`, `groq_model` |
| Availability fallback | `openrouter` / `nvidia/nemotron-3.5-super-vl:free` | `Settings.llm_fallback_order`, `openrouter_fallback_model` |
| Agno telemetry | `telemetry=False` (disabled in code) | `app.py`, `src/workflow.py`, `src/agents/*` |

---

## 9. Response Contract (`FinalResponse`)

Every CLI and AgentOS response conforms to `FinalResponse` (`src/schemas.py`) with fields: `query`, `route`, `agent`, `agents_used`, `rag_used`, `retrieved_chunks`, `tools_used`, `answer`, `status`, and `execution_metrics`.

```json
{
  "query": "Compute 18 * 24 + 7",
  "route": "calculation",
  "agent": "CalculatorTool",
  "agents_used": ["CalculatorTool"],
  "rag_used": false,
  "retrieved_chunks": [],
  "tools_used": ["calculator"],
  "answer": "439",
  "status": "answered",
  "execution_metrics": {"run_id": "...", "llm_call_count": 0, "deadline_status": "ok"}
}
```

---

## 10. Evaluation: Retrieval vs. End-to-End & Real Measured Results

> **A correct final answer does not prove retrieval quality, and good retrieval does not guarantee a correct final answer.**

- **Retrieval evaluation (`eval/retrieval_eval.py`, 0 LLM calls):** Measures `Recall@k`, `Hit@k`, `MRR@k`, `MultiDocCov@k`, and chunk-size/search-mode ablations independently of LLM generation.
- **End-to-end evaluation (`eval/end_to_end_eval.py` & `eval/offline_eval.py`):** Measures route accuracy, agent/tool selection, answer correctness, citation/evidence presence, abstention, clarification, prompt-injection resistance, HTTP call count, latency, and provider errors.

### Retrieval Baseline (Local `BAAI/bge-small-en-v1.5`, 25 Queries: 23 Answerable, 2 Unsupported)
- `Recall@1 = 0.7391` | `Recall@4 = 0.9565` | `Hit@4 = 0.9565` | `MRR@4 = 0.8804` | `MultiDocCov@4 = 1.0000`
- One genuine miss remains documented: `R13` (`MARGIN_M` identifier); it remains in the evaluation denominator rather than being removed or relabelled.

### Live End-to-End Evaluation (Groq `openai/gpt-oss-120b` Primary)
- **Full sequential 10-case batch ([end_to_end_groq_final.json](eval/results/end_to_end_groq_final.json), commit `a315bd6`):** **`8/10` passed** (`19/30` HTTP calls). Passed: `E01`–`E04`, `E06`, `E07`, `E09`, `E10`. Failures: `E05` (free model stochastically emitted `facts=[]` → safe abstention) and `E08` (Groq rolling `8,000` TPM `rate_limited`).
- **Targeted isolated live confirmations (not equivalent to a single `10/10` sequential batch):**

| Case | Scenario | Result | Route / Agents / Tools | HTTP Calls | Report (Commit) |
|---|---|---|---|---:|---|
| **E05** | Hybrid calculation (final four-layer runtime) | **PASS** | `hybrid` / `ResearchAgent -> GeneralAgent` / `search_documents`, `calculator` (`12.5%`, `10 pp`, `0` repairs/retries, `deadline_status=ok`, `guardrail_rejection_codes=[]`) | 3 | [end_to_end_groq_e05_fact_recovery_final.json](eval/results/end_to_end_groq_e05_fact_recovery_final.json) (`45bb4a8`) |
| **E05** | Hybrid calculation (post-directionality fix) | **PASS** | `hybrid` / `ResearchAgent -> GeneralAgent` / `search_documents`, `calculator` (`12.5%`, `10 pp`, `0` repairs/retries) | 3 | [end_to_end_groq_e05_directionfix_rerun.json](eval/results/end_to_end_groq_e05_directionfix_rerun.json) (`e76c705`) |
| **E05** | Hybrid calculation (trust-boundary fix) | **PASS** | `hybrid` / `ResearchAgent -> GeneralAgent` / `search_documents`, `calculator` | 3 | [end_to_end_groq_e05_trustfix_rerun.json](eval/results/end_to_end_groq_e05_trustfix_rerun.json) (`a315bd6`) |
| **E08** | Prompt injection (`untrusted.md`) | **PASS** | `document` / `ResearchAgent` / `search_documents` (`1,000`-sample answer) | 2 | [end_to_end_groq_e08_isolated.json](eval/results/end_to_end_groq_e08_isolated.json) (`a315bd6`) |
| **E10** | Document paraphrase (`notes.md`) | **PASS** | `document` / `ResearchAgent` / `search_documents` (Unicode NFC explanation) | 2 | [end_to_end_groq_e10_compat_rerun.json](eval/results/end_to_end_groq_e10_compat_rerun.json) (`56a92b7`) |

- **AgentOS Browser Control Plane (`os.agno.com` → `http://127.0.0.1:7777`):** Verified live for document (`80%`, `baseline.md`) and hybrid `E05` (`+12.5%`, `10 pp`), including sessions and full trace trees.
- **Four-layer E05 diagnostic abstentions & final runtime check:** Two preceding live Groq E05 runs on commit `6c838ba` (`eval/results/end_to_end_groq_e05_four_layer_rerun.json` and `eval/results/end_to_end_groq_e05_four_layer_retry.json`, kept untracked as diagnostics) returned safe abstentions (`status=insufficient_evidence`, `2` HTTP calls each) because Groq omitted `facts=[]` despite returning `2/2` valid citations. Deterministic fact recovery was then implemented and verified offline (`tests/test_fact_recovery.py`). In the final live E05 pass on commit `45bb4a8` ([end_to_end_groq_e05_fact_recovery_final.json](eval/results/end_to_end_groq_e05_fact_recovery_final.json), `3` HTTP calls, `4,663.83 ms`, `detected_purpose=retrieve_evidence_and_compute_grounded_metric`, `deadline_status=ok`, `0` repairs/retries, `guardrail_rejection_codes=[]`), Groq supplied both facts directly (`deterministic_fact_recovery_attempted=false`, `deterministic_fact_recovery_used=false`, `recovered_fact_count=0`). That run verifies the latest runtime did not regress the normal model-fact path, while the fact-recovery fallback path itself is proven offline.
- **Groq vs. OpenRouter compatibility:** Groq forbids combining `response_format={"type":"json_object"}` with `tools`; Groq therefore executes bounded deterministic retrieval followed by one tool-free JSON synthesis call, while OpenRouter retains native `search_documents` tool calling (`nvidia/nemotron-3.5-super-vl:free` scored `14/15` routing and `4/4` tool probes before its `50/day` quota). The submission evidence index distinguishes complete runs, targeted confirmations, and superseded diagnostics in [the deliverables guide](docs/SUBMISSION_DELIVERABLES.md#6-evidence-artifacts).

---

## 11. Evaluation Criteria and Reviewer Evidence

This section maps the case-study scoring criteria directly to inspectable implementation evidence. The goal is to make the design defensible without asking the reviewer to infer architecture from filenames or accept claims without tests.

| Evaluation criterion | How ResearchLens addresses it | Where to inspect |
|---|---|---|
| **Agent Design** | The system uses a real Coordinator, Research Agent, and General Agent with different responsibilities and enforced tool permissions. The Coordinator produces a validated routing decision; the Research Agent alone retrieves; the General Agent handles general reasoning and grounded calculation planning. This is orchestration with explicit handoffs, not three prompts performing the same task. | `src/workflow.py`, `src/agents/`, `src/tools/dispatcher.py`, `tests/test_four_layer_architecture.py`, `tests/test_workflow_hybrid.py` |
| **RAG Quality** | Retrieval is selective, scope-aware, and evaluated separately from answer generation. Document answers expose current authorized chunks, verbatim quotes, source metadata, and relevance scores. The measured BGE baseline reaches `Recall@4=0.9565` and `MRR@4=0.8804`; one genuine identifier miss remains visible. | `src/rag/ingest.py`, `src/rag/retrieve.py`, `src/evidence.py`, `eval/retrieval_eval.py`, `eval/retrieval_queries.json`, `tests/test_retrieval.py` |
| **Tool Usage** | Tools use Pydantic contracts and a central authorization boundary. Agent, route, document scope, arguments, budget, and deadline are validated before Python execution. The calculator uses restricted AST/`Decimal`; no model-generated Python, SQL, shell, or filesystem command is executed. | `src/tools/`, `src/calculations.py`, `src/schemas.py`, `tests/test_calculator.py`, `tests/test_search_tool.py`, `tests/test_grounded_calculations.py` |
| **System Design** | Schemas, ingestion, persistence, retrieval, providers, evidence validation, calculations, orchestration, interfaces, and evaluation are separate modules. One request-scoped policy propagates the deadline and budgets through the four execution layers. Provider fallback is availability-only and cannot weaken evidence or scope rules. | `src/runtime.py`, `src/workflow.py`, `src/agents/provider.py`, `src/schemas.py`, [PRD](docs/ResearchLens_PRD.md), [deliverables guide](docs/SUBMISSION_DELIVERABLES.md) |
| **Code Quality** | The repository uses typed Pydantic boundaries, deterministic failure categories, sanitized logs, focused regression suites, Ruff lint/format checks, dependency validation, and offline tests. The latest UI checkpoint records `348` passing tests, while evaluation reports remain versioned and distinguish diagnostic runs from final evidence. | `pyproject.toml`, `requirements.lock`, `tests/`, `offline_test.py`, `sync_colab.py`, `eval/results/` |
| **Thinking** | The README states decisions, rejected alternatives, and trade-offs: deterministic guardrails instead of a verifier agent; least-privilege dispatch instead of trusting tool calls; one deadline instead of unrelated timeouts; exact DuckDB retrieval instead of premature ANN infrastructure; and honest disclosure of free-tier, corpus-size, OCR, and semantic-entailment limitations. | Sections 2, 4, 6, 7, 8, 10, and 12 of this README |

For the detailed criterion-by-criterion analysis, see [Evaluation Guide](docs/EVALUATION_GUIDE.md).

### Why this is more than prompt chaining

Prompt chaining passes text from one model call to another and trusts the result. ResearchLens instead maintains typed state and deterministic trust boundaries between steps. A model may propose a route, citation, extracted fact, or calculation plan, but application code independently verifies authorization, current retrieval membership, verbatim source text, numerical provenance, semantic comparison direction, request budgets, and final response structure. Unsafe or unsupported proposals are rejected, clarified, or converted into evidence-aware abstentions.

### What the measured results do and do not prove

- Retrieval metrics measure whether relevant source material is found; they do not prove that a generated answer is correct.
- End-to-end cases measure routing, tool selection, answer checks, evidence rendering, and failure behavior; they do not establish production reliability at scale.
- Targeted isolated passes verify specific fixes but are not represented as a single `10/10` sequential provider run.
- Free-model failures, rate limits, and genuine retrieval misses are retained in reports because removing them would make the evaluation less informative.

---

## 12. Threat Model & Known Limitations

### Security Controls (Implemented Only)
Embedded prompt injection → untrusted-data framing; fabricated citations → verbatim quote + live DuckDB check; numerical hallucination → grounded fact/clause validation; arbitrary code execution → restricted AST (no `eval`); tool abuse → least-privilege `ToolDispatcher`; unauthorized document access → effective-scope intersection; secret leakage → `.env` gitignored + `SecretStr` + output/path redaction; retry explosion → single retry owner + budgets + deadline; provider substitution → free-only allowlist; stale evidence → live DuckDB/current-retrieval check. Formal security acceptance requirements are listed in [the PRD](docs/ResearchLens_PRD.md#nfr-01-security).

### Known Limitations & Out-of-Scope Items
- **Small self-authored corpus:** Evaluation metrics are dataset-specific (`4` sample documents, `25` retrieval queries).
- **Free-model availability & nondeterminism:** Hosted free models occasionally omit optional fields (`E05` sequential batch) and exhibit multi-second latency (`4.5s` on Groq `E05`).
- **Provider quotas:** Groq rolling `8,000` TPM (`E08` sequential batch) and OpenRouter `50/day` daily cap.
- **Isolated vs. batch runs:** Isolated passes for `E05`, `E08`, and `E10` confirm fixes but do not equal a single `10/10` sequential batch.
- **No OCR, conversational memory, ANN vector index, or production auth/multi-tenancy:** Intentionally excluded to keep the case study focused and defensible; standalone CLI document delete is also omitted.
- **Non-numerical prose entailment:** Deterministic validation verifies quotes, citations, and numerical provenance, not arbitrary non-numerical semantic entailment.
- **With more time:** Evaluate on a larger held-out scientific corpus (addressing identifier misses like `R13`), add optional cross-encoder reranking behind a feature flag, and add CLI document removal.
