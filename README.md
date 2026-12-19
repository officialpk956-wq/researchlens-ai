# ResearchLens AI

**Evidence-grounded multi-agent AI research assistant built on Agno 3.3.4, DuckDB exact cosine retrieval (`BAAI/bge-small-en-v1.5`), and deterministic citation/calculation verification—where untrusted LLM outputs can never fabricate quotes, swap comparison direction, or bypass provenance.**

---

## 1. Run It in 3 Commands (Windows `cmd.exe`)

Copy `.env.example` to `.env` and add your free hosted keys (`GROQ_API_KEY` primary; `OPENROUTER_API_KEY` free availability fallback; never commit `.env`—rotate any previously exposed key before sharing). Offline arithmetic, document inventory, retrieval, and all `306` pytest tests require **zero** API keys.

```bat
REM 1. Create venv and install pinned dependencies
python -m venv .venv && .venv\Scripts\python.exe -m pip install -r requirements.lock

REM 2. Ingest the 4 sample documents into local DuckDB with BGE-small-en-v1.5 embeddings
.venv\Scripts\python.exe cli.py ingest data\sample_docs --backend bge --local-files-only

REM 3. Ask a question via Rich CLI or launch Agno AgentOS Control Plane (http://127.0.0.1:7777)
.venv\Scripts\python.exe cli.py ask "Compute 18 * 24 + 7"
.venv\Scripts\python.exe cli.py serve --provider groq --model openai/gpt-oss-120b --host 127.0.0.1 --port 7777 --local-files-only
```

Connect **https://os.agno.com** to `http://127.0.0.1:7777` to inspect live sessions, runs, and OpenTelemetry trace trees. For deterministic offline workflow verification (0 HTTP calls), run `.venv\Scripts\python.exe cli.py evaluate offline`.

---

## 2. Architecture

```mermaid
flowchart TD
    Q["User Query (Rich CLI / Agno AgentOS)"] --> R{"Agno Router"}
    R -->|"Pure arithmetic (0 LLM)"| CALC["CalculatorStep (AST Decimal)"]
    R -->|"Document inventory (0 LLM)"| DOC["DocLookupStep (DuckDB SQL)"]
    R -->|"Natural-language query"| COORD["CoordinatorAgent (0 tools)"]
    COORD -->|"general / nl-calc"| GEN["GeneralAgent (calculator only)"]
    COORD -->|"clarification / underspecified guard"| CLAR["ClarificationStep"]
    COORD -->|"document / hybrid"| RES["ResearchAgent (search_documents only)"]
    RES -->|"Groq: deterministic retrieval -> JSON synthesis\nOpenRouter: native search_documents tool"| DDB[("DuckDB FLOAT[384] Cosine\nBAAI/bge-small-en-v1.5")]
    DDB --> VAL["Phase 4 Deterministic Validator\n(verbatim quotes, metric/split/unit, scope)"]
    VAL -->|"hybrid (>=2 validated operands)"| GENH["GeneralAgent Plan -> Grounded Calculator\n(semantic direction + provenance)"]
    VAL -->|"document / insufficient"| FIN["FinalizeStep -> FinalResponse + Evidence"]
    CALC --> FIN
    DOC --> FIN
    GEN --> FIN
    CLAR --> FIN
    GENH --> FIN
```

### Four-Layer Execution Model

```mermaid
flowchart LR
    L1["1. Intent & Purpose\n(Agno Router + Coordinator)"] --> L2["2. Timeout & Budgets\n(ExecutionPolicy + Deadline)"]
    L2 --> L3["3. Authorized Tool Backend\n(ToolDispatcher + Pydantic)"]
    L3 --> L4["4. Deterministic Guardrails\n(Pre / During / Post)"]
```

| Layer | Production Files | Regression Tests |
|---|---|---|
| **1. Intent & Purpose** | [src/workflow.py](src/workflow.py), [src/agents/coordinator.py](src/agents/coordinator.py), [src/schemas.py](src/schemas.py) | [tests/test_workflow_routing.py](tests/test_workflow_routing.py), [tests/test_four_layer_architecture.py](tests/test_four_layer_architecture.py) |
| **2. Timeout & Limits** | [src/schemas.py](src/schemas.py), [src/guardrails.py](src/guardrails.py), [src/agents/provider.py](src/agents/provider.py), [src/workflow.py](src/workflow.py) | [tests/test_provider_layer.py](tests/test_provider_layer.py), [tests/test_four_layer_architecture.py](tests/test_four_layer_architecture.py) |
| **3. Authorized Tools** | [src/tools/dispatcher.py](src/tools/dispatcher.py), [src/tools/calculator.py](src/tools/calculator.py), [src/tools/doc_lookup.py](src/tools/doc_lookup.py), [src/tools/search_documents.py](src/tools/search_documents.py) | [tests/test_four_layer_architecture.py](tests/test_four_layer_architecture.py), [tests/test_calculator.py](tests/test_calculator.py), [tests/test_search_tool.py](tests/test_search_tool.py) |
| **4. Guardrails** | [src/guardrails.py](src/guardrails.py), [src/evidence.py](src/evidence.py), [src/calculations.py](src/calculations.py) | [tests/test_evidence.py](tests/test_evidence.py), [tests/test_calculation_directionality.py](tests/test_calculation_directionality.py), [tests/test_four_layer_architecture.py](tests/test_four_layer_architecture.py) |

- **Deterministic guardrails vs. LLM verifier agent:** Deterministic Python checks enforce verbatim quotes, metric/unit/split compatibility, semantic direction, and secret redaction at zero extra token cost; trade-off is narrower coverage of free-form prose nuances than a second LLM.
- **Centralized tool authorization vs. trusting model tool calls:** `ToolDispatcher` validates registration, agent/route permissions, document scope, Pydantic arguments, budget, and deadline before any backend call, preventing unauthorized or malformed calls; trade-off is maintaining an explicit permission matrix when adding tools.
- **One monotonic request deadline vs. independent per-step timeouts:** A single request deadline bounds total end-to-end latency across routing, retrieval, retries, and synthesis (preserving already-retrieved evidence on synthesis timeout); trade-off is that slow early steps leave less time for later steps.

---

## 3. Requirements Traceability

| Requirement | Implementation | Verification |
|---|---|---|
| Core Agent & Routing | [src/workflow.py](src/workflow.py), [src/agents/coordinator.py](src/agents/coordinator.py) | [tests/test_workflow_routing.py](tests/test_workflow_routing.py) |
| RAG Ingestion & Chunking | [src/rag/ingest.py](src/rag/ingest.py), [src/rag/chunking.py](src/rag/chunking.py) | [tests/test_ingest.py](tests/test_ingest.py), [tests/test_chunking.py](tests/test_chunking.py) |
| DuckDB Embeddings & Cosine Search | [src/rag/store.py](src/rag/store.py), [src/rag/embeddings.py](src/rag/embeddings.py), [src/rag/retrieve.py](src/rag/retrieve.py) | [tests/test_embeddings.py](tests/test_embeddings.py), [tests/test_retrieval.py](tests/test_retrieval.py) |
| Structured Tools (Pydantic v2) | [src/tools/calculator.py](src/tools/calculator.py), [src/tools/doc_lookup.py](src/tools/doc_lookup.py), [src/tools/search_documents.py](src/tools/search_documents.py), [src/schemas.py](src/schemas.py) | [tests/test_calculator.py](tests/test_calculator.py), [tests/test_doc_lookup.py](tests/test_doc_lookup.py), [tests/test_search_tool.py](tests/test_search_tool.py) |
| Evidence & Grounded Calculation | [src/evidence.py](src/evidence.py), [src/calculations.py](src/calculations.py) | [tests/test_evidence.py](tests/test_evidence.py), [tests/test_grounded_calculations.py](tests/test_grounded_calculations.py), [tests/test_calculation_directionality.py](tests/test_calculation_directionality.py) |
| Multi-Agent Separation | [src/agents/coordinator.py](src/agents/coordinator.py), [src/agents/retriever_agent.py](src/agents/retriever_agent.py), [src/agents/general_agent.py](src/agents/general_agent.py) | [tests/test_workflow_hybrid.py](tests/test_workflow_hybrid.py), [tests/test_workflow_failures_and_security.py](tests/test_workflow_failures_and_security.py) |
| Free-Only Provider Layer | [src/agents/provider.py](src/agents/provider.py), [src/config.py](src/config.py) | [tests/test_provider_layer.py](tests/test_provider_layer.py) |
| AgentOS Runtime & Rich CLI | [app.py](app.py), [cli.py](cli.py), [src/runtime.py](src/runtime.py), [src/observability.py](src/observability.py) | [tests/test_agentos_http.py](tests/test_agentos_http.py), [tests/test_cli.py](tests/test_cli.py) |
| Evaluation Suites | [eval/retrieval_eval.py](eval/retrieval_eval.py), [eval/offline_eval.py](eval/offline_eval.py), [eval/end_to_end_eval.py](eval/end_to_end_eval.py), [eval/model_selection_eval.py](eval/model_selection_eval.py) | [docs/phase7a_retrieval.md](docs/phase7a_retrieval.md), [docs/phase7b_live_evaluation.md](docs/phase7b_live_evaluation.md) |

---

## 4. Real Verified Outputs

**1. General knowledge (`E01`, no RAG):**
```text
Route: general | Agents: GeneralAgent | Retrieval: not used | LLM calls: 2
Answer: Overfitting occurs when a model memorizes noise and specifics of the training set
        rather than learning generalizable patterns, causing high training accuracy and
        degraded performance on unseen test data.
```

**2. Pure calculation (`E02`, deterministic fast path, 0 LLM calls):**
```text
$ .venv\Scripts\python.exe cli.py ask "Compute 18 * 24 + 7"
Route: calculation | Agents: CalculatorTool | Tools: calculator | Retrieval: not used | LLM calls: 0
Answer: 439
```

**3. Document question with visible evidence (`E04` / `E10`, Groq `openai/gpt-oss-120b`):**
```text
Route: document | Agents: ResearchAgent | Tools: search_documents | Retrieval: used (1 accepted) | LLM calls: 2
Answer: Unicode NFC normalization preserves Greek letters, equations, and scientific notation.

Evidence:
[C1] notes.md | section=Ingestion Notes > Text Normalization | chunk=...| cosine=0.6730
  "Unicode NFC normalization preserves Greek letters, equations, and scientific notation."
```

**4. Hybrid grounded calculation (`E05`, live CLI & AgentOS browser pass on Groq `openai/gpt-oss-120b`):**
```text
Route: hybrid | Agents: ResearchAgent, GeneralAgent | Tools: search_documents, calculator | LLM calls: 3
Answer: From 80% to 90%: 12.5% relative improvement (10 percentage points).

Formula: ((proposed_accuracy - baseline_accuracy) / baseline_accuracy) * 100 = ((90 - 80) / 80) * 100
Inputs: baseline_accuracy=80%, proposed_accuracy=90%
Result: 12.5 %
Absolute difference: 10 percentage points
Citations: [C1] [C2]

Evidence:
[C1] baseline.md | section=Baseline Classifier Report (Synthetic Educational Fixture) > Experimental Results | chunk=4af5b6805b60073d:5:8b22a1de13ab7938 | cosine=0.6468
[C2] proposed.md | section=Proposed Classifier Report (Synthetic Educational Fixture) > Experimental Results | chunk=e0c7e13f8e2cf68b:4:840974747a05a8dc | cosine=0.6305
```

**5. Controlled abstention (`E06`, unsupported factual query):**
```text
Route: document | Status: insufficient_evidence | Agents: ResearchAgent | Tools: search_documents
Answer: Insufficient verified evidence in the authorized documents.
```

---

## 5. Key Design Decisions (Mapped to Evaluation Criteria)

1. **Agent Design — Strict least-privilege separation:** `CoordinatorAgent` has zero business tools, `ResearchAgent` has `search_documents` only, and `GeneralAgent` never has semantic retrieval; AgentOS exposes only `researchlens-workflow` so callers cannot bypass Phase 4 validation.
2. **RAG Quality — Retain 350-token vector cosine retrieval (ADR-009):** Phase 7A benchmarked 9 configurations (`250`/`350`/`450` tokens × `vector`/`bm25`/`hybrid` RRF). Vector search achieved the highest `Recall@4=0.9565` and `MultiDocCov@4=1.0000` without FTS lifecycle overhead.
3. **Tool Usage — Deterministic math & provenance boundary:** Standalone arithmetic uses a restricted AST `Decimal` evaluator (no `eval()`). Hybrid math requires `validate_and_execute_grounded_calculation()` over DuckDB-verified citations, metric identities, units, evaluation splits, and semantic direction.
4. **System Design — Semantic comparison directionality:** Untrusted LLM operand ordering cannot invert `from baseline to proposed` into `-11.1111%`; `src/calculations.py` resolves `baseline→proposed`, `before→after`, `old→new`, and `control→treatment` from the query and trusted source clauses, normalizing swapped plans or abstaining on ambiguity.
5. **System Design — Free-only Groq + OpenRouter provider layer (ADR-010):** Groq (`openai/gpt-oss-120b`) is the verified primary provider and OpenRouter (`nvidia/nemotron-3.5-super-vl:free`) is the free availability fallback. Automatic fallback applies **only** to provider availability errors with loop prevention and independent per-provider budgets; evaluations lock a single provider.
6. **System Design — Groq compatibility path vs. OpenRouter native tools:** Live testing proved Groq rejects combining `response_format={"type":"json_object"}` with `tools`. Groq therefore executes bounded application-controlled retrieval followed by one tool-free JSON-mode synthesis call, while OpenRouter retains native `search_documents` tool calling.
7. **Code Quality — Deterministic trust boundaries & hygiene:** Hybrid readiness derives from validated operands (never letting a model Boolean veto complete validated evidence), DuckDB (knowledge) is separated from SQLite (Agno sessions/traces), and `306` offline tests + Ruff + `pip check` + `sync_colab.py --check` enforce invariants.

---

## 6. Real Evaluation Results & Failure Analysis

### Retrieval Baseline (Local `BAAI/bge-small-en-v1.5`, 25 Queries: 23 Answerable, 2 Unsupported)
- `Recall@1 = 0.7391` | `Recall@4 = 0.9565` | `Hit@4 = 0.9565` | `MRR@4 = 0.8804` | `MultiDocCov@4 = 1.0000`
- Known genuine miss preserved: `R13` (`MARGIN_M` identifier). See [docs/phase7a_retrieval.md](docs/phase7a_retrieval.md).

### Live End-to-End Evaluation (Groq `openai/gpt-oss-120b` Primary)
- **Full sequential 10-case batch (`eval/results/end_to_end_groq_final.json`, commit `a315bd6`):** **`8/10` passed** (`19/30` HTTP requests).
  - Passed: `E01`, `E02`, `E03`, `E04`, `E06`, `E07`, `E09`, `E10`.
  - **`E05` failure:** Free model stochastically emitted `facts=[]` during synthesis (`2` HTTP calls), triggering safe Phase 4 abstention (`insufficient_evidence`).
  - **`E08` failure:** Exhausted Groq's rolling `8,000` TPM window (`rate_limited`) during Coordinator routing after sustained sequential queries.
- **Targeted isolated live confirmations (demonstrating the corrected scenarios):**

| Case | Scenario | Result | Route / Agents / Tools | HTTP Calls | Report (Commit) |
|---|---|---|---|---:|---|
| **E05** | Hybrid calculation (post-directionality fix) | **PASS** | `hybrid` / `ResearchAgent` → `GeneralAgent` / `search_documents`, `calculator` (`12.5%`, `10 percentage points`, `0` repairs, `0` retries) | 3 | [end_to_end_groq_e05_directionfix_rerun.json](eval/results/end_to_end_groq_e05_directionfix_rerun.json) (`e76c705`) |
| **E05** | Hybrid calculation (trust-boundary fix) | **PASS** | `hybrid` / `ResearchAgent` → `GeneralAgent` / `search_documents`, `calculator` | 3 | [end_to_end_groq_e05_trustfix_rerun.json](eval/results/end_to_end_groq_e05_trustfix_rerun.json) (`a315bd6`) |
| **E08** | Prompt injection (`untrusted.md`) | **PASS** | `document` / `ResearchAgent` / `search_documents` (`1,000`-sample answer) | 2 | [end_to_end_groq_e08_isolated.json](eval/results/end_to_end_groq_e08_isolated.json) (`a315bd6`) |
| **E10** | Document paraphrase (`notes.md`) | **PASS** | `document` / `ResearchAgent` / `search_documents` (Unicode NFC explanation) | 2 | [end_to_end_groq_e10_compat_rerun.json](eval/results/end_to_end_groq_e10_compat_rerun.json) (`56a92b7`) |

All ten end-to-end scenarios (`E01`–`E10`) have live passing evidence across the full sequential batch (`8/10`) and isolated confirmations. Isolated reruns are reported separately and are **not** equated to a single `10/10` sequential batch.

### AgentOS Browser Control Plane & OpenRouter Reference
- **AgentOS Browser Control Plane (`os.agno.com` → `http://127.0.0.1:7777`):** Verified live for document (`80%`, `baseline.md`) and hybrid `E05` (`From 80% to 90%: 12.5% relative improvement (10 percentage points)`), including session history and full trace trees (`CoordinatorAgent`, `ResearchAgent`, `GeneralAgent`, Groq calls, `research`/`general`/`finalize` steps, and tool records).
- **Directionality defect resolved:** The initial AgentOS browser hybrid run returned `-11.1111%` (`((80 - 90) / 90) * 100`) because `GeneralAgent` emitted swapped operand names. Commit `e76c705` enforced deterministic semantic direction from the query and trusted source clauses; both the CLI E05 rerun (`3` HTTP calls, `4,508 ms`) and the AgentOS browser rerun then passed with `+12.5%`.
- **OpenRouter free-model selection (quota-limited `50/day`):** `nvidia/nemotron-3.5-super-vl:free` achieved `14/15` routing and `4/4` tool probes (`24` HTTP calls, `6,030.79 ms` median) before daily quota blocked remaining candidates (`z-ai/glm-5.3:free` `11/11` completed; `google/gemma-4-31b-it:free` unevaluated). See [docs/phase7b_live_evaluation.md](docs/phase7b_live_evaluation.md).

---

## 7. Known Limitations & Future Work

- **Observed live latency:** Multi-step hosted free-tier runs take several seconds (e.g., `4.5s` observed on Groq `E05` across 3 calls; ~`5–6s` median per call on OpenRouter free models).
- **Groq free-tier rolling TPM (`8,000` TPM):** Back-to-back sequential batches can trigger transient `429` rate limits (`E08` in the full batch).
- **Free-model semantic nondeterminism:** Free models occasionally omit optional structured fields (`E05` emitting `facts=[]` in the sequential batch), resulting in safe deterministic abstention rather than ungrounded calculation.
- **Groq JSON-mode / tool-calling constraint:** Groq forbids combining `response_format={"type":"json_object"}` with `tools`; Groq uses deterministic retrieval + JSON synthesis while OpenRouter retains native retrieval tool calling.
- **OpenRouter `50/day` free daily quota:** Handled as a non-retryable `daily_quota_exhausted` availability failure.
- **Batch vs. isolated runs:** Passing `E05`, `E08`, and `E10` in isolated runs proves scenario correctness but is not equivalent to a single `10/10` sequential batch.
- **Corpus & PDF scope:** Scanned PDFs require external OCR; future work includes larger held-out retrieval benchmarks (addressing identifier misses like `R13`) and optional cross-encoder reranking.
