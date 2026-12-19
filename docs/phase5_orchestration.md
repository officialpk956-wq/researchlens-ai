# Phase 5: Native Agno Multi-Agent Orchestration, Routing, Grounded Tool Execution & OpenRouter Integration

## 1. Architecture Overview

ResearchLens AI uses a single authoritative native **Agno 3.3.4 `Workflow`** (`src/workflow.py`) composed of a native **`Router`** followed by a shared deterministic **`finalize_step`**. Every request executes with an isolated per-request `RequestContext` passed through `workflow.run(input=query, additional_data={"ctx": ctx})` — zero global mutable state.

```mermaid
flowchart TD
    U["User Query + Optional allowed_document_ids"] --> WF["Agno Workflow (researchlens-workflow)"]
    WF --> R["Agno Router (researchlens_router)"]
    R --> FP{"Deterministic Fast Path?"}
    FP -->|"Pure Arithmetic"| CALC["calculator_step\n(0 LLM, 0 RAG)"]
    FP -->|"Doc Inventory"| DOCL["doc_lookup_step\n(0 LLM, 0 RAG, Scope-Filtered)"]
    FP -->|"Natural Language"| COORD["CoordinatorAgent\n(0 Tools -> RoutingDecision)"]
    COORD -->|"general / calculation"| GEN["general_step\n(GeneralAgent)"]
    COORD -->|"document"| RES["research_step\n(ResearchAgent + search_documents\n+ Phase 4 Validation)"]
    COORD -->|"hybrid"| RESH["research_step\n-> ResearchHandoff"]
    RESH -->|"previous_step_content"| GENH["general_step\n(GeneralAgent Plan\n-> validate_and_execute_grounded_calculation)"]
    COORD -->|"document_lookup"| DOCL
    COORD -->|"clarification / invalid scope"| CLAR["clarification_step\n(0 RAG, 0 Tools)"]
    CALC --> FIN["finalize_step\n(assemble_final_response + ExecutionMetrics)"]
    DOCL --> FIN
    GEN --> FIN
    RES --> FIN
    GENH --> FIN
    CLAR --> FIN
    FIN --> OUT["Validated FinalResponse (JSON + Evidence)"]
```

---

## 2. Hybrid Execution Sequence Diagram

```mermaid
sequenceDiagram
    participant User
    participant Router as Agno Router
    participant Coord as CoordinatorAgent
    participant Res as ResearchAgent (research_step)
    participant RAG as Phase 3 DuckDB BGE Retrieval
    participant Ev as Phase 4 Evidence Validator
    participant Gen as GeneralAgent (general_step)
    participant Calc as Phase 4 Grounded Calc + AST Decimal
    participant Fin as finalize_step

    User->>Router: "Calculate relative improvement between baseline and proposed accuracy"
    Router->>Coord: Metadata-only prompt (no chunk text)
    Coord-->>Router: RoutingDecision(route="hybrid", requires_retrieval=True, tools=["search_documents","calculator"])
    Router->>Res: Execute [research_step, general_step]
    Res->>RAG: search_documents_tool(query, allowed_document_ids)
    RAG-->>Res: RetrievalResult (exact cosine FLOAT[384] chunks)
    Res-->>Ev: CandidateResearchOutput (citations + ExtractedFacts)
    Ev-->>Res: EvidenceValidationResult (verified [C1], [C2], facts)
    Res->>Gen: ResearchHandoff via Agno StepInput.previous_step_content
    Gen-->>Calc: HybridCalculationDecision(operation="relative_percentage_change", operands=[baseline, proposed])
    Calc-->>Gen: GroundedCalculationResult(value=12.5%, abs_diff=10 pp, verified citations)
    Gen->>Fin: StepOutput
    Fin-->>User: FinalResponse (Formula, Inputs, Result, Citations, Evidence, ExecutionMetrics)
```

---

## 3. Verified Installed Agno 3.3.4 APIs

Verified via Python introspection against `agno==3.3.4`:
- `agno.workflow.Workflow(id, name, description, db, steps, telemetry=False)` and `Workflow.run(input, additional_data, session_id, run_id)`
- `agno.workflow.Router(name, selector, choices)` supporting single `Step` or sequential `list[Step]` returns
- `agno.workflow.Step(name, executor)` with `StepInput(input, previous_step_content, previous_step_outputs, additional_data)` and `StepOutput(content, success, error, steps)`
- `agno.agent.Agent(name, model, instructions, tools, tool_call_limit, markdown=False, telemetry=False)` and `Agent.run(message)`
- `agno.models.openrouter.OpenRouter(id, api_key, base_url, timeout, retries=0)`
- `agno.models.base.Model` and `agno.models.response.ModelResponse` (subclassed cleanly by `ScriptedAgnoModel` in `tests/agno_test_helpers.py` so deterministic tests exercise the real Agno runtime)

---

## 4. Agent & Tool Permission Matrix

| Component | Permitted Tools | Explicitly Denied | Structured Output |
| --- | --- | --- | --- |
| **CoordinatorAgent** | None (`tools=[]`) | `search_documents`, `calculator`, `doc_lookup`, SQL | `RoutingDecision` |
| **ResearchAgent** | `search_documents_tool` (bounded by `MAX_RETRIEVAL_ATTEMPTS`) | `calculator`, `doc_lookup`, arbitrary SQL, Python, filesystem | `CandidateResearchOutput` |
| **GeneralAgent (general)** | None (`tools=[]`) | `search_documents`, `calculator`, `doc_lookup` | `GeneralAnswerOutput` |
| **GeneralAgent (calculation)** | `tracked_calculator` (restricted AST Decimal) | `search_documents`, `doc_lookup` | `GeneralAnswerOutput` |
| **GeneralAgent (hybrid)** | None (`tools=[]`; app executes `validate_and_execute_grounded_calculation`) | `search_documents`, raw `calculator` bypass | `HybridCalculationDecision` |
| **Fast-Path Tools** | `calculator_step` or `doc_lookup_step` | Zero LLM calls, zero retrieval calls | `CalculatorOutput` / metadata dict |

---

## 5. Document Scope Semantics (Critical Correction)

`RoutingDecision.document_scope` is now `list[str] | None = None`:
- `None` → search all application-permitted documents.
- `[]` → explicitly empty scope (never converted to `None`; triggers controlled clarification, 0 retrieval).
- `[ids_or_filenames]` → resolved against DuckDB and **strictly intersected** with application-controlled `allowed_document_ids`.
- Unknown or unauthorized references never broaden retrieval; if no permitted documents remain, the Router directs the request to `clarification_step`.
- Document inventories exposed to `CoordinatorAgent` and `doc_lookup_step` are also filtered by `allowed_document_ids`.

---

## 6. Reliability, Fallback, Repair & Accounting

- **Deterministic Fast Paths:** Unambiguous arithmetic (`18 * 24 + 7`, `Calculate 2400 * 0.15`, `(100 + 50) / 3`) and document inventory queries (`How many documents are indexed?`, `List the indexed documents.`) bypass LLM routing and retrieval completely (`llm_call_count=0`, `retrieval_count=0`). Document-content questions (`How many samples were used in the experiment?`) are explicitly excluded from fast paths.
- **Research Tool Fallback & Cap:** If the Research Agent omits `search_documents` or the free OpenRouter model lacks native tool calling (`unsupported_tool_calling`), `research_step` rejects ungrounded claims, executes deterministic retrieval within the shared `MAX_RETRIEVAL_ATTEMPTS` budget, supplies passages marked as `untrusted_reference_passages`, and validates all citations/facts through Phase 4.
- **Malformed-Output Repair:** `run_agent_for_schema()` enforces strict Pydantic v2 validation and performs at most `MAX_OUTPUT_REPAIR_ATTEMPTS` (`1`) compact schema repair before returning `invalid_structured_output`.
- **Provider Failure Policy (`src/agents/provider.py`):** Explicitly classifies `missing_api_key`, `authentication_error` (401), `insufficient_credits` (402), `access_restricted` (403), `rate_limited` (429), `provider_server_error` (5xx), `timeout`, `model_unavailable`, `unsupported_tool_calling`, and `invalid_structured_output`. Never retries 401/402/403; uses bounded backoff retries only for transient 429/5xx/timeout within the overall request deadline. Scrubs `sk-or-*` keys via `redact_secrets()`.
- **Actual LLM Call Accounting:** `instrument_model_for_tracking()` wraps `Model.invoke()` per request to count every real provider call (tool selection, tool interpretation, repair, retries) accurately rather than counting agents.

---

## 7. Key Architectural Decisions

1. **Agno `Workflow` vs Agno `Team`:** `Workflow` provides explicit deterministic control over routing, scope enforcement, and ordered sequential handoffs (`[research_step, general_step]`) without opaque agent-to-agent chatter.
2. **Explicit `Router` vs autonomous delegation:** Guarantees least-privilege boundaries and ensures document-free routes never trigger retrieval.
3. **Deterministic fast paths vs LLM-only classification:** Eliminates latency, token cost, and flakiness on trivial arithmetic and metadata inventory queries while routing all natural-language and document-dependent questions through `CoordinatorAgent`.
4. **Separate specialist agents vs one unrestricted agent:** Prevents ResearchAgent from doing unverified mental math and prevents GeneralAgent from performing unauthorized retrieval or bypassing grounded calculation provenance.
5. **Structured `ResearchHandoff` vs unstructured text:** Passes application-validated `ExtractedFact` and `ValidatedCitation` objects via Agno's `previous_step_content` so GeneralAgent cannot alter source numbers.
6. **Tool fallback vs trusting model compliance:** Free OpenRouter models vary in tool-calling reliability; deterministic fallback preserves grounding without switching to paid models.
7. **Deterministic response assembly vs unconstrained final generation:** Guarantees every document/hybrid answer displays verified `[C1]`..`[Cn]` citations, exact formulas, trusted calculator results, and `Evidence:` passages.

---

## 8. Illustrative Contract Examples

### Example `RoutingDecision`
```json
{
  "route": "hybrid",
  "requires_retrieval": true,
  "required_tools": ["search_documents", "calculator"],
  "document_scope": null,
  "routing_reason": "Requires retrieving baseline/proposed accuracies and computing relative improvement."
}
```

### Example Validated Hybrid Output (Real Cached BGE Retrieval + Deterministic Model Double)
```text
From 80% to 90%: 12.5% relative improvement (10 percentage points).

Formula: ((proposed_accuracy - baseline_accuracy) / baseline_accuracy) * 100 = ((90 - 80) / 80) * 100
Inputs: baseline_accuracy=80%, proposed_accuracy=90%
Result: 12.5 %
Absolute difference: 10 percentage points
Citations: [C1] [C2]

Evidence:
[C1] baseline.md | section=... | chunk=... | cosine=0.6359
[C2] proposed.md | section=... | chunk=... | cosine=0.6829
```

---

## 9. Known Limitations & Phase 6 Handoff

- **No conversation memory:** Each `run_query()` call is stateless and isolated by design in Phase 5.
- **Opt-in live OpenRouter smoke test:** `eval/live_smoke.py` requires a valid `OPENROUTER_API_KEY`; without credentials, live verification is explicitly marked `BLOCKED` while all deterministic Agno Workflow and real-BGE integration tests run offline.
- **UI deferred to Phase 6:** Rich CLI presentation and Agno AgentOS Control Plane server wiring belong to Phase 6.

---

## 10. Phase 5 Corrective Engineering Pass (Defects A, B, C & Telemetry)

An independent audit of commit `e9bcbac` identified three correctness/accounting issues and one external-environment telemetry observation. All three issues were reproduced with automated tests before being fixed.

### Defect A — Empty Metadata Scope Expansion (`src/workflow.py`)
- **Root cause:** `doc_lookup_executor` checked `if req_scope:` instead of distinguishing `None` vs `[]`, treating an explicitly empty selection (`document_scope=[]`) as unrestricted within `permitted_docs`.
- **Fix:** `doc_lookup_executor` now delegates directly to `compute_effective_document_scope(store, allowed_document_ids=..., requested_scope=...)`, unifying scope semantics across Router, Research, Hybrid, and Metadata Lookup:
  - `None` → all application-permitted documents.
  - `[]` → explicitly empty selection (returns `0 documents`, never broadens).
  - Unknown/unauthorized references → never broaden; mixed permitted + unauthorized returns only the permitted intersection.
- **Verification:** All 10 scope matrix cases (model `None`, model `[]`, app `[]`, both `[]`, single permitted, mixed permitted + unauthorized, unknown, duplicates, filename selection, sequential scope switch) pass in `tests/test_workflow_phase5_corrections.py`.

### Defect B — Answer-Level Numerical Grounding & Partial Evidence (`src/evidence.py`, `src/workflow.py`)
- **Root cause:** When `candidate_out.sufficient_evidence=True` and a valid citation existed (e.g. quoting `80%`), `research_executor` copied `candidate_out.answer` directly into `FinalResponse.answer` even when `facts=[]` and the answer text claimed an unsupported number (`95%`) or when `validation.status == "partial"` (e.g. `80%` supported + `98%` unsupported). Additionally, untrusted `candidate_out.missing_information` and hybrid `decision.explanation` strings could leak unverified numbers into `FinalResponse.answer`, and `ResearchResult` lacked `abstention_reason` when `sufficient_evidence=False`.
- **Fix:**
  - Added `verify_answer_numerical_grounding()` in `src/evidence.py`, which strips legitimate non-claim digits (`[C1]`, `EXP-SYN-BASE-01`, `Section 2`, `v1.5`) and verifies every remaining numerical claim in the answer against accepted citations (value, unit, metric identity, and qualifiers).
  - Added `build_verified_evidence_answer()` so whenever `validation.status == "partial"` or answer-level grounding fails, the unverified model draft is replaced with strictly trusted verbatim evidence (`Verified evidence: <quote> [C1] (Additional unverified claims in the draft answer were omitted.)`).
  - Untrusted model `missing_information`, `conflicts`, and ungrounded `decision.explanation` strings are never copied verbatim into `FinalResponse.answer`.
- **Limitations:** Deterministic answer-level grounding verifies numerical values, units, metric identities, and mutually exclusive qualifiers; it does not claim full semantic entailment of arbitrary non-numerical free-text paraphrases.

### Defect C — Actual Provider HTTP Request Accounting & Retry Ownership (`src/agents/provider.py`)
- **Root cause:** Although `OpenRouter` was constructed with `retries=0`, the underlying OpenAI Python SDK defaults to `DEFAULT_MAX_RETRIES = 2` whenever `max_retries` is not explicitly set (`OpenRouter(retries=0)` left `client.max_retries == 2`). Furthermore, Agno workflow `Step` defaults to step retries unless `max_retries=0` is set, and Agno's `Agent.run()` strips the numeric `500` code from `"Internal server error"` responses.
- **Fix:**
  - `create_openrouter_model()` now explicitly passes `retries=0, max_retries=0` (confirmed `model.get_client().max_retries == 0`) and supports an injectable `http_client` for deterministic transport testing.
  - All workflow `Step` instances set `max_retries=0`, so retry policy is owned exclusively by `run_agent_for_schema()`.
  - `classify_provider_exception()` recognizes stripped HTTP 5xx strings (`internal server error`, `bad gateway`, `service unavailable`, `gateway timeout`).
- **Counter definitions:** With Agno retries (`0`), OpenAI SDK retries (`0`), and Step retries (`0`) all disabled, every `Model.invoke()` corresponds **1:1** to a single HTTP inference request:
  - `llm_call_count` == actual HTTP inference requests sent.
  - `provider_retry_count` == transient HTTP retries (`429`/`5xx`/timeout) executed by `run_agent_for_schema()`.
  - `repair_count` == compact structured-output repair turns executed after Pydantic validation failure.
- **Mock HTTP Transport Verification (`httpx.MockTransport`):** Verified 1:1 HTTP-to-counter equality across all 9 scenarios: 200 OK (`1`), 429→200 (`2`, `retry=1`), 500→200 (`2`, `retry=1`), 401 (`1`, `retry=0`), 402 (`1`, `retry=0`), `ReadTimeout` (`2`, `retry=1`), malformed JSON repair (`2`, `repair=1`), tool call + interpretation (`2`, `native_tool_calling_used=True`), and 429→malformed JSON→repair (`3`, `retry=1`, `repair=1`).

### Offline Telemetry Investigation (`dc.services.visualstudio.com`)
- Scanned the entire repository (`*.py`) and core installed packages (`agno`, `openai`, `duckdb`, `sentence_transformers`, `pydantic`) for `dc.services.visualstudio.com` and Application Insights endpoints: **0 hits**.
- All Agno `Agent` and `Workflow` instances in production and test code explicitly configure `telemetry=False`.
- Conclusion: The `dc.services.visualstudio.com` request observed in the external audit environment originates from host/IDE-level Microsoft Visual Studio / VS Code telemetry, not from ResearchLens AI or its Python dependencies.

---

## 11. Compound Numerical Association Grounding (Final Phase 5 Correction)

An independent audit of commit `aeae696` reproduced two compound-sentence grounding failures through the native Agno Workflow with `facts=[]`:
- **Failure A (Swapped metrics):** Source `"The model achieved 90% accuracy and 85% precision."` accepted candidate answer `"The model achieved 85% accuracy and 90% precision."`.
- **Failure B (Swapped splits):** Source `"Training accuracy was 95% and test accuracy was 80%."` accepted candidate answer `"Test accuracy was 95%."`.

### Root Cause
`verify_answer_numerical_grounding()` split the **candidate answer** into local numeric subclauses via `_split_compound_numeric_subclauses()`, but extracted metrics and qualifiers from the **unsplit trusted source clause** `t_clause`. As a result, a compound source sentence collapsed into bags (`metrics={'accuracy', 'precision'}`, `splits={'train', 'test'}`), allowing any overlapping metric or qualifier to match any number in the same sentence.

### Presence vs Association & Corrected Strategy
Numerical **presence** (that `85%` and `90%` both appear in the citation) does not prove numerical **association** (which metric or split owns each number). The fix applies symmetric segmentation:
1. `_split_compound_numeric_subclauses()` now segments both answer clauses and recovered trusted source clauses on `and`, comma lists (including Oxford `, and`), and comparative conjunctions (`compared with/to`, `versus`, `vs`, `while`, `whereas`) whenever every segment contains a numeric mention.
2. Parent-clause metrics/qualifiers are inherited into a subclause **only** when unambiguous (cardinality 1).
3. If an indivisible trusted subclause still contains conflicting metrics/qualifiers or a paired `"respectively"` construction, verification conservatively rejects the draft and falls back to `build_verified_evidence_answer()` (rendering the trusted verbatim citation with an omission note while never preserving the swapped claim in the answer body).

### Remaining Limitations
- Deterministic segmentation covers standard conjunctions and comparative clauses; deeply nested natural-language prose or coreference across distant sentences conservatively falls back to verbatim cited evidence rather than guessing.


