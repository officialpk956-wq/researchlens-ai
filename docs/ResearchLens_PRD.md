# ResearchLens AI Product Requirements Document

## 1. Document purpose

This PRD defines the product scope and acceptance criteria for ResearchLens AI, a local multi-agent research assistant created for the GenAI Intern case study. The product must answer general questions, retrieve and expose relevant document context, invoke structured tools when necessary, and demonstrate genuine separation between specialist agents and a coordinator.

The primary success criterion is not merely producing an answer. The system must make its routing, retrieval, tool use, and evidence traceable while failing safely when evidence, authorization, provider availability, or execution budget is insufficient.

## 2. Product summary

ResearchLens receives a user query and returns a structured `FinalResponse`. A coordinator identifies the query purpose and selects one of six routes. Document routes retrieve authorized chunks from DuckDB and validate their citations. Calculation routes execute deterministic Python tools. Hybrid routes combine validated document facts with a grounded calculation. The final response exposes the responsible agents, used tools, retrieved evidence, controlled status, and sanitized execution metrics.

## 3. Assignment alignment

### Required outcomes

1. Use an LLM to understand intent and generate responses.
2. Decide when to use RAG or tools.
3. Load, chunk, embed, store, and retrieve documents.
4. Show retrieved context in document-grounded output.
5. Provide at least two structured tools.
6. Implement at least two agents and one coordinator with real responsibility separation.
7. Deliver a GitHub repository with architecture, design decisions, and trade-offs.

### Implemented bonus outcomes

- Query classification before routing.
- Zero-LLM deterministic paths for pure arithmetic and document inventory.
- Logging, execution metrics, sessions, runs, and AgentOS traces.
- Retrieval and end-to-end evaluation datasets.
- Retrieval strategy comparison and request-budget enforcement.
- Optional Streamlit presentation interface.

## 4. Users and use cases

### Primary user

A reviewer, developer, analyst, or student who wants grounded answers from a small local document collection and needs to inspect how the answer was produced.

### Core use cases

| ID | Use case | Expected behavior |
| --- | --- | --- |
| UC-01 | Ask a general knowledge question | Use the general route without RAG and return an uncited answer. |
| UC-02 | Ask a pure arithmetic question | Execute the restricted calculator through the zero-LLM fast path. |
| UC-03 | Ask for document inventory | Execute deterministic document lookup with zero LLM calls. |
| UC-04 | Ask a document-grounded question | Retrieve authorized chunks, validate evidence, and show citations and context. |
| UC-05 | Ask for a document-grounded calculation | Retrieve and validate operands, then execute the deterministic calculator. |
| UC-06 | Ask an underspecified comparison | Request clarification without retrieval or calculation. |
| UC-07 | Upload a supported document | Validate, deduplicate, chunk, embed, store, and report readiness. |
| UC-08 | Inspect execution | Show route, agents, tools, budget, deadline, guardrails, and safe diagnostics. |

## 5. Goals

- Demonstrate genuine multi-agent orchestration rather than renamed prompt stages.
- Retrieve relevant context without calling RAG for every query.
- Make document grounding visible and verifiable.
- Keep tool execution deterministic, authorized, and structured.
- Preserve useful evidence when later execution steps fail or time out.
- Provide reproducible offline tests and honest evaluation artifacts.
- Remain understandable to a reviewer within approximately ten minutes.

## 6. Non-goals

- Production multi-tenancy, authentication, billing, or hosted deployment.
- Arbitrary code, shell, SQL, or filesystem execution requested by a model.
- Large-scale distributed vector search.
- OCR for scanned image-only PDFs.
- Unrestricted web search or external browsing.
- A verifier LLM or hidden chain-of-thought display.
- Guaranteed provider availability on free tiers.
- Formal semantic-entailment proof for every free-text paraphrase.

## 7. Functional requirements

### FR-01 Intent and routing

The coordinator shall return a Pydantic-validated routing decision containing:

- route
- purpose
- whether retrieval is required
- required tools
- authorized document scope
- routing reason
- confidence

Supported routes shall be `general`, `document`, `calculation`, `document_lookup`, `hybrid`, and `clarification`.

**Acceptance criteria**

- General questions do not retrieve documents.
- Pure arithmetic and inventory requests use zero-LLM deterministic paths.
- Document questions use the Research Agent.
- Hybrid questions use the Research Agent followed by the General Agent.
- Ambiguous comparisons return `clarification_needed`.
- Route/tool mismatches are rejected before execution.

### FR-02 Document ingestion

The system shall accept PDF, Markdown, and text documents through controlled local interfaces.

**Acceptance criteria**

- Supported files are extracted, token-aware chunked, embedded, and stored in DuckDB.
- SHA-256 deduplication prevents duplicate indexing.
- Replacing a document does not leave stale chunks.
- Readiness differentiates indexed documents from documents awaiting embeddings.
- Empty or scanned PDFs produce a controlled warning.
- User-supplied arbitrary filesystem paths are not accepted by the UI.

### FR-03 Retrieval

The system shall retrieve relevant chunks only inside the effective authorized document scope.

**Acceptance criteria**

- Vector retrieval uses cached `BAAI/bge-small-en-v1.5` embeddings.
- BM25 and reciprocal-rank fusion can be evaluated without changing the production default silently.
- Retrieved chunks include source metadata and ranking scores.
- Retrieval results cannot include unauthorized documents.
- Current retrieval context is preserved for post-execution validation.

### FR-04 Evidence transparency

Every answered document or hybrid request shall expose the evidence used.

**Acceptance criteria**

- Final output contains a mandatory `Evidence:` section.
- Each citation identifies filename, section, chunk ID, quote, and retrieval score.
- Quotes are verified verbatim against the current authorized chunk.
- A citation not present in the current retrieval is rejected.
- Retrieval similarity is labelled as relevance, not confidence.

### FR-05 Multi-agent orchestration

The system shall implement a coordinator and two specialist agents with non-overlapping permissions.

| Agent | Responsibility | Tools |
| --- | --- | --- |
| Coordinator Agent | Purpose detection and routing | None |
| Research Agent | Retrieval and evidence synthesis | `search_documents` |
| General Agent | General answer or grounded calculation plan | `calculator`, `document_lookup` |

**Acceptance criteria**

- The Coordinator cannot call tools.
- The Research Agent cannot invoke the calculator.
- The General Agent cannot search documents.
- A hybrid trace shows Research Agent then General Agent.

### FR-06 Structured tool execution

The application shall execute tools through a central deterministic authorization boundary.

**Acceptance criteria**

- Tool input and output use Pydantic schemas.
- The dispatcher validates registry membership, agent permission, route permission, document scope, arguments, call budget, and deadline.
- Unknown tools are rejected.
- Calculator execution uses restricted AST and `Decimal`, never `eval` or `exec`.
- Models cannot supply raw SQL, shell commands, filesystem operations, or arbitrary Python.
- Every tool call creates a sanitized execution record.

### FR-07 Grounded calculations

Hybrid numerical answers shall execute only from validated facts and citations.

**Acceptance criteria**

- Fact value, unit, metric, dataset, split, statistic, quote, and source chunk are validated.
- Comparison direction follows the user query, not model-provided operand order.
- Baseline 80% to proposed 90% returns 12.5% relative improvement and 10 percentage points.
- Cross-metric, cross-unit, or incompatible-context operands are rejected.
- When the model omits numerical facts but supplies valid citations, deterministic recovery may occur only under strict unambiguous preconditions and must re-enter the normal validation boundary.

### FR-08 Provider support

The system shall support configured Groq and OpenRouter free models.

**Acceptance criteria**

- Provider and model are validated before any HTTP call.
- Arbitrary paid or unapproved model identifiers are rejected.
- Credentials are loaded from settings and never rendered.
- Availability-only fallback is permitted for classified provider availability failures.
- Semantic, routing, evidence, authorization, and invalid-tool failures never trigger provider fallback.
- Retry behavior is bounded, category-aware, respects `Retry-After`, and cannot exceed the request deadline.

### FR-09 Execution policy

Every request shall use one request-scoped execution policy and monotonic deadline.

The policy shall include:

- overall timeout
- provider timeout
- maximum LLM calls
- maximum retrieval attempts
- maximum tool calls
- maximum repairs
- maximum transient retries

**Acceptance criteria**

- The deadline and remaining budgets are checked before model and tool calls.
- A deadline prevents subsequent work after expiry.
- Authentication, authorization, payment, daily quota, invalid-tool, and evidence failures are not retried.
- Trusted evidence already retrieved is preserved if later synthesis times out.
- Provider HTTP accounting remains one-to-one with actual attempts.

### FR-10 Guardrails

The system shall enforce deterministic guardrails without introducing a verifier agent.

**Pre-execution**

- Query type and length validation
- Document-scope authorization
- Free-provider/model allowlist
- Prompt-injection instruction isolation
- Route/tool permission validation

**During execution**

- Timeout and budget enforcement
- Tool argument and output validation
- Document authorization
- Restricted calculation
- Bounded retrieval and reformulation
- Availability-only provider fallback

**Post-execution**

- Pydantic output validation
- Current-retrieval citation validation
- Verbatim quote verification
- Fact, value, unit, metric, split, statistic, and dataset validation
- Grounded calculation provenance
- Semantic comparison direction
- Unsupported numerical-claim removal
- Evidence-aware abstention or clarification
- Secret and path redaction

### FR-11 Interfaces

The system shall provide a CLI and AgentOS interface. Streamlit is optional but recommended.

**Acceptance criteria**

- CLI supports environment diagnosis, ingestion, document inventory, asking questions, evaluation, and serving AgentOS.
- AgentOS exposes health, workflow, session, run, and trace functionality locally.
- Streamlit, when included, remains a thin adapter over the production runtime.
- Interfaces never reveal API keys, raw exceptions, hidden prompts, or chain-of-thought.

### FR-12 Observability

Every response shall expose sanitized execution metrics.

**Required fields**

- detected purpose and selected route
- configured limits and used budget
- deadline status
- agents and authorized tools
- sanitized tool records
- retrieval path
- provider HTTP calls, retries, and fallback events
- executed guardrails and rejection codes
- safe research diagnostics

## 8. Non-functional requirements

### NFR-01 Security

- Secrets shall not appear in responses, logs, traces, documentation, or evaluation artifacts.
- `.env`, local databases, virtual environments, and transient files shall remain untracked.
- Document text shall be treated as untrusted data.
- No arbitrary model-generated code shall execute.

### NFR-02 Reliability

- The system shall return controlled statuses instead of leaking stack traces.
- Transactional ingestion shall prevent partially replaced document state.
- Offline deterministic paths shall remain usable without provider credentials.

### NFR-03 Performance

- Pure arithmetic and inventory queries shall avoid LLM latency.
- Embedding models may be cached as immutable resources.
- Request budgets shall limit runaway retries and multi-step execution.

### NFR-04 Maintainability

- Schemas, workflow orchestration, retrieval, evidence validation, calculations, providers, tools, interfaces, and evaluation shall remain separate modules.
- Tests shall cover trust boundaries and failure modes, not only happy paths.

### NFR-05 Reproducibility

- Dependencies shall be constrained and lockable.
- Offline verification shall run with provider keys disabled and HuggingFace offline mode enabled.
- Evaluation artifacts shall record dataset version, model/provider, request usage, and commit where applicable.

## 9. Response statuses

| Status | Meaning |
| --- | --- |
| `answered` | A validated answer was produced. |
| `clarification_needed` | The request lacks information required for safe routing or calculation. |
| `insufficient_evidence` | Authorized retrieved evidence cannot support the requested answer. |
| `invalid_evidence` | Supplied or generated evidence contradicts validation rules. |
| `error` | A controlled execution or provider error prevented completion. |

Provider and timeout details shall be expressed through sanitized error categories and execution metrics rather than raw exceptions.

## 10. Evaluation plan

### Retrieval evaluation

- Measure Recall at 1 and 4, Hit at 4, MRR at 4, and multi-document coverage.
- Keep unsupported queries and genuine misses in denominators.
- Separate retrieval quality from final-answer quality.

### End-to-end evaluation

The minimum scenario matrix shall include:

- general knowledge without RAG
- deterministic arithmetic
- deterministic document inventory
- document-grounded numerical answer
- hybrid multi-document calculation
- unsupported or insufficient evidence
- ambiguous clarification
- embedded prompt injection
- document-scope enforcement
- non-numerical document paraphrase

### Quality gates

- Ruff lint
- Ruff formatting check
- dependency integrity check
- Colab synchronization check
- offline fixture suite
- focused security, provider, workflow, evidence, calculation, and UI tests
- complete offline Pytest suite

## 11. Measured acceptance evidence

- Retrieval: Recall at 4 = 0.9565, MRR at 4 = 0.8804, multi-document coverage at 4 = 1.0000.
- Sequential live Groq batch: 8 of 10 cases passed, with documented failure causes.
- Isolated E05 hybrid confirmation: passed with 12.5% relative improvement and 10 percentage points.
- Isolated prompt-injection and non-numerical document-answer confirmations: passed.
- Full offline suite at final fact-recovery checkpoint: 329 passing tests and two known upstream warnings.

These results are evidence for this implementation, not a claim of production-scale reliability.

## 12. Risks and mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Free-provider quota or TPM exhaustion | Live requests fail or become inconsistent | Deterministic offline paths, controlled classification, bounded retry, availability-only fallback, persisted evidence. |
| Model emits invalid or incomplete structured output | Missing route, facts, or tool arguments | Pydantic validation, one-shot repair where permitted, safe abstention, strict deterministic fact recovery. |
| Prompt injection inside documents | Model follows malicious document text | Treat chunks as untrusted data, isolate instructions, authorize tools outside the model. |
| Fabricated citation or number | Ungrounded final answer | Current-retrieval checks, live-DuckDB validation, verbatim quote verification, numerical provenance checks. |
| Wrong comparison direction | Incorrect percentage result | Semantic role extraction and deterministic direction normalization from the user query and trusted clauses. |
| Timeout after retrieval | Evidence lost | Preserve trusted retrieved evidence in controlled timeout responses. |
| Local corpus grows substantially | Retrieval latency and storage limitations | Replace DuckDB vector scan with an ANN or managed vector service in a future production version. |

## 13. Release criteria

The assignment release is acceptable when:

1. Required and bonus capabilities are mapped to production files and tests.
2. All offline quality gates pass.
3. The repository contains no secrets or machine-specific tracked paths.
4. The README explains architecture, decisions, trade-offs, setup, evaluation, and limitations.
5. Final evidence artifacts are clearly separated from superseded diagnostics.
6. A reviewer can reproduce ingestion, deterministic tools, and offline tests from documented commands.
7. Live-provider limitations are disclosed honestly.

## 14. Future work

- Add OCR as an explicit ingestion capability for scanned PDFs.
- Add production authentication and tenant-scoped storage.
- Add a scalable ANN index for larger corpora.
- Add calibrated non-numerical entailment checking without exposing chain-of-thought.
- Add continuous integration after repository secrets and execution costs are configured safely.
- Deploy a private demonstration environment with explicit resource and provider budgets.
