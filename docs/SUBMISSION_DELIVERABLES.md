# ResearchLens AI Submission Deliverables

## 1. Submission summary

ResearchLens AI satisfies the required GenAI Intern case-study scope and implements all listed bonus areas. The submission emphasizes selective RAG, real agent responsibility separation, structured deterministic tools, visible retrieved context, clean modular design, and honest evaluation evidence.

**Repository:** https://github.com/officialpk956-wq/researchlens-ai  
**Default branch:** `main`  
**Final submission evidence commit:** `5ef2c67`  
**Final grounded hybrid verification:** passed using Groq with three inference calls

## 2. Required deliverables

| Deliverable | Status | Evidence |
| --- | --- | --- |
| Public GitHub repository | Complete | Repository URL above; `main` pushed successfully. |
| Core LLM agent behavior | Complete | Validated coordinator routing and specialist-agent execution. |
| Basic RAG pipeline | Complete | PDF/Markdown/text ingestion, token-aware chunks, BGE embeddings, DuckDB storage, scoped retrieval. |
| Retrieved context visible | Complete | Document and hybrid responses contain `retrieved_chunks` plus a mandatory `Evidence:` section. |
| At least two tools | Complete | Restricted calculator, deterministic document lookup, and bounded document search. |
| Two agents and one coordinator | Complete | Research Agent, General Agent, Coordinator Agent. |
| Interface | Complete | Rich CLI and AgentOS satisfy the optional UI requirement; Streamlit is a planned extension. |
| README architecture diagram | Complete | Multi-agent and four-layer execution architecture. |
| Design decisions | Complete | Deterministic guardrails, centralized authorization, one deadline, DuckDB, free providers. |
| Trade-offs | Complete | Reliability, scale, provider availability, semantic-grounding, and interface limitations documented. |

## 3. Requirement traceability matrix

| Brief requirement | Implementation evidence | Verification evidence |
| --- | --- | --- |
| Understand user intent | Pydantic routing decision with purpose, route, tools, scope, reason, confidence | Intent and routing regression tests |
| Decide when to use tools or RAG | Six-route coordinator plus deterministic fast paths | General no-RAG, arithmetic zero-LLM, inventory zero-LLM tests |
| Generate final responses | Structured `FinalResponse` with controlled status and metrics | Workflow and schema tests |
| Load documents | PDF, Markdown, and text ingestion | Ingestion and CLI tests |
| Chunk and embed data | Token-aware chunking and BGE embeddings | Embedding and retrieval tests |
| Store in DuckDB | Transactional document, chunk, metadata, vector, and FTS lifecycle | Store, replacement, and index-lifecycle tests |
| Retrieve relevant chunks | Scoped vector retrieval; BM25/RRF evaluation | Retrieval suite and persisted metrics |
| Show retrieved context | Structured chunks and rendered evidence section | Evidence rendering and end-to-end tests |
| Calculator tool | Restricted AST and Decimal backend | Calculator security and grounded calculation tests |
| Lookup tool | Deterministic document inventory | Zero-LLM document lookup tests |
| Structured tool I/O | Pydantic request/response contracts and dispatcher | Tool authorization and malformed-argument tests |
| Retriever Agent | Research Agent owns document evidence work | Document route and trace tests |
| General Agent | Owns general answers and grounded calculation plans | General and hybrid tests |
| Coordinator | Owns purpose detection and routing, with no tools | Route and permission tests |

## 4. Bonus deliverables

| Bonus | Status | Evidence |
| --- | --- | --- |
| Query classification before routing | Complete | Explicit purpose and route in routing decision and execution metrics. |
| Avoid unnecessary RAG | Complete | General route excludes RAG; arithmetic and inventory are zero-LLM fast paths. |
| Logging and tracing | Complete | Sanitized metrics, tool records, provider accounting, AgentOS sessions/runs/traces. |
| Evaluation dataset | Complete | 25-query retrieval dataset and 10-case end-to-end suite. |
| Performance optimization | Complete within assignment scope | Cached embeddings, deterministic fast paths, bounded retrieval, request budgets. |

## 5. Evaluation-criteria response

### Agent design

The implementation is not a sequence of agents with identical privileges. The Coordinator decides purpose and route without tools. The Research Agent alone handles retrieval. The General Agent handles general responses and calculation planning but cannot retrieve documents. The Python dispatcher enforces the separation even when a model requests an invalid tool.

### RAG quality

Retrieval is measured independently of answer quality. The final BGE baseline reports Recall at 4 of 0.9565 and MRR at 4 of 0.8804, while preserving a genuine miss. Document scope is applied before retrieval, and citations must belong to the current authorized retrieval.

### Tool usage

Tools have structured inputs and outputs, explicit agent and route permissions, and deterministic implementations. The calculator cannot run arbitrary code. Hybrid calculations execute only after citation and fact validation.

### System design

The repository separates schemas, ingestion, storage, embeddings, retrieval, evidence validation, grounded calculations, providers, orchestration, interfaces, and evaluation. One execution policy controls deadlines and budgets across all steps.

### Code quality

Offline linting, formatting, dependency checks, synchronization checks, fixture tests, focused trust-boundary tests, and the full test suite are documented. Errors are classified and returned as controlled statuses instead of raw exceptions.

### Clarity of thinking

The documentation explains why deterministic guardrails are used instead of a verifier agent, why tool authorization is outside the model, why one request deadline is propagated, and where the local DuckDB and free-provider design stops being production-grade.

## 6. Evidence artifacts

### Recommended reviewer evidence

| Artifact | Purpose |
| --- | --- |
| `README.md` | Reviewer-first overview, setup, architecture, results, and limitations |
| `docs/architecture.md` | Detailed invariants, lifecycle, threat model, and file/test mapping |
| `docs/phase7b_live_evaluation.md` | Honest live-evaluation chronology and failure analysis |
| `eval/results/end_to_end_groq_final.json` | Full sequential ten-case Groq run |
| `eval/results/end_to_end_groq_e05_fact_recovery_final.json` | Final grounded hybrid verification |
| `eval/results/end_to_end_groq_e08_isolated.json` | Prompt-injection resistance confirmation |
| `eval/results/end_to_end_groq_e10_compat_rerun.json` | Non-numerical document paraphrase confirmation |
| Retrieval evaluation results | BGE retrieval metrics and genuine miss documentation |

### Final E05 behavior

- Route: `hybrid`
- Status: `answered`
- Agents: Research Agent, then General Agent
- Tools: `search_documents`, then `calculator`
- Sources: `baseline.md`, `proposed.md`
- Inputs: baseline accuracy 80%, proposed accuracy 90%
- Result: 12.5% relative improvement
- Absolute difference: 10 percentage points
- Inference calls: 3
- Deadline: OK
- Guardrail rejections: none

## 7. Verification record

| Check | Final recorded result |
| --- | --- |
| Ruff lint | Passed |
| Ruff format check | Passed |
| Dependency integrity | Passed |
| Colab synchronization | Passed |
| Offline fixture | 9 of 9 passed |
| Retrieval baseline | Recall@4 0.9565; MRR@4 0.8804; MultiDocCov@4 1.0000 |
| Full offline Pytest suite | 329 passed; 2 known upstream warnings |
| Final live E05 | Passed; 3 of 8 request budget used |
| Secret/path scan of final E05 report | No hits |

The known warnings are upstream Agno/FastAPI duplicate-operation-ID warnings and are not hidden as passing application behavior.

## 8. Security checklist

- [x] `.env` is ignored and untracked.
- [x] API keys are absent from tracked results and documentation.
- [x] Provider keys are redacted from settings summaries and errors.
- [x] Local virtual environments and databases are not submission artifacts.
- [x] Model-generated arbitrary code, SQL, shell, and filesystem operations are rejected.
- [x] Document instructions are isolated as untrusted data.
- [x] Tool permissions are enforced outside the model.
- [x] Retrieved citations are validated against current authorized chunks.
- [x] Machine-specific paths are excluded from tracked documentation and final evidence.
- [ ] Any key pasted into a chat or external tool should be rotated before long-term use.

## 9. Reproduction checklist

From Windows `cmd.exe`:

```bat
git clone https://github.com/officialpk956-wq/researchlens-ai.git
cd researchlens-ai
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set AGNO_TELEMETRY=false
.venv\Scripts\python.exe cli.py ingest data\sample_docs --backend bge --local-files-only
.venv\Scripts\python.exe cli.py documents
.venv\Scripts\python.exe offline_test.py
.venv\Scripts\python.exe -m pytest -q
```

Live inference additionally requires a valid configured Groq or OpenRouter key and remains subject to free-tier limits.

## 10. Reviewer demonstration script

1. Run `cli.py doctor` and show four retrieval-ready sample documents.
2. Ask `Compute 18 * 24 + 7` and show the zero-LLM calculator path.
3. Ask `How many documents are indexed?` and show deterministic lookup.
4. Ask the baseline accuracy question and show `baseline.md`, the verified quote, and cosine relevance.
5. Ask the hybrid baseline-to-proposed improvement question and show the two agents, two tools, validated evidence, 12.5% result, and 10 percentage points.
6. Ask `Compare the results and compute the improvement.` and show controlled clarification.
7. Open AgentOS traces and show Coordinator, Research, General, and finalization steps without exposing hidden prompts or secrets.
8. Explain the four execution layers and why the application verifies model proposals.

## 11. Honest limitations to disclose

- Provider free tiers can throttle or remove models.
- DuckDB vector search is designed for a small local corpus.
- Scanned PDFs need an OCR extension.
- Arbitrary non-numerical entailment is not formally guaranteed.
- Local interfaces do not provide production authentication or multi-tenancy.
- Sequential live evaluations can be affected by provider TPM and quota windows; isolated confirmations are labelled separately.

## 12. Final submission checklist

- [x] Repository is public and `main` is pushed.
- [x] README contains architecture, decisions, trade-offs, setup, results, security, and limitations.
- [x] Required agents, tools, RAG pipeline, and visible evidence are implemented.
- [x] Bonus routing, fast paths, tracing, and evaluation are implemented.
- [x] Final grounded hybrid evidence is tracked.
- [x] `.env` is ignored and not tracked.
- [x] Commit history remains logically staged by phase and correction.
- [x] Superseded local diagnostic files are not confused with final submission evidence.
- [ ] Add repository topics and an optional screenshot after the Streamlit UI is implemented.
- [ ] Rotate any provider credential that was ever pasted into chat.

## 13. Suggested submission message

**Subject:** GenAI Intern Case Study Submission - ResearchLens AI

Hello,

Please find my completed ResearchLens AI case-study submission:

https://github.com/officialpk956-wq/researchlens-ai

The project implements a selective multi-agent RAG workflow with a Coordinator Agent, Research Agent, and General Agent; structured Python tools; visible retrieved evidence; deterministic guardrails; request-level execution limits; Groq/OpenRouter support; AgentOS observability; and reproducible retrieval and end-to-end evaluation.

The README provides the architecture, design decisions, trade-offs, reproduction commands, measured results, and known limitations.

Regards,  
Priyanshu Kumar
