# Architecture Decision Records (ADRs)

This document records the core architectural decisions for **ResearchLens**, a multi-agent AI Research Assistant built on Agno, DuckDB, local BGE embeddings, and OpenRouter's free model tier. Each decision reflects the specific constraints of this case study: strict evidence grounding, deterministic tool execution, free-tier LLM reliability limits, local/Colab reproducibility, and minimal infrastructure overhead.

---

## ADR-001: Agno Workflow and Router versus Agno Team

### Problem
Queries entering ResearchLens span six distinct execution patterns (`general`, `document`, `calculation`, `document_lookup`, `hybrid`, and `clarification`). Some queries require zero LLM calls (deterministic arithmetic and metadata lookup), some require a single specialist, and `hybrid` queries require strict sequential handoff from document evidence extraction to calculation. We need an orchestration construct that enforces these boundaries deterministically.

### Selected Approach
Use native **Agno `Workflow`** with a **`Router`** as the first workflow component, backed by a deterministic fast-path selector that falls back to a structured-output Coordinator Agent and returns either a single `Step` or an ordered `list[Step]` (for example, `[research_step, general_step]` on `hybrid`).

### Alternatives Considered
1. **Agno `Team` (`coordinate` / `route` / `collaborate` mode)** where a team leader dynamically delegates to member agents over free-form text messages.
2. **Flat sequential `Workflow`** without a `Router`, running retrieval on every query and letting a final agent ignore irrelevant context.

### Why Alternatives Were Rejected
- **Agno `Team`**: Team coordination relies on an LLM leader deciding delegation via tool calls on every request. Under OpenRouter's `:free` tier, this adds unnecessary LLM round-trips even for trivial arithmetic (`Compute 18 * 24 + 7`) or document counts (`How many documents are indexed?`), increases latency and 429/timeout risk, and makes enforcing strict "never run RAG on general/math queries" harder to test deterministically.
- **Flat sequential `Workflow`**: Violates the explicit requirement to avoid unnecessary RAG calls and wastes embedding/retrieval compute on general knowledge and pure calculation requests.

### Benefits
- Zero-LLM fast paths execute in milliseconds for arithmetic and inventory queries.
- Route invariants (`RoutingDecision`) and sequential handoff (`ResearchResult` -> `GeneralAgent`) are structurally enforced by code rather than prompt hope.
- Each branch can be unit-tested offline using deterministic step executors and fixtures without live model calls.

### Trade-offs
- Adding a new route or multi-step collaboration pattern requires updating the `Router` choices and `QueryRoute` enum rather than just editing a team leader prompt.
- Less flexible for open-ended, multi-turn autonomous agent negotiation (not needed for this query-answering workload).

### Conditions to Revisit
Revisit in favor of an Agno `Team` (or nested `Team` inside a `Workflow` step) if future requirements demand open-ended iterative research loops where agents must dynamically debate, spawn ad-hoc sub-tasks, or re-plan mid-execution beyond fixed routes.

---

## ADR-002: Agno Orchestration versus Pure Python Dispatch

### Problem
The existing Phase 0 implementation (`src/agents/coordinator.py` and `src/client.py`) uses custom `urllib.request` HTTP calls and an `if/elif` Python dispatch loop. While compact, it lacks native session storage, standardized step execution, OpenTelemetry tracing, and a control-plane API/UI.

### Selected Approach
Migrate orchestration onto native **Agno primitives** (`Workflow`, `Router`, `Step`, `StepInput`, `StepOutput`, `Agent`, `OpenRouter`, `SqliteDb`, `AgentOS`), while keeping pure Python functions strictly for deterministic policies (fast-path regex/AST checks, Pydantic validation, DuckDB retrieval, calculator AST evaluation, and metadata SQL).

### Alternatives Considered
1. **Retaining pure Python dispatch** (`src/agents/coordinator.py` + `urllib`) and hand-rolling FastAPI routes, SQLite trace logging, and structured-output retry logic.
2. **LangGraph / CrewAI** as alternative orchestration frameworks.

### Why Alternatives Were Rejected
- **Pure Python dispatch**: Reimplementing session persistence, OpenTelemetry span capture, workflow run history, and a web control plane from scratch duplicates what Agno AgentOS provides out of the box and leaves the mandatory AgentOS UI requirement unmet.
- **LangGraph / CrewAI**: Explicitly outside the approved stack; LangGraph introduces heavier graph boilerplate for a 6-route pipeline, and CrewAI's role-playing abstractions blur deterministic step handoff boundaries.

### Benefits
- Native `Workflow` execution provides built-in `StepInput.previous_step_content`, SQLite session persistence, OpenTelemetry/OpenInference tracing, and first-class registration in `AgentOS`.
- Deterministic Python functions remain cleanly testable as `Step(executor=...)` callables without sacrificing framework observability.

### Trade-offs
- Introduces a framework dependency (`agno`, `fastapi`, `uvicorn`, `sqlalchemy`, `opentelemetry-*`) that increases `.venv` and Colab install time compared to the original 4-line `requirements.txt`.
- Ties workflow handoff contracts to Agno's `StepInput`/`StepOutput` lifecycle, requiring version pinning and API verification tests.

### Conditions to Revisit
Revisit if Agno introduces breaking changes to `Router` multi-step execution or if deployment moves to an ultra-constrained serverless environment where cold-start package size must stay under ~20 MB.

---

## ADR-003: Two Specialist Agents versus a Single Agent

### Problem
A single omnipotent agent with simultaneous access to document retrieval, arithmetic calculation, metadata lookup, and general answering can easily hallucinate numbers from prose instead of calling the calculator, invoke RAG on general knowledge questions, or fall victim to prompt injection embedded inside untrusted documents (`data/sample_docs/untrusted.md`).

### Selected Approach
Enforce genuine least-privilege separation across three distinct roles:
1. **Coordinator Agent**: Intent classification only (`RoutingDecision`). No calculator, no retrieval, no database access.
2. **Research Agent**: Semantic/lexical document retrieval, verbatim quote verification, structured fact extraction (`ResearchResult`), and abstention when evidence is missing. Cannot execute calculations or arbitrary SQL.
3. **General Agent**: General explanations, AST calculator tool, document metadata lookup, and hybrid synthesis strictly over structured `ResearchResult` facts passed from the Research Agent. Cannot query the vector store.

### Alternatives Considered
1. **Single ReAct/tool-calling agent** with all three tools (`search_documents`, `calculator`, `doc_lookup`) attached.
2. **Four or more micro-agents** (separate Planner, Retriever, Fact-Extractor, Calculator, and Synthesizer agents).

### Why Alternatives Were Rejected
- **Single agent**: Fails the multi-agent architectural requirement and blurs trust boundaries—untrusted document text retrieved into the same context window that holds the calculator and DB tools enlarges the prompt-injection blast radius.
- **Four+ micro-agents**: Artificial wrapper explosion. On free-tier OpenRouter models, every extra LLM hop compounds latency, JSON-formatting failures, and rate-limit exhaustion without improving answer accuracy.

### Benefits
- Clear security boundary: untrusted document passages are processed by the Research Agent and reduced to verified `RetrievedChunk` quotes + `ExtractedFact` objects before reaching the General Agent for calculation.
- Independent unit testing and prompt tuning for retrieval/grounding versus explanation/tool execution.
- Transparent attribution in `FinalResponse.agents_used` (e.g., `["ResearchAgent", "GeneralAgent"]` for hybrid runs).

### Trade-offs
- Hybrid queries require two sequential agent stages (higher latency than a single call when both stages invoke the LLM).
- Requires maintaining clean Pydantic handoff contracts (`ResearchResult`) between the two specialists.

### Conditions to Revisit
Revisit if future workloads add fundamentally distinct tool domains (e.g., external web search, SQL analytics over structured CSVs, or code execution) that warrant an additional isolated specialist.

---

## ADR-004: Custom DuckDB Retrieval versus External Vector Databases

### Problem
ResearchLens must store document metadata, chunk text, and 384-dimensional embeddings locally, support exact cosine similarity now and DuckDB FTS (BM25) + Reciprocal Rank Fusion later, and run identically on a Windows developer laptop and an ephemeral Google Colab container with zero external services.

### Selected Approach
Use an embedded **DuckDB** database (`knowledge.duckdb` on disk, `:memory:` in offline tests) with relational `documents` and `chunks` tables, `FLOAT[384]` fixed-size array vectors, and `array_cosine_similarity` for exact vector ranking.

### Alternatives Considered
1. **ChromaDB** (embedded vector database).
2. **Qdrant / Pinecone / Milvus** (dedicated vector database servers or managed cloud services).
3. **SQLite + sqlite-vec / numpy flat arrays**.

### Why Alternatives Were Rejected
- **ChromaDB**: Explicitly excluded; adds heavier dependency chains (onnxruntime/telemetry/sqlite migrations) and weakens relational metadata querying compared to native SQL joins.
- **Qdrant / Pinecone**: Explicitly excluded; requires provisioning Docker containers or external hosted accounts, violating the local/Colab zero-infrastructure requirement and adding credential/network failure modes.
- **SQLite + numpy**: Requires loading all embeddings into Python memory for scoring and lacks DuckDB's built-in vectorized `array_cosine_similarity` and native `fts` BM25 extension in a single analytical engine.

### Benefits
- Single-file zero-daemon storage that works out of the box in Windows `.venv`, pytest `:memory:`, and Google Colab.
- Atomic SQL transactions keep `documents` and `chunks` metadata strictly synchronized with vectors.
- Direct path to Phase 3 hybrid search using DuckDB's built-in `fts` extension (`PRAGMA create_fts_index`) without introducing a second database.

### Trade-offs
- Single-writer concurrency model (file lock per process); not suited for high-concurrency multi-worker write workloads.
- Exact scan latency scales linearly ($O(N)$) with chunk count rather than sub-linearly like HNSW indexes.

### Conditions to Revisit
Revisit if the corpus grows past ~100,000 chunks, requires concurrent multi-user live ingestion across multiple API replicas, or demands sub-20ms filtered ANN queries at million-vector scale.

---

## ADR-005: Local Embeddings versus Hosted Embedding APIs

### Problem
Document ingestion and query retrieval require converting text into 384-dimensional dense vectors. Relying on a hosted embedding API would couple indexing and retrieval to network availability, API quotas, and potentially paid billing tiers.

### Selected Approach
Run **`BAAI/bge-small-en-v1.5`** (384 dimensions) locally via `sentence-transformers` on CPU (or Colab GPU when available), with normalized embeddings and the BGE query prefix (`"Represent this sentence for searching relevant passages: "`).

### Alternatives Considered
1. **Hosted OpenRouter / OpenAI / Cohere embedding APIs** (e.g., `text-embedding-3-small`).
2. **Pure lexical TF-IDF / BM25 only** with no dense embeddings.

### Why Alternatives Were Rejected
- **Hosted embedding APIs**: Introduces paid or rate-limited API dependencies for every document chunk and query, sends full document corpora over the network during ingestion, and breaks local deterministic reproducibility when offline or rate-limited.
- **Lexical-only**: Fails semantic paraphrase queries (e.g., matching conceptual questions where exact terms do not overlap) and does not satisfy the mandatory embedding-based RAG requirement.

### Benefits
- Zero per-token embedding cost and zero external API key required for ingestion or vector search.
- Strong retrieval quality-to-size ratio (~130 MB model weights, 384-d vectors keep DuckDB storage compact).
- Same BGE tokenizer can be reused for token-accurate chunking (`CHUNK_SIZE=350`, `CHUNK_OVERLAP=50`).

### Trade-offs
- Requires installing `sentence-transformers` (and PyTorch) in the environment, plus a one-time Hugging Face model download on first live run.
- CPU inference for large PDF corpora (thousands of pages) is slower than batched GPU or hosted API throughput.

### Conditions to Revisit
Revisit if the system must index multilingual corpora (switch to a multilingual BGE/E5 model), handle large real-time ingestion pipelines without GPU hardware, or deploy into a minimal container image where PyTorch footprint is unacceptable.

---

## ADR-006: Exact Cosine Search versus Approximate Nearest Neighbours (ANN)

### Problem
Vector retrieval needs to rank candidate chunks in DuckDB by cosine similarity accurately and deterministically.

### Selected Approach
Use **exact cosine similarity** via DuckDB's `array_cosine_similarity(vec, ?::FLOAT[384])` ordered with a deterministic tie-breaker (`ORDER BY score DESC, c.id`).

### Alternatives Considered
1. **HNSW / IVF approximate nearest neighbour indexes** (e.g., DuckDB `vss` experimental extension or FAISS).

### Why Alternatives Were Rejected
- **ANN indexes (HNSW/FAISS)**: For a research-assistant knowledge base ranging from dozens to a few thousand chunks, exact vectorized scan in DuckDB executes in single-digit milliseconds with **100% recall** and zero index-build or persistence fragility (note that DuckDB's `vss` HNSW persistence has historically required experimental flags). Approximate recall variance also complicates deterministic evaluation tests.

### Benefits
- Exact 100% recall with zero index tuning (`ef_search`, `M`, `nprobe`) and deterministic tie-breaking.
- Zero index corruption risk across restarts and `:memory:` test runs.
- Trivial metadata pre-filtering (`WHERE d.filename IN (...)` for `document_scope`) without HNSW post-filtering recall degradation.

### Trade-offs
- Scan time grows linearly with total chunk count; at 100k+ chunks, exact search latency will become noticeable.

### Conditions to Revisit
Revisit when corpus size exceeds ~50,000–100,000 chunks or when p95 vector query latency exceeds 100 ms under profiling.

---

## ADR-007: Vector Baseline before Hybrid Retrieval

### Problem
Dense vector retrieval excels at semantic similarity, while lexical BM25 excels at exact identifiers, numbers, and rare technical terms (such as `"80%"`, `"1,000"`, or specific filenames/acronyms). However, jumping straight to hybrid retrieval + reranking in Phase 1 obscures baseline defects and prevents measuring whether hybrid fusion actually improves recall.

### Selected Approach
Establish a clean, validated **exact vector baseline** (`RETRIEVAL_MODE=vector`, `VECTOR_TOP_K=10`, `FINAL_TOP_K=4`) first, while provisioning all configuration hooks (`KEYWORD_TOP_K`, `RRF_K=60`, `RETRIEVAL_MODE`, `ENABLE_RERANKING`) and schema score types (`cosine`, `bm25`, `rrf`, `rerank`) upfront so DuckDB FTS BM25 + Reciprocal Rank Fusion (`k=60`) can be added and benchmarked cleanly in a later phase.

### Alternatives Considered
1. **Implementing full hybrid BM25 + RRF + cross-encoder reranking immediately in Phase 1**.
2. **Never supporting lexical search** and hardcoding cosine-only schemas.

### Why Alternatives Were Rejected
- **Full hybrid in Phase 1**: Violates Phase 1 scope boundaries, mixes retrieval tuning with framework migration, and leaves no baseline metrics to prove whether BM25/RRF actually improves or harms ranking on the evaluation suite.
- **Cosine-only schema**: Would force breaking contract changes later when adding `bm25` and `rrf` scores.

### Benefits
- Measurable before/after evaluation: vector baseline metrics can be compared directly against hybrid RRF (`k=60`) on an expanded evaluation corpus.
- Forward-compatible `Settings` and `RetrievedChunk.score_type` contracts prevent schema churn in later phases.

### Trade-offs
- Until BM25/RRF is activated, queries relying purely on exact rare identifiers or numeric strings depend solely on BGE dense embeddings.

### Conditions to Revisit
Planned transition in the retrieval enhancement phase once the evaluation corpus is expanded beyond 4 tiny files (where `top_k=4` currently returns the entire corpus regardless of ranking quality).

---

## ADR-008: AgentOS and Rich CLI versus Streamlit

### Problem
The case study requires a user-facing interface for interacting with the multi-agent system, inspecting retrieved evidence and tool usage, and observing traces, while remaining lightweight and maintainable.

### Selected Approach
Provide **Agno AgentOS** as the primary web control plane (serving the registered `Workflow` and specialist `Agent` instances with SQLite session/trace inspection over FastAPI/Uvicorn) paired with a **lightweight Rich CLI** for local terminal usage, scripted demos, and headless verification.

### Alternatives Considered
1. **Streamlit** custom web UI.
2. **React + custom FastAPI frontend**.
3. **Plain `print()` / JSON CLI only**.

### Why Alternatives Were Rejected
- **Streamlit**: Explicitly excluded by the target stack; encourages coupling UI rerun loops directly to agent state, duplicates control-plane features already built into AgentOS, and adds extra maintenance overhead with no native trace viewer.
- **React frontend**: Explicitly excluded; disproportionate frontend build toolchain overhead for a backend Generative AI case study.
- **Plain CLI only**: Fails the mandatory AgentOS control plane requirement and offers poor visual readability for multi-section evidence citations.

### Benefits
- AgentOS natively exposes workflow execution endpoints, session history, and OpenTelemetry traces backed by `SqliteDb` with minimal boilerplate.
- Rich CLI gives evaluators a zero-browser, fast, formatted terminal experience with tables/panels for retrieved chunks, tool calls, and metrics, and works cleanly in Colab or SSH sessions.

### Trade-offs
- AgentOS requires running an ASGI server (`uvicorn`) and connecting to the AgentOS control plane UI when visual web inspection is desired.
- Two thin presentation entrypoints (AgentOS + Rich CLI) must both consume the same `Workflow` / `FinalResponse` contract to avoid behavioral drift.

### Conditions to Revisit
Revisit if a future product requirement demands bespoke interactive document annotation, custom authentication/RBAC workflows, or domain-specific visual dashboards that exceed AgentOS's built-in control plane.

---

## ADR-009: Retain 350-token Vector Retrieval after Phase 7A

### Decision and evidence

Keep `RETRIEVAL_MODE=vector`, `CHUNK_SIZE=350`, and `CHUNK_OVERLAP=50`.
Phase 7A implements BM25 and scoped reciprocal rank fusion as optional modes.
The `c90b460` real-BGE comparison covers 250/350/450 tokens and all three modes,
with 23 answerable queries, two unsupported queries, and 27 gold evidence units.
At final k=4, vector recall is 0.9565 versus 0.8913 for BM25 and 0.9130 for
hybrid. Hybrid improves MRR (0.8913 versus 0.8804) but loses recall; BM25
reduces multi-document coverage from 1.0 to 0.75. All sizes produce 24 chunks
and identical quality metrics. No candidate justifies replacing the baseline.

### Trade-offs and limits

Vector still misses R13 (`MARGIN_M`) at final k=4. Hybrid brings the relevant
candidate to rank 5 but does not resolve that miss. Both unsupported queries
return candidates in every mode, so validated evidence remains mandatory.
BM25 and hybrid require FTS index lifecycle maintenance and an available
DuckDB extension; pure vector retrieval does not.

The benchmark is a small reused development set. Its recall is macro-averaged
per query; the declared `1/27` evidence-unit threshold is not equivalent to a
single evidence-unit gain in that macro metric. Clarify that criterion before
any future promotion. See [Phase 7A](phase7a_retrieval.md) for artifact hashes,
all nine configurations, telemetry investigation, and verification evidence.

### Conditions to revisit

Use a larger held-out corpus with passages long enough to exercise chunk-size
boundaries, define a consistent promotion metric in advance, and demonstrate
better recall without scope/evidence regressions. Measure repeated latency
under controlled conditions before making performance claims.

---

## ADR-010: Free-Only Multi-Provider Layer (Groq Primary + OpenRouter Fallback)

### Decision

Add a shared free-only provider factory in `src/agents/provider.py` supporting exactly two hosted
free providers via native Agno adapters:

- **Primary (`LLM_PROVIDER=groq`):** `agno.models.groq.Groq` with default model
  `openai/gpt-oss-120b` (`GROQ_API_KEY`) and strict free allowlist
  (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`).
- **Fallback (`LLM_FALLBACK_ORDER=groq,openrouter`):** `agno.models.openrouter.OpenRouter`
  preserving all existing OpenRouter settings and defaulting fallback to
  `nvidia/nemotron-3.5-super-vl:free` (`OPENROUTER_API_KEY`; `:free` and `openrouter/free` only).

### Rationale & Policy Boundaries

- **Original assignment alignment:** OpenRouter remains fully supported and aligned with the
  original assignment specification.
- **Second free hosted provider:** Groq provides a fast, zero-cost hosted inference tier that
  mitigates OpenRouter free-tier daily quota exhaustion without introducing paid APIs or local
  model servers.
- **Groq tool calling + structured output:** Because Groq strict structured outputs cannot be
  combined with tool use, tool-enabled agents use normal Groq tool calling followed by the
  existing Pydantic schema validation and one-shot repair loop (`run_agent_for_schema`).
- **Availability-only fallback:** Automatic fallback is permitted strictly for provider
  availability failures (`missing_api_key`, `daily_quota_exhausted`, `rate_limited` after bounded
  retry, `connection_error`, `provider_server_error`, `model_unavailable`, `timeout`). Semantic,
  routing, citation, numerical-evidence, calculation-provenance, prompt-injection, and
  clarification failures never trigger fallback.
- **Loop prevention & independent budgets:** Each provider is attempted at most once per request
  and tracks its own `InferenceBudget` and HTTP call count (`provider_http_calls`).
- **Single-provider evaluations:** All evaluation scripts (`eval/end_to_end_eval.py`,
  `eval/model_selection_eval.py`) lock `llm_fallback_order=[provider]` via
  `--provider groq|openrouter --model MODEL_ID` and never mix providers within a run.

