# ResearchLens

Ask document questions, inspect verbatim evidence and calculate the relative change between two reported accuracies. This small implementation uses an **OpenAI-compatible OpenRouter adapter**, not Agno or AgentOS. It implements two separately permissioned agents and an explicit routing coordinator. The optional CLI is the interface.

## Run from Windows cmd.exe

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

For offline plumbing checks install duckdb and Pydantic 2, then run python offline_test.py. This uses real DuckDB, scripted agent replies and hashed word vectors. It measures no live model quality.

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
| Core agent and orchestration | src/agents/coordinator.py bypasses classification for arithmetic and inventory. Other questions use a validated model decision. Explicit Python dispatch keeps dependencies small but lacks Agno traces. |
| Agent design | src/agents/retriever_agent.py selects quotes. src/agents/general_agent.py handles explanations, calculator and inventory. Only validated percentage facts cross the hybrid boundary. |
| Ingestion | src/rag/ingest.py reads PDF pages, Markdown sections and text. SHA-256 avoids duplicate content. BGE token windows use 350 tokens with 50 overlap. Scans require external OCR. |
| Vector search | src/rag/store.py batches local BGE-small-en-v1.5 embeddings into FLOAT[384] vectors. Exact cosine ranking is simple for a small corpus. No BM25 or reranking claims. |
| Tools | src/tools/calculator.py restricts AST arithmetic. src/tools/doc_lookup.py runs fixed metadata SQL. Both validate Pydantic inputs and outputs. |
| Transparency | JSON includes agent, route, rag_used, retrieved_chunks, tools, answer and llm_calls. Chunks are accepted evidence, not rejected candidates. Quotes must occur in the returned ID. Page is null for non-PDF files. |
| Model failures | src/client.py reads the key at runtime and retries malformed JSON once. Provider failures fail the case and do not silently use paid models. |
| Evaluation | colab_runner.py checks eval/queries.json against actual DuckDB rows, source names, tool sequence, route, agent, answer and fast-path request counts. |

## Reading the results

Every test prints a JSON line. An empty failed_checks list means the specified checks passed. Cases cover the three original requests, document count and list, baseline, hybrid, unsupported salary and an embedded instruction. With 80% baseline and 90% proposed, expect 12.5% relative improvement and 10 percentage points. Inspect both quoted sources. General-answer checks are keyword checks, so read the explanation for accuracy. Require LIVE 9 / 9 passed and VERIFIED_ALL_QUERIES from the sync command.

Offline fixture checks passed locally on nine cases. Live Colab, OpenRouter and BGE results are unverified. The four tiny sample files fit in the four-candidate window, so this suite does not establish retrieval ranking quality. The instruction filter handles the sample attack only. Quotation matching does not guarantee relevance. Hybrid arithmetic supports the baseline/proposed percentage comparison only. The index is append-only. If changing sample files use a fresh database to avoid stale rows. Keep evaluation fixtures separate from additional user documents.
