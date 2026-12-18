# Phase 3 Engineering Report — Real BGE Embeddings, Scoped DuckDB Vector Retrieval & Baseline Evaluation

**Modules:** `src/rag/embeddings.py`, `src/rag/retrieve.py`, `src/rag/store.py`, `src/schemas.py`, `eval/retrieval_queries.json`, `eval/retrieval_eval.py`, `sync_colab.py`  
**Scope:** Real vector-only baseline using `BAAI/bge-small-en-v1.5` (384-d) and DuckDB exact cosine similarity. BM25, Reciprocal Rank Fusion, reranking, and LLM generation are intentionally excluded from Phase 3.

---

## 1. Embedding & Retrieval Architecture

```mermaid
flowchart TD
    Q["RetrievalRequest (query, document_ids / filenames, top_k)"] --> V["Validate Request & Resolve Scope"]
    V -->|"Empty KB"| E1["empty_knowledge_base"]
    V -->|"Empty / Unknown Scope"| E2["empty_scope (never broadened)"]
    V -->|"Valid Scope"| C{"Compatible Embeddings in Scope?"}
    C -->|"None / Fixture Mismatch"| E3["no_compatible_embeddings"]
    C -->|"Ready Chunks > 0"| P["Prepare Query (BGE Prefix Once + <=512 Token Check)"]
    P --> E["BGEEmbeddingService.encode_query() (torch.inference_mode, float32, L2=1.0)"]
    E --> D["DuckDB Exact Vector Search (Pre-Filter Scope/Model/Readiness -> array_cosine_similarity)"]
    D --> S["Deduplicate chunk_id & Passage Hash -> Select Top final_top_k"]
    S --> R["Validated RetrievalResult (candidates, selected_chunks, latencies, warnings)"]
```

---

## 2. BGE-Small Selection Rationale

- **Model:** `BAAI/bge-small-en-v1.5` (verified local Hugging Face snapshot revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`).
- **Dimensions:** `384` (`float32`, unit-normalized via built-in `['Transformer', 'Pooling', 'Normalize']` pipeline).
- **Why selected:** Strong English retrieval quality on MTEB at a compact ~133 MB weight footprint, fast CPU inference (~35 ms per query on Windows CPU), 512-token context window matching Phase 2 chunking (`CHUNK_SIZE=350`, `CHUNK_OVERLAP=50`), and zero external API cost or credential requirements.

---

## 3. Document and Query Encoding Strategy

Direct inspection of installed `sentence-transformers==5.7.0` on `BAAI/bge-small-en-v1.5` revealed:
- `model.prompts == {'query': '', 'document': ''}` and `model.encode_query(q)` produces identical vectors to `model.encode(q)`.
- The official BGE v1.5 model card recommends prepending `"Represent this sentence for searching relevant passages: "` **only** to short retrieval queries—never to corpus passages.

Accordingly, `BGEEmbeddingService` centralizes encoding in `src/rag/embeddings.py`:
- **Documents (`encode_documents`):** Encoded raw in batches (`batch_size=32`, `torch.inference_mode()`, `normalize_embeddings=True`, `float32`). Document inputs accidentally starting with the query prefix are rejected.
- **Queries (`encode_query`):** Prepared via `prepare_bge_query()` which prepends `BGE_QUERY_PREFIX` exactly once (never duplicating if already present).
- Changing query preparation never forces recomputing stored document embeddings because `document_encoding_version = "doc-raw-v1"` is tracked separately.

---

## 4. Token Limit Handling

- Verified model limits: `max_seq_length = 512`, `BertTokenizer` special token overhead = `2` (`[CLS]`, `[SEP]`), giving **`max_content_tokens = 510`**.
- **Documents:** `encode_documents()` verifies `tokenizer.count_tokens_with_special(text) <= 512` before encoding and raises `ValueError` on oversized chunks rather than silently truncating.
- **Queries:** `encode_query()` verifies `tokenizer.count_tokens_with_special(prepared_query) <= 512` (including the BGE query prefix) and rejects oversized queries with a clear `ValueError` (`status="invalid_query"` in `retrieve()`) rather than silently dropping trailing constraints or numbers.

---

## 5. Embedding Identity & Offline Fixture Isolation

`EmbeddingModelIdentity` records `model_name`, `storage_model_id`, `backend`, `is_fixture`, `embedding_dimension`, `max_seq_length`, `max_content_tokens`, `normalize_embeddings`, `document_encoding_version`, `query_prefix`, and `model_revision`.

- **Real backend:** `storage_model_id = "BAAI/bge-small-en-v1.5"`, `backend = "bge_sentence_transformers"`, `is_fixture = False`.
- **Offline fixture backend:** `storage_model_id = "offline-hash-v1"`, `backend = "offline_hash_fixture"`, `is_fixture = True`.
- `BGEEmbeddingService` never silently falls back to `OfflineHashEmbeddingService` on load failure (`EmbeddingError` is raised).
- Attempted cross-backend retrieval (querying a fixture-embedded store with `BGEEmbeddingService`) returns `status = "no_compatible_embeddings"` with zero results and an explicit exclusion warning.

---

## 6. Embedding Lifecycle

`Store.embed_pending_documents(embedding_service)` integrates with the Phase 2 transactional schema:
1. Skips documents already marked `indexed` with complete compatible embeddings (`0` redundant encode calls).
2. Identifies `awaiting_embeddings`, partially missing, or model-mismatched documents.
3. Generates and validates all vectors (`float32`, finite, exact dimension, unit L2 norm within `1e-3`) **before** mutating DuckDB.
4. Atomically replaces document embeddings via `Store.replace_document_embeddings()` and marks `ingestion_status = 'indexed'` only after all active chunks are persisted. Failed runs roll back completely, leaving prior valid indexes intact and `check_integrity()["is_clean"] == True`.

---

## 7. DuckDB Vector Schema & 8. Exact Cosine Similarity

Embeddings are stored in `embeddings(chunk_id, embedding_model, embedding_dimension, embedding FLOAT[384])`. Similarity is computed directly inside DuckDB via `array_cosine_similarity(e.embedding, ?::FLOAT[384])`:

$$\text{cosine}(q, d) = \frac{q \cdot d}{\|q\|_2 \|d\|_2}$$

For unit-normalized BGE vectors ($\|q\|_2 = \|d\|_2 = 1$), cosine similarity equals the exact inner product bounded in $[-1, 1]$. Tie-breaking is deterministic (`ORDER BY score DESC, c.chunk_id ASC`).

---

## 9. Document Scope Filtering & 10. Candidate / Final Top-K

- Filters (`d.ingestion_status = 'indexed'`, `e.embedding_model = ?`, `e.embedding_dimension = ?`, and optional `d.document_id IN (...)`) execute in SQL **before** ranking.
- `document_ids = None` (and `filenames = None`) searches all permitted indexed documents.
- `document_ids = []` or unknown document IDs/filenames return `status = "empty_scope"` and **never** broaden to unrestricted retrieval.
- Duplicate document IDs are deduplicated deterministically.
- `VECTOR_TOP_K = 10` (`candidate_top_k`) fetches exact candidates from DuckDB; `select_distinct_chunks()` removes duplicate `chunk_id`s and identical normalized passage hashes before returning up to `FINAL_TOP_K = 4` (`final_top_k`).

---

## 11. Retrieval Result Contract & Real Retrieved Example

`RetrievalRequest` and `RetrievalResult` (containing `RetrievedChunk` entries with `chunk_id`, `document_id`, `filename`, `chunk_index`, `text`, `page_start`, `page_end`, `section`, `score`, `score_type="cosine"`) are validated via Pydantic v2 in `src/schemas.py`.

**Real BGE Retrieved Chunk Example (`R02`: `"According to the baseline report what accuracy was achieved on the held-out test set?"`):**
```json
{
  "chunk_id": "4af5b6805b60073d:5:8b22a1de13ab7938",
  "document_id": "4af5b6805b60073d1118b03970ec1c828bedb5e43014201e99c9be9d3a7c2617",
  "filename": "baseline.md",
  "chunk_index": 5,
  "section": "Baseline Classifier Report (Synthetic Educational Fixture) > Experimental Results",
  "page_start": null,
  "page_end": null,
  "score": 0.8143,
  "score_type": "cosine"
}
```

---

## 12. Evaluation Dataset Design & 13. Gold Evidence Mapping

- Location: `eval/retrieval_queries.json` (separate from `eval/queries.json`).
- **Corpus:** 4 self-authored synthetic Markdown documents (`baseline.md`, `notes.md`, `proposed.md`, `untrusted.md`), **24 total chunks** at `CHUNK_SIZE=350`, `CHUNK_OVERLAP=50` (6x larger than `FINAL_TOP_K=4`).
- **Questions:** 25 total — 23 answerable (27 distinct gold evidence units) + 2 unsupported (`R24`, `R25`):
  - `direct_factual`: 6 | `semantic_paraphrase`: 5 | `technical_identifier`: 4 | `numerical_evidence`: 4 | `multi_document`: 4 | `unsupported`: 2.
- **Chunk-size-independent Gold Mapping:** Each gold evidence unit stores `(evidence_id, filename, anchor_text, section_hint)` and resolves dynamically to active `chunk_id`s at evaluation time. Missing documents or unmatched anchors raise `ValueError` rather than being masked as retrieval misses. Each `evidence_id` is credited at most once even if multiple overlapping chunks match.

---

## 14. Metric Definitions & 15. Actual Real-Model Baseline Results

Executed locally on Windows CPU via `.venv\Scripts\python.exe -m eval.retrieval_eval --backend bge` (**`REAL_BGE`**, `BAAI/bge-small-en-v1.5`, `rev=5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, `CHUNK_SIZE=350`, `CHUNK_OVERLAP=50`, `VECTOR_TOP_K=10`, `FINAL_TOP_K=4`). *Note: This is an initial diagnostic baseline on a 25-query synthetic corpus.*

- **Recall@k:** Mean over answerable queries of distinct relevant evidence units found in top-k divided by total required evidence units for that query.
- **MRR:** Mean reciprocal rank ($1 / \text{rank}$) of the first relevant result in top-4.
- **Hit Rate@4:** Fraction of answerable queries with at least one relevant chunk in top-4.
- **Multi-Doc Coverage@4:** Fraction of `multi_document` queries where all required documents' evidence units appear in top-4.

| Metric (23 Answerable Queries) | Real BGE Baseline |
|---|---|
| **Recall@1** | **0.7391** |
| **Recall@4** | **0.9565** |
| **MRR** | **0.8804** |
| **Hit Rate@4** | **0.9565** |
| **Multi-Document Coverage@4** (4 queries) | **1.0000** |

### Breakdown by Category
| Category | Count | Recall@1 | Recall@4 | MRR | Hit Rate@4 |
|---|---:|---:|---:|---:|---:|
| `direct_factual` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `multi_document` | 4 | 0.5000* | 1.0000 | 1.0000 | 1.0000 |
| `numerical_evidence` | 4 | 0.7500 | 1.0000 | 0.8750 | 1.0000 |
| `semantic_paraphrase` | 5 | 0.8000 | 1.0000 | 0.8500 | 1.0000 |
| `technical_identifier` | 4 | 0.5000 | 0.7500 | 0.6250 | 0.7500 |

*\*Maximum possible Recall@1 for a 2-unit multi-document query is 0.5000.*

### Unsupported Queries (Reported Separately)
- `R24` (*"What is the author's annual salary according to the notes?"*): `top1_score = 0.5148` (`notes.md > Evaluation Hygiene and Limitations`).
- `R25` (*"How much did the NVIDIA H100 GPU cluster rental cost for training the proposed model?"*): `top1_score = 0.6352` (`baseline.md > Training Methodology and Hyperparameters`).

---

## 16. Query-Level Failure Analysis

1. **`R13` (`technical_identifier` — MISS, Recall@4 = 0.00, rank = None):** Query asked for `MARGIN_M` in the proposed model configuration. Dense BGE vectors ranked `proposed.md > Model Architecture` (`0.6498`, which mentions cosine-margin regularization `m = 0.15` in prose) and `Experimental Results` (`0.6415`) ahead of the Markdown hyperparameters table row (`| Margin penalty | MARGIN_M | 0.15 |`). **Takeaway:** Dense semantic embeddings dilute rare uppercase-underscore identifiers in tabular layouts—a classic failure mode that lexical BM25 + RRF is specifically suited to address.
2. **`R12` (`technical_identifier` — Rank 2, MRR = 0.50):** Query for `LR_BASE` ranked `baseline.md > Model Architecture` (`0.6615`) slightly ahead of `Training Methodology and Hyperparameters` (`0.6567`).
3. **`R16` (`numerical_evidence` — Rank 2, MRR = 0.50):** Query for baseline Macro F1 & ECE ranked `proposed.md > Experimental Results` (`0.8249`) slightly ahead of `baseline.md > Experimental Results` (`0.8143`) because both chunks share dense F1/ECE terminology.
4. **`R09` (`semantic_paraphrase` — Rank 4, MRR = 0.25):** Paraphrase about unembedded chunks ranked 4th (`0.6506`) behind three other `notes.md` sections (`0.6885`–`0.6707`).
5. **`R25` (`unsupported` — High Cosine Score = 0.6352):** Demonstrates directly that raw cosine similarity alone cannot gate abstention; evidence-grounded verification in the Research Agent is essential.

---

## 17. Performance Measurements (Local Windows CPU)

| Measurement | Actual Value |
|---|---:|
| Cold `BAAI/bge-small-en-v1.5` model load | `21,926.32 ms` |
| Document batch embedding (24 chunks) | `2,358.19 ms` |
| Warm query latency — Mean (embed + DB) | `51.24 ms` (`35.42 ms` embed + `15.83 ms` DuckDB) |
| Warm query latency — Median | `51.66 ms` |
| Warm query latency — P95 | `53.99 ms` |

---

## 18. Known Limitations

- Vector-only retrieval struggled on exact technical identifier lookup in tables (`R13` missed at top-4; `technical_identifier` MRR = `0.6250`).
- 25-query synthetic corpus is a diagnostic baseline, not a statistically large benchmark.
- Cold CPU model load takes ~22s on first process startup (mitigated by process-wide caching).
- No LLM-based evidence verification or abstention exists yet (Phase 4+ scope).

---

## 19. Deferred Alternatives

| Deferred Alternative | Reason Deferred Beyond Phase 3 |
|---|---|
| **Larger embedding models (BGE-base/large)** | 2–3x storage/latency overhead on CPU without first establishing a small-model baseline. |
| **Hosted embedding APIs** | Adds network/cost/credential dependency and breaks offline reproducibility. |
| **ANN indexing (HNSW/IVF)** | Unnecessary at tens-to-thousands of chunks; exact DuckDB cosine already runs in ~15.8 ms with 100% recall. |
| **BM25 lexical search & RRF (`k=60`)** | Intentionally deferred so Phase 3 establishes an unconfounded vector-only baseline to measure future hybrid gains against. |
| **Cross-encoder reranking** | High CPU latency; only justified if hybrid RRF still leaves ranking gaps on larger corpora. |

---

## 20. Conditions for Introducing Hybrid Retrieval

Our Phase 3 baseline results **already provide concrete evidence** for evaluating DuckDB FTS BM25 + Reciprocal Rank Fusion (`k=60`) in a subsequent phase:
- `technical_identifier` Recall@4 (`0.7500`) and MRR (`0.6250`) lagged all semantic/factual categories due to `R13` (`MARGIN_M`) and `R12` (`LR_BASE`).
- Hybrid retrieval should be promoted only when controlled before/after evaluation on `eval/retrieval_queries.json` demonstrates measurable gains in `technical_identifier` Recall@4 / MRR without regressing `semantic_paraphrase` or `multi_document` coverage.
