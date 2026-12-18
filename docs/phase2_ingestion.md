# Phase 2 Engineering Design — Document Ingestion, Structure-Aware Chunking & DuckDB Persistence

**Module Scope:** `src/rag/ingest.py`, `src/rag/chunking.py`, `src/rag/store.py`, `src/schemas.py`  
**Status:** Phase 2 implementation (prior to Phase 3 retrieval optimization and Phase 7 chunk-size evaluation)

---

## 1. Ingestion Architecture

The Phase 2 ingestion subsystem separates document extraction/lifecycle (`src/rag/ingest.py`), token-aware structural splitting (`src/rag/chunking.py`), and transactional DuckDB storage (`src/rag/store.py`), bound together by shared Pydantic v2 contracts (`src/schemas.py`) and centralized settings (`src/config.py`).

```mermaid
flowchart TD
    A["Source File (.pdf / .md / .txt)"] --> B["Validate Extension & Read Raw Bytes"]
    B --> C["Compute SHA-256 & Logical document_id"]
    C --> D["Resolve Tokenizer & Ingestion Fingerprint"]
    D --> E{"Existing DB State?"}
    E -->|"New filename, matching SHA-256"| F["Canonical-First Skip (skipped_duplicate)"]
    E -->|"Same filename, same SHA-256 & fingerprint"| G{"Compatible Embeddings?"}
    G -->|"Complete & compatible"| H["Skip Reprocessing (skipped_duplicate)"]
    G -->|"Model changed / pending"| I["Reuse Chunks & Replace/Invalidate Embeddings (reindexed)"]
    E -->|"New file, content changed, or chunk config changed"| J["Extract Document (PDF / MD / TXT)"]
    J -->|"Corrupted / Encrypted / Bad UTF-8"| K["Controlled Failure (failed, prior index preserved)"]
    J -->|"No extractable text"| L["Empty Result (empty, not indexed)"]
    J -->|"Extracted Units"| M["Conservative Text Normalization (NFC, LF)"]
    M --> N["Structure-Aware Token Chunking"]
    N --> O["Validate DocumentMetadata & DocumentChunk"]
    O --> P["Optional Embedding Generation"]
    P --> Q["DuckDB Atomic Transaction (BEGIN -> Replace -> COMMIT / ROLLBACK)"]
    Q --> R["Return Structured IngestionResult"]
```

---

## 2. Document Extraction Decisions

- **PDF (`pypdf`):** Retained the existing lightweight `pypdf` dependency (no native binary bloat, full Google Colab compatibility). Extracts strictly page-by-page preserving physical 1-indexed `page_start = page_end = page_num`. Empty pages emit per-page warnings; fully empty/scanned PDFs return `status="empty"` with a scanned-PDF warning and are **never** marked indexed. Corrupted and password-protected PDFs (`reader.is_encrypted`) return controlled `status="failed"` results without crashing or corrupting DuckDB. OCR is intentionally excluded in Phase 2.
- **Markdown:** Decoded strictly via `utf-8-sig` (handling optional UTF-8 BOM). Tracks heading hierarchy (`#` through `######`) into readable section breadcrumbs (e.g., `"Baseline Classifier Report (Synthetic Educational Fixture) > Experimental Results"`). Fenced code blocks (` ``` ` and `~~~`) are tracked explicitly so `#` comments inside code are never misparsed as headings. Tables, equations, and numerical expressions are preserved verbatim. `page_start` and `page_end` remain `null`.
- **Plain Text (`.txt`):** Decoded strictly via `utf-8-sig`; invalid byte sequences raise a controlled `ExtractionError` (`status="failed"`). Paragraph boundaries and 1-indexed line ranges (`lines X-Y` in `section`) are preserved; `page_start` and `page_end` remain `null`.

---

## 3. Text Normalization Decisions

`normalize_text()` applies **conservative, meaning-preserving normalization** only:
- Normalizes `\r\n` and `\r` line endings to `\n`.
- Strips null bytes (`\x00`).
- Applies Unicode **NFC** normalization (explicitly avoiding NFKC so mathematical superscripts, Greek symbols `α`/`β`/`Δ`, fractions, and technical notation remain unaltered).
- Collapses 3+ consecutive blank lines to 2 outside fenced code blocks while preserving indentation inside fenced code blocks.
- Preserves equations (`L_CE = -(1/N) * sum(y_i * log(p_i))`), percentages (`80%`, `90%`), negative numbers (`-12.5%`), scientific notation (`1.5e-4`), negations (`not`, `never`), citations, and embedded untrusted prompt-injection text (stored inertly as raw document data without simplistic keyword stripping).
- Repeated PDF headers/footers are intentionally **not** stripped heuristically to avoid silent data loss.
- **Coordinate Semantics:** `DocumentChunk.source_start` and `DocumentChunk.source_end` are explicitly defined as **normalized-source character offsets** into the conservatively normalized text of the document (or normalized page text for page-scoped PDFs), guaranteeing `normalized_text[source_start:source_end] == chunk.text`.

---

## 4. Chunking Algorithm

Implemented in `src/rag/chunking.py` (`CHUNKING_VERSION = "chunk-v2.0"`). Splitting follows a strict four-level hierarchy within each extracted structural unit:

1. **Section / Page boundary:** Units are pre-segmented by Markdown heading section or PDF physical page. Overlap **never** crosses unrelated sections, different PDF pages, or different documents.
2. **Block / Paragraph boundary:** Each unit is segmented into atomic blocks keeping fenced code blocks (` ``` `/`~~~`) and Markdown tables (`|...|`) intact alongside blank-line prose paragraphs.
3. **Sentence / Line boundary:** Any prose block exceeding `effective_chunk_size` splits on sentence boundaries while guarding decimals (`0.885`), scientific notation (`1.5e-4`), and common abbreviations (`e.g.`, `i.e.`, `vs.`, `Fig.`, `Eq.`, `et al.`). Oversized code/table blocks split on line boundaries first.
4. **Token-level fallback:** Any single sentence or line exceeding `effective_chunk_size` is sliced via exact tokenizer character spans (`offset_mapping`) using stride `max(1, effective_chunk_size - effective_overlap)`.

**Packing and Overlap Semantics:**
- Atomic spans are packed greedily up to `effective_chunk_size = min(chunk_size, tokenizer.max_content_tokens)`.
- When another chunk remains in the same unit, the packer rewinds backward from the end of the current chunk by up to `chunk_overlap` tokens—only as long as rewinding still allows including at least one new span (`spans[j]`) within `effective_chunk_size` and strictly advances `next_start >= start_idx + 1`.
- This guarantees: (a) no infinite loops, (b) no empty or duplicate chunks, (c) zero lost source content, and (d) context retention for trailing spans without exceeding the embedding model's token limit.

---

## 5. Tokenizer Selection

- **Production tokenizer:** `BAAI/bge-small-en-v1.5` loaded via `transformers.AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5", use_fast=True)` (`BertTokenizer`, `is_fast=True`, `model_max_length=512`, `special_token_overhead=2` for `[CLS]`/`[SEP]`, giving **`max_content_tokens = 510`**). Loading the tokenizer fetches only vocabulary/tokenizer JSON metadata—**never** full model weights.
- **Offline test fixture:** `DeterministicTestTokenizer` (`tokenizer_id="deterministic-test-tokenizer-v1"`) is injected explicitly for offline unit tests and `offline_test.py`. Production ingestion (`offline=False`) never silently falls back to whitespace word counting.

---

## 6. Chunk Size and Overlap Rationale

- Defaults are read from centralized Phase 1 settings (`CHUNK_SIZE = 350`, `CHUNK_OVERLAP = 50`).
- These values are **starting engineering hypotheses**, not claimed optima. Optimal chunk size (`250` vs `350` vs `450` tokens) and overlap will be determined empirically during Phase 7 retrieval evaluation.
- All three target configurations (`250`, `350`, `450`) remain well below BGE-small's `510`-token usable content ceiling (`<= 512` including special tokens).

---

## 7. SHA-256 Duplicate Detection & Alias Policy

- Every source file's raw bytes are hashed via SHA-256 (`compute_sha256`).
- **Exact Duplicate (Case 1):** Same filename, same `sha256`, same `ingestion_fingerprint`, and compatible embeddings -> skipped (`status="skipped_duplicate"`, `duplicate_detected=True`), zero chunk writes or re-embedding.
- **Identical Content Under Another Filename (Case 5 — Canonical-First Policy):** If a new filename carries a `sha256` already stored under an existing canonical filename (e.g., `study_copy.md` matching `study.md`), ResearchLens refuses to duplicate the document content, keeps the canonical record intact, returns `status="skipped_duplicate"` with `document_id` pointing to the canonical document, and emits a warning recording the skipped alias. This prevents corpus inflation and skewed `doc_lookup` counts while keeping the schema simple.

---

## 8. Index Fingerprint Design

`compute_ingestion_fingerprint()` hashes a canonical sorted JSON payload containing:
- `sha256` (original document bytes)
- `chunk_size`
- `chunk_overlap`
- `extraction_version` (`"extract-v2.0"`)
- `normalization_version` (`"norm-v2.0"`)
- `chunking_version` (`"chunk-v2.0"`)
- `tokenizer_id`

**Key design property:** `embedding_model` is intentionally **excluded** from `ingestion_fingerprint`. Changing `chunk_size` (Case 2) or `chunk_overlap` (Case 3) alters the fingerprint and triggers full re-chunking; changing only `embedding_model` (Case 6) keeps the fingerprint identical so valid persisted chunks are reused while only embeddings are replaced/invalidated.

---

## 9. Document & Chunk Identity

- **Logical document identity (`document_id`):** Deterministic `sha256("doc:v1:" + filename)`. Remains stable when the file's content is updated (Case 4), allowing clean in-place transactional replacement without orphan records.
- **Chunk identity (`chunk_id`):** Deterministic `f"{document_id[:16]}:{chunk_index}:{sha256(payload)[:16]}"` computed over `document_id`, `chunk_index`, `page_start`, `page_end`, `source_start`, `source_end`, `indexing_fingerprint`, and chunk `content_hash`. Python's non-deterministic built-in `hash()` is never used.

---

## 10. DuckDB Schema

Selected a normalized **3-table DuckDB schema** (`documents`, `chunks`, `embeddings`) verified on `duckdb==1.5.6`. Separating `embeddings` from `chunks` allows reusing chunks across embedding model changes, enforcing model/dimension isolation, and supporting `awaiting_embeddings` ingestion cleanly without nullable vector columns.

```mermaid
erDiagram
    DOCUMENTS ||--o{ CHUNKS : contains
    CHUNKS ||--o{ EMBEDDINGS : embeds

    DOCUMENTS {
        VARCHAR document_id PK
        VARCHAR filename UK
        VARCHAR file_type
        VARCHAR sha256
        INTEGER page_count
        INTEGER chunk_count
        VARCHAR ingestion_fingerprint
        VARCHAR ingestion_status
        TIMESTAMP created_at
        TIMESTAMP updated_at
    }

    CHUNKS {
        VARCHAR chunk_id PK
        VARCHAR document_id
        INTEGER chunk_index
        VARCHAR text
        INTEGER page_start
        INTEGER page_end
        VARCHAR section
        INTEGER token_count
        INTEGER source_start
        INTEGER source_end
        VARCHAR content_hash
        VARCHAR indexing_fingerprint
    }

    EMBEDDINGS {
        VARCHAR chunk_id PK
        VARCHAR embedding_model PK
        INTEGER embedding_dimension
        FLOAT_384 embedding
    }
```

- **DuckDB-specific design:** Because DuckDB does not support PostgreSQL-style `ON DELETE CASCADE` and has strict parent-table update constraints with foreign keys, referential integrity is enforced explicitly inside atomic DuckDB transactions (`DELETE embeddings -> DELETE chunks -> DELETE/INSERT documents`).
- **Pre-Phase-2 compatibility:** Opening a legacy Phase 0/1 database (`documents(id, filename)`) raises `SchemaCompatibilityError` non-destructively without modifying or deleting the existing file.

---

## 11. Transaction Lifecycle

Every ingestion follows an 11-step lifecycle:
1. Validate path & extension -> 2. Read raw bytes -> 3. Compute `sha256`, `document_id`, `ingestion_fingerprint` -> 4. Evaluate deduplication/reindexing case -> 5. Extract document -> 6. Normalize conservatively -> 7. Chunk structurally -> 8. Validate `DocumentChunk` & `DocumentMetadata` -> 9. Generate optional embeddings -> 10. Execute atomic DuckDB transaction (`BEGIN` -> remove prior child embeddings/chunks -> insert updated document, chunks, embeddings -> `COMMIT`, or `ROLLBACK` on any error) -> 11. Return `IngestionResult`.

If replacement fails prior to commit (verified via `_before_commit_hook` rollback tests), the previous valid document, chunks, and embeddings remain 100% intact.

---

## 12. Embedding Invalidation

- `documents.ingestion_status` tracks durable readiness: `'awaiting_embeddings'` (chunks persisted, not searchable) vs `'indexed'` (all chunks have compatible embeddings for the active model).
- `Store.search()` joins `embeddings` strictly on `d.ingestion_status = 'indexed' AND e.embedding_model = ? AND e.embedding_dimension = ?`, preventing unembedded chunks or mixed embedding spaces from ever being retrieved.
- `Store.replace_document_embeddings()` replaces embeddings for existing chunks without re-chunking (Case 6).
- `Store.invalidate_incompatible_embeddings()` removes vectors from mismatched models/dimensions and downgrades affected documents to `'awaiting_embeddings'`.

---

## 13. Error Handling

- Unsupported file types, missing files, corrupted PDFs, password-protected PDFs, and non-UTF-8 text files return `IngestionResult(status="failed", readiness="not_indexed", errors=[...])` without modifying existing database rows.
- Empty/whitespace files and scanned/textless PDFs return `IngestionResult(status="empty", readiness="not_indexed", warnings=[...])` without inserting into `documents`.
- Invalid metadata, mismatched vector dimensions, and `NaN`/`Inf` vectors raise `ValueError` before database mutation.

---

## 14. Known Limitations

- **No OCR:** Scanned image-only PDFs are detected and warned as `empty` rather than OCR-processed.
- **Page-scoped PDF chunking:** Chunks do not span across PDF page boundaries in Phase 2 (`page_start == page_end`).
- **Canonical-first alias policy:** Identical content under a second filename is skipped rather than tracked in a separate alias table.
- **Synthetic sample corpus:** `data/sample_docs/` contains 4 self-authored synthetic educational fixtures (24 chunks total with BGE tokenizer) for deterministic testing—not real-world research benchmarks.
- **Vector-only search stub:** BM25 / DuckDB FTS and RRF (`k=60`) hybrid retrieval are deferred to Phase 3.

---

## 15. Actual Examples & Test Results

### Example `DocumentMetadata` (Real Output — `baseline.md`)
```json
{
  "document_id": "4af5b6805b60073d1118b03970ec1c828bedb5e43014201e99c9be9d3a7c2617",
  "filename": "baseline.md",
  "file_type": "md",
  "page_count": null,
  "chunk_count": 7,
  "sha256": "135cfec8286b2b1bf4e67b1fa97444556c13a9face5b43e44290b5313fc3012a",
  "ingestion_fingerprint": "700ec922d05bab5fc6ae49acd96c91f1b9bb6ba3820e381ed7cbad0afb880754",
  "ingestion_status": "indexed",
  "ingested_at": "2026-12-18T21:02:36.081155",
  "created_at": "2026-12-18T21:02:36.081155",
  "updated_at": "2026-12-18T21:02:36.081155"
}
```

### Example Generated `DocumentChunk` (Real Output — `baseline.md`, BGE-small Tokenizer)
```json
{
  "chunk_id": "4af5b6805b60073d:5:8b22a1de13ab7938",
  "document_id": "4af5b6805b60073d1118b03970ec1c828bedb5e43014201e99c9be9d3a7c2617",
  "filename": "baseline.md",
  "chunk_index": 5,
  "text": "## Experimental Results\n\nAccording to this baseline report (`EXP-SYN-BASE-01`), evaluation was conducted on the locked held-out test split with deterministic decoding and no test-time augmentation. The baseline classifier achieved 80% accuracy on the held-out test set. Macro F1 on the same split reached `0.784` with an expected calibration error (`ECE`) of `0.062`.",
  "page_start": null,
  "page_end": null,
  "section": "Baseline Classifier Report (Synthetic Educational Fixture) > Experimental Results",
  "token_count": 98,
  "source_start": 2061,
  "source_end": 2428,
  "content_hash": "48316880b10db348efa85b5634b8e402cff951394c58b693d6289f4324f5214d",
  "indexing_fingerprint": "700ec922d05bab5fc6ae49acd96c91f1b9bb6ba3820e381ed7cbad0afb880754"
}
```
*(Verified with real `BAAI/bge-small-en-v1.5` tokenizer: `token_count=98`, `tokens_with_special=100 <= 512`.)*

### Example Reindexing `IngestionResult` (Real Output — `chunk_size` 350 -> 250)
```json
{
  "document_id": "4af5b6805b60073d1118b03970ec1c828bedb5e43014201e99c9be9d3a7c2617",
  "filename": "baseline.md",
  "status": "reindexed",
  "readiness": "indexed",
  "page_count": null,
  "chunks_created": 7,
  "chunks_reused": 0,
  "embeddings_created": 7,
  "embeddings_pending": 0,
  "duplicate_detected": false,
  "reindex_reason": "ingestion_config_changed",
  "warnings": [],
  "errors": []
}
```

### Real `BAAI/bge-small-en-v1.5` Tokenizer Verification (2,222-Token Long Document)
- Raw document length: `2,222` content tokens (`2,224` with `[CLS]`/`[SEP]`, > 512 model limit).
- `chunk_size=250, overlap=50`: `13` chunks, token counts `[176, 196, ..., 107]`, max with special tokens = `198 <= 512`.
- `chunk_size=350, overlap=50`: `9` chunks, token counts `[265, 285, ..., 107]`, max with special tokens = `287 <= 512`.
- `chunk_size=450, overlap=50`: `6` chunks, token counts `[443, 374, 374, 374, 373, 374]`, max with special tokens = `445 <= 512`.

### Verification Suite Summary
- `pytest -q`: **99 passed**, 1 upstream Agno 3.3.4 FastAPI OpenAPI warning.
- `offline_test.py`: **OFFLINE FIXTURE 9 / 9 passed** (against enriched 24-chunk `data/sample_docs/`).
- `ruff check .`: **All checks passed!** (0 errors).
- `ruff format --check .`: **34 files already formatted**.
- `pip check`: **No broken requirements found.**
- `sync_colab.py --check`: **SYNC_OK 26** (includes `src/rag/chunking.py`).

---

## 17. Corrective Pass — Duplicate Indexing During Document Replacement

### Defect & Root Cause
An independent audit discovered that modifying an already-indexed file so its new content matched a different indexed document bypassed canonical-first deduplication. Specifically, `src/rag/ingest.py` previously checked only:

```python
if existing_by_name is None and existing_by_sha is not None:
```

When `b.md` already existed in `documents` (`existing_by_name is not None`) and was overwritten with the exact bytes of `a.md` (`existing_by_sha` pointing to `a.md`), the check evaluated to `False` and fell through to the `content_changed` replacement path—creating two active document rows, duplicated chunks, and duplicated embeddings for the same SHA-256 content hash.

### Actual Before-and-After Reproduction Evidence
Steps: (1) index `a.md` with `"alpha unique"`, (2) index `b.md` with `"beta different"`, (3) overwrite `b.md` with `"alpha unique"`, (4) re-ingest `b.md`.

- **Before fix (`2ab302d`):**
  - Status sequence: `indexed`, `indexed`, `reindexed`
  - `documents` table: `[('a.md', 'fc13e'), ('b.md', 'fc13e')]` (2 documents, 2 chunks, 2 embeddings for identical content)
- **After fix:**
  - Status sequence: `indexed`, `indexed`, `skipped_duplicate` (`duplicate_detected=True`, `reindex_reason="retired_duplicate_replacement"`, `embeddings_created=0`, `store.encode()` called `0` times)
  - `documents` table: `[('a.md', 'fc13e')]` (1 document, 1 chunk, 1 embedding, zero stale `"beta different"` text, `store.check_integrity()["is_clean"] == True`)

### Selected Policy vs. Rejected Alternatives
- **Selected — Option A (Canonical-First Deduplication with Transactional Stale-Document Retirement):**
  When an existing filename (`b.md`) changes so its `sha256` matches another canonical document (`a.md`), `ingest_file()` transactionally retires `b.md` (deleting its stale embeddings, stale chunks, and document row via `Store.delete_document()`), reuses `a.md`'s existing chunks and embeddings without calling `encode()`, and returns `status="skipped_duplicate"` with `reindex_reason="retired_duplicate_replacement"`.
  - *Inventory consequence:* `doc_lookup` reflects unique active canonical documents (`count=1, filenames=['a.md']`).
  - *Deletion consequence:* Deleting canonical `a.md` removes its chunks/embeddings cleanly with zero orphans; re-ingesting `b.md` afterward promotes `b.md` as the new canonical document. Deleting an already-retired duplicate ID is a safe no-op.
  - *Subsequent content change consequence:* If `b.md` later receives new unique content (`"gamma independent"`), neither `existing_by_name` nor `existing_by_sha` matches, so `b.md` is freshly indexed as an independent document (`['a.md', 'b.md']`).
- **Rejected — Option B (Filename Alias Mapping Table):** Requires a 4th DuckDB table (`document_aliases`), creates ambiguous `doc_lookup` count semantics (1 vs 2 documents), and requires promotion/cascade logic on canonical deletion.
- **Rejected — Option C (Independent Logical Metadata Over Shared Content Blobs):** Requires splitting `documents` into logical records + content blobs and makes chunk provenance (`DocumentChunk.filename` and citations) ambiguous when multiple logical documents reference the same chunk.

### Transactional Safety & Read-Only Integrity Diagnostics
- `Store.delete_document()` executes inside an atomic DuckDB transaction (`BEGIN` -> `DELETE embeddings` -> `DELETE chunks` -> `DELETE documents` -> `COMMIT`, with `ROLLBACK` on failure). Verified via `_before_commit_hook` failure injection that a failed duplicate replacement leaves `b.md`'s prior `"beta different"` state intact and `a.md` untouched.
- Added read-only `Store.check_integrity()` reporting duplicate `sha256` content hashes, orphaned chunks, orphaned embeddings, `indexed` documents missing compatible embeddings, and `chunk_count` mismatches without ever auto-deleting pre-existing rows.
- Verified by new automated tests in `tests/test_ingest.py` (`test_existing_document_replaced_with_another_documents_content_no_duplicates`, `test_duplicate_replacement_rollback_reopen_inventory_and_deletion`) and `tests/test_store.py` (`test_check_integrity_detects_anomalies_without_mutating_data`).

---

## 16. Alternatives Considered and Rejected

| Alternative | Reason Not Selected in Phase 2 |
|---|---|
| **Fixed-character chunking** | Ignores subword tokenization (equations/identifiers inflate token counts unpredictably), splits mid-word/mid-number, and risks silently truncating chunks past BGE's 512-token limit. |
| **Pure fixed-token splitting** | Cuts across section headings, tables, code blocks, and sentences—separating numerical values from their explanatory qualifiers and degrading citation readability. |
| **Semantic chunking (embedding similarity breakpoints)** | Requires loading and running full embedding inference over every sentence during ingestion, adds opaque threshold tuning, and couples chunk boundaries to one embedding model (breaking Case 6 chunk reuse). |
| **Agentic chunking using LLMs** | Prohibitive latency, nondeterminism, and rate-limit failures on OpenRouter `:free` models; risks hallucinating or rewriting verbatim source text. |
| **External vector databases (Chroma/Qdrant/Pinecone)** | Violates zero-infrastructure local/Colab portability and duplicates relational metadata storage already handled atomically by DuckDB. |
| **Full OCR infrastructure (Tesseract/PaddleOCR)** | Heavy OS/binary dependencies incompatible with clean Windows + Colab reproducibility; scoped out of Phase 2 in favor of honest scanned-PDF detection and warnings. |
| **Complex document versioning systems** | Unnecessary schema and query complexity for an internship-scale research assistant; clean transactional replacement of the active document record prevents stale retrieval without version-tree overhead. |
