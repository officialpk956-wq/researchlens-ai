# Research Notes

> Notice: These notes are synthetic educational fixtures documenting design conventions for local retrieval experiments (`NOTE-SYN-ARCH-01`).

## Abstract

These engineering notes summarize local storage conventions, deterministic text preprocessing rules, and evaluation hygiene for small-scale retrieval-augmented research assistants. Keeping indexing state reproducible across local developer machines and ephemeral notebook runtimes is a primary design constraint.

## Local Knowledge Storage

In our notes on local storage, the core design choice is explicit: DuckDB stores embeddings and metadata locally for deterministic retrieval.

This local store keeps normalized chunk text, document SHA-256 checksums, ingestion fingerprints, and fixed-width `FLOAT[384]` vectors inside a single embedded analytical database without external service management. Exact cosine ranking over normalized dense vectors provides deterministic ordering with zero approximate-nearest-neighbor index drift when corpora contain fewer than tens of thousands of passages.

## Preprocessing and Chunking Conventions

Document preprocessing applies conservative normalization only: line endings are standardized to LF, null bytes are removed, and Unicode NFC normalization preserves Greek letters (`alpha`, `beta`, `Delta`), equations, scientific notation (`1.5e-4`), negative numbers (`-12.5`), and Markdown code indentation.

Token-aware splitting respects structural boundaries in priority order: section headings first, paragraphs and tables second, sentences third, and exact tokenizer spans as a fallback. Default starting parameters (`CHUNK_SIZE = 350`, `CHUNK_OVERLAP = 50`) are hypotheses to be benchmarked against `250` and `450` token windows during formal retrieval evaluation.

## Evaluation Hygiene and Limitations

Evaluation suites must isolate synthetic fixtures from user-uploaded corpora and verify that unembedded chunks (`awaiting_embeddings`) are never exposed as retrieval-ready. These notes intentionally contain no personal compensation, HR, or payroll records; queries requesting unsupported private attributes should abstain cleanly.

## Future Work

Planned retrieval experiments include enabling full-text BM25 scoring alongside dense vector search, combining rankings via Reciprocal Rank Fusion (`k = 60`), and measuring recall and citation faithfulness across multi-page PDF documents.
