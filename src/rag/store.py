"""DuckDB knowledge store for documents, chunks, metadata, and embeddings."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import re
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from src.config import Settings, get_settings
from src.rag.embeddings import EmbeddingService, validate_embedding_vector
from src.schemas import DocumentChunk, DocumentMetadata, RetrievedChunk

logger = logging.getLogger(__name__)

OFFLINE_EMBEDDING_MODEL = "offline-hash-v1"
FTS_STEMMER = "porter"
FTS_STOPWORDS = "english"
FTS_IGNORE_PATTERN = "[^a-z0-9_]+"
FTS_TOKENIZER_SIGNATURE = (
    f"fts-v1|stemmer={FTS_STEMMER}|stopwords={FTS_STOPWORDS}|"
    f"ignore={FTS_IGNORE_PATTERN}|strip_accents=1|lower=1"
)

_EXPECTED_DOCUMENT_COLS = {
    "document_id",
    "filename",
    "file_type",
    "sha256",
    "page_count",
    "chunk_count",
    "ingestion_fingerprint",
    "ingestion_status",
    "created_at",
    "updated_at",
}

_EXPECTED_CHUNK_COLS = {
    "chunk_id",
    "document_id",
    "chunk_index",
    "text",
    "page_start",
    "page_end",
    "section",
    "token_count",
    "source_start",
    "source_end",
    "content_hash",
    "indexing_fingerprint",
}


class SchemaCompatibilityError(RuntimeError):
    """Raised when opening a pre-Phase-2 or incompatible DuckDB schema non-destructively."""


class FTSUnavailableError(RuntimeError):
    """Raised when DuckDB full-text search extension or index cannot be loaded or built."""


class FTSStaleIndexError(FTSUnavailableError):
    """Raised when keyword search refuses to read a missing or stale FTS index."""


def _utc_now() -> datetime:
    """Return a naive UTC timestamp compatible with DuckDB TIMESTAMP columns."""
    return datetime.now(UTC).replace(tzinfo=None)


def _validate_vectors(
    vectors: list[list[float]],
    expected_count: int,
    expected_dim: int,
) -> list[list[float]]:
    if len(vectors) != expected_count:
        raise ValueError(f"Expected {expected_count} embedding vectors, received {len(vectors)}")
    validated: list[list[float]] = []
    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dim:
            raise ValueError(
                f"Embedding vector {idx} has dimension {len(vec)}, expected {expected_dim}"
            )
        floats = [float(v) for v in vec]
        if any(not math.isfinite(v) for v in floats):
            raise ValueError(f"Embedding vector {idx} contains non-finite values")
        validated.append(floats)
    return validated


def _vector_param(vec: list[float]) -> str:
    """Serialize a validated finite float vector for fast parameterized DuckDB FLOAT[N] binding."""
    return json.dumps(vec, separators=(",", ":"))


class Store:
    """DuckDB-backed persistence layer for documents, chunks, and embeddings.

    Maintains three normalized tables: ``documents``, ``chunks``, and ``embeddings``.
    Referential integrity and embedding invalidation are enforced transactionally so
    failed writes roll back cleanly and never leave stale or orphaned records.
    """

    def __init__(
        self,
        path: str | Path,
        offline: bool = False,
        *,
        settings: Settings | None = None,
        embedding_model: str | None = None,
        embedding_dimension: int | None = None,
        load_embedding_model: bool | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.path = str(path)
        self.offline = offline
        self.embedding_dimension = (
            self.settings.embedding_dimension
            if embedding_dimension is None
            else int(embedding_dimension)
        )
        if self.embedding_dimension <= 0:
            raise ValueError(
                f"embedding_dimension must be positive, got {self.embedding_dimension}"
            )

        if embedding_model is not None:
            self.embedding_model = embedding_model
        elif offline:
            self.embedding_model = OFFLINE_EMBEDDING_MODEL
        else:
            self.embedding_model = self.settings.embedding_model

        should_load = (not offline) if load_embedding_model is None else load_embedding_model
        self.model = None
        if should_load and not offline:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(self.embedding_model, device="cpu")

        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)

        self._fts_extension_loaded = False
        self._fts_verified_ready = False
        self._fts_batch_depth = 0
        self._fts_batch_mutated = False
        self.fts_build_count = 0

        self.db = duckdb.connect(self.path)
        try:
            self._init_schema()
        except Exception:
            self.db.close()
            raise

    def __enter__(self) -> Store:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying DuckDB connection."""
        self.db.close()

    def _table_columns(self, table_name: str) -> dict[str, str]:
        rows = self.db.execute(
            """
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'main' AND table_name = ?
            """,
            [table_name],
        ).fetchall()
        return {str(col): str(dtype) for col, dtype in rows}

    def _init_schema(self) -> None:
        doc_cols = self._table_columns("documents")
        if doc_cols:
            if "id" in doc_cols and "document_id" not in doc_cols:
                raise SchemaCompatibilityError(
                    "Detected legacy pre-Phase-2 DuckDB 'documents' table (columns: "
                    f"{sorted(doc_cols)}). The existing database at {self.path!r} was not "
                    "modified or deleted. Archive or migrate it before opening with Phase 2 Store."
                )
            missing_doc = _EXPECTED_DOCUMENT_COLS - set(doc_cols)
            if missing_doc:
                raise SchemaCompatibilityError(
                    f"Incompatible 'documents' schema in {self.path!r}; missing columns: "
                    f"{sorted(missing_doc)}."
                )

        chunk_cols = self._table_columns("chunks")
        if chunk_cols:
            missing_chunk = _EXPECTED_CHUNK_COLS - set(chunk_cols)
            if missing_chunk:
                raise SchemaCompatibilityError(
                    f"Incompatible 'chunks' schema in {self.path!r}; missing columns: "
                    f"{sorted(missing_chunk)}."
                )

        emb_cols = self._table_columns("embeddings")
        if emb_cols:
            expected_vec_type = f"FLOAT[{self.embedding_dimension}]"
            actual_vec_type = emb_cols.get("embedding", "")
            if actual_vec_type and actual_vec_type.upper() != expected_vec_type:
                raise SchemaCompatibilityError(
                    f"Incompatible 'embeddings' vector dimension in {self.path!r}: "
                    f"table uses {actual_vec_type}, configured {expected_vec_type}."
                )

        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                document_id VARCHAR PRIMARY KEY,
                filename VARCHAR NOT NULL UNIQUE,
                file_type VARCHAR NOT NULL,
                sha256 VARCHAR NOT NULL,
                page_count INTEGER,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                ingestion_fingerprint VARCHAR NOT NULL,
                ingestion_status VARCHAR NOT NULL,
                created_at TIMESTAMP NOT NULL,
                updated_at TIMESTAMP NOT NULL
            )
            """
        )
        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id VARCHAR PRIMARY KEY,
                document_id VARCHAR NOT NULL,
                chunk_index INTEGER NOT NULL,
                text VARCHAR NOT NULL,
                page_start INTEGER,
                page_end INTEGER,
                section VARCHAR NOT NULL DEFAULT '',
                token_count INTEGER NOT NULL,
                source_start INTEGER NOT NULL,
                source_end INTEGER NOT NULL,
                content_hash VARCHAR NOT NULL,
                indexing_fingerprint VARCHAR NOT NULL
            )
            """
        )
        self.db.execute(
            f"""
            CREATE TABLE IF NOT EXISTS embeddings (
                chunk_id VARCHAR NOT NULL,
                embedding_model VARCHAR NOT NULL,
                embedding_dimension INTEGER NOT NULL,
                embedding FLOAT[{self.embedding_dimension}] NOT NULL,
                PRIMARY KEY (chunk_id, embedding_model)
            )
            """
        )
        self.db.execute(
            """
            CREATE TABLE IF NOT EXISTS fts_metadata (
                key VARCHAR PRIMARY KEY,
                value VARCHAR NOT NULL
            )
            """
        )

    def _row_to_metadata(self, row: tuple[object, ...]) -> DocumentMetadata:
        return DocumentMetadata(
            document_id=str(row[0]),
            filename=str(row[1]),
            file_type=row[2],  # type: ignore[arg-type]
            sha256=str(row[3]),
            page_count=None if row[4] is None else int(row[4]),
            chunk_count=int(row[5]),
            ingestion_fingerprint=str(row[6]),
            ingestion_status=row[7],  # type: ignore[arg-type]
            ingested_at=row[9],  # type: ignore[arg-type]
            created_at=row[8],  # type: ignore[arg-type]
            updated_at=row[9],  # type: ignore[arg-type]
        )

    def get_document_by_id(self, document_id: str) -> DocumentMetadata | None:
        row = self.db.execute(
            """
            SELECT document_id, filename, file_type, sha256, page_count, chunk_count,
                   ingestion_fingerprint, ingestion_status, created_at, updated_at
            FROM documents
            WHERE document_id = ?
            """,
            [document_id],
        ).fetchone()
        return None if row is None else self._row_to_metadata(row)

    def get_document_by_filename(self, filename: str) -> DocumentMetadata | None:
        row = self.db.execute(
            """
            SELECT document_id, filename, file_type, sha256, page_count, chunk_count,
                   ingestion_fingerprint, ingestion_status, created_at, updated_at
            FROM documents
            WHERE filename = ?
            """,
            [filename],
        ).fetchone()
        return None if row is None else self._row_to_metadata(row)

    def get_document_by_sha256(self, sha256: str) -> DocumentMetadata | None:
        row = self.db.execute(
            """
            SELECT document_id, filename, file_type, sha256, page_count, chunk_count,
                   ingestion_fingerprint, ingestion_status, created_at, updated_at
            FROM documents
            WHERE sha256 = ?
            ORDER BY created_at ASC, filename ASC
            LIMIT 1
            """,
            [sha256],
        ).fetchone()
        return None if row is None else self._row_to_metadata(row)

    def list_documents(self) -> list[DocumentMetadata]:
        rows = self.db.execute(
            """
            SELECT document_id, filename, file_type, sha256, page_count, chunk_count,
                   ingestion_fingerprint, ingestion_status, created_at, updated_at
            FROM documents
            ORDER BY filename ASC
            """
        ).fetchall()
        return [self._row_to_metadata(row) for row in rows]

    def get_chunks(self, document_id: str) -> list[DocumentChunk]:
        rows = self.db.execute(
            """
            SELECT c.chunk_id, c.document_id, d.filename, c.chunk_index, c.text,
                   c.page_start, c.page_end, c.section, c.token_count,
                   c.source_start, c.source_end, c.content_hash, c.indexing_fingerprint
            FROM chunks c
            JOIN documents d ON d.document_id = c.document_id
            WHERE c.document_id = ?
            ORDER BY c.chunk_index ASC
            """,
            [document_id],
        ).fetchall()
        return [
            DocumentChunk(
                chunk_id=str(r[0]),
                document_id=str(r[1]),
                filename=str(r[2]),
                chunk_index=int(r[3]),
                text=str(r[4]),
                page_start=None if r[5] is None else int(r[5]),
                page_end=None if r[6] is None else int(r[6]),
                section=str(r[7]),
                token_count=int(r[8]),
                source_start=int(r[9]),
                source_end=int(r[10]),
                content_hash=str(r[11]),
                indexing_fingerprint=str(r[12]),
            )
            for r in rows
        ]

    def count_compatible_embeddings(
        self,
        document_id: str,
        embedding_model: str | None = None,
        embedding_dimension: int | None = None,
    ) -> int:
        model = self.embedding_model if embedding_model is None else embedding_model
        dim = self.embedding_dimension if embedding_dimension is None else embedding_dimension
        row = self.db.execute(
            """
            SELECT COUNT(*)
            FROM embeddings e
            JOIN chunks c ON c.chunk_id = e.chunk_id
            WHERE c.document_id = ?
              AND e.embedding_model = ?
              AND e.embedding_dimension = ?
            """,
            [document_id, model, dim],
        ).fetchone()
        return int(row[0]) if row else 0

    def count_all_embeddings(self, document_id: str | None = None) -> int:
        if document_id is None:
            row = self.db.execute("SELECT COUNT(*) FROM embeddings").fetchone()
        else:
            row = self.db.execute(
                """
                SELECT COUNT(*)
                FROM embeddings e
                JOIN chunks c ON c.chunk_id = e.chunk_id
                WHERE c.document_id = ?
                """,
                [document_id],
            ).fetchone()
        return int(row[0]) if row else 0

    def count_orphaned_embeddings(self) -> int:
        row = self.db.execute(
            """
            SELECT COUNT(*)
            FROM embeddings e
            LEFT JOIN chunks c ON c.chunk_id = e.chunk_id
            WHERE c.chunk_id IS NULL
            """
        ).fetchone()
        return int(row[0]) if row else 0

    def upsert_document(
        self,
        metadata: DocumentMetadata,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]] | None = None,
        *,
        embedding_model: str | None = None,
        embedding_dimension: int | None = None,
        _before_commit_hook: Callable[[], None] | None = None,
    ) -> None:
        """Atomically insert or replace a document, its chunks, and optional embeddings."""
        validated_meta = DocumentMetadata.model_validate(metadata)
        validated_chunks = [DocumentChunk.model_validate(c) for c in chunks]
        if not validated_chunks:
            raise ValueError("Cannot persist a document with zero chunks")
        if validated_meta.chunk_count != len(validated_chunks):
            raise ValueError(
                f"metadata.chunk_count ({validated_meta.chunk_count}) does not match "
                f"len(chunks) ({len(validated_chunks)})"
            )
        for chunk in validated_chunks:
            if chunk.document_id != validated_meta.document_id:
                raise ValueError(
                    f"Chunk {chunk.chunk_id!r} document_id {chunk.document_id!r} "
                    f"does not match document {validated_meta.document_id!r}"
                )
            if chunk.token_count is None or chunk.source_start is None or chunk.source_end is None:
                raise ValueError(
                    f"Chunk {chunk.chunk_id!r} is missing required persistence fields "
                    "(token_count, source_start, source_end)"
                )
            if chunk.content_hash is None or chunk.indexing_fingerprint is None:
                raise ValueError(
                    f"Chunk {chunk.chunk_id!r} is missing required persistence fields "
                    "(content_hash, indexing_fingerprint)"
                )

        model = self.embedding_model if embedding_model is None else embedding_model
        dim = self.embedding_dimension if embedding_dimension is None else embedding_dimension
        if dim != self.embedding_dimension:
            raise ValueError(
                f"Embedding dimension {dim} does not match store schema dimension "
                f"{self.embedding_dimension}"
            )

        validated_vectors: list[list[float]] | None = None
        if embeddings is not None:
            validated_vectors = _validate_vectors(embeddings, len(validated_chunks), dim)
            readiness = "indexed"
        else:
            readiness = "awaiting_embeddings"

        now = _utc_now()
        self.db.begin()
        try:
            existing_row = self.db.execute(
                "SELECT created_at FROM documents WHERE document_id = ?",
                [validated_meta.document_id],
            ).fetchone()
            created_at = existing_row[0] if existing_row else (validated_meta.created_at or now)

            # Remove prior embeddings and chunks for this logical document first (no orphans).
            self.db.execute(
                """
                DELETE FROM embeddings
                WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE document_id = ?)
                """,
                [validated_meta.document_id],
            )
            self.db.execute(
                "DELETE FROM chunks WHERE document_id = ?",
                [validated_meta.document_id],
            )
            self.db.execute(
                "DELETE FROM documents WHERE document_id = ?",
                [validated_meta.document_id],
            )

            self.db.execute(
                """
                INSERT INTO documents (
                    document_id, filename, file_type, sha256, page_count, chunk_count,
                    ingestion_fingerprint, ingestion_status, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    validated_meta.document_id,
                    validated_meta.filename,
                    validated_meta.file_type,
                    validated_meta.sha256,
                    validated_meta.page_count,
                    validated_meta.chunk_count,
                    validated_meta.ingestion_fingerprint,
                    readiness,
                    created_at,
                    now,
                ],
            )

            self.db.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, document_id, chunk_index, text, page_start, page_end,
                    section, token_count, source_start, source_end, content_hash,
                    indexing_fingerprint
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.document_id,
                        c.chunk_index,
                        c.text,
                        c.page_start,
                        c.page_end,
                        c.section,
                        c.token_count,
                        c.source_start,
                        c.source_end,
                        c.content_hash,
                        c.indexing_fingerprint,
                    )
                    for c in validated_chunks
                ],
            )

            if validated_vectors is not None:
                self.db.executemany(
                    f"""
                    INSERT INTO embeddings (
                        chunk_id, embedding_model, embedding_dimension, embedding
                    )
                    VALUES (?, ?, ?, ?::FLOAT[{self.embedding_dimension}])
                    """,
                    [
                        (c.chunk_id, model, dim, _vector_param(vec))
                        for c, vec in zip(validated_chunks, validated_vectors, strict=True)
                    ],
                )

            if _before_commit_hook is not None:
                _before_commit_hook()

            self._mark_fts_stale_in_tx()
            self.db.commit()
        except Exception:
            self._fts_verified_ready = False
            self.db.rollback()
            raise

        self._after_corpus_mutation()

    def replace_document_embeddings(
        self,
        document_id: str,
        embeddings: list[list[float]],
        *,
        embedding_model: str | None = None,
        embedding_dimension: int | None = None,
        invalidate_others: bool = True,
        _before_commit_hook: Callable[[], None] | None = None,
    ) -> int:
        """Replace embeddings for existing chunks of ``document_id`` without re-chunking."""
        chunks = self.get_chunks(document_id)
        if not chunks:
            raise ValueError(f"Document {document_id!r} has no stored chunks to embed")

        model = self.embedding_model if embedding_model is None else embedding_model
        dim = self.embedding_dimension if embedding_dimension is None else embedding_dimension
        if dim != self.embedding_dimension:
            raise ValueError(
                f"Embedding dimension {dim} does not match store schema dimension "
                f"{self.embedding_dimension}"
            )
        validated_vectors = _validate_vectors(embeddings, len(chunks), dim)
        now = _utc_now()

        self.db.begin()
        try:
            if invalidate_others:
                self.db.execute(
                    """
                    DELETE FROM embeddings
                    WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE document_id = ?)
                    """,
                    [document_id],
                )
            else:
                self.db.execute(
                    """
                    DELETE FROM embeddings
                    WHERE embedding_model = ?
                      AND chunk_id IN (SELECT chunk_id FROM chunks WHERE document_id = ?)
                    """,
                    [model, document_id],
                )

            self.db.executemany(
                f"""
                INSERT INTO embeddings (
                    chunk_id, embedding_model, embedding_dimension, embedding
                )
                VALUES (?, ?, ?, ?::FLOAT[{self.embedding_dimension}])
                """,
                [
                    (c.chunk_id, model, dim, _vector_param(vec))
                    for c, vec in zip(chunks, validated_vectors, strict=True)
                ],
            )
            self.db.execute(
                """
                UPDATE documents
                SET ingestion_status = 'indexed', updated_at = ?
                WHERE document_id = ?
                """,
                [now, document_id],
            )
            if _before_commit_hook is not None:
                _before_commit_hook()
            self.db.commit()
            return len(validated_vectors)
        except Exception:
            self.db.rollback()
            raise

    def invalidate_incompatible_embeddings(
        self,
        embedding_model: str | None = None,
        embedding_dimension: int | None = None,
        *,
        document_id: str | None = None,
    ) -> int:
        """Delete embeddings not matching ``(embedding_model, embedding_dimension)``.

        Downgrades affected documents lacking complete compatible embeddings to
        ``awaiting_embeddings`` so unembedded chunks are never treated as retrieval-ready.
        """
        model = self.embedding_model if embedding_model is None else embedding_model
        dim = self.embedding_dimension if embedding_dimension is None else embedding_dimension
        now = _utc_now()

        self.db.begin()
        try:
            if document_id is None:
                count_row = self.db.execute(
                    """
                    SELECT COUNT(*) FROM embeddings
                    WHERE embedding_model != ? OR embedding_dimension != ?
                    """,
                    [model, dim],
                ).fetchone()
                removed = int(count_row[0]) if count_row else 0
                if removed > 0:
                    self.db.execute(
                        """
                        DELETE FROM embeddings
                        WHERE embedding_model != ? OR embedding_dimension != ?
                        """,
                        [model, dim],
                    )
                self.db.execute(
                    """
                    UPDATE documents
                    SET ingestion_status = 'awaiting_embeddings', updated_at = ?
                    WHERE ingestion_status = 'indexed'
                      AND (
                          SELECT COUNT(*)
                          FROM embeddings e
                          JOIN chunks c ON c.chunk_id = e.chunk_id
                          WHERE c.document_id = documents.document_id
                            AND e.embedding_model = ?
                            AND e.embedding_dimension = ?
                      ) < documents.chunk_count
                    """,
                    [now, model, dim],
                )
            else:
                count_row = self.db.execute(
                    """
                    SELECT COUNT(*)
                    FROM embeddings e
                    JOIN chunks c ON c.chunk_id = e.chunk_id
                    WHERE c.document_id = ?
                      AND (e.embedding_model != ? OR e.embedding_dimension != ?)
                    """,
                    [document_id, model, dim],
                ).fetchone()
                removed = int(count_row[0]) if count_row else 0
                if removed > 0:
                    self.db.execute(
                        """
                        DELETE FROM embeddings
                        WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE document_id = ?)
                          AND (embedding_model != ? OR embedding_dimension != ?)
                        """,
                        [document_id, model, dim],
                    )
                self.db.execute(
                    """
                    UPDATE documents
                    SET ingestion_status = 'awaiting_embeddings', updated_at = ?
                    WHERE document_id = ?
                      AND (
                          SELECT COUNT(*)
                          FROM embeddings e
                          JOIN chunks c ON c.chunk_id = e.chunk_id
                          WHERE c.document_id = ?
                            AND e.embedding_model = ?
                            AND e.embedding_dimension = ?
                      ) < chunk_count
                    """,
                    [now, document_id, document_id, model, dim],
                )

            self.db.commit()
            return removed
        except Exception:
            self.db.rollback()
            raise

    def delete_document(
        self,
        document_id: str,
        *,
        _before_commit_hook: Callable[[], None] | None = None,
    ) -> bool:
        """Atomically delete a document along with all its chunks and embeddings."""
        self.db.begin()
        try:
            exists = self.db.execute(
                "SELECT 1 FROM documents WHERE document_id = ?",
                [document_id],
            ).fetchone()
            if not exists:
                self.db.rollback()
                return False
            self.db.execute(
                """
                DELETE FROM embeddings
                WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE document_id = ?)
                """,
                [document_id],
            )
            self.db.execute("DELETE FROM chunks WHERE document_id = ?", [document_id])
            self.db.execute("DELETE FROM documents WHERE document_id = ?", [document_id])
            if _before_commit_hook is not None:
                _before_commit_hook()
            self._mark_fts_stale_in_tx()
            self.db.commit()
        except Exception:
            self._fts_verified_ready = False
            self.db.rollback()
            raise

        self._after_corpus_mutation()
        return True

    def check_integrity(
        self,
        embedding_model: str | None = None,
        embedding_dimension: int | None = None,
    ) -> dict[str, object]:
        """Run read-only integrity diagnostics without mutating any stored data."""
        model = self.embedding_model if embedding_model is None else embedding_model
        dim = self.embedding_dimension if embedding_dimension is None else embedding_dimension

        dup_rows = self.db.execute(
            """
            SELECT sha256, filename
            FROM documents
            WHERE sha256 IN (
                SELECT sha256 FROM documents GROUP BY sha256 HAVING COUNT(*) > 1
            )
            ORDER BY sha256 ASC, filename ASC
            """
        ).fetchall()
        duplicate_content_hashes: dict[str, list[str]] = {}
        for digest, fname in dup_rows:
            duplicate_content_hashes.setdefault(str(digest), []).append(str(fname))

        orphan_chunk_row = self.db.execute(
            """
            SELECT COUNT(*)
            FROM chunks c
            LEFT JOIN documents d ON d.document_id = c.document_id
            WHERE d.document_id IS NULL
            """
        ).fetchone()
        orphaned_chunks = int(orphan_chunk_row[0]) if orphan_chunk_row else 0
        orphaned_embeddings = self.count_orphaned_embeddings()

        missing_emb_rows = self.db.execute(
            """
            SELECT d.filename
            FROM documents d
            WHERE d.ingestion_status = 'indexed'
              AND (
                  SELECT COUNT(*)
                  FROM embeddings e
                  JOIN chunks c ON c.chunk_id = e.chunk_id
                  WHERE c.document_id = d.document_id
                    AND e.embedding_model = ?
                    AND e.embedding_dimension = ?
              ) < d.chunk_count
            ORDER BY d.filename ASC
            """,
            [model, dim],
        ).fetchall()
        indexed_missing_embeddings = [str(r[0]) for r in missing_emb_rows]

        mismatch_rows = self.db.execute(
            """
            SELECT d.filename
            FROM documents d
            WHERE d.chunk_count != (
                SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.document_id
            )
            ORDER BY d.filename ASC
            """
        ).fetchall()
        chunk_count_mismatches = [str(r[0]) for r in mismatch_rows]

        is_clean = (
            not duplicate_content_hashes
            and orphaned_chunks == 0
            and orphaned_embeddings == 0
            and not indexed_missing_embeddings
            and not chunk_count_mismatches
        )
        return {
            "is_clean": is_clean,
            "duplicate_content_hashes": duplicate_content_hashes,
            "orphaned_chunks": orphaned_chunks,
            "orphaned_embeddings": orphaned_embeddings,
            "indexed_missing_embeddings": indexed_missing_embeddings,
            "chunk_count_mismatches": chunk_count_mismatches,
        }

    def resolve_document_ids(
        self,
        *,
        document_ids: list[str] | None = None,
        filenames: list[str] | None = None,
    ) -> tuple[list[str] | None, list[str]]:
        """Resolve optional document_id / filename filters without silently broadening scope.

        Returns ``(resolved_ids, warnings)`` where ``None`` means unrestricted (all documents)
        and ``[]`` means an explicit or unresolved empty scope.
        """
        if document_ids is None and filenames is None:
            return None, []

        warnings: list[str] = []
        known_docs = self.list_documents()
        id_set = {d.document_id for d in known_docs}
        name_to_id = {d.filename: d.document_id for d in known_docs}

        resolved: list[str] = []
        seen: set[str] = set()

        if document_ids is not None:
            for doc_id in document_ids:
                cleaned = doc_id.strip()
                if not cleaned:
                    warnings.append("Ignored blank document_id in retrieval scope.")
                    continue
                if cleaned not in id_set:
                    warnings.append(f"Unknown document_id in retrieval scope: '{cleaned}'.")
                    continue
                if cleaned not in seen:
                    seen.add(cleaned)
                    resolved.append(cleaned)

        if filenames is not None:
            for fname in filenames:
                cleaned = fname.strip()
                if not cleaned:
                    warnings.append("Ignored blank filename in retrieval scope.")
                    continue
                matched_id = name_to_id.get(cleaned)
                if matched_id is None:
                    warnings.append(f"Unknown filename in retrieval scope: '{cleaned}'.")
                    continue
                if matched_id not in seen:
                    seen.add(matched_id)
                    resolved.append(matched_id)

        return resolved, warnings

    def count_indexed_chunks(self, *, document_ids: list[str] | None = None) -> int:
        """Count chunks belonging to retrieval-ready (``ingestion_status = 'indexed'``) docs."""
        if document_ids is not None and len(document_ids) == 0:
            return 0
        params: list[object] = []
        scope_sql = ""
        if document_ids is not None:
            placeholders = ", ".join(["?"] * len(document_ids))
            scope_sql = f" AND d.document_id IN ({placeholders})"
            params.extend(document_ids)
        row = self.db.execute(
            f"""
            SELECT COUNT(*)
            FROM chunks c
            JOIN documents d ON d.document_id = c.document_id
            WHERE d.ingestion_status = 'indexed'
              {scope_sql}
            """,
            params,
        ).fetchone()
        return int(row[0]) if row else 0

    def has_fts_schema(self) -> bool:
        """Return True iff the DuckDB FTS schema ``fts_main_chunks`` exists in this database."""
        row = self.db.execute(
            """
            SELECT 1
            FROM information_schema.tables
            WHERE table_schema = 'fts_main_chunks' AND table_name = 'docs'
            LIMIT 1
            """
        ).fetchone()
        return row is not None

    def _compute_chunks_fts_fingerprint(self) -> str:
        """Compute a deterministic digest of active chunk rows and FTS tokenizer settings."""
        rows = self.db.execute(
            "SELECT chunk_id, content_hash FROM chunks ORDER BY chunk_id ASC"
        ).fetchall()
        hasher = hashlib.sha256()
        hasher.update(FTS_TOKENIZER_SIGNATURE.encode("utf-8"))
        hasher.update(b"\n")
        for cid, chash in rows:
            hasher.update(f"{cid}:{chash}\n".encode())
        return hasher.hexdigest()

    def _get_fts_meta(self, key: str) -> str | None:
        row = self.db.execute(
            "SELECT value FROM fts_metadata WHERE key = ?",
            [key],
        ).fetchone()
        return None if row is None else str(row[0])

    def _set_fts_meta(self, key: str, value: str) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO fts_metadata (key, value) VALUES (?, ?)",
            [key, value],
        )

    def _mark_fts_stale_in_tx(self) -> None:
        """Mark FTS metadata stale inside an active document mutation transaction."""
        self._fts_verified_ready = False
        self._set_fts_meta("status", "stale")

    def invalidate_fts_index(self) -> None:
        """Explicitly mark the FTS index stale so it cannot be queried without rebuilding."""
        self._fts_verified_ready = False
        self._set_fts_meta("status", "stale")

    def is_fts_ready(self) -> bool:
        """Return True iff ``fts_main_chunks`` exists and matches live ``chunks`` rows."""
        if not self.has_fts_schema():
            return False
        if self._get_fts_meta("status") != "ready":
            return False
        recorded_fp = self._get_fts_meta("fingerprint")
        if not recorded_fp:
            return False
        return recorded_fp == self._compute_chunks_fts_fingerprint()

    def get_fts_state(self) -> dict[str, object]:
        """Return diagnostic metadata describing current FTS index consistency."""
        has_schema = self.has_fts_schema()
        meta_status = self._get_fts_meta("status") or ("missing" if not has_schema else "unknown")
        recorded_fp = self._get_fts_meta("fingerprint")
        live_fp = self._compute_chunks_fts_fingerprint()
        ready = has_schema and meta_status == "ready" and recorded_fp == live_fp
        return {
            "has_fts_schema": has_schema,
            "recorded_status": meta_status,
            "is_ready": ready,
            "is_stale": not ready,
            "fts_build_count": self.fts_build_count,
            "tokenizer_signature": FTS_TOKENIZER_SIGNATURE,
        }

    def _ensure_fts_extension(self) -> None:
        """Install (if missing locally) and load DuckDB's official ``fts`` extension once."""
        if self._fts_extension_loaded:
            return
        try:
            row = self.db.execute(
                """
                SELECT loaded, installed
                FROM duckdb_extensions()
                WHERE extension_name = 'fts'
                """
            ).fetchone()
        except Exception as exc:
            raise FTSUnavailableError(
                f"Failed to query DuckDB extension registry for 'fts': {exc}"
            ) from exc

        if row is None:
            raise FTSUnavailableError(
                "DuckDB 'fts' extension is not available in this DuckDB build."
            )

        is_loaded, is_installed = bool(row[0]), bool(row[1])
        try:
            if not is_installed:
                self.db.execute("INSTALL fts")
            if not is_loaded:
                self.db.execute("LOAD fts")
        except Exception as exc:
            raise FTSUnavailableError(
                f"Failed to install or load DuckDB 'fts' extension: {exc}"
            ) from exc

        self._fts_extension_loaded = True

    def rebuild_fts_index(self) -> float:
        """Rebuild the DuckDB FTS index over ``chunks(chunk_id, text)`` and return elapsed ms."""
        self._ensure_fts_extension()
        self._fts_verified_ready = False
        self._set_fts_meta("status", "stale")
        t0 = time.perf_counter()
        try:
            self.db.execute(
                f"""
                PRAGMA create_fts_index(
                    'chunks',
                    'chunk_id',
                    'text',
                    stemmer = '{FTS_STEMMER}',
                    stopwords = '{FTS_STOPWORDS}',
                    ignore = '{FTS_IGNORE_PATTERN}',
                    strip_accents = 1,
                    lower = 1,
                    overwrite = 1
                )
                """
            )
            live_fp = self._compute_chunks_fts_fingerprint()
            self._set_fts_meta("fingerprint", live_fp)
            self._set_fts_meta("tokenizer", FTS_TOKENIZER_SIGNATURE)
            self._set_fts_meta("status", "ready")
        except Exception as exc:
            self._fts_verified_ready = False
            with contextlib.suppress(Exception):
                self._set_fts_meta("status", "stale")
            raise FTSUnavailableError(f"Failed to build DuckDB FTS index: {exc}") from exc

        self.fts_build_count += 1
        self._fts_verified_ready = True
        return (time.perf_counter() - t0) * 1000.0

    def ensure_fts_index(self, *, auto_rebuild: bool = True) -> bool:
        """Ensure the FTS extension is loaded and ``fts_main_chunks`` is current.

        Returns True if the index was built/rebuilt, or False if an existing current index was
        reused without rebuilding.
        """
        self._ensure_fts_extension()
        if self._fts_verified_ready:
            return False
        if self.is_fts_ready():
            self._fts_verified_ready = True
            return False
        if not auto_rebuild:
            raise FTSStaleIndexError(
                "DuckDB FTS index is missing or stale relative to current chunks; "
                "refusing to return potentially obsolete keyword results."
            )
        self.rebuild_fts_index()
        return True

    def _after_corpus_mutation(self) -> None:
        """Refresh an existing FTS index once after a committed corpus change (or batch-defer)."""
        self._fts_verified_ready = False
        if self._fts_batch_depth > 0:
            self._fts_batch_mutated = True
            return
        if self.has_fts_schema():
            try:
                self.rebuild_fts_index()
            except FTSUnavailableError as exc:
                logger.warning("Deferred FTS index rebuild after mutation (marked stale): %s", exc)

    @contextlib.contextmanager
    def fts_batch(self) -> Iterator[None]:
        """Coalesce FTS index rebuilds across a multi-document ingestion batch."""
        if self._fts_batch_depth == 0:
            self._fts_batch_mutated = False
        self._fts_batch_depth += 1
        try:
            yield
        finally:
            self._fts_batch_depth -= 1
            if self._fts_batch_depth == 0 and self._fts_batch_mutated:
                self._fts_batch_mutated = False
                if self.has_fts_schema():
                    try:
                        self.rebuild_fts_index()
                    except FTSUnavailableError as exc:
                        logger.warning(
                            "Deferred FTS index rebuild after batch ingestion (marked stale): %s",
                            exc,
                        )

    def count_ready_chunks(
        self,
        *,
        embedding_model: str,
        embedding_dimension: int,
        document_ids: list[str] | None = None,
    ) -> int:
        """Count active chunks ready for exact search under the given model and scope."""
        if document_ids is not None and len(document_ids) == 0:
            return 0
        params: list[object] = [embedding_model, embedding_dimension]
        scope_sql = ""
        if document_ids is not None:
            placeholders = ", ".join(["?"] * len(document_ids))
            scope_sql = f" AND d.document_id IN ({placeholders})"
            params.extend(document_ids)
        row = self.db.execute(
            f"""
            SELECT COUNT(*)
            FROM chunks c
            JOIN documents d ON d.document_id = c.document_id
            JOIN embeddings e ON e.chunk_id = c.chunk_id
            WHERE d.ingestion_status = 'indexed'
              AND e.embedding_model = ?
              AND e.embedding_dimension = ?
              {scope_sql}
            """,
            params,
        ).fetchone()
        return int(row[0]) if row else 0

    def embed_pending_documents(
        self,
        embedding_service: EmbeddingService,
        *,
        document_ids: list[str] | None = None,
        batch_size: int | None = None,
        _before_commit_hook: Callable[[], None] | None = None,
    ) -> dict[str, int]:
        """Generate and transactionally persist embeddings for pending or incompatible documents.

        Reuses complete compatible embeddings without recomputing. Validates all generated
        vectors before mutating DuckDB so failures preserve any prior valid index.
        """
        identity = embedding_service.get_model_identity()
        if identity.embedding_dimension != self.embedding_dimension:
            raise ValueError(
                f"Embedding service dimension ({identity.embedding_dimension}) does not match "
                f"DuckDB store schema dimension ({self.embedding_dimension})"
            )

        docs = self.list_documents()
        if document_ids is not None:
            allowed = set(document_ids)
            docs = [d for d in docs if d.document_id in allowed]

        summary = {
            "documents_embedded": 0,
            "documents_reused": 0,
            "chunks_embedded": 0,
            "chunks_reused": 0,
        }

        for doc in docs:
            compat = self.count_compatible_embeddings(
                doc.document_id,
                embedding_model=identity.storage_model_id,
                embedding_dimension=identity.embedding_dimension,
            )
            total_emb = self.count_all_embeddings(doc.document_id)
            if (
                compat == doc.chunk_count
                and total_emb == compat
                and doc.ingestion_status == "indexed"
            ):
                summary["documents_reused"] += 1
                summary["chunks_reused"] += doc.chunk_count
                continue

            chunks = self.get_chunks(doc.document_id)
            if not chunks:
                continue

            vectors = embedding_service.encode_documents(
                [c.text for c in chunks],
                batch_size=batch_size,
            )
            created = self.replace_document_embeddings(
                doc.document_id,
                vectors,
                embedding_model=identity.storage_model_id,
                embedding_dimension=identity.embedding_dimension,
                invalidate_others=True,
                _before_commit_hook=_before_commit_hook,
            )
            summary["documents_embedded"] += 1
            summary["chunks_embedded"] += created

        return summary

    def vector_search(
        self,
        query_vector: list[float],
        *,
        embedding_model: str,
        embedding_dimension: int,
        candidate_top_k: int = 10,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Exact DuckDB cosine similarity search with pre-ranking scope & model filtering."""
        if candidate_top_k <= 0:
            raise ValueError(f"candidate_top_k must be positive, got {candidate_top_k}")
        if embedding_dimension != self.embedding_dimension:
            raise ValueError(
                f"Requested embedding_dimension ({embedding_dimension}) does not match "
                f"store schema dimension ({self.embedding_dimension})"
            )
        if document_ids is not None and len(document_ids) == 0:
            return []

        validated_q = validate_embedding_vector(
            query_vector,
            self.embedding_dimension,
            require_unit_norm=False,
        )

        params: list[object] = [
            _vector_param(validated_q),
            embedding_model,
            embedding_dimension,
        ]
        scope_sql = ""
        if document_ids is not None:
            placeholders = ", ".join(["?"] * len(document_ids))
            scope_sql = f" AND d.document_id IN ({placeholders})"
            params.extend(document_ids)
        params.append(candidate_top_k)

        rows = self.db.execute(
            f"""
            SELECT c.chunk_id, c.document_id, d.filename, c.chunk_index, c.text,
                   c.page_start, c.page_end, c.section,
                   array_cosine_similarity(
                       e.embedding, ?::FLOAT[{self.embedding_dimension}]
                   ) AS score
            FROM chunks c
            JOIN documents d ON d.document_id = c.document_id
            JOIN embeddings e ON e.chunk_id = c.chunk_id
            WHERE d.ingestion_status = 'indexed'
              AND e.embedding_model = ?
              AND e.embedding_dimension = ?
              {scope_sql}
            ORDER BY score DESC, c.chunk_id ASC
            LIMIT ?
            """,
            params,
        ).fetchall()

        return [
            RetrievedChunk(
                chunk_id=str(r[0]),
                document_id=str(r[1]),
                filename=str(r[2]),
                chunk_index=int(r[3]),
                text=str(r[4]),
                page_start=None if r[5] is None else int(r[5]),
                page_end=None if r[6] is None else int(r[6]),
                section=str(r[7]),
                score=float(r[8]),
                score_type="cosine",
                vector_score=float(r[8]),
                vector_rank=rank,
            )
            for rank, r in enumerate(rows, start=1)
        ]

    def bm25_search(
        self,
        query: str,
        *,
        keyword_top_k: int = 10,
        document_ids: list[str] | None = None,
        auto_rebuild: bool = True,
    ) -> list[RetrievedChunk]:
        """Execute parameterized DuckDB FTS Okapi BM25 search with pre-ranking scope filtering."""
        if keyword_top_k <= 0:
            raise ValueError(f"keyword_top_k must be positive, got {keyword_top_k}")
        cleaned = query.strip()
        if not cleaned:
            return []
        if document_ids is not None and len(document_ids) == 0:
            return []

        self.ensure_fts_index(auto_rebuild=auto_rebuild)
        if self.count_indexed_chunks(document_ids=document_ids) == 0:
            return []

        params: list[object] = [cleaned]
        scope_sql = ""
        if document_ids is not None:
            placeholders = ", ".join(["?"] * len(document_ids))
            scope_sql = f" AND d.document_id IN ({placeholders})"
            params.extend(document_ids)
        params.append(keyword_top_k)

        rows = self.db.execute(
            f"""
            WITH scored AS (
                SELECT c.chunk_id, c.document_id, d.filename, c.chunk_index, c.text,
                       c.page_start, c.page_end, c.section,
                       fts_main_chunks.match_bm25(c.chunk_id, ?) AS score
                FROM chunks c
                JOIN documents d ON d.document_id = c.document_id
                WHERE d.ingestion_status = 'indexed'
                  {scope_sql}
            )
            SELECT chunk_id, document_id, filename, chunk_index, text,
                   page_start, page_end, section, score
            FROM scored
            WHERE score IS NOT NULL
            ORDER BY score DESC, chunk_id ASC
            LIMIT ?
            """,
            params,
        ).fetchall()

        return [
            RetrievedChunk(
                chunk_id=str(r[0]),
                document_id=str(r[1]),
                filename=str(r[2]),
                chunk_index=int(r[3]),
                text=str(r[4]),
                page_start=None if r[5] is None else int(r[5]),
                page_end=None if r[6] is None else int(r[6]),
                section=str(r[7]),
                score=float(r[8]),
                score_type="bm25",
                bm25_score=float(r[8]),
                bm25_rank=rank,
            )
            for rank, r in enumerate(rows, start=1)
        ]

    def encode(self, texts: list[str], query: bool = False) -> list[list[float]]:
        """Encode text strings using either the loaded embedding model or offline hash fixture."""
        if self.model is not None:
            if query:
                prefix = "Represent this sentence for searching relevant passages: "
                texts = [prefix + x for x in texts]
            return self.model.encode(texts, normalize_embeddings=True).tolist()

        if not self.offline:
            raise RuntimeError(
                "Embedding model is not loaded. Pass load_embedding_model=True for live "
                "embeddings, or use offline=True for offline plumbing checks."
            )

        # Offline plumbing check only. Never substitute this for live BGE results.
        dim = self.embedding_dimension
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * dim
            for term in re.findall(r"\w+", text.lower()):
                bucket = int(hashlib.sha256(term.encode("utf-8")).hexdigest(), 16) % dim
                vector[bucket] += 1.0
            norm = math.sqrt(sum(v * v for v in vector))
            if norm > 0.0:
                vector = [v / norm for v in vector]
            vectors.append(vector)
        return vectors

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, object]]:
        """Exact cosine search over indexed chunks matching the store's active embedding model."""
        limit = self.settings.final_top_k if top_k is None else top_k
        query_vec = self.encode([query], query=True)[0]
        if not any(v != 0.0 for v in query_vec):
            return []

        rows = self.db.execute(
            f"""
            SELECT c.chunk_id, d.filename, c.page_start, c.section, c.text,
                   array_cosine_similarity(
                       e.embedding, ?::FLOAT[{self.embedding_dimension}]
                   ) AS score
            FROM chunks c
            JOIN documents d ON d.document_id = c.document_id
            JOIN embeddings e ON e.chunk_id = c.chunk_id
            WHERE d.ingestion_status = 'indexed'
              AND e.embedding_model = ?
              AND e.embedding_dimension = ?
            ORDER BY score DESC, c.chunk_id ASC
            LIMIT ?
            """,
            [
                _vector_param(query_vec),
                self.embedding_model,
                self.embedding_dimension,
                limit,
            ],
        ).fetchall()
        cols = ("id", "filename", "page", "section", "text", "score")
        return [dict(zip(cols, row, strict=True)) for row in rows]
