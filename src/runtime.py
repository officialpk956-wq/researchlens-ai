"""Shared runtime resource management for AgentOS (app.py), Rich CLI (cli.py), and Colab.

Responsibilities:
- Separate DuckDB (document knowledge base) from SQLite (Agno sessions & traces).
- Lazy embedding service initialization so fast paths, metadata listing, and doctor checks
  never load PyTorch/BGE weights unnecessarily.
- Graceful database-lock error handling for DuckDB single-writer semantics.
- Deterministic resource cleanup on shutdown.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agno.db.sqlite import SqliteDb
from agno.tracing import setup_tracing
from agno.workflow import Workflow

from src.config import Settings, get_settings
from src.observability import DEFAULT_RUNS_LOG_PATH
from src.rag.embeddings import BGEEmbeddingService, EmbeddingService, OfflineHashEmbeddingService
from src.rag.store import Store
from src.schemas import EmbeddingModelIdentity
from src.workflow import ModelFactory, build_workflow


class DatabaseBusyError(RuntimeError):
    """Raised when DuckDB cannot open the knowledge file because another process holds a lock."""


class LazyEmbeddingService:
    """Proxy deferring real BGE weight loading until an embedding or retrieval call occurs."""

    def __init__(
        self,
        *,
        backend: str = "bge",
        model_name: str = "BAAI/bge-small-en-v1.5",
        embedding_dimension: int = 384,
        local_files_only: bool = False,
    ) -> None:
        self._backend = backend
        self._model_name = model_name
        self._embedding_dimension = embedding_dimension
        self._local_files_only = local_files_only
        self._service: EmbeddingService | None = None

    @property
    def is_loaded(self) -> bool:
        return self._service is not None

    def _ensure(self) -> EmbeddingService:
        if self._service is None:
            if self._backend == "fixture":
                self._service = OfflineHashEmbeddingService(
                    embedding_dimension=self._embedding_dimension
                )
            else:
                self._service = BGEEmbeddingService(
                    model_name=self._model_name,
                    embedding_dimension=self._embedding_dimension,
                    local_files_only=self._local_files_only,
                )
        return self._service

    def get_model_identity(self) -> EmbeddingModelIdentity:
        if self._service is not None:
            return self._service.get_model_identity()
        if self._backend == "fixture":
            return OfflineHashEmbeddingService(
                embedding_dimension=self._embedding_dimension
            ).get_model_identity()
        return EmbeddingModelIdentity(
            model_name=self._model_name,
            storage_model_id=self._model_name,
            backend="bge_sentence_transformers",
            is_fixture=False,
            embedding_dimension=self._embedding_dimension,
            max_seq_length=512,
            max_content_tokens=510,
            normalize_embeddings=True,
        )

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> list[list[float]]:
        return self._ensure().encode_documents(texts, batch_size=batch_size)

    def encode_query(self, query: str) -> list[float]:
        return self._ensure().encode_query(query)

    def validate_embedding(self, vector: Sequence[float]) -> list[float]:
        return self._ensure().validate_embedding(vector)


def open_knowledge_store(
    path: str | Path,
    *,
    settings: Settings | None = None,
) -> Store:
    """Open the DuckDB knowledge store with a friendly DatabaseBusyError on file lock conflicts."""
    try:
        return Store(path, settings=settings, load_embedding_model=False)
    except Exception as exc:  # noqa: BLE001
        msg = str(exc).lower()
        if "lock" in msg or "being used by another process" in msg or "conflicting" in msg:
            raise DatabaseBusyError(
                f"Knowledge database '{path}' is currently locked by another process "
                "(for example, a running AgentOS server). Stop the server before running "
                "offline CLI writes, or query the running server over HTTP."
            ) from exc
        raise


class ResearchLensRuntime:
    """Shared lifecycle container owning DuckDB, SQLite, lazy embeddings, and the Agno Workflow."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        knowledge_db_path: str | Path | None = None,
        agno_db_path: str | Path | None = None,
        runs_log_path: Path | None = None,
        embedding_service: EmbeddingService | None = None,
        embedding_backend: str = "bge",
        local_files_only: bool = False,
        model_factory: ModelFactory | None = None,
        allowed_document_ids: list[str] | None = None,
        enable_tracing: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.knowledge_db_path = Path(
            knowledge_db_path if knowledge_db_path is not None else self.settings.database_path
        )
        self.agno_db_path = Path(
            agno_db_path if agno_db_path is not None else self.settings.agno_database_path
        )
        self.runs_log_path = runs_log_path or DEFAULT_RUNS_LOG_PATH
        self.allowed_document_ids = (
            list(allowed_document_ids) if allowed_document_ids is not None else None
        )

        self.store = open_knowledge_store(self.knowledge_db_path, settings=self.settings)
        self.agno_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.agno_db = SqliteDb(db_file=str(self.agno_db_path), id="researchlens-os-db")
        if enable_tracing:
            setup_tracing(db=self.agno_db, batch_processing=False)

        self.embedding_service: EmbeddingService = embedding_service or LazyEmbeddingService(
            backend=embedding_backend,
            model_name=self.settings.embedding_model,
            embedding_dimension=self.settings.embedding_dimension,
            local_files_only=local_files_only,
        )
        self.workflow: Workflow = build_workflow(
            self.store,
            self.embedding_service,
            model_factory=model_factory,
            settings=self.settings,
            db=self.agno_db,
            default_allowed_document_ids=self.allowed_document_ids,
            runs_log_path=self.runs_log_path,
        )
        self._closed = False

    def close(self) -> None:
        """Safely release DuckDB and SQLite connections."""
        if self._closed:
            return
        self._closed = True
        try:
            self.store.close()
        finally:
            engine = getattr(self.agno_db, "db_engine", None)
            if engine is not None:
                engine.dispose()

    def __enter__(self) -> ResearchLensRuntime:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
