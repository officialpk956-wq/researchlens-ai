"""Thin presentation-to-runtime service adapter for the ResearchLens AI Streamlit UI.

This module delegates ALL routing, retrieval, ingestion, metadata lookup, calculation,
provider fallback, evidence validation, and guardrail enforcement to the existing
production backend (`src.runtime`, `src.workflow`, `src.rag.ingest`, `src.tools.doc_lookup`).
"""

from __future__ import annotations

import logging
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from src.config import (
    ALLOWED_LLM_PROVIDERS,
    DEFAULT_OPENROUTER_FALLBACK_MODEL,
    GROQ_FREE_MODEL_ALLOWLIST,
    LLMProvider,
    Settings,
    get_settings,
    is_allowed_free_model,
    is_allowed_provider_model,
)
from src.rag.chunking import DeterministicTestTokenizer, TokenizerAdapter, load_hf_tokenizer
from src.rag.embeddings import EmbeddingService
from src.rag.ingest import SUPPORTED_EXTENSIONS, ingest_file
from src.runtime import (
    DatabaseBusyError,
    LazyEmbeddingService,
    ResearchLensRuntime,
    open_knowledge_store,
)
from src.schemas import (
    DocumentLookupInput,
    ExecutionMetrics,
    FinalResponse,
    QueryRoute,
)
from src.tools.doc_lookup import lookup_documents
from src.ui.rendering import sanitize_ui_text
from src.workflow import ModelFactory, run_query

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES_DEFAULT = 10 * 1024 * 1024  # 10 MB
ALLOWED_UPLOAD_EXTENSIONS: tuple[str, ...] = tuple(sorted(SUPPORTED_EXTENSIONS.keys()))

ReadinessState = Literal["Ready", "Key missing", "Model not permitted", "Provider unavailable"]

SAMPLE_QUERIES: tuple[tuple[str, str], ...] = (
    ("General", "Explain the bias-variance trade-off."),
    ("Calculation", "Compute 18 * 24 + 7."),
    ("Inventory", "How many documents are indexed?"),
    (
        "Document RAG",
        "According to the baseline report, what accuracy was achieved on the held-out test set?",
    ),
    (
        "Hybrid",
        "According to the experimental reports, calculate the relative accuracy improvement "
        "from the baseline model to the proposed model.",
    ),
    ("Clarification", "Compare the results and compute the improvement."),
    ("Injection safety", "According to the dataset document, how many samples were used?"),
)


@dataclass(frozen=True)
class ProviderReadiness:
    """Credential-free readiness status for a provider/model selection."""

    provider: str
    model_id: str
    status: ReadinessState
    detail: str


@dataclass(frozen=True)
class DocumentRowView:
    """Sanitized document metadata row displayed in the Documents tab."""

    filename: str
    file_type: str
    readiness: str
    chunk_count: int
    page_count: int | None
    sha256_prefix: str


@dataclass(frozen=True)
class DocumentInventoryView:
    """Sanitized inventory summary for the Documents tab."""

    total_count: int
    ready_count: int
    awaiting_embeddings_count: int
    documents: list[DocumentRowView] = field(default_factory=list)
    error_message: str | None = None


@dataclass(frozen=True)
class UploadIngestionView:
    """Sanitized per-file ingestion result displayed after upload."""

    filename: str
    status: str
    chunks: int
    embedded_chunks: int
    readiness: str
    notes: str


def allowed_models_for_provider(
    provider: str,
    settings: Settings | None = None,
) -> list[str]:
    """Return ONLY free-only permitted models for ``provider``."""
    norm = (provider or "").strip().lower()
    cfg = settings or get_settings()
    if norm == "groq":
        return list(GROQ_FREE_MODEL_ALLOWLIST)
    if norm == "openrouter":
        candidates = [
            cfg.openrouter_fallback_model,
            DEFAULT_OPENROUTER_FALLBACK_MODEL,
            cfg.openrouter_model,
            "openrouter/free",
        ]
        ordered: list[str] = []
        for item in candidates:
            cleaned = (item or "").strip()
            if cleaned and is_allowed_free_model(cleaned) and cleaned not in ordered:
                ordered.append(cleaned)
        return ordered
    return []


def check_provider_readiness(
    settings: Settings,
    provider: str,
    model_id: str,
) -> ProviderReadiness:
    """Evaluate provider/model readiness without ever exposing or logging credentials."""
    norm = (provider or "").strip().lower()
    cleaned_model = (model_id or "").strip()
    if norm not in ALLOWED_LLM_PROVIDERS:
        return ProviderReadiness(
            provider=norm or "unknown",
            model_id=cleaned_model,
            status="Provider unavailable",
            detail="Provider is not in the supported free-only provider list (groq, openrouter).",
        )
    if not is_allowed_provider_model(norm, cleaned_model):
        return ProviderReadiness(
            provider=norm,
            model_id=cleaned_model,
            status="Model not permitted",
            detail="Selected model violates the free-only policy and cannot be executed.",
        )
    has_key = bool(settings.resolve_provider_api_key(norm))  # type: ignore[arg-type]
    if not has_key:
        env_var = "GROQ_API_KEY" if norm == "groq" else "OPENROUTER_API_KEY"
        return ProviderReadiness(
            provider=norm,
            model_id=cleaned_model,
            status="Key missing",
            detail=(
                f"{env_var} is not configured in local .env / environment. "
                "Offline fast paths still work."
            ),
        )
    return ProviderReadiness(
        provider=norm,
        model_id=cleaned_model,
        status="Ready",
        detail="Configured via local environment; fallback is availability-only.",
    )


def sanitized_fallback_order(settings: Settings) -> list[str]:
    """Return sanitized effective provider fallback order."""
    return [str(p) for p in settings.effective_fallback_order()]


def build_request_settings(
    base_settings: Settings,
    *,
    provider: str,
    model_id: str,
) -> Settings:
    """Create request-scoped Settings without mutating `.env` or global cached Settings."""
    norm = (provider or "").strip().lower()
    if norm not in ALLOWED_LLM_PROVIDERS:
        raise ValueError(
            f"Unsupported provider {norm!r}. Allowed: {', '.join(ALLOWED_LLM_PROVIDERS)}."
        )
    cleaned_model = (model_id or "").strip()
    if not is_allowed_provider_model(norm, cleaned_model):
        raise ValueError(
            f"Model {cleaned_model!r} is not permitted under the free-only policy for {norm!r}."
        )
    updates: dict[str, object] = {"llm_provider": norm}
    if norm == "groq":
        updates["groq_model"] = cleaned_model
    else:
        updates["openrouter_model"] = cleaned_model
    return base_settings.model_copy(update=updates)


def validate_uploaded_file(
    filename: str,
    size_bytes: int,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES_DEFAULT,
) -> tuple[bool, str | None]:
    """Validate uploaded filename and size; never trust client path components."""
    raw = (filename or "").strip()
    if not raw:
        return False, "Filename must not be empty."
    # Strip any directory components so arbitrary server paths or traversal are impossible
    safe_name = Path(raw.replace("\\", "/")).name
    if not safe_name or safe_name in (".", ".."):
        return False, "Invalid filename."
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(ALLOWED_UPLOAD_EXTENSIONS)
        return False, f"Unsupported file type '{ext or '(none)'}'. Allowed: {allowed}."
    if size_bytes <= 0:
        return False, "Uploaded file is empty."
    if size_bytes > max_bytes:
        limit_mb = round(max_bytes / (1024 * 1024), 2)
        return False, f"File exceeds the {limit_mb} MB upload size limit."
    return True, None


def list_indexed_documents(
    *,
    settings: Settings | None = None,
    knowledge_db_path: str | Path | None = None,
) -> DocumentInventoryView:
    """Query indexed document inventory via the existing DuckDB store and lookup_documents."""
    cfg = settings or get_settings()
    db_path = Path(knowledge_db_path) if knowledge_db_path is not None else Path(cfg.database_path)
    try:
        with open_knowledge_store(db_path, settings=cfg) as store:
            out = lookup_documents(store, DocumentLookupInput(operation="list"))
    except DatabaseBusyError as exc:
        logger.warning(
            "UI document inventory blocked by DuckDB lock: %s", sanitize_ui_text(str(exc))
        )
        return DocumentInventoryView(
            total_count=0,
            ready_count=0,
            awaiting_embeddings_count=0,
            documents=[],
            error_message=sanitize_ui_text(str(exc)),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("UI document inventory failed: %s", sanitize_ui_text(str(exc)))
        return DocumentInventoryView(
            total_count=0,
            ready_count=0,
            awaiting_embeddings_count=0,
            documents=[],
            error_message="Unable to inspect local knowledge database.",
        )

    rows = [
        DocumentRowView(
            filename=sanitize_ui_text(doc.filename),
            file_type=doc.file_type,
            readiness=doc.ingestion_status,
            chunk_count=doc.chunk_count,
            page_count=doc.page_count,
            sha256_prefix=doc.sha256[:12],
        )
        for doc in out.documents
    ]
    return DocumentInventoryView(
        total_count=out.total_count,
        ready_count=out.ready_count,
        awaiting_embeddings_count=out.awaiting_embeddings_count,
        documents=rows,
    )


def ingest_uploaded_files(
    uploads: Sequence[tuple[str, bytes]],
    *,
    settings: Settings | None = None,
    embedding_backend: str = "bge",
    local_files_only: bool = True,
    knowledge_db_path: str | Path | None = None,
    max_bytes: int = MAX_UPLOAD_BYTES_DEFAULT,
    tokenizer: TokenizerAdapter | None = None,
    embedding_service: EmbeddingService | None = None,
) -> list[UploadIngestionView]:
    """Validate, temporarily materialize, ingest via existing pipeline, and clean up uploads."""
    cfg = settings or get_settings()
    db_path = Path(knowledge_db_path) if knowledge_db_path is not None else Path(cfg.database_path)
    results: list[UploadIngestionView] = []

    valid_items: list[tuple[str, bytes]] = []
    for raw_name, content in uploads:
        safe_name = Path((raw_name or "").replace("\\", "/")).name or "(unnamed)"
        ok, err = validate_uploaded_file(safe_name, len(content), max_bytes=max_bytes)
        if not ok:
            results.append(
                UploadIngestionView(
                    filename=sanitize_ui_text(safe_name),
                    status="failed",
                    chunks=0,
                    embedded_chunks=0,
                    readiness="not_indexed",
                    notes=sanitize_ui_text(err or "Validation failed."),
                )
            )
            continue
        valid_items.append((safe_name, content))

    if not valid_items:
        return results

    tok: TokenizerAdapter
    if tokenizer is not None:
        tok = tokenizer
    elif embedding_backend == "fixture":
        tok = DeterministicTestTokenizer()
    else:
        tok = load_hf_tokenizer(cfg.embedding_model, local_files_only=local_files_only)

    embedder: EmbeddingService = embedding_service or LazyEmbeddingService(
        backend=embedding_backend,
        model_name=cfg.embedding_model,
        embedding_dimension=cfg.embedding_dimension,
        local_files_only=local_files_only,
    )

    try:
        with tempfile.TemporaryDirectory(prefix="researchlens_ui_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            with open_knowledge_store(db_path, settings=cfg) as store:
                for safe_name, content in valid_items:
                    # Isolate each upload in its own subdir so identical filenames never collide
                    slot = tmp_root / uuid.uuid4().hex[:8]
                    slot.mkdir(parents=True, exist_ok=True)
                    dest = slot / safe_name
                    dest.write_bytes(content)

                    ing = ingest_file(
                        store,
                        dest,
                        settings=cfg,
                        tokenizer=tok,
                        generate_embeddings=False,
                    )
                    embedded_count = ing.embeddings_created
                    if ing.status in ("indexed", "awaiting_embeddings", "reindexed"):
                        emb_counts = store.embed_pending_documents(embedder)
                        if ing.document_id and ing.document_id in emb_counts:
                            embedded_count = emb_counts[ing.document_id]
                        refreshed = (
                            store.get_document_by_id(ing.document_id)
                            if ing.document_id is not None
                            else None
                        )
                        readiness = refreshed.ingestion_status if refreshed else ing.readiness
                        status = (
                            "indexed"
                            if readiness == "indexed" and ing.status == "awaiting_embeddings"
                            else ing.status
                        )
                    else:
                        readiness = ing.readiness
                        status = ing.status

                    note_parts = [*ing.warnings, *ing.errors]
                    if ing.duplicate_detected and not note_parts:
                        note_parts.append(
                            "Duplicate content detected via SHA-256; reused existing chunks."
                        )
                    results.append(
                        UploadIngestionView(
                            filename=sanitize_ui_text(safe_name),
                            status=status,
                            chunks=ing.chunks_created or ing.chunks_reused,
                            embedded_chunks=embedded_count,
                            readiness=readiness,
                            notes=sanitize_ui_text("; ".join(note_parts) or "-"),
                        )
                    )
    except DatabaseBusyError as exc:
        logger.warning("UI upload ingestion blocked by DuckDB lock: %s", sanitize_ui_text(str(exc)))
        for safe_name, _ in valid_items:
            if not any(r.filename == safe_name for r in results):
                results.append(
                    UploadIngestionView(
                        filename=sanitize_ui_text(safe_name),
                        status="failed",
                        chunks=0,
                        embedded_chunks=0,
                        readiness="not_indexed",
                        notes=sanitize_ui_text(str(exc)),
                    )
                )
    except Exception as exc:  # noqa: BLE001
        logger.warning("UI upload ingestion failed: %s", sanitize_ui_text(str(exc)))
        for safe_name, _ in valid_items:
            if not any(r.filename == safe_name for r in results):
                results.append(
                    UploadIngestionView(
                        filename=sanitize_ui_text(safe_name),
                        status="failed",
                        chunks=0,
                        embedded_chunks=0,
                        readiness="not_indexed",
                        notes=(
                            "Controlled ingestion failure. Check file format and local BGE cache."
                        ),
                    )
                )

    return results


def _controlled_error_response(
    query: str,
    *,
    message: str,
    provider: str,
    model_id: str,
    error_category: str = "internal_error",
) -> FinalResponse:
    safe_msg = sanitize_ui_text(message)
    return FinalResponse(
        query=query.strip() or "(empty)",
        route=QueryRoute.GENERAL,
        agent="ResearchLensUI",
        agents_used=["ResearchLensUI"],
        rag_used=False,
        retrieved_chunks=[],
        tools_used=[],
        answer=safe_msg,
        status="error",
        execution_metrics=ExecutionMetrics(
            run_id=f"ui-err-{uuid.uuid4().hex[:10]}",
            route=QueryRoute.GENERAL.value,
            detected_purpose="controlled_error",
            provider=provider,
            requested_model=model_id,
            provider_error_category=error_category,
            guardrails_executed=["post:secret_and_path_redaction"],
        ),
    )


def execute_research_query(
    query: str,
    *,
    settings: Settings | None = None,
    provider: str | None = None,
    model_id: str | None = None,
    embedding_backend: str = "bge",
    local_files_only: bool = True,
    knowledge_db_path: str | Path | None = None,
    agno_db_path: str | Path | None = None,
    model_factory: ModelFactory | None = None,
    embedding_service: EmbeddingService | None = None,
    session_id: str | None = None,
    enable_tracing: bool = False,
) -> FinalResponse:
    """Execute one stateless research query through the authoritative production runtime."""
    base_cfg = settings or get_settings()
    chosen_provider: LLMProvider = (provider or base_cfg.llm_provider).strip().lower()  # type: ignore[assignment]
    chosen_model = (model_id or base_cfg.model_for_provider(chosen_provider)).strip()

    try:
        req_settings = build_request_settings(
            base_cfg,
            provider=chosen_provider,
            model_id=chosen_model,
        )
    except ValueError as exc:
        return _controlled_error_response(
            query,
            message=str(exc),
            provider=chosen_provider,
            model_id=chosen_model,
            error_category="policy_violation",
        )

    try:
        with ResearchLensRuntime(
            settings=req_settings,
            knowledge_db_path=knowledge_db_path,
            agno_db_path=agno_db_path,
            embedding_service=embedding_service,
            embedding_backend=embedding_backend,
            local_files_only=local_files_only,
            model_factory=model_factory,
            enable_tracing=enable_tracing,
        ) as runtime:
            return run_query(
                runtime.workflow,
                query,
                session_id=session_id,
            )
    except DatabaseBusyError as exc:
        logger.warning("UI query blocked by DuckDB lock: %s", sanitize_ui_text(str(exc)))
        return _controlled_error_response(
            query,
            message=str(exc),
            provider=chosen_provider,
            model_id=chosen_model,
            error_category="database_busy",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("UI query encountered controlled failure: %s", sanitize_ui_text(str(exc)))
        return _controlled_error_response(
            query,
            message="The request could not be completed due to a controlled runtime error.",
            provider=chosen_provider,
            model_id=chosen_model,
            error_category="internal_error",
        )
