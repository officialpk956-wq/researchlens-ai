"""Exact semantic vector retrieval over DuckDB with strict scope and model isolation."""

from __future__ import annotations

import hashlib
import time

from src.config import Settings, get_settings
from src.rag.embeddings import EmbeddingService
from src.rag.store import Store
from src.schemas import RetrievalRequest, RetrievalResult, RetrievedChunk


def _normalized_passage_hash(text: str) -> str:
    """Hash normalized whitespace text to suppress duplicate identical passages."""
    collapsed = " ".join(text.split())
    return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


def select_distinct_chunks(
    candidates: list[RetrievedChunk],
    final_top_k: int,
) -> list[RetrievedChunk]:
    """Select top ``final_top_k`` distinct chunks without duplicate chunk IDs or identical text."""
    selected: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()

    for chunk in candidates:
        if chunk.chunk_id in seen_ids:
            continue
        text_hash = _normalized_passage_hash(chunk.text)
        if text_hash in seen_hashes:
            continue
        seen_ids.add(chunk.chunk_id)
        seen_hashes.add(text_hash)
        selected.append(chunk)
        if len(selected) >= final_top_k:
            break

    return selected


def retrieve(
    store: Store,
    request: RetrievalRequest,
    embedding_service: EmbeddingService,
) -> RetrievalResult:
    """Execute exact cosine vector retrieval with document-scope and backend isolation.

    Separates raw retrieval from LLM evidence sufficiency: no arbitrary similarity threshold
    is applied to suppress results.
    """
    validated_req = RetrievalRequest.model_validate(request)
    identity = embedding_service.get_model_identity()
    warnings: list[str] = []

    if identity.embedding_dimension != store.embedding_dimension:
        return RetrievalResult(
            query=validated_req.query,
            status="error",
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            warnings=[
                f"Embedding dimension mismatch: backend={identity.embedding_dimension}, "
                f"store={store.embedding_dimension}."
            ],
        )

    all_docs = store.list_documents()
    if not all_docs:
        return RetrievalResult(
            query=validated_req.query,
            status="empty_knowledge_base",
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            warnings=["Knowledge base contains no indexed documents."],
        )

    resolved_ids, scope_warnings = store.resolve_document_ids(
        document_ids=validated_req.document_ids,
        filenames=validated_req.filenames,
    )
    warnings.extend(scope_warnings)

    # Explicit empty scope (e.g. document_ids=[]) or all-unknown scope must never broaden.
    if resolved_ids is not None and len(resolved_ids) == 0:
        warnings.append("Empty or unresolved document scope; retrieval was not broadened.")
        return RetrievalResult(
            query=validated_req.query,
            status="empty_scope",
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            resolved_document_ids=[],
            warnings=warnings,
        )

    ready_count = store.count_ready_chunks(
        embedding_model=identity.storage_model_id,
        embedding_dimension=identity.embedding_dimension,
        document_ids=resolved_ids,
    )
    if ready_count == 0:
        total_any_embeddings = store.count_all_embeddings()
        if total_any_embeddings > 0:
            warnings.append(
                f"No compatible indexed embeddings found for model "
                f"'{identity.storage_model_id}' (dim={identity.embedding_dimension}) in the "
                "requested scope; incompatible or fixture embeddings were excluded."
            )
        else:
            warnings.append(
                "Documents exist in the requested scope but none are indexed with embeddings."
            )
        return RetrievalResult(
            query=validated_req.query,
            status="no_compatible_embeddings",
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            resolved_document_ids=resolved_ids,
            warnings=warnings,
        )

    t_emb_start = time.perf_counter()
    try:
        query_vector = embedding_service.encode_query(validated_req.query)
    except ValueError as exc:
        return RetrievalResult(
            query=validated_req.query,
            status="invalid_query",
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            resolved_document_ids=resolved_ids,
            warnings=[*warnings, str(exc)],
        )
    embedding_latency_ms = (time.perf_counter() - t_emb_start) * 1000.0

    t_search_start = time.perf_counter()
    candidates = store.vector_search(
        query_vector,
        embedding_model=identity.storage_model_id,
        embedding_dimension=identity.embedding_dimension,
        candidate_top_k=validated_req.candidate_top_k,
        document_ids=resolved_ids,
    )
    retrieval_latency_ms = (time.perf_counter() - t_search_start) * 1000.0

    if not candidates:
        return RetrievalResult(
            query=validated_req.query,
            status="no_candidates",
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            resolved_document_ids=resolved_ids,
            embedding_latency_ms=round(embedding_latency_ms, 3),
            retrieval_latency_ms=round(retrieval_latency_ms, 3),
            warnings=[*warnings, "Exact vector search returned zero candidates."],
        )

    selected = select_distinct_chunks(candidates, final_top_k=validated_req.final_top_k)
    return RetrievalResult(
        query=validated_req.query,
        status="ok",
        embedding_model=identity.storage_model_id,
        is_fixture_backend=identity.is_fixture,
        resolved_document_ids=resolved_ids,
        candidates=candidates,
        selected_chunks=selected,
        candidate_count=len(candidates),
        selected_count=len(selected),
        embedding_latency_ms=round(embedding_latency_ms, 3),
        retrieval_latency_ms=round(retrieval_latency_ms, 3),
        warnings=warnings,
    )


def retrieve_from_settings(
    store: Store,
    query: str,
    embedding_service: EmbeddingService,
    *,
    document_ids: list[str] | None = None,
    filenames: list[str] | None = None,
    settings: Settings | None = None,
) -> RetrievalResult:
    """Convenience wrapper building ``RetrievalRequest`` from centralized ``Settings``."""
    cfg = settings or store.settings or get_settings()
    req = RetrievalRequest(
        query=query,
        document_ids=document_ids,
        filenames=filenames,
        candidate_top_k=cfg.vector_top_k,
        final_top_k=cfg.final_top_k,
    )
    return retrieve(store, req, embedding_service)
