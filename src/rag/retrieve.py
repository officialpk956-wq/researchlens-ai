"""Scoped exact vector, DuckDB FTS BM25, and Reciprocal Rank Fusion retrieval over DuckDB."""

from __future__ import annotations

import hashlib
import time
from typing import Literal

from src.config import Settings, get_settings
from src.rag.embeddings import EmbeddingService
from src.rag.store import FTSUnavailableError, Store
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


def fuse_candidates_rrf(
    vector_candidates: list[RetrievedChunk],
    bm25_candidates: list[RetrievedChunk],
    *,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Fuse ranked vector and BM25 candidates via 1-based Reciprocal Rank Fusion.

    Formula:
        ``RRF(d) = sum_{r in available_rankings} 1.0 / (rrf_k + rank_r(d))``

    Deduplicates by stable ``chunk_id`` within and across both rankings, preserves original
    ``vector_score``, ``bm25_score``, 1-based ``vector_rank``, 1-based ``bm25_rank``, and
    ``fusion_score``, and breaks ties deterministically by ``(-fusion_score, chunk_id)``.
    """
    if rrf_k <= 0:
        raise ValueError(f"rrf_k must be positive, got {rrf_k}")

    base_chunks: dict[str, RetrievedChunk] = {}
    vec_info: dict[str, tuple[int, float]] = {}
    bm25_info: dict[str, tuple[int, float]] = {}

    vec_pos = 0
    for item in vector_candidates:
        if item.chunk_id in vec_info:
            continue
        vec_pos += 1
        base_chunks[item.chunk_id] = item
        v_score = item.vector_score if item.vector_score is not None else item.score
        vec_info[item.chunk_id] = (vec_pos, float(v_score))

    bm25_pos = 0
    for item in bm25_candidates:
        if item.chunk_id in bm25_info:
            continue
        bm25_pos += 1
        base_chunks.setdefault(item.chunk_id, item)
        b_score = item.bm25_score if item.bm25_score is not None else item.score
        bm25_info[item.chunk_id] = (bm25_pos, float(b_score))

    fused: list[RetrievedChunk] = []
    for cid, template in base_chunks.items():
        v_entry = vec_info.get(cid)
        b_entry = bm25_info.get(cid)
        rrf_score = 0.0
        if v_entry is not None:
            rrf_score += 1.0 / (rrf_k + v_entry[0])
        if b_entry is not None:
            rrf_score += 1.0 / (rrf_k + b_entry[0])

        fused.append(
            template.model_copy(
                update={
                    "score": rrf_score,
                    "score_type": "rrf",
                    "vector_rank": v_entry[0] if v_entry is not None else None,
                    "vector_score": v_entry[1] if v_entry is not None else None,
                    "bm25_rank": b_entry[0] if b_entry is not None else None,
                    "bm25_score": b_entry[1] if b_entry is not None else None,
                    "fusion_score": rrf_score,
                }
            )
        )

    fused.sort(key=lambda c: (-round(c.score, 12), c.chunk_id))
    return fused


def retrieve(
    store: Store,
    request: RetrievalRequest,
    embedding_service: EmbeddingService,
) -> RetrievalResult:
    """Execute scoped vector, BM25, or hybrid RRF retrieval over DuckDB.

    Separates candidate ranking from downstream evidence sufficiency: no arbitrary score
    threshold is applied to cosine, BM25, or RRF scores.
    """
    validated_req = RetrievalRequest.model_validate(request)
    req_mode = validated_req.retrieval_mode
    vec_top_k = validated_req.candidate_top_k
    kw_top_k = (
        validated_req.candidate_top_k
        if validated_req.keyword_top_k is None
        else validated_req.keyword_top_k
    )
    identity = embedding_service.get_model_identity()
    warnings: list[str] = []

    if (
        req_mode in ("vector", "hybrid")
        and identity.embedding_dimension != store.embedding_dimension
    ):
        return RetrievalResult(
            query=validated_req.query,
            status="error",
            retrieval_mode=req_mode,
            requested_retrieval_mode=req_mode,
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
            retrieval_mode=req_mode,
            requested_retrieval_mode=req_mode,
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
            retrieval_mode=req_mode,
            requested_retrieval_mode=req_mode,
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            resolved_document_ids=[],
            warnings=warnings,
        )

    # ---- PURE BM25 LEXICAL RETRIEVAL (zero query embedding calls) ----
    if req_mode == "bm25":
        indexed_count = store.count_indexed_chunks(document_ids=resolved_ids)
        if indexed_count == 0:
            warnings.append(
                "Documents exist in the requested scope but none are retrieval-ready "
                "(status='indexed')."
            )
            return RetrievalResult(
                query=validated_req.query,
                status="no_compatible_embeddings",
                retrieval_mode="bm25",
                requested_retrieval_mode="bm25",
                embedding_model=identity.storage_model_id,
                is_fixture_backend=identity.is_fixture,
                resolved_document_ids=resolved_ids,
                keyword_candidate_top_k=kw_top_k,
                warnings=warnings,
            )

        t_bm25_start = time.perf_counter()
        try:
            kw_candidates = store.bm25_search(
                validated_req.query,
                keyword_top_k=kw_top_k,
                document_ids=resolved_ids,
            )
        except FTSUnavailableError as exc:
            return RetrievalResult(
                query=validated_req.query,
                status="error",
                retrieval_mode="bm25",
                requested_retrieval_mode="bm25",
                embedding_model=identity.storage_model_id,
                is_fixture_backend=identity.is_fixture,
                resolved_document_ids=resolved_ids,
                keyword_candidate_top_k=kw_top_k,
                warnings=[*warnings, str(exc)],
            )
        retrieval_latency_ms = (time.perf_counter() - t_bm25_start) * 1000.0

        if not kw_candidates:
            return RetrievalResult(
                query=validated_req.query,
                status="no_candidates",
                retrieval_mode="bm25",
                requested_retrieval_mode="bm25",
                embedding_model=identity.storage_model_id,
                is_fixture_backend=identity.is_fixture,
                resolved_document_ids=resolved_ids,
                keyword_candidate_top_k=kw_top_k,
                keyword_candidate_count=0,
                embedding_latency_ms=0.0,
                retrieval_latency_ms=round(retrieval_latency_ms, 3),
                warnings=[*warnings, "DuckDB FTS BM25 search returned zero matching candidates."],
            )

        selected = select_distinct_chunks(kw_candidates, final_top_k=validated_req.final_top_k)
        return RetrievalResult(
            query=validated_req.query,
            status="ok",
            retrieval_mode="bm25",
            requested_retrieval_mode="bm25",
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            resolved_document_ids=resolved_ids,
            keyword_candidate_top_k=kw_top_k,
            keyword_candidate_count=len(kw_candidates),
            candidates=kw_candidates,
            selected_chunks=selected,
            candidate_count=len(kw_candidates),
            selected_count=len(selected),
            embedding_latency_ms=0.0,
            retrieval_latency_ms=round(retrieval_latency_ms, 3),
            warnings=warnings,
        )

    # ---- VECTOR OR HYBRID RRF RETRIEVAL ----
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
            retrieval_mode=req_mode,
            requested_retrieval_mode=req_mode,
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
            retrieval_mode=req_mode,
            requested_retrieval_mode=req_mode,
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            resolved_document_ids=resolved_ids,
            warnings=[*warnings, str(exc)],
        )
    embedding_latency_ms = (time.perf_counter() - t_emb_start) * 1000.0

    t_search_start = time.perf_counter()
    vec_candidates = store.vector_search(
        query_vector,
        embedding_model=identity.storage_model_id,
        embedding_dimension=identity.embedding_dimension,
        candidate_top_k=vec_top_k,
        document_ids=resolved_ids,
    )

    if req_mode == "vector":
        retrieval_latency_ms = (time.perf_counter() - t_search_start) * 1000.0
        if not vec_candidates:
            return RetrievalResult(
                query=validated_req.query,
                status="no_candidates",
                retrieval_mode="vector",
                requested_retrieval_mode="vector",
                embedding_model=identity.storage_model_id,
                is_fixture_backend=identity.is_fixture,
                resolved_document_ids=resolved_ids,
                vector_candidate_top_k=vec_top_k,
                vector_candidate_count=0,
                embedding_latency_ms=round(embedding_latency_ms, 3),
                retrieval_latency_ms=round(retrieval_latency_ms, 3),
                warnings=[*warnings, "Exact vector search returned zero candidates."],
            )

        selected = select_distinct_chunks(vec_candidates, final_top_k=validated_req.final_top_k)
        return RetrievalResult(
            query=validated_req.query,
            status="ok",
            retrieval_mode="vector",
            requested_retrieval_mode="vector",
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            resolved_document_ids=resolved_ids,
            vector_candidate_top_k=vec_top_k,
            vector_candidate_count=len(vec_candidates),
            candidates=vec_candidates,
            selected_chunks=selected,
            candidate_count=len(vec_candidates),
            selected_count=len(selected),
            embedding_latency_ms=round(embedding_latency_ms, 3),
            retrieval_latency_ms=round(retrieval_latency_ms, 3),
            warnings=warnings,
        )

    # ---- HYBRID RRF (vector + BM25) ----
    try:
        kw_candidates = store.bm25_search(
            validated_req.query,
            keyword_top_k=kw_top_k,
            document_ids=resolved_ids,
        )
    except FTSUnavailableError as exc:
        retrieval_latency_ms = (time.perf_counter() - t_search_start) * 1000.0
        if not validated_req.allow_degraded_fallback:
            return RetrievalResult(
                query=validated_req.query,
                status="error",
                retrieval_mode="hybrid",
                requested_retrieval_mode="hybrid",
                embedding_model=identity.storage_model_id,
                is_fixture_backend=identity.is_fixture,
                resolved_document_ids=resolved_ids,
                vector_candidate_top_k=vec_top_k,
                keyword_candidate_top_k=kw_top_k,
                rrf_k=validated_req.rrf_k,
                vector_candidate_count=len(vec_candidates),
                embedding_latency_ms=round(embedding_latency_ms, 3),
                retrieval_latency_ms=round(retrieval_latency_ms, 3),
                warnings=[*warnings, str(exc)],
            )

        warnings.append(
            f"Controlled fallback from 'hybrid' to 'vector' because DuckDB FTS was unavailable: "
            f"{exc}"
        )
        selected = select_distinct_chunks(vec_candidates, final_top_k=validated_req.final_top_k)
        return RetrievalResult(
            query=validated_req.query,
            status="ok" if vec_candidates else "no_candidates",
            retrieval_mode="vector",
            requested_retrieval_mode="hybrid",
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            resolved_document_ids=resolved_ids,
            vector_candidate_top_k=vec_top_k,
            keyword_candidate_top_k=kw_top_k,
            rrf_k=validated_req.rrf_k,
            vector_candidate_count=len(vec_candidates),
            keyword_candidate_count=0,
            candidates=vec_candidates,
            selected_chunks=selected,
            candidate_count=len(vec_candidates),
            selected_count=len(selected),
            embedding_latency_ms=round(embedding_latency_ms, 3),
            retrieval_latency_ms=round(retrieval_latency_ms, 3),
            warnings=warnings,
        )

    fused_candidates = fuse_candidates_rrf(
        vec_candidates,
        kw_candidates,
        rrf_k=validated_req.rrf_k,
    )
    retrieval_latency_ms = (time.perf_counter() - t_search_start) * 1000.0

    if not fused_candidates:
        return RetrievalResult(
            query=validated_req.query,
            status="no_candidates",
            retrieval_mode="hybrid",
            requested_retrieval_mode="hybrid",
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            resolved_document_ids=resolved_ids,
            vector_candidate_top_k=vec_top_k,
            keyword_candidate_top_k=kw_top_k,
            rrf_k=validated_req.rrf_k,
            vector_candidate_count=len(vec_candidates),
            keyword_candidate_count=len(kw_candidates),
            embedding_latency_ms=round(embedding_latency_ms, 3),
            retrieval_latency_ms=round(retrieval_latency_ms, 3),
            warnings=[*warnings, "Hybrid vector + BM25 search returned zero candidates."],
        )

    selected = select_distinct_chunks(fused_candidates, final_top_k=validated_req.final_top_k)
    return RetrievalResult(
        query=validated_req.query,
        status="ok",
        retrieval_mode="hybrid",
        requested_retrieval_mode="hybrid",
        embedding_model=identity.storage_model_id,
        is_fixture_backend=identity.is_fixture,
        resolved_document_ids=resolved_ids,
        vector_candidate_top_k=vec_top_k,
        keyword_candidate_top_k=kw_top_k,
        rrf_k=validated_req.rrf_k,
        vector_candidate_count=len(vec_candidates),
        keyword_candidate_count=len(kw_candidates),
        candidates=fused_candidates,
        selected_chunks=selected,
        candidate_count=len(fused_candidates),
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
    retrieval_mode: Literal["vector", "bm25", "hybrid"] | None = None,
    settings: Settings | None = None,
) -> RetrievalResult:
    """Convenience wrapper building ``RetrievalRequest`` from centralized ``Settings``."""
    cfg = settings or store.settings or get_settings()
    mode = cfg.retrieval_mode if retrieval_mode is None else retrieval_mode
    req = RetrievalRequest(
        query=query,
        retrieval_mode=mode,
        document_ids=document_ids,
        filenames=filenames,
        candidate_top_k=cfg.vector_top_k,
        keyword_top_k=cfg.keyword_top_k,
        final_top_k=cfg.final_top_k,
        rrf_k=cfg.rrf_k,
    )
    return retrieve(store, req, embedding_service)
