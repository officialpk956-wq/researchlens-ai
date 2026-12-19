"""Structured search_documents tool adapter over Phase 3 exact vector retrieval.

Security & scope invariants:
- Thin adapter over ``src.rag.retrieve.retrieve`` (zero duplicated SQL or embedding logic).
- Application-controlled ``allowed_document_ids`` ALWAYS takes precedence over model-supplied
  ``document_ids`` / ``filenames`` via strict intersection.
- Unauthorized document IDs are excluded with explicit warnings and NEVER retrieved.
- Empty or disjoint scopes return ``status='empty_scope'`` and NEVER broaden to the full KB.
- Prepared for exclusive registration with the Research Agent in Phase 5.
"""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import RetrievalMode, Settings, get_settings
from src.rag.embeddings import EmbeddingService
from src.rag.retrieve import retrieve
from src.rag.store import Store
from src.schemas import RetrievalRequest, RetrievalResult


class SearchDocumentsInput(BaseModel):
    """Model-facing validated input for the search_documents tool."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    document_ids: list[str] | None = None
    filenames: list[str] | None = None
    top_k: int | None = Field(default=None, gt=0)

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty or whitespace-only")
        return cleaned


def _enforce_application_scope(
    store: Store,
    *,
    allowed_document_ids: list[str] | None,
    requested_document_ids: list[str] | None,
    requested_filenames: list[str] | None,
) -> tuple[list[str] | None, list[str]]:
    """Intersect model-requested scope with application-permitted ``allowed_document_ids``."""
    warnings: list[str] = []

    if allowed_document_ids is None:
        return store.resolve_document_ids(
            document_ids=requested_document_ids,
            filenames=requested_filenames,
        )

    # Deduplicate application-allowed IDs while preserving order.
    permitted_list: list[str] = []
    permitted_set: set[str] = set()
    for doc_id in allowed_document_ids:
        cleaned = doc_id.strip()
        if cleaned and cleaned not in permitted_set:
            permitted_set.add(cleaned)
            permitted_list.append(cleaned)

    if not permitted_list:
        warnings.append("Application policy permits zero documents; retrieval blocked.")
        return [], warnings

    # If the model did not narrow scope, use the application-permitted list directly.
    if requested_document_ids is None and requested_filenames is None:
        resolved_allowed, allow_warnings = store.resolve_document_ids(document_ids=permitted_list)
        return resolved_allowed, [*warnings, *allow_warnings]

    # Resolve model request first, then strictly intersect with permitted_set.
    req_resolved, req_warnings = store.resolve_document_ids(
        document_ids=requested_document_ids,
        filenames=requested_filenames,
    )
    warnings.extend(req_warnings)

    if req_resolved is None:
        return permitted_list, warnings

    excluded = [doc_id for doc_id in req_resolved if doc_id not in permitted_set]
    if excluded:
        warnings.append(
            f"Excluded unauthorized document_id(s) outside permitted scope: {excluded}."
        )
    intersected = [doc_id for doc_id in req_resolved if doc_id in permitted_set]
    return intersected, warnings


def search_documents(
    store: Store,
    embedding_service: EmbeddingService,
    request: SearchDocumentsInput,
    *,
    allowed_document_ids: list[str] | None = None,
    max_top_k: int | None = None,
    candidate_top_k: int | None = None,
    keyword_top_k: int | None = None,
    retrieval_mode: RetrievalMode | None = None,
    rrf_k: int | None = None,
    allow_degraded_fallback: bool = False,
    settings: Settings | None = None,
) -> RetrievalResult:
    """Execute scoped document search enforcing application permissions and top-k limits."""
    cfg = settings or store.settings or get_settings()
    identity = embedding_service.get_model_identity()
    eff_mode = cfg.retrieval_mode if retrieval_mode is None else retrieval_mode
    eff_rrf_k = cfg.rrf_k if rrf_k is None else rrf_k

    eff_max_k = cfg.final_top_k if max_top_k is None else max_top_k
    if eff_max_k <= 0:
        raise ValueError(f"max_top_k must be positive, got {eff_max_k}")

    eff_final_k = eff_max_k if request.top_k is None else request.top_k
    if eff_final_k <= 0 or eff_final_k > eff_max_k:
        return RetrievalResult(
            query=request.query,
            status="error",
            retrieval_mode=eff_mode,
            requested_retrieval_mode=eff_mode,
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            warnings=[
                f"Requested top_k ({eff_final_k}) exceeds configured maximum limit ({eff_max_k})."
            ],
        )

    eff_cand_k = max(eff_final_k, cfg.vector_top_k if candidate_top_k is None else candidate_top_k)
    eff_kw_k = max(eff_final_k, cfg.keyword_top_k if keyword_top_k is None else keyword_top_k)

    # Check empty KB before scope resolution for an accurate status.
    if not store.list_documents():
        return RetrievalResult(
            query=request.query,
            status="empty_knowledge_base",
            retrieval_mode=eff_mode,
            requested_retrieval_mode=eff_mode,
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            warnings=["Knowledge base contains no indexed documents."],
        )

    effective_ids, scope_warnings = _enforce_application_scope(
        store,
        allowed_document_ids=allowed_document_ids,
        requested_document_ids=request.document_ids,
        requested_filenames=request.filenames,
    )

    if effective_ids is not None and len(effective_ids) == 0:
        return RetrievalResult(
            query=request.query,
            status="empty_scope",
            retrieval_mode=eff_mode,
            requested_retrieval_mode=eff_mode,
            embedding_model=identity.storage_model_id,
            is_fixture_backend=identity.is_fixture,
            resolved_document_ids=[],
            warnings=[
                *scope_warnings,
                "Effective document scope is empty; retrieval was not broadened.",
            ],
        )

    retrieval_req = RetrievalRequest(
        query=request.query,
        retrieval_mode=eff_mode,
        document_ids=effective_ids,
        candidate_top_k=eff_cand_k,
        keyword_top_k=eff_kw_k,
        final_top_k=eff_final_k,
        rrf_k=eff_rrf_k,
        allow_degraded_fallback=allow_degraded_fallback,
    )
    result = retrieve(store, retrieval_req, embedding_service)
    if scope_warnings:
        result = result.model_copy(update={"warnings": [*scope_warnings, *result.warnings]})
    return result


def make_search_documents_tool(
    store: Store,
    embedding_service: EmbeddingService,
    *,
    allowed_document_ids: list[str] | None = None,
    max_top_k: int | None = None,
    candidate_top_k: int | None = None,
    settings: Settings | None = None,
) -> Callable[..., dict[str, object]]:
    """Bind store, embedding service, and scope policy for Research Agent registration.

    The LLM never receives or controls DuckDB connections, file paths, embedding models,
    credentials, or application-enforced document scope limits.
    """

    def search_documents_tool(
        query: str,
        document_ids: list[str] | None = None,
        filenames: list[str] | None = None,
        top_k: int | None = None,
    ) -> dict[str, object]:
        """Search indexed documents using exact semantic cosine similarity.

        Args:
            query: Natural-language search query.
            document_ids: Optional list of document IDs to narrow search within permitted scope.
            filenames: Optional list of filenames to narrow search within permitted scope.
            top_k: Optional number of passages to return (up to configured maximum).

        Returns:
            JSON-serializable dictionary matching RetrievalResult.
        """
        identity = embedding_service.get_model_identity()
        try:
            req = SearchDocumentsInput(
                query=query,
                document_ids=document_ids,
                filenames=filenames,
                top_k=top_k,
            )
        except Exception as exc:
            return RetrievalResult(
                query=query.strip() if isinstance(query, str) else "",
                status="invalid_query",
                embedding_model=identity.storage_model_id,
                is_fixture_backend=identity.is_fixture,
                warnings=[str(exc)],
            ).model_dump(mode="json")

        return search_documents(
            store,
            embedding_service,
            req,
            allowed_document_ids=allowed_document_ids,
            max_top_k=max_top_k,
            candidate_top_k=candidate_top_k,
            settings=settings,
        ).model_dump(mode="json")

    return search_documents_tool
