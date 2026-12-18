"""Deterministic document metadata and inventory lookup tool over DuckDB.

Guarantees:
- Fixed parameterized SQL queries only (no LLM-generated SQL).
- Never invokes an LLM, generates embeddings, or runs vector search.
- Never returns raw document chunk text when metadata is requested.
- Clearly distinguishes total stored documents from retrieval-ready (``indexed``)
  and unembedded (``awaiting_embeddings``) documents.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel

from src.rag.store import Store
from src.schemas import DocumentLookupInput, DocumentLookupOutput, DocumentMetadata


def _filter_documents(
    docs: list[DocumentMetadata],
    request: DocumentLookupInput,
) -> list[DocumentMetadata]:
    filtered = (
        docs if request.include_unready else [d for d in docs if d.ingestion_status == "indexed"]
    )
    if request.document_id is not None:
        target_id = request.document_id.strip()
        filtered = [d for d in filtered if d.document_id == target_id]
    if request.filename_filter is not None:
        needle = request.filename_filter.strip()
        if needle:
            exact = [d for d in filtered if d.filename == needle]
            filtered = (
                exact if exact else [d for d in filtered if needle.lower() in d.filename.lower()]
            )
    return filtered


def lookup_documents(store: Store, request: DocumentLookupInput) -> DocumentLookupOutput:
    """Execute a structured metadata lookup against the DuckDB ``documents`` table."""
    req = DocumentLookupInput.model_validate(request)
    all_docs = store.list_documents()
    total_count = len(all_docs)
    ready_count = sum(1 for d in all_docs if d.ingestion_status == "indexed")
    awaiting_count = sum(1 for d in all_docs if d.ingestion_status == "awaiting_embeddings")

    matched = _filter_documents(all_docs, req)
    matched_names = [d.filename for d in matched]

    if req.operation == "count":
        return DocumentLookupOutput(
            success=True,
            operation="count",
            count=len(matched),
            total_count=total_count,
            ready_count=ready_count,
            awaiting_embeddings_count=awaiting_count,
            filenames=[],
            documents=[],
        )

    if req.operation == "list":
        return DocumentLookupOutput(
            success=True,
            operation="list",
            count=len(matched),
            total_count=total_count,
            ready_count=ready_count,
            awaiting_embeddings_count=awaiting_count,
            filenames=matched_names,
            documents=matched,
        )

    if req.operation == "exists":
        if not req.document_id and not req.filename_filter:
            return DocumentLookupOutput(
                success=False,
                operation="exists",
                count=0,
                total_count=total_count,
                ready_count=ready_count,
                awaiting_embeddings_count=awaiting_count,
                exists=False,
                error_code="MISSING_SELECTOR",
                error_message="operation='exists' requires document_id or filename_filter.",
            )
        found = len(matched) > 0
        return DocumentLookupOutput(
            success=True,
            operation="exists",
            count=len(matched),
            total_count=total_count,
            ready_count=ready_count,
            awaiting_embeddings_count=awaiting_count,
            exists=found,
            filenames=matched_names,
            documents=matched,
        )

    # operation == "details"
    if not req.document_id and not req.filename_filter:
        return DocumentLookupOutput(
            success=False,
            operation="details",
            count=0,
            total_count=total_count,
            ready_count=ready_count,
            awaiting_embeddings_count=awaiting_count,
            error_code="MISSING_SELECTOR",
            error_message="operation='details' requires document_id or filename_filter.",
        )
    if not matched:
        return DocumentLookupOutput(
            success=False,
            operation="details",
            count=0,
            total_count=total_count,
            ready_count=ready_count,
            awaiting_embeddings_count=awaiting_count,
            exists=False,
            error_code="DOCUMENT_NOT_FOUND",
            error_message="No matching document found in the knowledge base.",
        )
    return DocumentLookupOutput(
        success=True,
        operation="details",
        count=len(matched),
        total_count=total_count,
        ready_count=ready_count,
        awaiting_embeddings_count=awaiting_count,
        exists=True,
        filenames=matched_names,
        documents=matched,
    )


def make_doc_lookup_tool(store: Store) -> Callable[..., dict[str, object]]:
    """Bind ``store`` in a closure to expose a safe Agno tool for General Agent registration."""

    def document_lookup(
        operation: LookupOperationArg = "list",
        document_id: str | None = None,
        filename_filter: str | None = None,
        include_unready: bool = True,
    ) -> dict[str, object]:
        """Inspect indexed document metadata and inventory without running semantic search.

        Args:
            operation: One of 'list', 'count', 'details', or 'exists'.
            document_id: Optional exact document_id selector.
            filename_filter: Optional filename or substring filter.
            include_unready: Whether to include documents awaiting embeddings.

        Returns:
            JSON-serializable dictionary matching DocumentLookupOutput.
        """
        try:
            req = DocumentLookupInput(
                operation=operation,
                document_id=document_id,
                filename_filter=filename_filter,
                include_unready=include_unready,
            )
        except Exception as exc:
            return DocumentLookupOutput(
                success=False,
                operation="list",
                count=0,
                error_code="INVALID_INPUT",
                error_message=str(exc),
            ).model_dump(mode="json")
        return lookup_documents(store, req).model_dump(mode="json")

    return document_lookup


LookupOperationArg = Literal["list", "count", "details", "exists"]


# ---------------------------------------------------------------------------
# Backward-compatible legacy Phase 0/1 adapters (preserved for offline_test.py
# and legacy GeneralAgent until Phase 5 migrates them).
# ---------------------------------------------------------------------------


class Lookup(BaseModel):
    operation: Literal["list", "count"]


class Inventory(BaseModel):
    count: int
    filenames: list[str]


def lookup(db, request: Lookup) -> Inventory:
    rows = db.execute("SELECT filename FROM documents ORDER BY filename").fetchall()
    names = [row[0] for row in rows]
    return Inventory(count=len(names), filenames=names if request.operation == "list" else [])
