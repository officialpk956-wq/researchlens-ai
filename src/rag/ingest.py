"""Document loading, conservative normalization, fingerprinting, and transactional ingestion."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from src.config import Settings, get_settings
from src.rag.chunking import (
    CHUNKING_VERSION,
    DeterministicTestTokenizer,
    ExtractedUnit,
    HuggingFaceTokenizerAdapter,
    TokenizerAdapter,
    chunk_units,
    load_hf_tokenizer,
)
from src.rag.store import Store
from src.schemas import DocumentMetadata, IngestionResult

logger = logging.getLogger(__name__)

EXTRACTION_VERSION = "extract-v2.0"
NORMALIZATION_VERSION = "norm-v2.0"

FileType = Literal["pdf", "md", "txt"]
SUPPORTED_EXTENSIONS: dict[str, FileType] = {
    ".pdf": "pdf",
    ".md": "md",
    ".txt": "txt",
}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


class ExtractionError(RuntimeError):
    """Controlled error raised when a document cannot be safely read or extracted."""


@dataclass(frozen=True)
class ExtractedDocument:
    """Normalized structural extraction output prior to chunking."""

    file_type: FileType
    page_count: int | None
    units: list[ExtractedUnit]
    warnings: list[str] = field(default_factory=list)


def compute_sha256(raw_bytes: bytes) -> str:
    """Return the SHA-256 hex digest of raw document bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def compute_document_id(filename: str) -> str:
    """Compute a stable logical document identifier from the logical source filename."""
    return hashlib.sha256(f"doc:v1:{filename}".encode()).hexdigest()


def compute_ingestion_fingerprint(
    *,
    sha256: str,
    chunk_size: int,
    chunk_overlap: int,
    tokenizer_id: str,
) -> str:
    """Compute a deterministic fingerprint covering content hash and chunking configuration.

    Embedding model identity is intentionally excluded so changing only the embedding model
    allows reusing valid extracted chunks while invalidating incompatible embeddings.
    """
    payload = {
        "sha256": sha256,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "extraction_version": EXTRACTION_VERSION,
        "normalization_version": NORMALIZATION_VERSION,
        "chunking_version": CHUNKING_VERSION,
        "tokenizer_id": tokenizer_id,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_text(raw: str) -> str:
    """Conservatively normalize document text while preserving semantics and structure.

    Operations:
    - Normalize CRLF and CR line endings to LF.
    - Remove null characters (``\\x00``).
    - Apply Unicode NFC normalization (preserves Greek symbols, superscripts, equations).
    - Normalize blank lines (collapse 3+ consecutive newlines to 2 outside fenced code blocks).
    - Strip irrelevant leading/trailing blank lines and whitespace at document boundaries.
    """
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = unicodedata.normalize("NFC", text)

    out_lines: list[str] = []
    in_fence = False
    fence_marker = ""
    blank_run = 0

    for line in text.split("\n"):
        fence_match = _FENCE_RE.match(line)
        if not in_fence and fence_match:
            in_fence = True
            fence_marker = fence_match.group(1)
            blank_run = 0
            out_lines.append(line.rstrip())
            continue
        if in_fence:
            out_lines.append(line.rstrip())
            if line.lstrip().startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            continue

        if not line.strip():
            blank_run += 1
            if blank_run <= 1:
                out_lines.append("")
        else:
            blank_run = 0
            out_lines.append(line.rstrip())

    normalized = "\n".join(out_lines).strip("\n")
    return normalized if normalized.strip() else ""


def _extract_pdf(path: Path) -> ExtractedDocument:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(path))
    except (PdfReadError, ValueError, OSError, KeyError) as exc:
        raise ExtractionError(f"Failed to read PDF '{path.name}': {exc}") from exc

    if reader.is_encrypted:
        raise ExtractionError(
            f"PDF '{path.name}' is password-protected/encrypted and cannot be extracted."
        )

    try:
        total_pages = len(reader.pages)
    except Exception as exc:
        raise ExtractionError(f"Corrupted PDF page tree in '{path.name}': {exc}") from exc

    warnings: list[str] = []
    units: list[ExtractedUnit] = []

    for page_num in range(1, total_pages + 1):
        try:
            raw_page = reader.pages[page_num - 1].extract_text() or ""
        except Exception as exc:
            raise ExtractionError(
                f"Failed to extract text from page {page_num} of '{path.name}': {exc}"
            ) from exc

        normalized = normalize_text(raw_page)
        if not normalized:
            warnings.append(f"Page {page_num} of '{path.name}' contained no extractable text.")
            continue

        units.append(
            ExtractedUnit(
                text=normalized,
                section="",
                page_start=page_num,
                page_end=page_num,
                source_offset=0,
            )
        )

    if not units:
        warnings.append(
            f"PDF '{path.name}' has no extractable text across {total_pages} page(s); "
            "it may be empty or scanned (OCR is not enabled in Phase 2)."
        )

    return ExtractedDocument(
        file_type="pdf",
        page_count=total_pages if total_pages > 0 else None,
        units=units,
        warnings=warnings,
    )


def _extract_markdown(path: Path, raw_bytes: bytes) -> ExtractedDocument:
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ExtractionError(
            f"Unsupported encoding in Markdown file '{path.name}' (expected UTF-8): {exc}"
        ) from exc

    normalized = normalize_text(decoded)
    if not normalized:
        return ExtractedDocument(
            file_type="md",
            page_count=None,
            units=[],
            warnings=[f"Markdown document '{path.name}' is empty."],
        )

    # Split into heading-scoped sections while ignoring '#' lines inside fenced code blocks.
    lines = normalized.splitlines(keepends=True)
    sections: list[tuple[int, int, str]] = []
    heading_stack: list[tuple[int, str]] = []
    in_fence = False
    fence_marker = ""

    sec_start = 0
    sec_label = ""
    pos = 0

    for line in lines:
        stripped_line = line.rstrip("\n")
        fence_match = _FENCE_RE.match(stripped_line)
        if not in_fence and fence_match:
            in_fence = True
            fence_marker = fence_match.group(1)
            pos += len(line)
            continue
        if in_fence:
            if stripped_line.lstrip().startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            pos += len(line)
            continue

        heading_match = _HEADING_RE.match(stripped_line)
        if heading_match:
            if pos > sec_start and normalized[sec_start:pos].strip():
                sections.append((sec_start, pos, sec_label))
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            sec_label = " > ".join(item[1] for item in heading_stack)
            sec_start = pos

        pos += len(line)

    if pos > sec_start and normalized[sec_start:pos].strip():
        sections.append((sec_start, pos, sec_label))

    units: list[ExtractedUnit] = []
    for start, end, label in sections:
        # Trim outer blank lines while preserving exact normalized-source start offset.
        s, e = start, end
        while s < e and normalized[s].isspace():
            s += 1
        while e > s and normalized[e - 1].isspace():
            e -= 1
        if e > s:
            units.append(
                ExtractedUnit(
                    text=normalized[s:e],
                    section=label,
                    page_start=None,
                    page_end=None,
                    source_offset=s,
                )
            )

    return ExtractedDocument(file_type="md", page_count=None, units=units)


def _extract_txt(path: Path, raw_bytes: bytes) -> ExtractedDocument:
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ExtractionError(
            f"Unsupported encoding in text file '{path.name}' (expected UTF-8): {exc}"
        ) from exc

    normalized = normalize_text(decoded)
    if not normalized:
        return ExtractedDocument(
            file_type="txt",
            page_count=None,
            units=[],
            warnings=[f"Text document '{path.name}' is empty."],
        )

    return ExtractedDocument(
        file_type="txt",
        page_count=None,
        units=[
            ExtractedUnit(
                text=normalized,
                section="",
                page_start=None,
                page_end=None,
                source_offset=0,
                track_line_ranges=True,
            )
        ],
    )


def extract_document(path: Path) -> ExtractedDocument:
    """Validate file format and extract normalized structural units from PDF, MD, or TXT."""
    if not path.exists() or not path.is_file():
        raise ExtractionError(f"Source file does not exist: '{path}'")

    file_type = SUPPORTED_EXTENSIONS.get(path.suffix.lower())
    if file_type is None:
        raise ExtractionError(
            f"Unsupported file format '{path.suffix}' for '{path.name}'. "
            f"Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if file_type == "pdf":
        return _extract_pdf(path)

    raw_bytes = path.read_bytes()
    if file_type == "md":
        return _extract_markdown(path, raw_bytes)
    return _extract_txt(path, raw_bytes)


def resolve_tokenizer(
    store: Store,
    settings: Settings,
    tokenizer: TokenizerAdapter | None = None,
) -> TokenizerAdapter:
    """Resolve the tokenizer used for chunking without silently substituting word counts."""
    if tokenizer is not None:
        return tokenizer
    if store.model is not None and hasattr(store.model, "tokenizer"):
        return HuggingFaceTokenizerAdapter(
            model_name=store.embedding_model,
            hf_tokenizer=store.model.tokenizer,
        )
    if store.offline:
        return DeterministicTestTokenizer()
    return load_hf_tokenizer(settings.embedding_model)


def ingest_file(
    store: Store,
    path: Path,
    *,
    settings: Settings | None = None,
    tokenizer: TokenizerAdapter | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    generate_embeddings: bool | None = None,
    _before_commit_hook: Callable[[], None] | None = None,
) -> IngestionResult:
    """Ingest a single document into DuckDB with deduplication, reindexing, and rollback safety."""
    cfg = settings or store.settings or get_settings()
    target_chunk_size = cfg.chunk_size if chunk_size is None else chunk_size
    target_chunk_overlap = cfg.chunk_overlap if chunk_overlap is None else chunk_overlap

    file_type = SUPPORTED_EXTENSIONS.get(path.suffix.lower())
    if not path.exists() or not path.is_file():
        return IngestionResult(
            filename=path.name,
            status="failed",
            readiness="not_indexed",
            errors=[f"Source file does not exist: '{path}'"],
        )
    if file_type is None:
        return IngestionResult(
            filename=path.name,
            status="failed",
            readiness="not_indexed",
            errors=[
                f"Unsupported file type '{path.suffix}' for '{path.name}'. "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            ],
        )

    raw_bytes = path.read_bytes()
    sha256 = compute_sha256(raw_bytes)
    document_id = compute_document_id(path.name)
    active_tokenizer = resolve_tokenizer(store, cfg, tokenizer=tokenizer)
    fingerprint = compute_ingestion_fingerprint(
        sha256=sha256,
        chunk_size=target_chunk_size,
        chunk_overlap=target_chunk_overlap,
        tokenizer_id=active_tokenizer.tokenizer_id,
    )

    should_embed = (
        (store.model is not None or store.offline)
        if generate_embeddings is None
        else generate_embeddings
    )

    existing_by_name = store.get_document_by_filename(path.name)
    existing_by_sha = store.get_document_by_sha256(sha256)

    # CASE 5A: New filename whose content matches an already-indexed canonical document.
    if existing_by_name is None and existing_by_sha is not None:
        return IngestionResult(
            document_id=existing_by_sha.document_id,
            filename=path.name,
            status="skipped_duplicate",
            readiness=existing_by_sha.ingestion_status,
            page_count=existing_by_sha.page_count,
            chunks_reused=existing_by_sha.chunk_count,
            embeddings_pending=(
                0 if existing_by_sha.ingestion_status == "indexed" else existing_by_sha.chunk_count
            ),
            duplicate_detected=True,
            warnings=[
                f"Identical content (sha256={sha256[:12]}...) already indexed under canonical "
                f"filename '{existing_by_sha.filename}'; skipped alias '{path.name}'."
            ],
        )

    # CASE 5B: Existing filename modified so its new content matches another canonical document.
    # Transactionally retire the stale document/chunks/embeddings and reuse canonical content.
    if (
        existing_by_name is not None
        and existing_by_sha is not None
        and existing_by_sha.document_id != existing_by_name.document_id
    ):
        try:
            store.delete_document(
                existing_by_name.document_id,
                _before_commit_hook=_before_commit_hook,
            )
        except Exception as exc:
            logger.error("Failed to retire duplicate replacement '%s': %s", path.name, exc)
            return IngestionResult(
                document_id=None,
                filename=path.name,
                status="failed",
                readiness="not_indexed",
                errors=[f"Failed to retire stale duplicate document (rolled back): {exc}"],
            )
        return IngestionResult(
            document_id=existing_by_sha.document_id,
            filename=path.name,
            status="skipped_duplicate",
            readiness=existing_by_sha.ingestion_status,
            page_count=existing_by_sha.page_count,
            chunks_created=0,
            chunks_reused=existing_by_sha.chunk_count,
            embeddings_created=0,
            embeddings_pending=(
                0 if existing_by_sha.ingestion_status == "indexed" else existing_by_sha.chunk_count
            ),
            duplicate_detected=True,
            reindex_reason="retired_duplicate_replacement",
            warnings=[
                f"Modified file '{path.name}' now matches canonical document "
                f"'{existing_by_sha.filename}' (sha256={sha256[:12]}...); retired stale records "
                f"for '{path.name}' and reused canonical content."
            ],
        )

    # CASE 1 & CASE 6: Same logical source, identical content, identical chunking fingerprint.
    if (
        existing_by_name is not None
        and existing_by_name.sha256 == sha256
        and existing_by_name.ingestion_fingerprint == fingerprint
    ):
        compat = store.count_compatible_embeddings(document_id)
        total_emb = store.count_all_embeddings(document_id)
        existing_chunks_count = existing_by_name.chunk_count

        if should_embed:
            if (
                compat == existing_chunks_count
                and total_emb == compat
                and existing_by_name.ingestion_status == "indexed"
            ):
                return IngestionResult(
                    document_id=document_id,
                    filename=path.name,
                    status="skipped_duplicate",
                    readiness="indexed",
                    page_count=existing_by_name.page_count,
                    chunks_reused=existing_chunks_count,
                    duplicate_detected=True,
                )

            # Reuse valid persisted chunks and refresh/invalidate embeddings for new model.
            stored_chunks = store.get_chunks(document_id)
            vectors = store.encode([c.text for c in stored_chunks])
            reason = "embedding_model_changed" if total_emb > 0 else "embeddings_generated"
            created = store.replace_document_embeddings(
                document_id,
                vectors,
                invalidate_others=True,
                _before_commit_hook=_before_commit_hook,
            )
            return IngestionResult(
                document_id=document_id,
                filename=path.name,
                status="reindexed",
                readiness="indexed",
                page_count=existing_by_name.page_count,
                chunks_created=0,
                chunks_reused=len(stored_chunks),
                embeddings_created=created,
                embeddings_pending=0,
                reindex_reason=reason,
            )

        # Ingestion-only mode without embeddings: invalidate any incompatible old embeddings.
        if total_emb > compat:
            store.invalidate_incompatible_embeddings(document_id=document_id)
            return IngestionResult(
                document_id=document_id,
                filename=path.name,
                status="reindexed",
                readiness="awaiting_embeddings",
                page_count=existing_by_name.page_count,
                chunks_created=0,
                chunks_reused=existing_chunks_count,
                embeddings_created=0,
                embeddings_pending=existing_chunks_count,
                reindex_reason="embedding_model_changed",
            )

        return IngestionResult(
            document_id=document_id,
            filename=path.name,
            status="skipped_duplicate",
            readiness=existing_by_name.ingestion_status,
            page_count=existing_by_name.page_count,
            chunks_reused=existing_chunks_count,
            embeddings_pending=(
                0 if existing_by_name.ingestion_status == "indexed" else existing_chunks_count
            ),
            duplicate_detected=True,
        )

    # CASE 2, CASE 3, CASE 4, or brand-new document.
    reindex_reason: str | None = None
    if existing_by_name is not None:
        reindex_reason = (
            "content_changed" if existing_by_name.sha256 != sha256 else "ingestion_config_changed"
        )

    try:
        extracted = extract_document(path)
    except ExtractionError as exc:
        logger.warning("Extraction failed for %s: %s", path.name, exc)
        return IngestionResult(
            document_id=None,
            filename=path.name,
            status="failed",
            readiness="not_indexed",
            errors=[str(exc)],
        )

    if not extracted.units:
        logger.info("No extractable content in %s", path.name)
        return IngestionResult(
            document_id=None,
            filename=path.name,
            status="empty",
            readiness="not_indexed",
            page_count=extracted.page_count,
            warnings=extracted.warnings,
        )

    chunks = chunk_units(
        units=extracted.units,
        document_id=document_id,
        filename=path.name,
        indexing_fingerprint=fingerprint,
        tokenizer=active_tokenizer,
        settings=cfg,
        chunk_size=target_chunk_size,
        chunk_overlap=target_chunk_overlap,
    )
    if not chunks:
        return IngestionResult(
            document_id=None,
            filename=path.name,
            status="empty",
            readiness="not_indexed",
            page_count=extracted.page_count,
            warnings=[*extracted.warnings, f"Chunking produced zero chunks for '{path.name}'."],
        )

    vectors: list[list[float]] | None = None
    if should_embed:
        vectors = store.encode([c.text for c in chunks])

    metadata = DocumentMetadata(
        document_id=document_id,
        filename=path.name,
        file_type=extracted.file_type,
        page_count=extracted.page_count,
        chunk_count=len(chunks),
        sha256=sha256,
        ingestion_fingerprint=fingerprint,
        ingestion_status="indexed" if vectors is not None else "awaiting_embeddings",
    )

    try:
        store.upsert_document(
            metadata,
            chunks,
            embeddings=vectors,
            _before_commit_hook=_before_commit_hook,
        )
    except Exception as exc:
        logger.error("Transactional persistence failed for %s: %s", path.name, exc)
        return IngestionResult(
            document_id=None,
            filename=path.name,
            status="failed",
            readiness="not_indexed",
            page_count=extracted.page_count,
            warnings=extracted.warnings,
            errors=[f"Database persistence failed (rolled back): {exc}"],
        )

    readiness = "indexed" if vectors is not None else "awaiting_embeddings"
    op_status = "reindexed" if reindex_reason is not None else readiness
    return IngestionResult(
        document_id=document_id,
        filename=path.name,
        status=op_status,
        readiness=readiness,
        page_count=extracted.page_count,
        chunks_created=len(chunks),
        chunks_reused=0,
        embeddings_created=len(vectors) if vectors is not None else 0,
        embeddings_pending=0 if vectors is not None else len(chunks),
        duplicate_detected=False,
        reindex_reason=reindex_reason,
        warnings=extracted.warnings,
    )


def ingest(
    store: Store,
    folder: Path,
    *,
    settings: Settings | None = None,
    tokenizer: TokenizerAdapter | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    generate_embeddings: bool | None = None,
) -> list[IngestionResult]:
    """Ingest all supported documents (``.pdf``, ``.md``, ``.txt``) in ``folder``."""
    results: list[IngestionResult] = []
    with store.fts_batch():
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            results.append(
                ingest_file(
                    store,
                    path,
                    settings=settings,
                    tokenizer=tokenizer,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    generate_embeddings=generate_embeddings,
                )
            )
    return results
