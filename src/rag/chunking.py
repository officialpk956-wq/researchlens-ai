"""Structure-aware, token-counted document chunking for ResearchLens.

Splitting hierarchy (within each document section or PDF page):
1. Section / page boundaries (overlap never crosses unrelated sections or PDF pages).
2. Block / paragraph boundaries (preserving fenced code blocks and Markdown tables).
3. Sentence boundaries (preserving decimals, scientific notation, and abbreviations).
4. Token-level fallback using exact tokenizer character offset spans.

All character offsets (``source_start``, ``source_end``) refer to the conservatively
normalized text of the source document (or normalized page text for page-scoped PDFs).
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from src.config import Settings, get_settings
from src.schemas import DocumentChunk

CHUNKING_VERSION = "chunk-v2.0"

# Abbreviations that should not trigger sentence splits when followed by whitespace.
_ABBREV_RE = re.compile(
    r"(?:\b(?:e\.g|i\.e|vs|etc|fig|eq|dr|mr|mrs|ms|prof|no|al|sec|ch|vol|pp|approx)\.$)",
    re.IGNORECASE,
)
_SENTENCE_BREAK_RE = re.compile(r"([.!?]+)(?=\s+)")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_DETERMINISTIC_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


class TokenizerAdapter(Protocol):
    """Minimal tokenizer contract required by the chunker."""

    @property
    def tokenizer_id(self) -> str: ...

    @property
    def max_model_tokens(self) -> int: ...

    @property
    def special_token_overhead(self) -> int: ...

    @property
    def max_content_tokens(self) -> int: ...

    def count_tokens(self, text: str) -> int: ...

    def count_tokens_with_special(self, text: str) -> int: ...

    def token_spans(self, text: str) -> list[tuple[int, int]]: ...


class DeterministicTestTokenizer:
    """Deterministic offline tokenizer fixture for unit tests and offline plumbing checks.

    Never used silently in production; production ingestion must load the real model tokenizer.
    """

    def __init__(
        self,
        tokenizer_id: str = "deterministic-test-tokenizer-v1",
        max_model_tokens: int = 512,
        special_token_overhead: int = 2,
    ) -> None:
        self._tokenizer_id = tokenizer_id
        self._max_model_tokens = max_model_tokens
        self._special_token_overhead = special_token_overhead

    @property
    def tokenizer_id(self) -> str:
        return self._tokenizer_id

    @property
    def max_model_tokens(self) -> int:
        return self._max_model_tokens

    @property
    def special_token_overhead(self) -> int:
        return self._special_token_overhead

    @property
    def max_content_tokens(self) -> int:
        return self._max_model_tokens - self._special_token_overhead

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for m in _DETERMINISTIC_TOKEN_RE.finditer(text)]

    def count_tokens(self, text: str) -> int:
        return len(self.token_spans(text))

    def count_tokens_with_special(self, text: str) -> int:
        return self.count_tokens(text) + self._special_token_overhead


class HuggingFaceTokenizerAdapter:
    """Adapter around a Hugging Face fast tokenizer (loads tokenizer files only, no weights)."""

    def __init__(
        self,
        model_name: str,
        hf_tokenizer: object | None = None,
        *,
        local_files_only: bool = False,
    ) -> None:
        if hf_tokenizer is None:
            from transformers import AutoTokenizer

            hf_tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                use_fast=True,
                local_files_only=local_files_only,
            )
        self._tokenizer = hf_tokenizer
        self._tokenizer_id = model_name
        raw_max = getattr(self._tokenizer, "model_max_length", 512)
        # Guard against sentinel huge lengths (e.g., 10**30) in some HF configs.
        self._max_model_tokens = (
            int(raw_max) if isinstance(raw_max, int) and raw_max < 100_000 else 512
        )
        self._special_token_overhead = int(self._tokenizer.num_special_tokens_to_add(pair=False))

    @property
    def tokenizer_id(self) -> str:
        return self._tokenizer_id

    @property
    def max_model_tokens(self) -> int:
        return self._max_model_tokens

    @property
    def special_token_overhead(self) -> int:
        return self._special_token_overhead

    @property
    def max_content_tokens(self) -> int:
        return max(1, self._max_model_tokens - self._special_token_overhead)

    def _encode_raw(
        self, text: str, *, add_special_tokens: bool, offsets: bool
    ) -> dict[str, object]:
        # Suppress HF length warnings during measurement; caller enforces max_content_tokens.
        return self._tokenizer(
            text,
            add_special_tokens=add_special_tokens,
            return_offsets_mapping=offsets,
            truncation=False,
            verbose=False,
        )

    def count_tokens(self, text: str) -> int:
        if not text.strip():
            return 0
        encoded = self._encode_raw(text, add_special_tokens=False, offsets=False)
        return len(encoded["input_ids"])

    def count_tokens_with_special(self, text: str) -> int:
        if not text.strip():
            return self._special_token_overhead
        encoded = self._encode_raw(text, add_special_tokens=True, offsets=False)
        return len(encoded["input_ids"])

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        if not text.strip():
            return []
        encoded = self._encode_raw(text, add_special_tokens=False, offsets=True)
        raw_offsets = encoded["offset_mapping"]
        return [(int(s), int(e)) for s, e in raw_offsets if int(e) > int(s)]


def _env_offline_enabled() -> bool:
    return os.getenv("HF_HUB_OFFLINE", "").strip() == "1" or (
        os.getenv("TRANSFORMERS_OFFLINE", "").strip() == "1"
    )


@lru_cache(maxsize=8)
def _load_hf_tokenizer_cached(
    model_name: str, local_files_only: bool
) -> HuggingFaceTokenizerAdapter:
    return HuggingFaceTokenizerAdapter(model_name=model_name, local_files_only=local_files_only)


def load_hf_tokenizer(
    model_name: str, *, local_files_only: bool | None = None
) -> HuggingFaceTokenizerAdapter:
    """Load and cache the Hugging Face tokenizer for ``model_name`` (no model weights)."""
    offline_flag = _env_offline_enabled() if local_files_only is None else local_files_only
    return _load_hf_tokenizer_cached(model_name, offline_flag)


@dataclass(frozen=True)
class ExtractedUnit:
    """A normalized section or PDF page ready for structure-aware chunking."""

    text: str
    section: str = ""
    page_start: int | None = None
    page_end: int | None = None
    source_offset: int = 0
    track_line_ranges: bool = False


def compute_content_hash(text: str) -> str:
    """Return the SHA-256 hex digest of UTF-8 chunk text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_chunk_id(
    *,
    document_id: str,
    chunk_index: int,
    page_start: int | None,
    page_end: int | None,
    source_start: int,
    source_end: int,
    indexing_fingerprint: str,
    content_hash: str,
) -> str:
    """Compute a deterministic, collision-resistant chunk identifier without Python hash()."""
    payload = "|".join(
        [
            document_id,
            str(chunk_index),
            "" if page_start is None else str(page_start),
            "" if page_end is None else str(page_end),
            str(source_start),
            str(source_end),
            indexing_fingerprint,
            content_hash,
        ]
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{document_id[:16]}:{chunk_index}:{digest[:16]}"


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Trim leading/trailing whitespace from ``text[start:end]`` and return updated span."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if end > start else None


def _split_blocks_with_spans(text: str) -> list[tuple[int, int, str]]:
    """Split normalized section text into atomic blocks with exact character spans.

    Returns tuples of ``(start, end, kind)`` where ``kind`` is ``'code'``, ``'table'``,
    or ``'prose'``.
    """
    blocks: list[tuple[int, int, str]] = []
    lines = text.splitlines(keepends=True)
    n = len(lines)
    idx = 0
    pos = 0

    while idx < n:
        line = lines[idx]
        if not line.strip():
            pos += len(line)
            idx += 1
            continue

        # 1. Fenced code block
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            fence_marker = fence_match.group(1)
            block_start = pos
            pos += len(line)
            idx += 1
            while idx < n:
                cur = lines[idx]
                pos += len(cur)
                idx += 1
                if cur.lstrip().startswith(fence_marker):
                    break
            trimmed = _trim_span(text, block_start, pos)
            if trimmed:
                blocks.append((trimmed[0], trimmed[1], "code"))
            continue

        # 2. Markdown table block
        if _TABLE_LINE_RE.match(line):
            block_start = pos
            while idx < n and _TABLE_LINE_RE.match(lines[idx]):
                pos += len(lines[idx])
                idx += 1
            trimmed = _trim_span(text, block_start, pos)
            if trimmed:
                blocks.append((trimmed[0], trimmed[1], "table"))
            continue

        # 3. Prose paragraph (until blank line, code fence, or table)
        block_start = pos
        while idx < n:
            cur = lines[idx]
            if not cur.strip() or _FENCE_RE.match(cur) or _TABLE_LINE_RE.match(cur):
                break
            pos += len(cur)
            idx += 1
        trimmed = _trim_span(text, block_start, pos)
        if trimmed:
            blocks.append((trimmed[0], trimmed[1], "prose"))

    return blocks


def _split_lines_with_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split an oversized code block or table into individual non-empty line spans."""
    spans: list[tuple[int, int]] = []
    pos = start
    for line in text[start:end].splitlines(keepends=True):
        trimmed = _trim_span(text, pos, pos + len(line))
        if trimmed:
            spans.append(trimmed)
        pos += len(line)
    return spans


def _split_sentences_with_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split a prose paragraph into sentence spans while preserving decimals and abbreviations."""
    segment = text[start:end]
    spans: list[tuple[int, int]] = []
    cur_start = 0

    for match in _SENTENCE_BREAK_RE.finditer(segment):
        punct_start = match.start()
        punct_end = match.end()

        # Preserve decimal numbers / scientific notation (e.g., 0.85, 1.5e-4) and ellipsis.
        if (
            segment[punct_start:punct_end] == "."
            and punct_start > 0
            and punct_end < len(segment)
            and segment[punct_start - 1].isdigit()
            and segment[punct_end].isdigit()
        ):
            continue

        prefix = segment[cur_start:punct_end]
        if _ABBREV_RE.search(prefix):
            continue

        trimmed = _trim_span(text, start + cur_start, start + punct_end)
        if trimmed:
            spans.append(trimmed)
        cur_start = punct_end

    if cur_start < len(segment):
        trimmed = _trim_span(text, start + cur_start, end)
        if trimmed:
            spans.append(trimmed)

    return spans or [(start, end)]


def _split_tokens_with_spans(
    text: str,
    start: int,
    end: int,
    tokenizer: TokenizerAdapter,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int]]:
    """Token-level fallback splitting a single oversized unit with exact character offsets."""
    segment = text[start:end]
    tok_spans = tokenizer.token_spans(segment)
    if not tok_spans:
        trimmed = _trim_span(text, start, end)
        return [trimmed] if trimmed else []

    if len(tok_spans) <= chunk_size:
        trimmed = _trim_span(text, start, end)
        return [trimmed] if trimmed else []

    stride = max(1, chunk_size - chunk_overlap)
    windows: list[tuple[int, int]] = []
    tok_idx = 0
    total = len(tok_spans)

    while tok_idx < total:
        tok_end = min(tok_idx + chunk_size, total)
        char_start = start + tok_spans[tok_idx][0]
        char_end = start + tok_spans[tok_end - 1][1]
        trimmed = _trim_span(text, char_start, char_end)
        if trimmed and (not windows or trimmed != windows[-1]):
            windows.append(trimmed)
        if tok_end >= total:
            break
        tok_idx += stride

    return windows


def _decompose_unit_to_atomic_spans(
    text: str,
    tokenizer: TokenizerAdapter,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int, str]]:
    """Decompose section text into ordered ``(start, end, kind)`` spans <= ``chunk_size``."""
    atomic: list[tuple[int, int, str]] = []

    for block_start, block_end, kind in _split_blocks_with_spans(text):
        block_text = text[block_start:block_end]
        if tokenizer.count_tokens(block_text) <= chunk_size:
            atomic.append((block_start, block_end, kind))
            continue

        # Level 3: sentence split for prose, line split for oversized code/table blocks.
        if kind == "prose":
            sub_spans = _split_sentences_with_spans(text, block_start, block_end)
        else:
            sub_spans = _split_lines_with_spans(text, block_start, block_end)

        for sub_start, sub_end in sub_spans:
            sub_text = text[sub_start:sub_end]
            if tokenizer.count_tokens(sub_text) <= chunk_size:
                atomic.append((sub_start, sub_end, kind))
            else:
                # Level 4: token-level fallback.
                for tok_start, tok_end in _split_tokens_with_spans(
                    text, sub_start, sub_end, tokenizer, chunk_size, chunk_overlap
                ):
                    atomic.append((tok_start, tok_end, kind))

    return atomic


def _trailing_prose_overlap_start(
    text: str,
    prev_span: tuple[int, int, str],
    next_end: int,
    tokenizer: TokenizerAdapter,
    chunk_size: int,
    chunk_overlap: int,
) -> int | None:
    """Return a sentence-aligned overlap start inside an oversized preceding prose block."""
    prev_start, prev_end, kind = prev_span
    if kind != "prose" or chunk_overlap <= 0:
        return None
    sentences = _split_sentences_with_spans(text, prev_start, prev_end)
    if len(sentences) <= 1:
        return None

    chosen_start: int | None = None
    for idx in range(len(sentences) - 1, 0, -1):
        cand_start = sentences[idx][0]
        overlap_tokens = tokenizer.count_tokens(text[cand_start:prev_end])
        with_next_tokens = tokenizer.count_tokens(text[cand_start:next_end])
        if overlap_tokens <= chunk_overlap and with_next_tokens <= chunk_size:
            chosen_start = cand_start
        else:
            break
    return chosen_start


def _pack_spans_with_overlap(
    text: str,
    spans: list[tuple[int, int, str]],
    tokenizer: TokenizerAdapter,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int]]:
    """Greedily pack atomic spans into chunks with overlap and strict forward progress."""
    if not spans:
        return []

    packed: list[tuple[int, int]] = []
    n = len(spans)
    i = 0
    carry_start: int | None = None

    while i < n:
        chunk_start = spans[i][0] if carry_start is None else carry_start
        # Always include at least spans[i]; verify carry_start still fits with spans[i].
        if tokenizer.count_tokens(text[chunk_start : spans[i][1]]) > chunk_size:
            chunk_start = spans[i][0]

        j = i + 1
        while j < n:
            candidate = text[chunk_start : spans[j][1]]
            if tokenizer.count_tokens(candidate) <= chunk_size:
                j += 1
            else:
                break

        chunk_span = _trim_span(text, chunk_start, spans[j - 1][1])
        if chunk_span and (not packed or chunk_span != packed[-1]):
            packed.append(chunk_span)

        if j >= n:
            break

        # Compute overlap rewind strictly within this section while guaranteeing progress.
        next_i = j
        carry_start = None
        if chunk_overlap > 0:
            candidate_k = j - 1
            while candidate_k > i:
                overlap_slice = text[spans[candidate_k][0] : spans[j - 1][1]]
                overlap_tokens = tokenizer.count_tokens(overlap_slice)
                with_next = text[spans[candidate_k][0] : spans[j][1]]
                if (
                    overlap_tokens <= chunk_overlap
                    and tokenizer.count_tokens(with_next) <= chunk_size
                ):
                    next_i = candidate_k
                    candidate_k -= 1
                else:
                    break

            # If the immediately preceding prose block exceeded chunk_overlap, carry trailing
            # sentences from it into the next chunk while keeping paragraph packing intact.
            if next_i == j:
                carry_start = _trailing_prose_overlap_start(
                    text,
                    spans[j - 1],
                    spans[j][1],
                    tokenizer,
                    chunk_size,
                    chunk_overlap,
                )

        # Strict progress guarantee: next_i must advance beyond i and never re-emit <= j-1.
        i = max(next_i, i + 1)

    return packed


def _line_range_label(text: str, start: int, end: int) -> str:
    """Compute a 1-indexed line-range label for a character span in normalized text."""
    start_line = text.count("\n", 0, start) + 1
    end_line = text.count("\n", 0, max(start, end - 1)) + 1
    return f"lines {start_line}-{end_line}"


def chunk_units(
    *,
    units: list[ExtractedUnit],
    document_id: str,
    filename: str,
    indexing_fingerprint: str,
    tokenizer: TokenizerAdapter,
    settings: Settings | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[DocumentChunk]:
    """Convert extracted document units into deterministic, validated ``DocumentChunk`` objects.

    Reads default ``chunk_size`` and ``chunk_overlap`` from centralized ``Settings`` when not
    explicitly overridden. Caps effective chunk size to ``tokenizer.max_content_tokens`` so
    encoding with special tokens never exceeds the embedding model's input limit.
    """
    cfg = settings or get_settings()
    target_size = cfg.chunk_size if chunk_size is None else chunk_size
    target_overlap = cfg.chunk_overlap if chunk_overlap is None else chunk_overlap

    if target_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {target_size}")
    if target_overlap < 0 or target_overlap >= target_size:
        raise ValueError(
            f"chunk_overlap ({target_overlap}) must satisfy "
            f"0 <= chunk_overlap < chunk_size ({target_size})"
        )

    effective_size = min(target_size, tokenizer.max_content_tokens)
    effective_overlap = min(target_overlap, effective_size - 1) if effective_size > 1 else 0

    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for unit in units:
        if not unit.text.strip():
            continue

        atomic_spans = _decompose_unit_to_atomic_spans(
            unit.text,
            tokenizer=tokenizer,
            chunk_size=effective_size,
            chunk_overlap=effective_overlap,
        )
        packed_spans = _pack_spans_with_overlap(
            unit.text,
            atomic_spans,
            tokenizer=tokenizer,
            chunk_size=effective_size,
            chunk_overlap=effective_overlap,
        )

        for local_start, local_end in packed_spans:
            chunk_text = unit.text[local_start:local_end]
            if not chunk_text.strip():
                continue

            token_count = tokenizer.count_tokens(chunk_text)
            if token_count <= 0:
                continue

            source_start = unit.source_offset + local_start
            source_end = unit.source_offset + local_end
            section = unit.section
            if not section and unit.track_line_ranges:
                section = _line_range_label(unit.text, local_start, local_end)

            content_hash = compute_content_hash(chunk_text)
            chunk_id = compute_chunk_id(
                document_id=document_id,
                chunk_index=chunk_index,
                page_start=unit.page_start,
                page_end=unit.page_end,
                source_start=source_start,
                source_end=source_end,
                indexing_fingerprint=indexing_fingerprint,
                content_hash=content_hash,
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    filename=filename,
                    chunk_index=chunk_index,
                    text=chunk_text,
                    page_start=unit.page_start,
                    page_end=unit.page_end,
                    section=section,
                    token_count=token_count,
                    source_start=source_start,
                    source_end=source_end,
                    content_hash=content_hash,
                    indexing_fingerprint=indexing_fingerprint,
                )
            )
            chunk_index += 1

    return chunks
