"""Phase 2 tests for structure-aware token chunking and real BGE tokenizer verification."""

from __future__ import annotations

import pytest

from src.config import Settings
from src.rag.chunking import (
    DeterministicTestTokenizer,
    ExtractedUnit,
    chunk_units,
    load_hf_tokenizer,
)

DOC_ID = "a" * 64
FP = "b" * 64


def _make_sentences(count: int, prefix: str = "Observation") -> str:
    return " ".join(
        f"{prefix} {i} measured accuracy {70 + (i % 25)}.5% with lr=1.5e-4 and beta=0.9."
        for i in range(1, count + 1)
    )


def test_small_document_single_chunk_and_exact_offsets() -> None:
    tok = DeterministicTestTokenizer()
    text = "# Intro\n\nAlpha is 0.05 and delta is -12.5%."
    unit = ExtractedUnit(text=text, section="Intro", page_start=None, page_end=None)

    chunks = chunk_units(
        units=[unit],
        document_id=DOC_ID,
        filename="small.md",
        indexing_fingerprint=FP,
        tokenizer=tok,
        chunk_size=350,
        chunk_overlap=50,
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.text == text
    assert chunk.source_start == 0
    assert chunk.source_end == len(text)
    assert text[chunk.source_start : chunk.source_end] == chunk.text
    assert chunk.page_start is None
    assert chunk.page_end is None
    assert chunk.section == "Intro"
    assert chunk.token_count == tok.count_tokens(text)


@pytest.mark.parametrize("chunk_size", [250, 350, 450])
def test_configurable_chunk_sizes_and_overlap_on_large_document(chunk_size: int) -> None:
    tok = DeterministicTestTokenizer()
    overlap = 40
    paragraphs = [_make_sentences(12, prefix=f"Para{p}Obs") for p in range(1, 7)]
    text = "\n\n".join(paragraphs)
    unit = ExtractedUnit(text=text, section="Results", page_start=None, page_end=None)

    chunks = chunk_units(
        units=[unit],
        document_id=DOC_ID,
        filename="large.md",
        indexing_fingerprint=FP,
        tokenizer=tok,
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )

    assert len(chunks) >= 2
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.text.strip()
        assert 1 <= (chunk.token_count or 0) <= chunk_size
        assert text[chunk.source_start : chunk.source_end] == chunk.text

    # Adjacent chunks within the same section overlap without creating duplicates.
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.source_start is not None and prev.source_end is not None
        assert nxt.source_start < prev.source_end
        assert nxt.source_end > prev.source_end
        assert prev.chunk_id != nxt.chunk_id

    # Verify zero source content lost: every unique marker appears in at least one chunk.
    combined = "\n".join(c.text for c in chunks)
    for p in range(1, 7):
        for obs in range(1, 13):
            assert f"Para{p}Obs {obs}" in combined


def test_long_single_sentence_and_long_paragraph_terminate_without_loss() -> None:
    tok = DeterministicTestTokenizer()
    long_sentence = " ".join(f"token{i}" for i in range(120))
    long_para = " ".join(f"Sentence {i} reports value {i}.25." for i in range(60))

    for label, body in [("sentence", long_sentence), ("paragraph", long_para)]:
        chunks = chunk_units(
            units=[ExtractedUnit(text=body, section=label)],
            document_id=DOC_ID,
            filename=f"{label}.txt",
            indexing_fingerprint=FP,
            tokenizer=tok,
            chunk_size=30,
            chunk_overlap=5,
        )
        assert len(chunks) >= 3
        for chunk in chunks:
            assert 1 <= (chunk.token_count or 0) <= 30
            assert body[chunk.source_start : chunk.source_end] == chunk.text

        combined = " ".join(c.text for c in chunks)
        if label == "sentence":
            assert "token0" in combined and "token119" in combined
        else:
            assert "Sentence 0" in combined and "Sentence 59" in combined


def test_section_boundaries_prevent_cross_section_overlap() -> None:
    tok = DeterministicTestTokenizer()
    u1 = ExtractedUnit(text="Section one content about alpha=0.01.", section="One", source_offset=0)
    u2 = ExtractedUnit(text="Section two content about beta=0.02.", section="Two", source_offset=40)

    chunks = chunk_units(
        units=[u1, u2],
        document_id=DOC_ID,
        filename="sections.md",
        indexing_fingerprint=FP,
        tokenizer=tok,
        chunk_size=50,
        chunk_overlap=15,
    )

    assert len(chunks) == 2
    assert chunks[0].section == "One"
    assert "beta=0.02" not in chunks[0].text
    assert chunks[1].section == "Two"
    assert "alpha=0.01" not in chunks[1].text
    assert chunks[1].source_start == 40


def test_pdf_page_metadata_and_txt_line_ranges() -> None:
    tok = DeterministicTestTokenizer()
    pdf_chunks = chunk_units(
        units=[
            ExtractedUnit(text="Page one data.", page_start=1, page_end=1),
            ExtractedUnit(text="Page three data.", page_start=3, page_end=3),
        ],
        document_id=DOC_ID,
        filename="paper.pdf",
        indexing_fingerprint=FP,
        tokenizer=tok,
        chunk_size=50,
        chunk_overlap=10,
    )
    assert [(c.page_start, c.page_end) for c in pdf_chunks] == [(1, 1), (3, 3)]

    txt_body = "Line one.\nLine two.\n\nLine four.\nLine five."
    txt_chunks = chunk_units(
        units=[ExtractedUnit(text=txt_body, track_line_ranges=True)],
        document_id=DOC_ID,
        filename="notes.txt",
        indexing_fingerprint=FP,
        tokenizer=tok,
        chunk_size=50,
        chunk_overlap=10,
    )
    assert len(txt_chunks) == 1
    assert txt_chunks[0].page_start is None
    assert txt_chunks[0].section == "lines 1-5"


def test_deterministic_chunk_ids_and_scientific_symbol_preservation() -> None:
    tok = DeterministicTestTokenizer()
    rich_text = (
        "Equation: L_CE = -(1/N) * sum(y_i * log(p_i)), α=0.05, β=0.99, Δ=+10pp.\n\n"
        "Values: -12.5%, 1.5e-4, 0.885, do not remove negation words.\n\n"
        "```python\ndef metric(a, b):\n    return ((b - a) / a) * 100\n```"
    )
    unit = ExtractedUnit(text=rich_text, section="Math")
    first = chunk_units(
        units=[unit],
        document_id=DOC_ID,
        filename="math.md",
        indexing_fingerprint=FP,
        tokenizer=tok,
        settings=Settings(_env_file=None, chunk_size=350, chunk_overlap=50),
    )
    second = chunk_units(
        units=[unit],
        document_id=DOC_ID,
        filename="math.md",
        indexing_fingerprint=FP,
        tokenizer=tok,
        settings=Settings(_env_file=None, chunk_size=350, chunk_overlap=50),
    )

    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    out = first[0].text
    for token in ("L_CE = -(1/N)", "α=0.05", "β=0.99", "Δ=+10pp", "-12.5%", "1.5e-4", "do not"):
        assert token in out
    assert "    return ((b - a) / a) * 100" in out


def test_real_bge_small_tokenizer_configurations_and_model_limit() -> None:
    """Verify chunking with the real BAAI/bge-small-en-v1.5 tokenizer (no model weights)."""
    tokenizer = load_hf_tokenizer("BAAI/bge-small-en-v1.5")
    assert tokenizer.tokenizer_id == "BAAI/bge-small-en-v1.5"
    assert tokenizer.max_model_tokens == 512
    assert tokenizer.special_token_overhead == 2
    assert tokenizer.max_content_tokens == 510

    # Construct a realistic multi-paragraph technical text exceeding the 512-token input limit.
    paragraphs = [
        (
            f"Section {i} evaluates EXP-SYN-{i:03d} with LR_BASE=1.0e-3, alpha=0.05, "
            f"Delta=+10pp, L_CE = -(1/N) * sum(y_i * log(p_i)), and F1_macro=0.{800 + i}. "
            "The model must not fabricate missing measurements or drop negative values like -3.75."
        )
        for i in range(1, 26)
    ]
    long_doc = "\n\n".join(paragraphs)
    total_tokens = tokenizer.count_tokens(long_doc)
    assert total_tokens > tokenizer.max_model_tokens

    unit = ExtractedUnit(text=long_doc, section="Benchmark")

    for target_size in (250, 350, 450):
        chunks = chunk_units(
            units=[unit],
            document_id=DOC_ID,
            filename="bge_eval.md",
            indexing_fingerprint=f"{FP}-{target_size}",
            tokenizer=tokenizer,
            chunk_size=target_size,
            chunk_overlap=50,
        )
        assert len(chunks) >= 2
        for chunk in chunks:
            assert 1 <= (chunk.token_count or 0) <= target_size
            with_special = tokenizer.count_tokens_with_special(chunk.text)
            assert with_special <= tokenizer.max_model_tokens
            assert long_doc[chunk.source_start : chunk.source_end] == chunk.text
