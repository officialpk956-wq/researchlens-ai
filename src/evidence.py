"""Deterministic citation validation, numerical provenance verification, and response assembly.

Validation boundaries (explicitly documented):
- Deterministic validation verifies:
  1. Citation existence in the current request's RetrievalResult and live DuckDB chunks table.
  2. Authorized document scope (allowed_document_ids).
  3. Verbatim quotation presence in trusted stored chunk text.
  4. Trusted source context recovery (recovering the surrounding clause/sentence/table row
     from stored chunk text so short quotes like '95%' cannot strip context).
  5. Exact numerical boundary and unit support (no substring false positives or silent unit
     conversions).
  6. Metric identity (accuracy vs precision vs recall vs f1 vs loss vs latency vs throughput
     vs sample_count vs learning_rate, etc.) and qualifier/role consistency (train/val/test,
     baseline/proposed, before/after, min/max, mean/median, absolute/relative).
- Deterministic validation does NOT claim to establish the full semantic truth of arbitrary
  free-text paraphrases; complex multi-metric constructions (e.g. 'respectively') are returned
  as ambiguous rather than guessed.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from src.rag.store import Store
from src.schemas import (
    CandidateCitation,
    EvidenceValidationResult,
    ExecutionMetrics,
    ExtractedFact,
    FinalResponse,
    GroundedCalculationResult,
    QueryRoute,
    RetrievalResult,
    RetrievedChunk,
    ToolName,
    ValidatedCitation,
)

DEFAULT_MAX_DISPLAY_CHARS = 240

# Boundary-aware numeric pattern: sign, scientific notation, thousands separators, decimals,
# followed by optional unit token (%, percentage points, pp, ms, s, samples, etc.).
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?<!\d[.,])"
    r"(?P<num>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"(?![A-Za-z0-9_]|[.,]\d)"
    r"(?:\s+(?:(?:training|train|test|testing|validation|val|held-out|total)\s+)?"
    r"(?P<unit>percentage\s+points|percent|pp|ms|milliseconds|seconds|sec|s|samples|records|epochs)\b|"
    r"(?P<pct>%))?",
    re.IGNORECASE,
)

_UNIT_ALIASES: dict[str, str] = {
    "": "",
    "%": "%",
    "percent": "%",
    "percentage": "%",
    "percentage points": "percentage points",
    "pp": "percentage points",
    "ms": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
    "s": "s",
    "sec": "s",
    "second": "s",
    "seconds": "s",
    "sample": "samples",
    "samples": "samples",
    "record": "records",
    "records": "records",
    "epoch": "epochs",
    "epochs": "epochs",
}

# Explicit canonical metric identity registry.
# Distinct metrics are NEVER treated as interchangeable.
METRIC_IDENTITY_ALIASES: dict[str, tuple[str, ...]] = {
    "accuracy": ("accuracy", "accuracies", "acc"),
    "precision": ("precision", "prec"),
    "recall": ("recall", "sensitivity"),
    "f1": (
        "f1-score",
        "f1 score",
        "f1_score",
        "macro f1",
        "micro f1",
        "weighted f1",
        "f1",
    ),
    "loss": ("cross-entropy loss", "loss", "mse", "mae", "rmse"),
    "latency": ("inference time", "response time", "latency", "runtime"),
    "throughput": ("throughput", "qps", "rps"),
    "sample_count": (
        "sample count",
        "sample_count",
        "dataset size",
        "samples",
        "sample",
        "records",
    ),
    "learning_rate": ("learning rate", "learning_rate", "lr"),
    "ece": ("expected calibration error", "ece"),
    "batch_size": ("batch size", "batch_size"),
    "warmup": ("warmup",),
}

# Mutually exclusive qualifier/role groups: canonical_label -> alias tokens.
QUALIFIER_GROUPS: tuple[dict[str, tuple[str, ...]], ...] = (
    {
        "train": ("train", "training"),
        "validation": ("val", "validation", "dev"),
        "test": ("test", "testing", "held-out", "heldout"),
    },
    {
        "baseline": ("baseline",),
        "proposed": ("proposed",),
    },
    {
        "before": ("before", "initial"),
        "after": ("after", "final"),
    },
    {
        "min": ("min", "minimum"),
        "max": ("max", "maximum"),
        "mean": ("mean", "average", "avg"),
        "median": ("median",),
    },
    {
        "absolute": ("absolute",),
        "relative": ("relative",),
    },
)

_GENERIC_NAME_STOPWORDS: set[str] = {
    "a",
    "an",
    "the",
    "of",
    "in",
    "on",
    "for",
    "to",
    "by",
    "with",
    "model",
    "classifier",
    "metric",
    "value",
    "score",
    "rate",
    "set",
    "split",
    "first",
    "second",
    "base",
    "prop",
    "target",
    "result",
}


def normalize_unit(unit: str) -> str:
    """Normalize common unit spellings into canonical form."""
    cleaned = " ".join(unit.strip().lower().split())
    return _UNIT_ALIASES.get(cleaned, cleaned)


def _parse_decimal(value: float | int | str) -> Decimal | None:
    if isinstance(value, bool):
        return None
    cleaned = str(value).strip().replace(",", "")
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None
    return dec if dec.is_finite() else None


def _normalize_phrase_text(text: str) -> str:
    """Normalize underscores/punctuation to spaces for phrase matching while keeping hyphens."""
    return " ".join(re.sub(r"[_/]+", " ", text.lower()).split())


def extract_metric_identities(text: str) -> set[str]:
    """Identify canonical metric identities present in ``text``."""
    norm = _normalize_phrase_text(text)
    found: set[str] = set()
    for canonical, aliases in METRIC_IDENTITY_ALIASES.items():
        for alias in aliases:
            alias_norm = _normalize_phrase_text(alias)
            pattern = rf"(?<![a-z0-9]){re.escape(alias_norm)}(?![a-z0-9])"
            if re.search(pattern, norm):
                found.add(canonical)
                break
    return found


def extract_qualifiers(text: str) -> list[set[str]]:
    """Return one set of matched canonical qualifiers per mutually exclusive group."""
    norm = _normalize_phrase_text(text)
    results: list[set[str]] = []
    for group in QUALIFIER_GROUPS:
        matched: set[str] = set()
        for canonical, aliases in group.items():
            for alias in aliases:
                pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
                if re.search(pattern, norm):
                    matched.add(canonical)
                    break
        results.append(matched)
    return results


def _build_display_excerpt(
    full_text: str,
    quote: str,
    max_chars: int = DEFAULT_MAX_DISPLAY_CHARS,
) -> str:
    """Create a readable excerpt preserving the cited quote and explicitly marking truncation."""
    collapsed_full = " ".join(full_text.split())
    if len(collapsed_full) <= max_chars:
        return collapsed_full

    collapsed_quote = " ".join(quote.split())
    idx = collapsed_full.find(collapsed_quote)
    if idx == -1:
        return collapsed_full[: max(1, max_chars - 16)].rstrip() + "... [truncated]"

    if len(collapsed_quote) >= max_chars - 16:
        return collapsed_quote[: max(1, max_chars - 16)].rstrip() + "... [truncated]"

    spare = max_chars - len(collapsed_quote) - 16
    start = max(0, idx - spare // 2)
    end = min(len(collapsed_full), idx + len(collapsed_quote) + (spare - (idx - start)))
    excerpt = collapsed_full[start:end].strip()
    prefix = "... " if start > 0 else ""
    suffix = "... [truncated]" if end < len(collapsed_full) else ""
    return f"{prefix}{excerpt}{suffix}"


def _extract_numeric_mentions(text: str) -> list[tuple[Decimal, str, str]]:
    """Extract ``(decimal_value, canonical_unit, raw_match)`` tuples from text."""
    mentions: list[tuple[Decimal, str, str]] = []
    for match in _NUMERIC_TOKEN_RE.finditer(text):
        dec = _parse_decimal(match.group("num"))
        if dec is None:
            continue
        raw_unit = match.group("unit") or match.group("pct") or ""
        mentions.append((dec, normalize_unit(raw_unit), match.group(0)))
    return mentions


def _split_clauses_with_spans(text: str) -> list[tuple[int, int, str]]:
    """Split trusted text into sentence/line/table-row clauses preserving exact character spans."""
    spans: list[tuple[int, int, str]] = []
    sep_re = re.compile(r"(?<=[.!?])\s+|\r?\n+|;\s*")
    start = 0
    for match in sep_re.finditer(text):
        seg = text[start : match.start()]
        stripped = seg.strip()
        if stripped:
            lead = len(seg) - len(seg.lstrip())
            c_start = start + lead
            spans.append((c_start, c_start + len(stripped), stripped))
        start = match.end()
    tail = text[start:]
    stripped_tail = tail.strip()
    if stripped_tail:
        lead = len(tail) - len(tail.lstrip())
        c_start = start + lead
        spans.append((c_start, c_start + len(stripped_tail), stripped_tail))
    return spans


def _split_compound_numeric_subclauses(clause: str) -> list[str]:
    """Split compound numeric sentences into local subclauses when every part has a number.

    Handles 'and', comma lists (including Oxford comma ', and'), and comparative conjunctions
    ('compared with/to', 'versus', 'vs', 'while', 'whereas'). Intentionally does NOT split
    'respectively' constructions so they are flagged as ambiguous rather than guessed.
    """
    if re.search(r"\brespectively\b", clause, re.IGNORECASE):
        return [clause]
    parts = [
        p.strip()
        for p in re.split(
            r"(?:,\s+\band\b\s+|\s+\band\b\s+|,\s+"
            r"|\s+\bcompared\s+(?:with|to)\b\s+|\s+\bversus\b\s+"
            r"|\s+\bvs\.?\b\s+|\s+\bwhile\b\s+|\s+\bwhereas\b\s+)",
            clause,
            flags=re.IGNORECASE,
        )
        if p.strip()
    ]
    if len(parts) >= 2 and all(_extract_numeric_mentions(p) for p in parts):
        return parts
    return [clause]


def _recover_trusted_clauses(full_text: str, quote: str) -> list[list[str]]:
    """For every verbatim occurrence of ``quote`` in ``full_text``, recover its trusted clauses."""
    clause_spans = _split_clauses_with_spans(full_text)
    if not clause_spans:
        return []

    occurrences: list[list[str]] = []
    search_start = 0
    while True:
        idx = full_text.find(quote, search_start)
        if idx == -1:
            break
        q_end = idx + len(quote)
        covering = [
            c_text for c_start, c_end, c_text in clause_spans if c_start < q_end and c_end > idx
        ]
        if covering:
            occurrences.append(covering)
        search_start = idx + 1
    return occurrences


_DATASET_PHRASE_RE = re.compile(
    r"\b(?:dataset|benchmark|corpus)\s+([a-z0-9][a-z0-9_-]*)\b"
    r"|\b([a-z0-9][a-z0-9_-]*)\s+(?:dataset|benchmark|corpus)\b"
    r"|\b(cifar-?10|cifar-?100|imagenet|mnist|squad|glue|mmlu|syn-bench-v[0-9]+)\b",
    re.IGNORECASE,
)
_NON_DATASET_TOKENS: set[str] = {
    "is",
    "was",
    "were",
    "the",
    "a",
    "an",
    "of",
    "on",
    "in",
    "for",
    "split",
    "set",
    "same",
    "this",
    "that",
    "our",
    "evaluation",
    "held-out",
    "test",
    "training",
    "validation",
}


def extract_dataset_identifiers(text: str) -> set[str]:
    """Extract explicitly named evaluation dataset/benchmark identifiers."""
    found: set[str] = set()
    for match in _DATASET_PHRASE_RE.finditer(text):
        raw = match.group(1) or match.group(2) or match.group(3) or ""
        norm = raw.strip().lower()
        if not norm or norm in _NON_DATASET_TOKENS:
            continue
        found.add(norm)
    return found


def resolve_primary_metric_identity(
    fact: ExtractedFact,
    citation: ValidatedCitation,
) -> set[str]:
    """Resolve an operand's primary metric identity without broadening from ``fact.context``.

    Priority:
    1. Explicit canonical metric identity in ``fact.name``.
    2. Trusted recovered source clause(s) in ``citation.full_text``.
    3. Fallback to ``fact.context`` only if neither (1) nor (2) identifies a metric.
    """
    from_name = extract_metric_identities(fact.name)
    if from_name:
        return from_name

    quote = fact.quote.strip() if fact.quote is not None else citation.quote.strip()
    occurrences = _recover_trusted_clauses(citation.full_text, quote)
    trusted_text = " ".join(c for occ in occurrences for c in occ) or citation.quote
    from_source = extract_metric_identities(trusted_text)
    if from_source:
        return from_source

    return extract_metric_identities(fact.context)


def extract_measurement_context(
    fact: ExtractedFact,
    citation: ValidatedCitation,
) -> tuple[set[str], set[str], set[str]]:
    """Extract (splits, statistics, datasets) from fact fields + trusted source clause.

    Intentionally excludes comparison roles (baseline/proposed, before/after) because those
    roles identify the two sides of a like-for-like comparison.
    """
    quote = fact.quote.strip() if fact.quote is not None else citation.quote.strip()
    occurrences = _recover_trusted_clauses(citation.full_text, quote)
    trusted_text = " ".join(c for occ in occurrences for c in occ) or citation.quote
    combined = f"{fact.name} {fact.context} {trusted_text}"
    quals = extract_qualifiers(combined)
    splits = quals[0]  # train / validation / test
    stats = quals[3]  # min / max / mean / median
    datasets = extract_dataset_identifiers(combined)
    return splits, stats, datasets


def _check_single_clause_against_fact(
    clause: str,
    fact: ExtractedFact,
    target_val: Decimal,
    target_unit: str,
) -> tuple[bool, str | None, str | None]:
    """Evaluate one trusted source clause against ``fact``.

    Returns ``(ok, error_code, error_message)``.
    """
    # Complex paired constructions ('Training and test accuracies were 95% and 80%, respectively.')
    # cannot be safely resolved by simple clause matching; abstain rather than guessing.
    if re.search(r"\brespectively\b", clause, re.IGNORECASE):
        mentions = _extract_numeric_mentions(clause)
        if len(mentions) >= 2:
            return (
                False,
                "AMBIGUOUS_METRIC_ASSOCIATION",
                f"Ambiguous paired construction ('respectively') for fact '{fact.name}' in "
                f"clause: {clause!r}.",
            )

    subclauses = _split_compound_numeric_subclauses(clause)
    matching_subs = [
        sub
        for sub in subclauses
        if any(
            val == target_val and unit == target_unit
            for val, unit, _ in _extract_numeric_mentions(sub)
        )
    ]
    if not matching_subs:
        return (
            False,
            "UNSUPPORTED_NUMERICAL_VALUE",
            f"Exact value {fact.value}{fact.unit} not found in recovered clause.",
        )

    # Primary metric identity comes from fact.name (never broadened by shared descriptive context).
    fact_metrics = extract_metric_identities(fact.name) or extract_metric_identities(fact.context)
    fact_quals = extract_qualifiers(f"{fact.name} {fact.context}")
    fact_datasets = extract_dataset_identifiers(f"{fact.name} {fact.context}")

    last_code = "AMBIGUOUS_METRIC_ASSOCIATION"
    last_msg = f"Ambiguous metric association for fact '{fact.name}'."

    for sub in matching_subs:
        sub_metrics = extract_metric_identities(sub)
        sub_quals = extract_qualifiers(sub)

        # 1. Metric identity check
        if fact_metrics:
            if sub_metrics and not (sub_metrics & fact_metrics):
                last_code = "METRIC_MISMATCH"
                last_msg = (
                    f"Metric mismatch for fact '{fact.name}': claimed {sorted(fact_metrics)}, "
                    f"but trusted source clause specifies {sorted(sub_metrics)} ({sub!r})."
                )
                continue
            if not sub_metrics:
                # Clause names no recognized metric -> check parent clause for conflicts.
                parent_metrics = extract_metric_identities(clause)
                if parent_metrics and not (parent_metrics & fact_metrics):
                    last_code = "METRIC_MISMATCH"
                    last_msg = (
                        f"Metric mismatch for fact '{fact.name}': claimed {sorted(fact_metrics)}, "
                        f"but trusted source context specifies {sorted(parent_metrics)}."
                    )
                    continue
        else:
            # Unknown metric: require at least one meaningful fact-name token in the clause
            # if the clause already names a different known canonical metric.
            raw_tokens = set(re.findall(r"[a-z][a-z0-9]+", _normalize_phrase_text(fact.name)))
            qual_tokens = {
                alias for grp in QUALIFIER_GROUPS for aliases in grp.values() for alias in aliases
            }
            meaningful = raw_tokens - _GENERIC_NAME_STOPWORDS - qual_tokens
            sub_norm = _normalize_phrase_text(sub)
            if meaningful:
                has_token = any(
                    re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", sub_norm)
                    for tok in meaningful
                )
                if not has_token and sub_metrics:
                    last_code = "METRIC_MISMATCH"
                    last_msg = (
                        f"Metric mismatch for unknown metric '{fact.name}': trusted source clause "
                        f"specifies {sorted(sub_metrics)} without '{fact.name}'."
                    )
                    continue
                if not has_token:
                    last_code = "AMBIGUOUS_METRIC_ASSOCIATION"
                    last_msg = (
                        f"Ambiguous metric association for unknown metric '{fact.name}': "
                        f"no explicit metric support in trusted source clause ({sub!r})."
                    )
                    continue

        # 2. Mutually exclusive qualifier/role checks (split, baseline/proposed, mean/median, etc.)
        qual_failed = False
        for req_q, sub_q in zip(fact_quals, sub_quals, strict=True):
            if not req_q:
                continue
            if sub_q and not (sub_q & req_q):
                last_code = "METRIC_MISMATCH"
                last_msg = (
                    f"Metric qualifier mismatch for fact '{fact.name}': claimed {sorted(req_q)}, "
                    f"but trusted source clause specifies {sorted(sub_q)} ({sub!r})."
                )
                qual_failed = True
                break
            if len(sub_q) > 1 and (sub_q - req_q):
                # Indivisible sub-clause mentions conflicting qualifiers (e.g. train & test).
                last_code = "AMBIGUOUS_METRIC_ASSOCIATION"
                last_msg = (
                    f"Ambiguous qualifier association for fact '{fact.name}': trusted clause "
                    f"contains multiple conflicting qualifiers {sorted(sub_q)} ({sub!r})."
                )
                qual_failed = True
                break
        if qual_failed:
            continue

        # 3. Also check if sub-clause has NO qualifier for a group, whether parent clause has a
        # conflicting qualifier (e.g. split sub-clause inside a single sentence).
        parent_quals = extract_qualifiers(clause)
        parent_failed = False
        for req_q, sub_q, par_q in zip(fact_quals, sub_quals, parent_quals, strict=True):
            if req_q and not sub_q and par_q and not (par_q & req_q):
                last_code = "METRIC_MISMATCH"
                last_msg = (
                    f"Metric qualifier mismatch for fact '{fact.name}': claimed {sorted(req_q)}, "
                    f"but trusted source context specifies {sorted(par_q)}."
                )
                parent_failed = True
                break
        if parent_failed:
            continue

        # 4. Reject if model-supplied context names a different dataset than the trusted clause.
        clause_datasets = extract_dataset_identifiers(clause)
        if fact_datasets and clause_datasets and fact_datasets.isdisjoint(clause_datasets):
            last_code = "INCOMPATIBLE_CONTEXTS"
            last_msg = (
                f"Dataset mismatch for fact '{fact.name}': claimed {sorted(fact_datasets)}, "
                f"but trusted source clause specifies {sorted(clause_datasets)}."
            )
            continue

        return True, None, None

    return False, last_code, last_msg


def verify_fact_against_citation(
    fact: ExtractedFact,
    citation: ValidatedCitation,
) -> tuple[bool, str | None, str | None]:
    """Verify an ``ExtractedFact`` against a ``ValidatedCitation`` using trusted source context.

    Returns ``(ok, error_code, error_message)``.
    """
    target_val = _parse_decimal(fact.value)
    if target_val is None:
        return (
            False,
            "UNSUPPORTED_NUMERICAL_VALUE",
            f"Rejected fact '{fact.name}': non-numeric value {fact.value!r}.",
        )

    supporting_quote = fact.quote.strip() if fact.quote is not None else citation.quote.strip()
    if not supporting_quote or supporting_quote not in citation.full_text:
        return (
            False,
            "UNSUPPORTED_NUMERICAL_VALUE",
            f"Rejected fact '{fact.name}': supporting quote not found verbatim in stored chunk.",
        )

    target_unit = normalize_unit(fact.unit)
    quote_mentions = _extract_numeric_mentions(supporting_quote)
    exact_quote_matches = [m for m in quote_mentions if m[0] == target_val and m[1] == target_unit]
    if not exact_quote_matches:
        val_only = [m for m in quote_mentions if m[0] == target_val]
        if val_only:
            found_units = sorted({m[1] or "<unitless>" for m in val_only})
            return (
                False,
                "INCOMPATIBLE_UNITS",
                f"Rejected fact '{fact.name}': unit mismatch "
                f"(claimed {target_unit or '<unitless>'!r}, evidence has {found_units}).",
            )
        return (
            False,
            "UNSUPPORTED_NUMERICAL_VALUE",
            f"Rejected fact '{fact.name}': exact value {fact.value}{fact.unit} not found "
            "in supporting quote.",
        )

    # Recover trusted surrounding clause(s) from citation.full_text for every occurrence of quote.
    occurrences = _recover_trusted_clauses(citation.full_text, supporting_quote)
    if not occurrences:
        return (
            False,
            "UNSUPPORTED_NUMERICAL_VALUE",
            f"Rejected fact '{fact.name}': could not locate supporting quote in stored chunk.",
        )

    matched_occurrences = 0
    first_err_code: str | None = None
    first_err_msg: str | None = None

    for occ_clauses in occurrences:
        # Filter to clauses within this occurrence that actually contain the target number & unit.
        num_clauses = [
            c
            for c in occ_clauses
            if any(
                val == target_val and unit == target_unit
                for val, unit, _ in _extract_numeric_mentions(c)
            )
        ]
        occ_ok = False
        for clause in num_clauses:
            ok, err_code, err_msg = _check_single_clause_against_fact(
                clause, fact, target_val, target_unit
            )
            if ok:
                occ_ok = True
                break
            if first_err_code is None:
                first_err_code = err_code
                first_err_msg = err_msg
        if occ_ok:
            matched_occurrences += 1

    if matched_occurrences == 0:
        return (
            False,
            first_err_code or "METRIC_MISMATCH",
            first_err_msg or f"Rejected fact '{fact.name}': failed trusted source context check.",
        )

    # If a bare short quote (containing no metric/qualifier text itself) occurs multiple times
    # in the chunk with conflicting contexts, reject as ambiguous rather than guessing.
    if len(occurrences) > 1 and not extract_metric_identities(supporting_quote):
        if matched_occurrences != len(occurrences) or matched_occurrences > 1:
            return (
                False,
                "AMBIGUOUS_METRIC_ASSOCIATION",
                f"Ambiguous short quote {supporting_quote!r} for fact '{fact.name}': appears "
                f"{len(occurrences)} times in chunk '{citation.chunk_id}' without disambiguating "
                "context.",
            )

    return True, None, None


def validate_citations(
    candidate_citations: list[CandidateCitation],
    current_retrieval: RetrievalResult,
    store: Store,
    *,
    allowed_document_ids: list[str] | None = None,
    max_display_chars: int = DEFAULT_MAX_DISPLAY_CHARS,
) -> tuple[list[ValidatedCitation], list[str]]:
    """Deterministically validate candidate citations against current retrieval and DuckDB."""
    if not candidate_citations:
        return [], ["No citations provided."]

    retrieved_map: dict[str, RetrievedChunk] = {
        c.chunk_id: c for c in current_retrieval.selected_chunks
    }
    permitted_set = set(allowed_document_ids) if allowed_document_ids is not None else None

    valid: list[ValidatedCitation] = []
    rejected: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()

    for cand in candidate_citations:
        chunk = retrieved_map.get(cand.chunk_id)
        if chunk is None:
            rejected.append(
                f"Rejected citation chunk_id='{cand.chunk_id}': not present in current retrieval."
            )
            continue

        if permitted_set is not None and chunk.document_id not in permitted_set:
            rejected.append(
                f"Rejected citation chunk_id='{cand.chunk_id}': document_id='{chunk.document_id}' "
                "is outside permitted document scope."
            )
            continue

        # Verify against live DuckDB row to detect stale references after reindexing.
        row = store.db.execute(
            """
            SELECT c.document_id, d.filename, c.text, c.page_start, c.page_end, c.section
            FROM chunks c
            JOIN documents d ON d.document_id = c.document_id
            WHERE c.chunk_id = ?
            """,
            [cand.chunk_id],
        ).fetchone()
        if row is None:
            rejected.append(
                f"Rejected stale citation chunk_id='{cand.chunk_id}': no longer exists in DuckDB."
            )
            continue

        db_doc_id, db_filename, db_text, db_page_start, db_page_end, db_section = (
            str(row[0]),
            str(row[1]),
            str(row[2]),
            None if row[3] is None else int(row[3]),
            None if row[4] is None else int(row[4]),
            str(row[5]),
        )

        if db_doc_id != chunk.document_id or db_text != chunk.text:
            rejected.append(
                f"Rejected stale citation chunk_id='{cand.chunk_id}': stored content changed."
            )
            continue

        # Reject candidate metadata that contradicts trusted stored records.
        if cand.document_id is not None and cand.document_id != db_doc_id:
            rejected.append(
                f"Rejected citation chunk_id='{cand.chunk_id}': mismatched document_id "
                f"'{cand.document_id}' != '{db_doc_id}'."
            )
            continue
        if cand.filename is not None and cand.filename != db_filename:
            rejected.append(
                f"Rejected citation chunk_id='{cand.chunk_id}': mismatched filename "
                f"'{cand.filename}' != '{db_filename}'."
            )
            continue
        if cand.page_start is not None and cand.page_start != db_page_start:
            rejected.append(
                f"Rejected citation chunk_id='{cand.chunk_id}': mismatched page_start "
                f"{cand.page_start} != {db_page_start}."
            )
            continue

        quote = cand.quote.strip()
        if not quote or quote not in db_text:
            rejected.append(
                f"Rejected citation chunk_id='{cand.chunk_id}': quote is not a verbatim "
                "substring of stored chunk text."
            )
            continue

        pair_key = (cand.chunk_id, quote)
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        label = f"[C{len(valid) + 1}]"
        valid.append(
            ValidatedCitation(
                label=label,
                chunk_id=chunk.chunk_id,
                document_id=db_doc_id,
                filename=db_filename,
                chunk_index=chunk.chunk_index,
                page_start=db_page_start,
                page_end=db_page_end,
                section=db_section,
                score=chunk.score,
                score_type=chunk.score_type,
                vector_score=chunk.vector_score,
                bm25_score=chunk.bm25_score,
                vector_rank=chunk.vector_rank,
                bm25_rank=chunk.bm25_rank,
                fusion_score=chunk.fusion_score,
                quote=quote,
                full_text=db_text,
                display_excerpt=_build_display_excerpt(db_text, quote, max_display_chars),
            )
        )

    return valid, rejected


def validate_extracted_facts(
    facts: list[ExtractedFact],
    current_retrieval: RetrievalResult,
    store: Store,
    *,
    allowed_document_ids: list[str] | None = None,
    max_display_chars: int = DEFAULT_MAX_DISPLAY_CHARS,
) -> EvidenceValidationResult:
    """Validate numerical facts, verbatim quotes, units, metric identity, and source context."""
    if not current_retrieval.selected_chunks:
        return EvidenceValidationResult(
            status="insufficient_evidence",
            missing_requirements=["No retrieved chunks available in current retrieval."],
        )

    # Build candidate citations preserving distinct (chunk_id, quote) spans within the same chunk.
    retrieved_map = {c.chunk_id: c for c in current_retrieval.selected_chunks}
    cand_citations: list[CandidateCitation] = []
    fact_quote_keys: list[tuple[str, str]] = []
    for fact in facts:
        chunk = retrieved_map.get(fact.source_chunk)
        quote = (
            fact.quote.strip()
            if fact.quote is not None
            else (chunk.text.strip() if chunk else "<missing>")
        )
        cand_citations.append(CandidateCitation(chunk_id=fact.source_chunk, quote=quote))
        fact_quote_keys.append((fact.source_chunk, quote))

    valid_citations, cit_rejected = validate_citations(
        cand_citations,
        current_retrieval,
        store,
        allowed_document_ids=allowed_document_ids,
        max_display_chars=max_display_chars,
    )
    valid_by_pair: dict[tuple[str, str], ValidatedCitation] = {
        (c.chunk_id, c.quote): c for c in valid_citations
    }

    valid_facts: list[ExtractedFact] = []
    used_pairs: set[tuple[str, str]] = set()
    rejected = list(cit_rejected)

    for fact, pair_key in zip(facts, fact_quote_keys, strict=True):
        cit = valid_by_pair.get(pair_key)
        if cit is None:
            rejected.append(
                f"Rejected fact '{fact.name}': source_chunk '{fact.source_chunk}' "
                "failed citation validation."
            )
            continue

        ok, _, err_msg = verify_fact_against_citation(fact, cit)
        if not ok:
            rejected.append(err_msg or f"Rejected fact '{fact.name}': failed evidence check.")
            continue

        valid_facts.append(fact)
        used_pairs.add(pair_key)

    # Detect conflicting values for the same normalized (name, context).
    conflicts: list[str] = []
    seen_metrics: dict[tuple[str, str], tuple[Decimal, str]] = {}
    for fact in valid_facts:
        key = (fact.name.strip().lower(), fact.context.strip().lower())
        val = _parse_decimal(fact.value)
        unit = normalize_unit(fact.unit)
        if val is None:
            continue
        if key in seen_metrics:
            prev_val, prev_unit = seen_metrics[key]
            if prev_val != val or prev_unit != unit:
                conflicts.append(
                    f"Conflicting values for '{fact.name}' (context={fact.context!r}): "
                    f"{prev_val}{prev_unit} vs {val}{unit}."
                )
        else:
            seen_metrics[key] = (val, unit)

    if conflicts:
        status = "conflicting_evidence"
    elif not valid_facts:
        status = "invalid_evidence" if rejected else "insufficient_evidence"
    elif rejected:
        status = "partial"
    else:
        status = "supported"

    # Keep only accepted citations that actually support valid facts, relabeling sequentially.
    kept_raw = [c for c in valid_citations if (c.chunk_id, c.quote) in used_pairs]
    final_citations = [
        c.model_copy(update={"label": f"[C{idx}]"}) for idx, c in enumerate(kept_raw, start=1)
    ]

    return EvidenceValidationResult(
        status=status,
        valid_citations=final_citations,
        valid_facts=valid_facts,
        rejected_reasons=rejected,
        conflicts=conflicts,
    )


# Patterns for legitimate non-claim digits (citation labels, section/page refs, code/ID tokens)
# stripped before answer-level numerical claim verification.
_NON_CLAIM_NUM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[C\d+\]", re.IGNORECASE),
    re.compile(r"\[\d+\]"),
    re.compile(
        r"\b(?:section|table|figure|fig\.?|page|pages|phase|step|appendix)\s+\d+(?:\.\d+)*\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b[A-Za-z][A-Za-z0-9_-]*-[A-Za-z0-9_-]*\d[A-Za-z0-9_.-]*\b"),
    re.compile(r"\bv\d+(?:\.\d+)+\b", re.IGNORECASE),
)


def _strip_non_claim_numbers(text: str) -> str:
    cleaned = text
    for pat in _NON_CLAIM_NUM_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    return cleaned


def verify_answer_numerical_grounding(
    answer_text: str,
    valid_citations: list[ValidatedCitation],
    valid_facts: list[ExtractedFact] | None = None,
) -> tuple[bool, list[str]]:
    """Deterministically verify that every numerical claim in ``answer_text`` is grounded.

    Prevents a model from attaching a valid citation (e.g. quoting 80%) while emitting an
    unsupported number (e.g. 95%) in ``answer_text``, even when ``facts=[]``.
    Legitimate non-claim digits ([C1], EXP-SYN-BASE-01, Section 2, v1.5) are excluded.
    """
    sanitized = _strip_non_claim_numbers(answer_text)
    clauses = _split_clauses_with_spans(sanitized)
    if not clauses:
        return True, []

    violations: list[str] = []
    for _, _, clause in clauses:
        subclauses = _split_compound_numeric_subclauses(clause)
        for sub in subclauses:
            mentions = _extract_numeric_mentions(sub)
            if not mentions:
                continue
            if not valid_citations:
                violations.append(
                    f"Unsupported numerical claim in answer ({sub!r}): no accepted citations."
                )
                continue

            # Inherit parent metric/qualifier ONLY when the parent clause is unambiguous (size 1).
            parent_metrics = extract_metric_identities(clause)
            sub_metrics = extract_metric_identities(sub) or (
                parent_metrics if len(parent_metrics) == 1 else set()
            )
            sub_quals = extract_qualifiers(sub)
            parent_quals = extract_qualifiers(clause)
            merged_quals = [
                sq or (pq if len(pq) == 1 else set())
                for sq, pq in zip(sub_quals, parent_quals, strict=True)
            ]

            for target_val, target_unit, raw_match in mentions:
                supported = False
                for cit in valid_citations:
                    # Must appear in the citation's verbatim quote.
                    quote_mentions = _extract_numeric_mentions(cit.quote)
                    if not any(v == target_val and u == target_unit for v, u, _ in quote_mentions):
                        continue

                    # Recover trusted surrounding clause(s) for cit.quote in cit.full_text.
                    occurrences = _recover_trusted_clauses(cit.full_text, cit.quote)
                    trusted_clauses = [
                        c
                        for occ in occurrences
                        for c in occ
                        if any(
                            v == target_val and u == target_unit
                            for v, u, _ in _extract_numeric_mentions(c)
                        )
                    ] or [cit.quote]

                    for t_clause in trusted_clauses:
                        # Conservative abstain on paired 'respectively' constructions.
                        if (
                            re.search(r"\brespectively\b", t_clause, re.IGNORECASE)
                            and len(_extract_numeric_mentions(t_clause)) >= 2
                        ):
                            continue

                        t_parent_metrics = extract_metric_identities(t_clause)
                        t_subclauses = _split_compound_numeric_subclauses(t_clause)
                        matching_t_subs = [
                            ts
                            for ts in t_subclauses
                            if any(
                                v == target_val and u == target_unit
                                for v, u, _ in _extract_numeric_mentions(ts)
                            )
                        ]
                        for t_sub in matching_t_subs:
                            t_metrics = extract_metric_identities(t_sub) or (
                                t_parent_metrics if len(t_parent_metrics) == 1 else set()
                            )
                            if sub_metrics and t_metrics:
                                if sub_metrics.isdisjoint(t_metrics):
                                    continue
                                if len(t_metrics) > 1 and (t_metrics - sub_metrics):
                                    continue

                            t_quals = extract_qualifiers(t_sub)
                            qual_conflict = False
                            for req_q, t_q in zip(merged_quals, t_quals, strict=True):
                                if not req_q:
                                    continue
                                if t_q and req_q.isdisjoint(t_q):
                                    qual_conflict = True
                                    break
                                if len(t_q) > 1 and (t_q - req_q):
                                    qual_conflict = True
                                    break
                            if qual_conflict:
                                continue

                            supported = True
                            break
                        if supported:
                            break
                    if supported:
                        break

                if not supported:
                    violations.append(
                        f"Unsupported numerical claim '{raw_match.strip()}' in answer: "
                        "not substantiated by accepted citations with matching unit, metric, "
                        "and qualifiers."
                    )

    return len(violations) == 0, violations


def build_verified_evidence_answer(
    valid_citations: list[ValidatedCitation],
    *,
    partial_omission_note: bool = False,
) -> str:
    """Construct a strictly trusted answer solely from accepted verbatim citations."""
    if not valid_citations:
        return "Insufficient verified evidence in the authorized documents."
    joined = " ".join(f"{c.quote} {c.label}" for c in valid_citations)
    if partial_omission_note:
        return (
            f"Verified evidence: {joined} "
            "(Additional unverified claims in the draft answer were omitted.)"
        )
    return joined


def render_evidence_section(citations: list[ValidatedCitation]) -> str:
    """Render a transparent, deterministic Evidence section from validated citations."""
    if not citations:
        return "Evidence:\nNo supporting passages accepted."

    lines = ["Evidence:"]
    for cit in citations:
        if cit.page_start is not None:
            loc = (
                f"page={cit.page_start}"
                if cit.page_end in (None, cit.page_start)
                else f"pages={cit.page_start}-{cit.page_end}"
            )
        else:
            loc = f"section={cit.section or 'N/A'}"
        lines.append(
            f"{cit.label} {cit.filename} | {loc} | chunk={cit.chunk_id} | "
            f"{cit.score_type}={cit.score:.4f}\n"
            f'  "{cit.display_excerpt}"'
        )
    return "\n".join(lines)


def _citations_to_retrieved_chunks(citations: list[ValidatedCitation]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            filename=c.filename,
            chunk_index=c.chunk_index,
            text=c.full_text,
            page_start=c.page_start,
            page_end=c.page_end,
            section=c.section,
            score=c.score,
            score_type=c.score_type,
            vector_score=c.vector_score,
            bm25_score=c.bm25_score,
            vector_rank=c.vector_rank,
            bm25_rank=c.bm25_rank,
            fusion_score=c.fusion_score,
            quote=c.quote,
        )
        for c in citations
    ]


def assemble_final_response(
    *,
    query: str,
    route: QueryRoute,
    agent: str,
    agents_used: list[str],
    answer_body: str,
    tools_used: list[ToolName],
    execution_metrics: ExecutionMetrics,
    rag_used: bool = False,
    citations: list[ValidatedCitation] | None = None,
    calculation: GroundedCalculationResult | None = None,
    status: str = "answered",
) -> FinalResponse:
    """Deterministically assemble a transparent, Pydantic-validated FinalResponse."""
    valid_citations = citations or []

    if not rag_used:
        return FinalResponse(
            query=query,
            route=route,
            agent=agent,
            agents_used=agents_used,
            rag_used=False,
            retrieved_chunks=[],
            tools_used=tools_used,
            answer=answer_body.strip(),
            status=status,  # type: ignore[arg-type]
            execution_metrics=execution_metrics,
        )

    parts: list[str] = [answer_body.strip()]
    if calculation is not None and calculation.status == "supported":
        operand_summary = ", ".join(f"{op.name}={op.value}{op.unit}" for op in calculation.operands)
        cite_labels = " ".join(c.label for c in valid_citations)
        calc_block = [
            f"Formula: {calculation.formula}",
            f"Inputs: {operand_summary}",
            f"Result: {calculation.formatted} {calculation.result_unit}".strip(),
        ]
        if calculation.absolute_difference is not None:
            calc_block.append(
                f"Absolute difference: {calculation.absolute_difference:g} "
                f"{calculation.absolute_difference_unit}".strip()
            )
        if cite_labels:
            calc_block.append(f"Citations: {cite_labels}")
        parts.append("\n".join(calc_block))

    parts.append(render_evidence_section(valid_citations))
    rendered_answer = "\n\n".join(p for p in parts if p)

    return FinalResponse(
        query=query,
        route=route,
        agent=agent,
        agents_used=agents_used,
        rag_used=True,
        retrieved_chunks=_citations_to_retrieved_chunks(valid_citations),
        tools_used=tools_used,
        answer=rendered_answer,
        status=status,  # type: ignore[arg-type]
        execution_metrics=execution_metrics,
    )
