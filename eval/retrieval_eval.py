"""Reproducible vector-only retrieval evaluation runner (no OpenRouter API key required).

Usage:
    python -m eval.retrieval_eval
    python -m eval.retrieval_eval --backend bge --output tmp/retrieval_baseline_report.json
    python -m eval.retrieval_eval --backend fixture
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import ROOT, Settings, get_settings
from src.rag.chunking import DeterministicTestTokenizer, load_hf_tokenizer
from src.rag.embeddings import (
    BGEEmbeddingService,
    EmbeddingService,
    OfflineHashEmbeddingService,
)
from src.rag.ingest import ingest
from src.rag.retrieve import retrieve
from src.rag.store import Store
from src.schemas import RetrievalRequest, RetrievedChunk

QueryCategory = Literal[
    "direct_factual",
    "semantic_paraphrase",
    "technical_identifier",
    "numerical_evidence",
    "multi_document",
    "unsupported",
]


class GoldEvidenceUnit(BaseModel):
    """Chunk-size-independent canonical gold evidence anchor."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    anchor_text: str = Field(min_length=1)
    section_hint: str = ""


class RetrievalEvalCase(BaseModel):
    """Validated retrieval evaluation query record."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: QueryCategory
    supported: bool
    query: str = Field(min_length=1)
    expected_documents: list[str] = Field(default_factory=list)
    gold_evidence: list[GoldEvidenceUnit] = Field(default_factory=list)
    evidence_requirements: str = ""

    @model_validator(mode="after")
    def _validate_case(self) -> RetrievalEvalCase:
        if self.supported and not self.gold_evidence:
            raise ValueError(f"Supported case {self.id!r} must define at least one gold_evidence")
        if not self.supported and self.gold_evidence:
            raise ValueError(f"Unsupported case {self.id!r} must have empty gold_evidence")
        if self.category == "multi_document":
            unique_files = {g.filename for g in self.gold_evidence}
            if len(unique_files) < 2:
                raise ValueError(
                    f"multi_document case {self.id!r} must require evidence from >= 2 documents"
                )
        return self


def load_eval_dataset(path: Path) -> list[RetrievalEvalCase]:
    """Load and validate the retrieval evaluation dataset JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Evaluation dataset at '{path}' must be a non-empty JSON list")
    cases = [RetrievalEvalCase.model_validate(item) for item in raw]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Evaluation dataset contains duplicate question IDs")
    return cases


def resolve_gold_evidence(
    store: Store,
    cases: list[RetrievalEvalCase],
) -> tuple[dict[str, dict[str, set[str]]], list[str]]:
    """Resolve canonical gold anchors to active DuckDB chunk IDs for the current index.

    Returns ``(resolved_map, warnings)`` where ``resolved_map[case_id][evidence_id]`` is the
    set of chunk IDs containing ``anchor_text``. Raises ``ValueError`` if any labelled
    document or anchor fails to resolve so evaluator bugs are never masked as retrieval misses.
    """
    docs_by_name = {d.filename: d for d in store.list_documents()}
    chunks_by_name = {
        fname: store.get_chunks(doc.document_id) for fname, doc in docs_by_name.items()
    }

    resolved: dict[str, dict[str, set[str]]] = {}
    warnings: list[str] = []

    for case in cases:
        if not case.supported:
            resolved[case.id] = {}
            continue

        unit_map: dict[str, set[str]] = {}
        for unit in case.gold_evidence:
            if unit.filename not in docs_by_name:
                raise ValueError(f"Case {case.id!r} references missing document {unit.filename!r}")
            matching_ids = {
                c.chunk_id for c in chunks_by_name[unit.filename] if unit.anchor_text in c.text
            }
            if not matching_ids:
                raise ValueError(
                    f"Case {case.id!r} gold evidence {unit.evidence_id!r} anchor not found in "
                    f"{unit.filename!r}: {unit.anchor_text!r}"
                )
            if len(matching_ids) > 1:
                warnings.append(
                    f"Case {case.id} evidence '{unit.evidence_id}' matched {len(matching_ids)} "
                    f"overlapping chunks in {unit.filename} (credited at most once)."
                )
            unit_map[unit.evidence_id] = matching_ids

        resolved[case.id] = unit_map

    return resolved, warnings


def score_query_results(
    retrieved: list[RetrievedChunk],
    gold_unit_chunks: dict[str, set[str]],
    gold_unit_files: dict[str, str],
    *,
    k: int = 4,
) -> dict[str, object]:
    """Compute Recall@1, Recall@K, truncated MRR@K, Hit@K, and multi-doc coverage@K.

    All ranking metrics are strictly truncated at cutoff ``k``: relevant passages ranked
    beyond ``k`` contribute ``0.0`` to ``mrr_at_k``, ``recall_at_k``, and ``hit_rate_at_k``.
    Overlapping chunks matching the same ``evidence_id`` are credited at most once.
    """
    if k <= 0:
        raise ValueError(f"Evaluation cutoff k must be positive, got {k}")
    total_units = len(gold_unit_chunks)
    if total_units == 0:
        raise ValueError("Cannot compute ranking metrics with zero gold evidence units")

    top_k = retrieved[:k]
    top_1 = retrieved[:1]

    def _matched_units(items: list[RetrievedChunk]) -> set[str]:
        ids = {c.chunk_id for c in items}
        return {uid for uid, valid_ids in gold_unit_chunks.items() if ids & valid_ids}

    matched_1 = _matched_units(top_1)
    matched_k = _matched_units(top_k)

    # Truncated MRR@K: only results within top_k contribute; outside top_k contributes 0.0.
    all_relevant_ids: set[str] = set().union(*gold_unit_chunks.values())
    first_rank: int | None = None
    for rank, chunk in enumerate(top_k, start=1):
        if chunk.chunk_id in all_relevant_ids:
            first_rank = rank
            break

    mrr_at_k = 1.0 / first_rank if first_rank is not None else 0.0
    required_files = set(gold_unit_files.values())
    covered_files = {gold_unit_files[uid] for uid in matched_k}
    all_docs_covered = required_files.issubset(covered_files) and len(matched_k) == total_units

    return {
        "evaluation_cutoff": k,
        "available_result_count": len(top_k),
        "recall_at_1": len(matched_1) / total_units,
        "recall_at_k": len(matched_k) / total_units,
        "mrr_at_k": mrr_at_k,
        "hit_rate_at_k": 1.0 if matched_k else 0.0,
        "first_relevant_rank": first_rank,
        "gold_evidence_ids": sorted(gold_unit_chunks),
        "matched_evidence_ids": sorted(matched_k),
        "missing_evidence_ids": sorted(set(gold_unit_chunks) - matched_k),
        "retrieved_chunk_ids": [c.chunk_id for c in top_k],
        "all_required_evidence_found": all_docs_covered,
    }


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil((p / 100.0) * len(ordered)) - 1)
    return ordered[min(idx, len(ordered) - 1)]


def run_retrieval_evaluation(
    *,
    dataset_path: Path = ROOT / "eval" / "retrieval_queries.json",
    docs_dir: Path = ROOT / "data" / "sample_docs",
    backend: Literal["bge", "fixture"] = "bge",
    embedding_service: EmbeddingService | None = None,
    settings: Settings | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    candidate_top_k: int | None = None,
    final_top_k: int | None = None,
    local_files_only: bool | None = None,
    db_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, object]:
    """Run an end-to-end isolated vector retrieval evaluation and return a structured report."""
    cfg = settings or get_settings()
    eff_chunk_size = cfg.chunk_size if chunk_size is None else chunk_size
    eff_chunk_overlap = cfg.chunk_overlap if chunk_overlap is None else chunk_overlap
    eff_cand_k = cfg.vector_top_k if candidate_top_k is None else candidate_top_k
    eff_final_k = cfg.final_top_k if final_top_k is None else final_top_k

    # Strict configuration boundary validation (never silently adjust invalid cutoffs).
    if eff_chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {eff_chunk_size}")
    if eff_chunk_overlap < 0 or eff_chunk_overlap >= eff_chunk_size:
        raise ValueError(
            f"chunk_overlap ({eff_chunk_overlap}) must satisfy "
            f"0 <= chunk_overlap < chunk_size ({eff_chunk_size})"
        )
    if eff_cand_k <= 0:
        raise ValueError(f"candidate_top_k must be positive, got {eff_cand_k}")
    if eff_final_k <= 0:
        raise ValueError(f"final_top_k must be positive, got {eff_final_k}")
    if eff_final_k > eff_cand_k:
        raise ValueError(
            f"final_top_k ({eff_final_k}) cannot exceed candidate_top_k ({eff_cand_k})"
        )

    dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    cases = load_eval_dataset(dataset_path)

    # 1. Initialize backend & measure cold model load time separately from warm query latency.
    t_model_start = time.perf_counter()
    if embedding_service is not None:
        service = embedding_service
    elif backend == "bge":
        service = BGEEmbeddingService(
            model_name=cfg.embedding_model,
            expected_dimension=cfg.embedding_dimension,
            device="cpu",
            local_files_only=local_files_only,
        )
        # Warm-load model now so query latency reflects warm inference.
        service._get_model()
    else:
        service = OfflineHashEmbeddingService(embedding_dimension=cfg.embedding_dimension)
    model_load_ms = (time.perf_counter() - t_model_start) * 1000.0

    identity = service.get_model_identity()
    tokenizer = (
        DeterministicTestTokenizer()
        if identity.is_fixture
        else load_hf_tokenizer(identity.model_name, local_files_only=local_files_only)
    )

    tmp_ctx = tempfile.TemporaryDirectory() if db_path is None else None
    eval_db_path = Path(tmp_ctx.name) / "eval_retrieval.duckdb" if tmp_ctx is not None else db_path

    try:
        with Store(
            eval_db_path,
            offline=identity.is_fixture,
            settings=cfg,
            embedding_model=identity.storage_model_id,
            embedding_dimension=identity.embedding_dimension,
            load_embedding_model=False,
        ) as store:
            # 2. Ingest sample corpus (chunks first, then batch-embed with the selected backend).
            ingest_results = ingest(
                store,
                docs_dir,
                settings=cfg,
                tokenizer=tokenizer,
                chunk_size=eff_chunk_size,
                chunk_overlap=eff_chunk_overlap,
                generate_embeddings=False,
            )
            t_embed_docs = time.perf_counter()
            embed_summary = store.embed_pending_documents(service)
            doc_embedding_ms = (time.perf_counter() - t_embed_docs) * 1000.0

            integrity = store.check_integrity(
                embedding_model=identity.storage_model_id,
                embedding_dimension=identity.embedding_dimension,
            )
            if not integrity["is_clean"]:
                raise RuntimeError(f"Evaluation DuckDB failed integrity check: {integrity}")

            # 3. Resolve canonical gold anchors against active index.
            resolved_gold, mapping_warnings = resolve_gold_evidence(store, cases)

            docs = store.list_documents()
            total_chunks = sum(d.chunk_count for d in docs)
            corpus_digest_payload = json.dumps(
                [
                    {
                        "filename": d.filename,
                        "sha256": d.sha256,
                        "ingestion_fingerprint": d.ingestion_fingerprint,
                        "chunk_count": d.chunk_count,
                    }
                    for d in docs
                ],
                sort_keys=True,
                separators=(",", ":"),
            )
            corpus_fingerprint = hashlib.sha256(corpus_digest_payload.encode("utf-8")).hexdigest()

            # 4. Run each retrieval query.
            answerable_rows: list[dict[str, object]] = []
            unsupported_rows: list[dict[str, object]] = []
            embed_latencies: list[float] = []
            db_latencies: list[float] = []
            total_latencies: list[float] = []

            for case in cases:
                req = RetrievalRequest(
                    query=case.query,
                    candidate_top_k=eff_cand_k,
                    final_top_k=eff_final_k,
                )
                res = retrieve(store, req, service)
                embed_latencies.append(res.embedding_latency_ms)
                db_latencies.append(res.retrieval_latency_ms)
                total_latencies.append(res.embedding_latency_ms + res.retrieval_latency_ms)

                top_summary = [
                    {
                        "rank": i,
                        "chunk_id": c.chunk_id,
                        "filename": c.filename,
                        "section": c.section,
                        "score": round(c.score, 4),
                    }
                    for i, c in enumerate(res.selected_chunks, start=1)
                ]

                if not case.supported:
                    unsupported_rows.append(
                        {
                            "id": case.id,
                            "category": case.category,
                            "query": case.query,
                            "status": res.status,
                            "top_1_score": top_summary[0]["score"] if top_summary else None,
                            "top_results": top_summary,
                            "embedding_latency_ms": res.embedding_latency_ms,
                            "db_search_latency_ms": res.retrieval_latency_ms,
                        }
                    )
                    continue

                gold_files = {u.evidence_id: u.filename for u in case.gold_evidence}
                metrics = score_query_results(
                    res.selected_chunks,
                    resolved_gold[case.id],
                    gold_files,
                    k=eff_final_k,
                )
                answerable_rows.append(
                    {
                        "id": case.id,
                        "category": case.category,
                        "query": case.query,
                        "status": res.status,
                        "expected_documents": case.expected_documents,
                        **metrics,
                        "top_results": top_summary,
                        "embedding_latency_ms": res.embedding_latency_ms,
                        "db_search_latency_ms": res.retrieval_latency_ms,
                    }
                )

        n_ans = len(answerable_rows)
        multi_rows = [r for r in answerable_rows if r["category"] == "multi_document"]
        multi_cov = (
            sum(1 for r in multi_rows if r["all_required_evidence_found"]) / len(multi_rows)
            if multi_rows
            else 0.0
        )

        by_category: dict[str, dict[str, float | int]] = {}
        for cat in sorted({str(r["category"]) for r in answerable_rows}):
            cat_rows = [r for r in answerable_rows if r["category"] == cat]
            by_category[cat] = {
                "count": len(cat_rows),
                "evaluation_cutoff": eff_final_k,
                "recall_at_1": round(
                    sum(float(r["recall_at_1"]) for r in cat_rows) / len(cat_rows), 4
                ),
                "recall_at_k": round(
                    sum(float(r["recall_at_k"]) for r in cat_rows) / len(cat_rows), 4
                ),
                "mrr_at_k": round(sum(float(r["mrr_at_k"]) for r in cat_rows) / len(cat_rows), 4),
                "hit_rate_at_k": round(
                    sum(float(r["hit_rate_at_k"]) for r in cat_rows) / len(cat_rows), 4
                ),
            }

        report: dict[str, object] = {
            "evaluation_mode": "FIXTURE_ONLY" if identity.is_fixture else "REAL_BGE",
            "warning": (
                "FIXTURE-ONLY EVALUATION: Do not treat hashed vectors as real semantic quality."
                if identity.is_fixture
                else "Initial diagnostic baseline on a small 25-query synthetic corpus."
            ),
            "model_identity": identity.model_dump(mode="json"),
            "config": {
                "chunk_size": eff_chunk_size,
                "chunk_overlap": eff_chunk_overlap,
                "candidate_top_k": eff_cand_k,
                "final_top_k": eff_final_k,
                "evaluation_cutoff": eff_final_k,
                "retrieval_mode": "vector",
                "mrr_definition": f"truncated_at_k (K={eff_final_k}; outside top-K contributes 0)",
            },
            "reproducibility": {
                "dataset_path": str(dataset_path.name),
                "dataset_sha256": dataset_sha256,
                "corpus_fingerprint": corpus_fingerprint,
            },
            "corpus_stats": {
                "documents_count": len(docs),
                "filenames": [d.filename for d in docs],
                "total_chunks": total_chunks,
                "total_questions": len(cases),
                "answerable_questions": n_ans,
                "unsupported_questions": len(unsupported_rows),
                "total_gold_evidence_units": sum(len(c.gold_evidence) for c in cases),
                "ingestion_statuses": [r.status for r in ingest_results],
                "embedding_summary": embed_summary,
            },
            "aggregate_metrics": {
                "evaluation_cutoff": eff_final_k,
                "candidate_top_k": eff_cand_k,
                "final_top_k": eff_final_k,
                "recall_at_1": round(
                    sum(float(r["recall_at_1"]) for r in answerable_rows) / n_ans, 4
                ),
                "recall_at_k": round(
                    sum(float(r["recall_at_k"]) for r in answerable_rows) / n_ans, 4
                ),
                "mrr_at_k": round(sum(float(r["mrr_at_k"]) for r in answerable_rows) / n_ans, 4),
                "hit_rate_at_k": round(
                    sum(float(r["hit_rate_at_k"]) for r in answerable_rows) / n_ans, 4
                ),
                "multi_document_coverage_at_k": round(multi_cov, 4),
            },
            "metrics_by_category": by_category,
            "performance_ms": {
                "cold_model_load_ms": round(model_load_ms, 2),
                "document_embedding_ms": round(doc_embedding_ms, 2),
                "warm_query_mean_ms": round(statistics.mean(total_latencies), 3),
                "warm_query_median_ms": round(statistics.median(total_latencies), 3),
                "warm_query_p95_ms": round(_percentile(total_latencies, 95), 3),
                "warm_embed_mean_ms": round(statistics.mean(embed_latencies), 3),
                "warm_db_search_mean_ms": round(statistics.mean(db_latencies), 3),
            },
            "mapping_warnings": mapping_warnings,
            "per_query_results": answerable_rows,
            "unsupported_query_results": unsupported_rows,
        }

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def format_summary(report: dict[str, object]) -> str:
    """Format a human-readable evaluation summary using the actual configured cutoff K."""
    mode = report["evaluation_mode"]
    identity = report["model_identity"]
    cfg = report["config"]
    stats = report["corpus_stats"]
    agg = report["aggregate_metrics"]
    perf = report["performance_ms"]
    k = int(agg["evaluation_cutoff"])

    lines: list[str] = [
        f"=== RETRIEVAL EVALUATION ({mode}) ===",
        (
            f"Model: {identity['model_name']} "
            f"(dim={identity['embedding_dimension']}, rev={identity['model_revision']})"
        ),
        (
            f"Cutoffs: candidate_top_k={cfg['candidate_top_k']} | "
            f"final_top_k={cfg['final_top_k']} | evaluation_cutoff={k}"
        ),
        (
            f"Corpus: {stats['documents_count']} docs, {stats['total_chunks']} chunks | "
            f"Questions: {stats['total_questions']} ({stats['answerable_questions']} answerable, "
            f"{stats['unsupported_questions']} unsupported) | "
            f"Gold units: {stats['total_gold_evidence_units']}"
        ),
    ]

    if k == 1:
        metrics_line = (
            f"Metrics (K=1): Recall@1={agg['recall_at_1']:.4f} | "
            f"Hit@1={agg['hit_rate_at_k']:.4f} | "
            f"MRR@1={agg['mrr_at_k']:.4f} | "
            f"MultiDocCov@1={agg['multi_document_coverage_at_k']:.4f}"
        )
    else:
        metrics_line = (
            f"Metrics (K={k}): Recall@1={agg['recall_at_1']:.4f} | "
            f"Recall@{k}={agg['recall_at_k']:.4f} | "
            f"Hit@{k}={agg['hit_rate_at_k']:.4f} | "
            f"MRR@{k}={agg['mrr_at_k']:.4f} | "
            f"MultiDocCov@{k}={agg['multi_document_coverage_at_k']:.4f}"
        )
    lines.append(metrics_line)
    lines.append(
        f"Latency: cold_load={perf['cold_model_load_ms']:.1f}ms | "
        f"doc_embed={perf['document_embedding_ms']:.1f}ms | "
        f"warm_mean={perf['warm_query_mean_ms']:.2f}ms | "
        f"warm_median={perf['warm_query_median_ms']:.2f}ms | "
        f"warm_p95={perf['warm_query_p95_ms']:.2f}ms"
    )

    for row in report["per_query_results"]:
        status_tag = "PASS" if row["recall_at_k"] == 1.0 else "MISS"
        top1_file = row["top_results"][0]["filename"] if row["top_results"] else "none"
        if k == 1:
            score_part = f"R@1={row['recall_at_1']:.2f} MRR@1={row['mrr_at_k']:.2f}"
        else:
            score_part = (
                f"R@1={row['recall_at_1']:.2f} R@{k}={row['recall_at_k']:.2f} "
                f"MRR@{k}={row['mrr_at_k']:.2f}"
            )
        lines.append(
            f"  [{status_tag}] {row['id']} ({row['category']}): {score_part} "
            f"rank={row['first_relevant_rank']} avail={row['available_result_count']} "
            f"top1={top1_file}"
        )

    for row in report["unsupported_query_results"]:
        top1_file = row["top_results"][0]["filename"] if row["top_results"] else "none"
        lines.append(f"  [UNSUP] {row['id']}: top1_score={row['top_1_score']} top1={top1_file}")

    lines.append("RETRIEVAL_EVAL_OK")
    return "\n".join(lines)


def _print_summary(report: dict[str, object]) -> None:
    print(format_summary(report), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ResearchLens Phase 3 retrieval evaluation.")
    parser.add_argument("--backend", choices=["bge", "fixture"], default="bge")
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--chunk-overlap", type=int, default=None)
    parser.add_argument("--candidate-top-k", type=int, default=None)
    parser.add_argument("--final-top-k", type=int, default=None)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        default=None,
        help="Load cached Hugging Face model/tokenizer files only without network requests.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tmp" / "retrieval_eval_report.json",
    )
    args = parser.parse_args()

    try:
        report = run_retrieval_evaluation(
            backend=args.backend,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            candidate_top_k=args.candidate_top_k,
            final_top_k=args.final_top_k,
            local_files_only=args.local_files_only,
            output_path=args.output,
        )
    except ValueError as exc:
        parser.error(str(exc))
    _print_summary(report)


if __name__ == "__main__":
    main()
