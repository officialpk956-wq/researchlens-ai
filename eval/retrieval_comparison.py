"""Phase 7A retrieval strategy x chunk-size comparison (offline, no LLM, no OpenRouter).

Runs ``{250, 350, 450}`` token chunk sizes x ``{vector, bm25, hybrid}`` retrieval modes on
isolated temporary DuckDB databases. Document embeddings are computed once per chunk size and
reused across the three retrieval modes. Gold evidence is chunk-size independent
(``GoldEvidenceUnit.anchor_text``) and re-resolved against each configuration's chunks.

Selection criteria are declared in ``DECISION_CRITERIA`` BEFORE any result is inspected and are
embedded in every report. The benchmark is a small development set (23 answerable queries,
27 evidence units); no statistical significance is claimed.

Usage:
    python -m eval.retrieval_comparison --compare-all --local-files-only
    python -m eval.retrieval_comparison --mode bm25 --chunk-size 250 --json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

from eval.retrieval_eval import (
    RetrievalEvalCase,
    _percentile,
    load_eval_dataset,
    score_query_results,
)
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
from src.schemas import RetrievalRequest

Mode = Literal["vector", "bm25", "hybrid"]
MODES: tuple[Mode, ...] = ("vector", "bm25", "hybrid")
CHUNK_SIZES: tuple[int, ...] = (250, 350, 450)
CHUNK_OVERLAP = 50
BASELINE_CONFIG = (350, "vector")

DECISION_CRITERIA: dict[str, Any] = {
    "declared_before_results": True,
    "primary": "Recall@4 over answerable queries (gold evidence units re-resolved per config).",
    "secondary_in_order": [
        "MRR@4",
        "Recall@1",
        "MultiDocCov@4",
        "unsupported-query behaviour (reported, not gated)",
        "retrieval latency",
        "index maintenance complexity and external extension dependency",
        "implementation readability",
    ],
    "change_rule": (
        "Replace the 350/vector baseline only if a candidate improves Recall@4 by >= 1 whole "
        "gold evidence unit (>= 1/27 units) without lowering MultiDocCov@4 or regressing more "
        "queries than it improves. Otherwise retain the simpler baseline."
    ),
    "tie_breaker": "Prefer the simpler configuration (vector over bm25 over hybrid; 350 default).",
    "caveat": (
        "Small development benchmark reused for selection and reporting; no independent "
        "generalisation or statistical significance is claimed."
    ),
}


def resolve_gold_tolerant(
    store: Store, cases: list[RetrievalEvalCase]
) -> tuple[dict[str, dict[str, set[str]]], list[dict[str, str]]]:
    """Map anchors to this config's chunk IDs; report (never hide) unresolved anchors."""
    docs = {d.filename: d for d in store.list_documents()}
    chunks = {name: store.get_chunks(d.document_id) for name, d in docs.items()}
    resolved: dict[str, dict[str, set[str]]] = {}
    unresolved: list[dict[str, str]] = []
    for case in cases:
        unit_map: dict[str, set[str]] = {}
        for unit in case.gold_evidence:
            ids = {c.chunk_id for c in chunks.get(unit.filename, []) if unit.anchor_text in c.text}
            if ids:
                unit_map[unit.evidence_id] = ids
            else:
                reason = (
                    "missing_document" if unit.filename not in docs else "anchor_spans_boundary"
                )
                unresolved.append(
                    {"case": case.id, "evidence_id": unit.evidence_id, "reason": reason}
                )
                unit_map[unit.evidence_id] = set()
        resolved[case.id] = unit_map
    return resolved, unresolved


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            cwd=ROOT,
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _env_info() -> dict[str, str]:
    pk = ["duckdb", "sentence-transformers", "torch", "transformers", "pydantic", "agno"]
    info = {"python": sys.version.split()[0]}
    for name in pk:
        try:
            info[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            info[name] = "not-installed"
    return info


def _first_rank(ids: list[str], relevant: set[str]) -> int | None:
    for i, cid in enumerate(ids, start=1):
        if cid in relevant:
            return i
    return None


def _run_modes_for_chunk_size(
    *,
    chunk_size: int,
    modes: list[Mode],
    cases: list[RetrievalEvalCase],
    service: EmbeddingService,
    tokenizer: Any,
    cfg: Settings,
    docs_dir: Path,
    final_k: int,
    cand_k: int,
    kw_k: int,
    rrf_k: int,
    passes: int,
) -> list[dict[str, Any]]:
    identity = service.get_model_identity()
    with tempfile.TemporaryDirectory() as tmp:
        with Store(
            Path(tmp) / "cmp.duckdb",
            offline=identity.is_fixture,
            settings=cfg,
            embedding_model=identity.storage_model_id,
            embedding_dimension=identity.embedding_dimension,
            load_embedding_model=False,
        ) as store:
            t0 = time.perf_counter()
            ingest(
                store,
                docs_dir,
                settings=cfg,
                tokenizer=tokenizer,
                chunk_size=chunk_size,
                chunk_overlap=CHUNK_OVERLAP,
                generate_embeddings=False,
            )
            ingest_ms = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            store.embed_pending_documents(service)
            embed_ms = (time.perf_counter() - t0) * 1000.0
            if not store.check_integrity(
                embedding_model=identity.storage_model_id,
                embedding_dimension=identity.embedding_dimension,
            )["is_clean"]:
                raise RuntimeError("Comparison DuckDB failed integrity check")

            fts_ms = store.rebuild_fts_index() if any(m != "vector" for m in modes) else 0.0
            resolved, unresolved = resolve_gold_tolerant(store, cases)
            docs = store.list_documents()
            total_chunks = sum(d.chunk_count for d in docs)

            results: list[dict[str, Any]] = []
            for mode in modes:

                def _req(q: str, mode: Mode = mode) -> RetrievalRequest:
                    return RetrievalRequest(
                        query=q,
                        retrieval_mode=mode,
                        candidate_top_k=cand_k,
                        keyword_top_k=kw_k,
                        final_top_k=final_k,
                        rrf_k=rrf_k,
                    )

                for case in cases[:3]:  # documented warm-up (not timed, not scored)
                    retrieve(store, _req(case.query), service)

                lat_total: list[float] = []
                lat_db: list[float] = []
                lat_emb: list[float] = []
                per_query: list[dict[str, Any]] = []
                unsupported: list[dict[str, Any]] = []
                for p in range(passes):
                    for case in cases:
                        t_start = time.perf_counter()
                        res = retrieve(store, _req(case.query), service)
                        wall = (time.perf_counter() - t_start) * 1000.0
                        lat_total.append(wall)
                        lat_db.append(res.retrieval_latency_ms)
                        lat_emb.append(res.embedding_latency_ms)
                        if p != passes - 1:
                            continue
                        sel = res.selected_chunks
                        if not case.supported:
                            unsupported.append(
                                {
                                    "id": case.id,
                                    "status": res.status,
                                    "returned": len(sel),
                                    "top1_score": round(sel[0].score, 4) if sel else None,
                                    "top1_score_type": sel[0].score_type if sel else None,
                                }
                            )
                            continue
                        gold_files = {u.evidence_id: u.filename for u in case.gold_evidence}
                        m = score_query_results(sel, resolved[case.id], gold_files, k=final_k)
                        relevant = set().union(*resolved[case.id].values())
                        pool_rank = _first_rank([c.chunk_id for c in res.candidates], relevant)
                        per_query.append(
                            {
                                "id": case.id,
                                "category": case.category,
                                "query": case.query,
                                "status": res.status,
                                "retrieval_mode": res.retrieval_mode,
                                "first_relevant_rank": m["first_relevant_rank"],
                                "first_relevant_rank_in_candidate_pool": pool_rank,
                                "recall_at_1": m["recall_at_1"],
                                "recall_at_k": m["recall_at_k"],
                                "hit_rate_at_k": m["hit_rate_at_k"],
                                "mrr_at_k": m["mrr_at_k"],
                                "all_required_evidence_found": m["all_required_evidence_found"],
                                "matched_evidence_ids": m["matched_evidence_ids"],
                                "missing_evidence_ids": m["missing_evidence_ids"],
                                "retrieved_chunk_ids": m["retrieved_chunk_ids"],
                                "retrieved_filenames": [c.filename for c in sel],
                            }
                        )

                n = len(per_query)
                multi = [r for r in per_query if r["category"] == "multi_document"]
                by_cat: dict[str, dict[str, float | int]] = {}
                for cat in sorted({r["category"] for r in per_query}):
                    rows = [r for r in per_query if r["category"] == cat]
                    by_cat[cat] = {
                        "count": len(rows),
                        "recall_at_k": round(sum(r["recall_at_k"] for r in rows) / len(rows), 4),
                        "mrr_at_k": round(sum(r["mrr_at_k"] for r in rows) / len(rows), 4),
                    }
                results.append(
                    {
                        "chunk_size": chunk_size,
                        "chunk_overlap": CHUNK_OVERLAP,
                        "retrieval_mode": mode,
                        "evaluation_cutoff": final_k,
                        "candidate_top_k": cand_k,
                        "keyword_top_k": kw_k,
                        "rrf_k": rrf_k if mode == "hybrid" else None,
                        "answerable_queries": n,
                        "unsupported_queries": len(unsupported),
                        "gold_evidence_units": sum(len(c.gold_evidence) for c in cases),
                        "unresolved_gold_anchors": unresolved,
                        "indexed_chunks": total_chunks,
                        "metrics": {
                            "recall_at_1": round(sum(r["recall_at_1"] for r in per_query) / n, 4),
                            "recall_at_k": round(sum(r["recall_at_k"] for r in per_query) / n, 4),
                            "hit_rate_at_k": round(
                                sum(r["hit_rate_at_k"] for r in per_query) / n, 4
                            ),
                            "mrr_at_k": round(sum(r["mrr_at_k"] for r in per_query) / n, 4),
                            "multi_document_coverage_at_k": round(
                                sum(1 for r in multi if r["all_required_evidence_found"])
                                / max(1, len(multi)),
                                4,
                            ),
                        },
                        "metrics_by_category": by_cat,
                        "timing_ms": {
                            "ingest_and_chunk_ms": round(ingest_ms, 2),
                            "document_embedding_ms": round(embed_ms, 2),
                            "fts_index_build_ms": round(fts_ms, 2) if mode != "vector" else 0.0,
                            "observations": len(lat_total),
                            "passes": passes,
                            "end_to_end_median_ms": round(statistics.median(lat_total), 3),
                            "end_to_end_p95_ms": round(_percentile(lat_total, 95), 3),
                            "db_search_median_ms": round(statistics.median(lat_db), 3),
                            "query_embedding_median_ms": round(statistics.median(lat_emb), 3),
                        },
                        "unsupported_query_results": unsupported,
                        "per_query_results": per_query,
                    }
                )
            return results


def _compare_to_baseline(results: list[dict[str, Any]]) -> dict[str, Any]:
    base = next(
        (r for r in results if (r["chunk_size"], r["retrieval_mode"]) == BASELINE_CONFIG),
        None,
    )
    if base is None:
        return {}
    base_rows = {r["id"]: r for r in base["per_query_results"]}
    out: dict[str, Any] = {}
    for r in results:
        key = f"{r['chunk_size']}/{r['retrieval_mode']}"
        improved, regressed, unchanged = [], [], []
        for row in r["per_query_results"]:
            b = base_rows[row["id"]]
            d = (row["recall_at_k"], row["mrr_at_k"])
            bd = (b["recall_at_k"], b["mrr_at_k"])
            (improved if d > bd else regressed if d < bd else unchanged).append(row["id"])
        out[key] = {"improved": improved, "regressed": regressed, "unchanged": unchanged}
    return out


def run_comparison(
    *,
    chunk_sizes: tuple[int, ...] = CHUNK_SIZES,
    modes: tuple[Mode, ...] = MODES,
    backend: Literal["bge", "fixture"] = "bge",
    local_files_only: bool | None = None,
    final_top_k: int = 4,
    candidate_top_k: int = 10,
    keyword_top_k: int = 10,
    rrf_k: int = 60,
    passes: int = 3,
    dataset_path: Path = ROOT / "eval" / "retrieval_queries.json",
    docs_dir: Path = ROOT / "data" / "sample_docs",
    settings: Settings | None = None,
) -> dict[str, Any]:
    cfg = settings or get_settings()
    cases = load_eval_dataset(dataset_path)
    t0 = time.perf_counter()
    if backend == "bge":
        service: EmbeddingService = BGEEmbeddingService(
            model_name=cfg.embedding_model,
            expected_dimension=cfg.embedding_dimension,
            device="cpu",
            local_files_only=local_files_only,
        )
        service._get_model()
    else:
        service = OfflineHashEmbeddingService(embedding_dimension=cfg.embedding_dimension)
    model_load_ms = (time.perf_counter() - t0) * 1000.0
    identity = service.get_model_identity()
    tokenizer = (
        DeterministicTestTokenizer()
        if identity.is_fixture
        else load_hf_tokenizer(identity.model_name, local_files_only=local_files_only)
    )

    results: list[dict[str, Any]] = []
    for size in chunk_sizes:
        results.extend(
            _run_modes_for_chunk_size(
                chunk_size=size,
                modes=list(modes),
                cases=cases,
                service=service,
                tokenizer=tokenizer,
                cfg=cfg,
                docs_dir=docs_dir,
                final_k=final_top_k,
                cand_k=candidate_top_k,
                kw_k=keyword_top_k,
                rrf_k=rrf_k,
                passes=passes,
            )
        )

    corpus = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        for p in sorted(docs_dir.iterdir())
        if p.is_file()
    }
    return {
        "evaluation_mode": "FIXTURE_ONLY" if identity.is_fixture else "REAL_BGE",
        "evaluated_commit": _git_commit(),
        "environment": _env_info(),
        "model_identity": identity.model_dump(mode="json"),
        "reproducibility": {
            "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            "corpus_file_sha256_prefix": corpus,
            "total_questions": len(cases),
            "answerable_questions": sum(c.supported for c in cases),
            "unsupported_questions": sum(not c.supported for c in cases),
        },
        "decision_criteria": DECISION_CRITERIA,
        "timing_methodology": {
            "timer": "time.perf_counter (monotonic, high resolution)",
            "model_load_ms_excluded_from_query_latency": round(model_load_ms, 2),
            "warmup": "first 3 queries executed once per (chunk size, mode) before timing",
            "passes": passes,
            "end_to_end": "wall time of retrieve(): scope + query embedding + DB search + fusion",
            "not_included": "LLM generation, workflow, evidence validation",
            "caveat": "Small sample; medians/p95 are descriptive, not statistical claims.",
        },
        "results": results,
        "query_level_vs_baseline_350_vector": _compare_to_baseline(results),
    }


CSV_FIELDS = [
    "chunk_size",
    "retrieval_mode",
    "indexed_chunks",
    "answerable_queries",
    "unsupported_queries",
    "recall_at_1",
    "recall_at_k",
    "hit_rate_at_k",
    "mrr_at_k",
    "multi_document_coverage_at_k",
    "end_to_end_median_ms",
    "end_to_end_p95_ms",
    "db_search_median_ms",
    "fts_index_build_ms",
    "observations",
    "unresolved_gold_anchors",
]


def write_reports(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "retrieval_comparison.json"
    csv_path = output_dir / "retrieval_comparison.csv"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in report["results"]:
            row = {
                "chunk_size": r["chunk_size"],
                "retrieval_mode": r["retrieval_mode"],
                "indexed_chunks": r["indexed_chunks"],
                "answerable_queries": r["answerable_queries"],
                "unsupported_queries": r["unsupported_queries"],
                **r["metrics"],
                "end_to_end_median_ms": r["timing_ms"]["end_to_end_median_ms"],
                "end_to_end_p95_ms": r["timing_ms"]["end_to_end_p95_ms"],
                "db_search_median_ms": r["timing_ms"]["db_search_median_ms"],
                "fts_index_build_ms": r["timing_ms"]["fts_index_build_ms"],
                "observations": r["timing_ms"]["observations"],
                "unresolved_gold_anchors": len(r["unresolved_gold_anchors"]),
            }
            w.writerow(row)
    return json_path, csv_path


def format_table(report: dict[str, Any]) -> str:
    k = report["results"][0]["evaluation_cutoff"]
    lines = [
        f"=== RETRIEVAL COMPARISON ({report['evaluation_mode']}) K={k} ===",
        f"{'chunk':>5} {'mode':<7} {'chunks':>6} {'R@1':>6} {'R@' + str(k):>6} "
        f"{'MRR@' + str(k):>7} {'MDC@' + str(k):>6} {'med_ms':>8} {'p95_ms':>8}",
    ]
    for r in report["results"]:
        m, t = r["metrics"], r["timing_ms"]
        lines.append(
            f"{r['chunk_size']:>5} {r['retrieval_mode']:<7} {r['indexed_chunks']:>6} "
            f"{m['recall_at_1']:>6.4f} {m['recall_at_k']:>6.4f} {m['mrr_at_k']:>7.4f} "
            f"{m['multi_document_coverage_at_k']:>6.4f} {t['end_to_end_median_ms']:>8.2f} "
            f"{t['end_to_end_p95_ms']:>8.2f}"
        )
    for r in report["results"]:
        for q in r["per_query_results"]:
            if q["id"] == "R13":
                lines.append(
                    f"R13 {r['chunk_size']}/{r['retrieval_mode']}: "
                    f"rank@{k}={q['first_relevant_rank']} pool_rank="
                    f"{q['first_relevant_rank_in_candidate_pool']}"
                )
    lines.append("RETRIEVAL_COMPARISON_OK")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ResearchLens Phase 7A retrieval comparison.")
    ap.add_argument("--backend", choices=["bge", "fixture"], default="bge")
    ap.add_argument("--mode", choices=list(MODES), default=None)
    ap.add_argument("--chunk-size", type=int, default=None)
    ap.add_argument("--compare-all", action="store_true")
    ap.add_argument("--final-top-k", type=int, default=4)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--local-files-only", action="store_true", default=None)
    ap.add_argument("--json", action="store_true", help="Single JSON document on stdout.")
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.compare_all:
        sizes, modes = CHUNK_SIZES, MODES
    else:
        sizes = (args.chunk_size or get_settings().chunk_size,)
        modes = (args.mode or "vector",)
    if args.final_top_k <= 0 or args.passes <= 0 or any(s <= CHUNK_OVERLAP for s in sizes):
        print("error: invalid --final-top-k/--passes/--chunk-size", file=sys.stderr)
        return 2

    if args.json:
        import logging

        logging.getLogger("agno").setLevel(logging.WARNING)
    try:
        report = run_comparison(
            chunk_sizes=sizes,
            modes=modes,
            backend=args.backend,
            local_files_only=args.local_files_only,
            final_top_k=args.final_top_k,
            candidate_top_k=max(10, args.final_top_k),
            keyword_top_k=max(10, args.final_top_k),
            passes=args.passes,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: comparison failed: {exc}", file=sys.stderr)
        return 1
    if args.output_dir is not None:
        jp, cp = write_reports(report, args.output_dir)
        print(f"wrote {jp.name}, {cp.name}", file=sys.stderr)
    if args.json:
        print(json.dumps(report))
    else:
        print(format_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
