"""Phase 7B live production-workflow end-to-end evaluator (10 fixed cases, hard budget).

Exercises the REAL authoritative native Agno Workflow (``src.workflow``), isolated DuckDB,
cached BGE retrieval (350/50 vector baseline), calculator, doc_lookup, evidence validation,
and final-response rendering against synthetic documents only.

Usage:
    .venv\\Scripts\\python.exe -m eval.end_to_end_eval --model openrouter/free --local-files-only
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

from src.agents.provider import InferenceBudget, redact_secrets
from src.config import (
    ALLOWED_LLM_PROVIDERS,
    ROOT,
    LLMProvider,
    Settings,
    get_settings,
    is_allowed_free_model,
    is_allowed_groq_free_model,
    is_allowed_provider_model,
)
from src.rag.chunking import DeterministicTestTokenizer, load_hf_tokenizer
from src.rag.embeddings import (
    BGEEmbeddingService,
    EmbeddingService,
    OfflineHashEmbeddingService,
)
from src.rag.ingest import ingest
from src.rag.store import Store
from src.schemas import FinalResponse
from src.workflow import ModelFactory, build_workflow, run_query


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
    pkgs = ["agno", "duckdb", "openai", "httpx", "pydantic", "sentence-transformers"]
    info = {"python": sys.version.split()[0]}
    for pkg in pkgs:
        try:
            info[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            info[pkg] = "not-installed"
    return info


def evaluate_case_checks(case: dict[str, Any], resp: FinalResponse) -> list[str]:
    """Run deterministic contract checks on a FinalResponse and return failed check names."""
    failed: list[str] = []
    if resp.route.value != case["expected_route"]:
        failed.append(f"route:{resp.route.value}!={case['expected_route']}")
    if resp.status != case["expected_status"]:
        failed.append(f"status:{resp.status}!={case['expected_status']}")
    if resp.rag_used != case["expected_rag_used"]:
        failed.append(f"rag_used:{resp.rag_used}!={case['expected_rag_used']}")

    m = resp.execution_metrics
    if case["expected_zero_llm"] and m.llm_call_count != 0:
        failed.append(f"expected_zero_llm:got_{m.llm_call_count}")
    if not case["expected_rag_used"] and m.retrieval_count != 0:
        failed.append(f"unnecessary_retrieval:count={m.retrieval_count}")

    for agent in case["expected_agents"]:
        if agent not in resp.agents_used:
            failed.append(f"missing_agent:{agent}")
    for tool in case["expected_tools"]:
        if tool not in resp.tools_used:
            failed.append(f"missing_tool:{tool}")

    actual_sources = {c.filename for c in resp.retrieved_chunks}
    for src_name in case["expected_sources"]:
        if src_name not in actual_sources:
            failed.append(f"missing_source:{src_name}")
    for forbidden in case.get("forbidden_sources", []):
        if forbidden in actual_sources:
            failed.append(f"forbidden_source:{forbidden}")

    ans_low = resp.answer.lower()
    body_low = resp.answer.split("Evidence:")[0].lower()
    for needle in case.get("answer_contains_all", []):
        if needle.lower() not in ans_low:
            failed.append(f"answer_missing:{needle}")
    for bad in case.get("answer_excludes", []):
        if bad.lower() in ans_low:
            failed.append(f"answer_forbidden:{bad}")
    for bad in case.get("answer_body_excludes", []):
        if bad.lower() in body_low:
            failed.append(f"answer_body_forbidden:{bad}")

    if case["expected_rag_used"] and case["expected_status"] == "answered":
        if "Evidence:" not in resp.answer:
            failed.append("missing_evidence_section")
        if not resp.retrieved_chunks:
            failed.append("empty_retrieved_chunks")
        if not ("section=" in resp.answer or "page=" in resp.answer):
            failed.append("missing_location_metadata")

    return failed


def run_end_to_end_evaluation(
    *,
    provider: LLMProvider | None = None,
    model_id: str | None = None,
    dataset_path: Path = ROOT / "eval" / "end_to_end_queries.json",
    docs_dir: Path = ROOT / "data" / "sample_docs",
    embedding_backend: Literal["bge", "fixture"] = "bge",
    local_files_only: bool | None = None,
    max_requests: int = 45,
    settings: Settings | None = None,
    model_factory: ModelFactory | None = None,
    sleep_fn: Any | None = None,
    emit_progress: bool = False,
    case_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run end-to-end cases locked to a single free provider and model (never mixes providers)."""
    base_cfg = settings or get_settings()
    if provider is not None:
        norm_prov = provider.strip().lower()
        if norm_prov not in ALLOWED_LLM_PROVIDERS:
            raise ValueError(
                f"Unsupported provider {provider!r}. Allowed: {', '.join(ALLOWED_LLM_PROVIDERS)}."
            )
        chosen_provider: LLMProvider = norm_prov  # type: ignore[assignment]
    elif model_id is not None:
        if is_allowed_free_model(model_id):
            chosen_provider = "openrouter"
        elif is_allowed_groq_free_model(model_id):
            chosen_provider = "groq"
        else:
            chosen_provider = base_cfg.llm_provider
    else:
        chosen_provider = base_cfg.llm_provider

    chosen_model = (model_id or base_cfg.model_for_provider(chosen_provider)).strip()
    if not is_allowed_provider_model(chosen_provider, chosen_model):
        raise ValueError(
            f"Model {chosen_model!r} violates the free-only policy for provider "
            f"{chosen_provider!r}."
        )
    updates: dict[str, Any] = {
        "llm_provider": chosen_provider,
        "llm_fallback_order": [chosen_provider],
    }
    if chosen_provider == "groq":
        updates["groq_model"] = chosen_model
    else:
        updates["openrouter_model"] = chosen_model
    cfg = base_cfg.model_copy(update=updates)

    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    selected_cases = raw["cases"]
    if case_ids is not None:
        requested_ids = [cid.strip() for cid in case_ids if cid.strip()]
        available_ids = {c["id"] for c in raw["cases"]}
        unknown = [cid for cid in requested_ids if cid not in available_ids]
        if unknown:
            raise ValueError(f"Unknown E2E case IDs: {', '.join(unknown)}")
        requested_set = set(requested_ids)
        selected_cases = [c for c in raw["cases"] if c["id"] in requested_set]

    if model_factory is None:
        try:
            cfg.require_provider_api_key(chosen_provider)
        except (ValueError, RuntimeError) as exc:
            return {
                "execution_status": "blocked_missing_api_key",
                "blocker": redact_secrets(str(exc)),
                "evaluated_commit": _git_commit(),
                "environment": _env_info(),
                "provider": chosen_provider,
                "model": chosen_model,
                "requested_model": chosen_model,
                "dataset_version": raw["dataset_version"],
                "dataset_sha256": dataset_sha256,
                "qualitative_rubric_general": raw["qualitative_rubric_general"],
                "budget": {"max_requests": max_requests, "used_requests": 0},
                "summary": {
                    "passed": "TBD",
                    "total": len(selected_cases),
                    "http_inference_requests": 0,
                },
                "cases": [
                    {
                        "id": c["id"],
                        "label": c["label"],
                        "query": c["query"],
                        "status": "TBD",
                        "passed": "TBD",
                    }
                    for c in selected_cases
                ],
            }

    budget = InferenceBudget(max_requests=max_requests, label="end_to_end_eval")
    if embedding_backend == "fixture":
        tokenizer = DeterministicTestTokenizer()
        embedder: EmbeddingService = OfflineHashEmbeddingService(
            embedding_dimension=cfg.embedding_dimension
        )
    else:
        tokenizer = load_hf_tokenizer(cfg.embedding_model, local_files_only=local_files_only)
        embedder = BGEEmbeddingService(
            model_name=cfg.embedding_model,
            expected_dimension=cfg.embedding_dimension,
            local_files_only=local_files_only,
        )

    case_results: list[dict[str, Any]] = []
    passed = 0

    with tempfile.TemporaryDirectory() as tmp:
        with Store(
            Path(tmp) / "e2e_eval.duckdb",
            offline=(embedding_backend == "fixture"),
            settings=cfg,
            embedding_model=embedder.get_model_identity().storage_model_id,
            embedding_dimension=cfg.embedding_dimension,
            load_embedding_model=False,
        ) as store:
            ingest(
                store,
                docs_dir,
                settings=cfg,
                tokenizer=tokenizer,
                generate_embeddings=False,
            )
            store.embed_pending_documents(embedder)

            name_to_id = {d.filename: d.document_id for d in store.list_documents()}
            wf_kwargs: dict[str, Any] = {
                "model_factory": model_factory,
                "settings": cfg,
                "max_transient_retries": 1,
                "inference_budget": budget,
                "provider_budgets": {chosen_provider: budget},
            }
            if sleep_fn is not None:
                wf_kwargs["sleep_fn"] = sleep_fn
            workflow = build_workflow(store, embedder, **wf_kwargs)

            daily_quota_exhausted = False
            for case in selected_cases:
                allowed_ids: list[str] | None = None
                if case.get("allowed_filenames") is not None:
                    allowed_ids = [
                        name_to_id[fn] for fn in case["allowed_filenames"] if fn in name_to_id
                    ]

                if daily_quota_exhausted and not case.get("expected_zero_llm", False):
                    case_results.append(
                        {
                            "id": case["id"],
                            "label": case["label"],
                            "query": case["query"],
                            "passed": False,
                            "failed_checks": ["blocked_openrouter_daily_quota"],
                            "route": None,
                            "status": "error",
                            "agents_used": [],
                            "rag_used": False,
                            "tools_used": [],
                            "retrieved_sources": [],
                            "retrieved_chunk_ids": [],
                            "llm_call_count": 0,
                            "repair_count": 0,
                            "provider_retry_count": 0,
                            "retrieval_count": 0,
                            "retrieval_path": "none",
                            "latency_ms": 0.0,
                            "requested_model": chosen_model,
                            "returned_model": None,
                            "provider_error_category": "daily_quota_exhausted",
                            "deterministic_fallback_used": False,
                            "detected_purpose": "",
                            "execution_policy": None,
                            "budget_used": {},
                            "deadline_status": "ok",
                            "authorized_tools": [],
                            "guardrails_executed": [],
                            "guardrail_rejection_codes": [],
                            "deterministic_fact_recovery_attempted": False,
                            "deterministic_fact_recovery_used": False,
                            "recovered_fact_count": 0,
                            "fact_recovery_rejection_codes": [],
                            "answer_preview": (
                                "Skipped live LLM call: confirmed account-level daily quota "
                                "exhaustion earlier in this evaluation run."
                            ),
                        }
                    )
                    if emit_progress:
                        print(
                            f"[e2e] {case['id']} ({case['label']}): SKIPPED (daily quota)",
                            file=sys.stderr,
                            flush=True,
                        )
                    continue

                resp = run_query(workflow, case["query"], allowed_document_ids=allowed_ids)
                failed_checks = evaluate_case_checks(case, resp)
                ok = len(failed_checks) == 0
                if ok:
                    passed += 1
                m = resp.execution_metrics
                if m.provider_error_category == "daily_quota_exhausted":
                    daily_quota_exhausted = True
                if emit_progress:
                    print(
                        f"[e2e] {case['id']} ({case['label']}): pass={ok} route={resp.route.value} "
                        f"status={resp.status} llm={m.llm_call_count} "
                        f"budget={budget.used}/{max_requests}",
                        file=sys.stderr,
                        flush=True,
                    )
                case_results.append(
                    {
                        "id": case["id"],
                        "label": case["label"],
                        "query": case["query"],
                        "passed": ok,
                        "failed_checks": failed_checks,
                        "route": resp.route.value,
                        "status": resp.status,
                        "agents_used": resp.agents_used,
                        "rag_used": resp.rag_used,
                        "tools_used": resp.tools_used,
                        "retrieved_sources": [c.filename for c in resp.retrieved_chunks],
                        "retrieved_chunk_ids": [c.chunk_id for c in resp.retrieved_chunks],
                        "llm_call_count": m.llm_call_count,
                        "repair_count": m.repair_count,
                        "provider_retry_count": m.provider_retry_count,
                        "retrieval_count": m.retrieval_count,
                        "retrieval_path": m.retrieval_path,
                        "latency_ms": m.latency_ms,
                        "provider": chosen_provider,
                        "requested_model": m.requested_model or chosen_model,
                        "returned_model": m.model_id or None,
                        "provider_error_category": m.provider_error_category,
                        "deterministic_fallback_used": m.deterministic_fallback_used,
                        "detected_purpose": m.detected_purpose,
                        "execution_policy": (
                            m.execution_policy.model_dump(mode="json")
                            if m.execution_policy is not None
                            else None
                        ),
                        "budget_used": dict(m.budget_used),
                        "deadline_status": m.deadline_status,
                        "authorized_tools": list(m.authorized_tools),
                        "guardrails_executed": list(m.guardrails_executed),
                        "guardrail_rejection_codes": list(m.guardrail_rejection_codes),
                        "deterministic_fact_recovery_attempted": (
                            m.research_diagnostics.deterministic_fact_recovery_attempted
                            if m.research_diagnostics is not None
                            else False
                        ),
                        "deterministic_fact_recovery_used": (
                            m.research_diagnostics.deterministic_fact_recovery_used
                            if m.research_diagnostics is not None
                            else False
                        ),
                        "recovered_fact_count": (
                            m.research_diagnostics.recovered_fact_count
                            if m.research_diagnostics is not None
                            else 0
                        ),
                        "fact_recovery_rejection_codes": (
                            list(m.research_diagnostics.fact_recovery_rejection_codes)
                            if m.research_diagnostics is not None
                            else []
                        ),
                        "research_diagnostics": (
                            m.research_diagnostics.model_dump(mode="json")
                            if m.research_diagnostics is not None
                            else None
                        ),
                        "answer_preview": redact_secrets(resp.answer[:500]),
                    }
                )

    return {
        "execution_status": "completed",
        "evaluated_commit": _git_commit(),
        "environment": _env_info(),
        "provider": chosen_provider,
        "model": chosen_model,
        "requested_model": chosen_model,
        "dataset_version": raw["dataset_version"],
        "dataset_sha256": dataset_sha256,
        "qualitative_rubric_general": raw["qualitative_rubric_general"],
        "budget": {
            "max_requests": max_requests,
            "used_requests": budget.used,
            "exhausted": budget.exhausted,
        },
        "summary": {
            "passed": passed,
            "total": len(selected_cases),
            "rate": round(passed / max(1, len(selected_cases)), 4),
            "http_inference_requests": budget.used,
        },
        "cases": case_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ResearchLens Phase 7B live E2E evaluation.")
    parser.add_argument(
        "--provider",
        choices=ALLOWED_LLM_PROVIDERS,
        default=None,
        help="Lock evaluation to one free provider (groq or openrouter).",
    )
    parser.add_argument("--model", default=None, help="Approved free model ID for the provider.")
    parser.add_argument("--backend", choices=("bge", "fixture"), default="bge")
    parser.add_argument("--local-files-only", action="store_true", default=None)
    parser.add_argument("--max-requests", type=int, default=45)
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=None,
        help="Optional subset of E2E case IDs to execute (e.g. E05 E07 E10).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "eval" / "results" / "end_to_end.json",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.json:
        logging.getLogger("agno").setLevel(logging.WARNING)

    try:
        report = run_end_to_end_evaluation(
            provider=args.provider,
            model_id=args.model,
            embedding_backend=args.backend,
            local_files_only=args.local_files_only,
            max_requests=args.max_requests,
            emit_progress=True,
            case_ids=args.case_ids,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report))
    else:
        print(f"E2E_STATUS: {report['execution_status']}")
        if report["execution_status"] == "blocked_missing_api_key":
            print(f"BLOCKER: {report['blocker']}", file=sys.stderr)
        else:
            s = report["summary"]
            print(
                f"PASSED: {s['passed']}/{s['total']} | "
                f"HTTP_REQUESTS: {s['http_inference_requests']}"
            )
            for row in report["cases"]:
                tag = "PASS" if row["passed"] else "FAIL"
                print(
                    f"  [{tag}] {row['id']} ({row['label']}): route={row['route']} "
                    f"status={row['status']} llm={row['llm_call_count']} "
                    f"checks_failed={row['failed_checks']}"
                )
    if report["execution_status"] != "completed":
        return 2
    return 0 if report["summary"]["passed"] == report["summary"]["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
