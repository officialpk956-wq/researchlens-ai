"""Phase 7B bounded free-model selection evaluator (routing + tool-calling probes).

Uses the existing Agno OpenRouter provider adapter, request-accounting wrapper, and hard
``InferenceBudget`` cap. Evaluates deterministic fast paths separately so models are never
credited for queries that bypass LLM classification.

Usage:
    .venv\\Scripts\\python.exe -m eval.model_selection_eval --local-files-only
    .venv\\Scripts\\python.exe -m eval.model_selection_eval --json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from agno.models.base import Model

from src.agents.coordinator import build_coordinator_prompt, create_coordinator_agent
from src.agents.general_agent import build_general_prompt, create_general_agent
from src.agents.provider import (
    InferenceBudget,
    ModelCallTracker,
    ProviderExecutionError,
    create_llm_model,
    instrument_model_for_tracking,
    redact_secrets,
    run_agent_for_schema,
)
from src.agents.retriever_agent import build_research_prompt, create_research_agent
from src.config import (
    ALLOWED_LLM_PROVIDERS,
    GROQ_FREE_MODEL_ALLOWLIST,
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
from src.schemas import (
    CandidateResearchOutput,
    GeneralAnswerOutput,
    RoutingDecision,
)
from src.tools.calculator import make_calculator_tool
from src.tools.search_documents import SearchDocumentsInput, search_documents
from src.workflow import detect_fast_path

ModelFactoryForId = Callable[[str], Model]

_ABORT_CANDIDATE_ERRORS = {
    "missing_api_key",
    "authentication_error",
    "insufficient_credits",
    "access_restricted",
    "daily_quota_exhausted",
    "model_unavailable",
    "budget_exhausted",
}

_ABORT_RUN_ERRORS = {
    "daily_quota_exhausted",
    "authentication_error",
    "insufficient_credits",
}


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


def evaluate_fast_paths(fast_path_checks: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate deterministic fast paths separately (0 LLM calls)."""
    results: list[dict[str, Any]] = []
    passed = 0
    for item in fast_path_checks:
        detected = detect_fast_path(item["query"])
        kind = detected[0] if detected is not None else None
        ok = kind == item["expected_fast_path"]
        if ok:
            passed += 1
        results.append(
            {
                "id": item["id"],
                "query": item["query"],
                "expected_fast_path": item["expected_fast_path"],
                "actual_fast_path": kind,
                "passed": ok,
                "llm_calls": 0,
            }
        )
    return {
        "passed": passed,
        "total": len(fast_path_checks),
        "rate": round(passed / max(1, len(fast_path_checks)), 4),
        "llm_calls": 0,
        "results": results,
    }


def _make_live_factory(
    settings: Settings,
    provider: LLMProvider,
    *,
    http_client: Any | None = None,
) -> ModelFactoryForId:
    def _factory(model_id: str) -> Model:
        if not is_allowed_provider_model(provider, model_id):
            raise ValueError(
                f"Model {model_id!r} violates free-only policy for provider {provider!r}."
            )
        return create_llm_model(
            settings,
            provider=provider,
            model_id=model_id,
            http_client=http_client,
        )

    return _factory


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist a JSON report so interruptions preserve completed candidates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _progress(msg: str) -> None:
    """Emit concise sanitized progress on stderr without polluting JSON stdout."""
    print(f"[model_selection] {redact_secrets(msg)}", file=sys.stderr, flush=True)


def _evaluate_candidate(
    *,
    candidate: dict[str, Any],
    routing_queries: list[dict[str, Any]],
    tool_probes: list[dict[str, Any]],
    store: Store,
    embedder: EmbeddingService,
    model_factory_for_id: ModelFactoryForId,
    total_budget: InferenceBudget,
    per_candidate_cap: int,
    max_repair_attempts: int = 1,
    max_transient_retries: int = 1,
    sleep_fn: Callable[[float], None] = time.sleep,
    emit_progress: bool = False,
    pre_aborted_reason: str | None = None,
) -> dict[str, Any]:
    model_id = str(candidate["id"])
    if not is_allowed_free_model(model_id):
        raise ValueError(f"Candidate {model_id!r} violates the free-only policy.")

    cand_budget = InferenceBudget(
        min(per_candidate_cap, max(1, total_budget.remaining)) if not total_budget.exhausted else 1,
        label=model_id,
    )
    docs = store.list_documents()

    routing_rows: list[dict[str, Any]] = []
    tool_rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    returned_models: set[str] = set()
    error_counts: dict[str, int] = {}
    aborted_reason: str | None = pre_aborted_reason
    total_http_requests = 0

    def _consume_both_and_wrap(tracker: ModelCallTracker) -> Model:
        # Wrap with per-candidate budget and total budget before invoking.
        model = model_factory_for_id(model_id)
        tracked = instrument_model_for_tracking(model, tracker, budget=cand_budget)
        inner_invoke = tracked.invoke

        def _guarded_invoke(*args: Any, **kwargs: Any) -> Any:
            total_budget.consume(1)
            return inner_invoke(*args, **kwargs)

        tracked.invoke = _guarded_invoke  # type: ignore[method-assign]
        return tracked

    # 1. Classifier-eligible routing queries (15 queries across all 6 routes)
    if emit_progress:
        _progress(
            f"START candidate={model_id} (cap={cand_budget.max_requests}, "
            f"total_remaining={total_budget.remaining})"
        )
    for item in routing_queries:
        if aborted_reason is not None or total_budget.exhausted or cand_budget.exhausted:
            reason = aborted_reason or "budget_exhausted"
            error_counts[reason] = error_counts.get(reason, 0) + 1
            routing_rows.append(
                {
                    "id": item["id"],
                    "expected_route": item["expected_route"],
                    "actual_route": None,
                    "route_correct": False,
                    "first_attempt_valid": False,
                    "valid_after_repair": False,
                    "failure_type": reason,
                    "http_requests": 0,
                    "repairs": 0,
                    "retries": 0,
                    "latency_ms": 0.0,
                    "requested_model": model_id,
                    "returned_model": None,
                }
            )
            continue

        tracker = ModelCallTracker(requested_model=model_id)
        t0 = time.perf_counter()
        try:
            model = _consume_both_and_wrap(tracker)
            agent = create_coordinator_agent(model)
            prompt = build_coordinator_prompt(item["query"], docs, None)
            decision, _ = run_agent_for_schema(
                agent,
                prompt,
                RoutingDecision,
                tracker,
                max_repair_attempts=max_repair_attempts,
                max_transient_retries=max_transient_retries,
                sleep_fn=sleep_fn,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)
            total_http_requests += tracker.llm_call_count
            if tracker.reported_model:
                returned_models.add(tracker.reported_model)
            route_ok = decision.route.value == item["expected_route"]
            first_ok = tracker.repair_count == 0
            failure_type = "none" if route_ok else "semantic_routing_error"
            if not route_ok:
                error_counts[failure_type] = error_counts.get(failure_type, 0) + 1
            routing_rows.append(
                {
                    "id": item["id"],
                    "expected_route": item["expected_route"],
                    "actual_route": decision.route.value,
                    "route_correct": route_ok,
                    "first_attempt_valid": first_ok,
                    "valid_after_repair": True,
                    "failure_type": failure_type,
                    "http_requests": tracker.llm_call_count,
                    "repairs": tracker.repair_count,
                    "retries": tracker.provider_retry_count,
                    "latency_ms": round(elapsed_ms, 2),
                    "requested_model": model_id,
                    "returned_model": tracker.reported_model or None,
                }
            )
            if emit_progress:
                _progress(
                    f"  {model_id} {item['id']}: route={decision.route.value} "
                    f"ok={route_ok} calls={tracker.llm_call_count} "
                    f"cand_used={cand_budget.used}/{cand_budget.max_requests}"
                )
        except ProviderExecutionError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            total_http_requests += tracker.llm_call_count
            error_counts[exc.category] = error_counts.get(exc.category, 0) + 1
            if exc.category in _ABORT_CANDIDATE_ERRORS:
                aborted_reason = exc.category
            routing_rows.append(
                {
                    "id": item["id"],
                    "expected_route": item["expected_route"],
                    "actual_route": None,
                    "route_correct": False,
                    "first_attempt_valid": False,
                    "valid_after_repair": False,
                    "failure_type": exc.category,
                    "error_message": redact_secrets(exc.safe_message),
                    "http_requests": tracker.llm_call_count,
                    "repairs": tracker.repair_count,
                    "retries": tracker.provider_retry_count,
                    "latency_ms": round(elapsed_ms, 2),
                    "requested_model": model_id,
                    "returned_model": tracker.reported_model or None,
                }
            )
            if emit_progress:
                _progress(
                    f"  {model_id} {item['id']}: ERROR={exc.category} "
                    f"calls={tracker.llm_call_count} "
                    f"cand_used={cand_budget.used}/{cand_budget.max_requests}"
                )

    # 2. Shared tool-calling probes (calculator + search_documents)
    for probe in tool_probes:
        if aborted_reason is not None or total_budget.exhausted or cand_budget.exhausted:
            reason = aborted_reason or "budget_exhausted"
            error_counts[reason] = error_counts.get(reason, 0) + 1
            tool_rows.append(
                {
                    "id": probe["id"],
                    "agent_role": probe["agent_role"],
                    "expected_tool": probe["expected_tool"],
                    "tool_invoked": False,
                    "tool_execution_usable": False,
                    "success": False,
                    "failure_type": reason,
                    "http_requests": 0,
                    "latency_ms": 0.0,
                    "requested_model": model_id,
                    "returned_model": None,
                }
            )
            continue

        tracker = ModelCallTracker(requested_model=model_id)
        t0 = time.perf_counter()
        tool_invoked = False
        tool_usable = False

        try:
            model = _consume_both_and_wrap(tracker)
            if probe["agent_role"] == "general_calculator":
                expected_val = float(probe["expected_numeric_result"])

                def tracked_calculator(
                    expression: str,
                    precision: int | None = None,
                    _expected: float = expected_val,
                ) -> dict[str, Any]:
                    """Evaluate a restricted arithmetic expression deterministically."""
                    nonlocal tool_invoked, tool_usable
                    tool_invoked = True
                    out = make_calculator_tool()(expression, precision=precision)
                    if out.get("success") and out.get("value") is not None:
                        if abs(float(out["value"]) - _expected) <= 1e-4:
                            tool_usable = True
                    return out

                agent = create_general_agent(model, tools=[tracked_calculator], tool_call_limit=2)
                prompt = build_general_prompt(probe["query"], allow_calculator=True)
                run_agent_for_schema(
                    agent,
                    prompt,
                    GeneralAnswerOutput,
                    tracker,
                    max_repair_attempts=max_repair_attempts,
                    max_transient_retries=max_transient_retries,
                    sleep_fn=sleep_fn,
                )
            else:
                expected_file = str(probe["expected_filename"])
                expected_sub = str(probe["expected_evidence_substring"])

                def search_documents_tool(
                    query: str,
                    document_ids: list[str] | None = None,
                    filenames: list[str] | None = None,
                    top_k: int | None = None,
                    _exp_file: str = expected_file,
                    _exp_sub: str = expected_sub,
                ) -> dict[str, Any]:
                    """Search authorized knowledge-base documents."""
                    nonlocal tool_invoked, tool_usable
                    tool_invoked = True
                    res = search_documents(
                        store,
                        embedder,
                        SearchDocumentsInput(
                            query=query,
                            document_ids=document_ids,
                            filenames=filenames,
                            top_k=top_k,
                        ),
                    )
                    if res.status == "ok" and any(
                        c.filename == _exp_file and _exp_sub in c.text for c in res.selected_chunks
                    ):
                        tool_usable = True
                    return res.model_dump(mode="json")

                agent = create_research_agent(model, search_documents_tool, tool_call_limit=2)
                prompt = build_research_prompt(
                    probe["query"], is_hybrid=False, effective_scope=None
                )
                run_agent_for_schema(
                    agent,
                    prompt,
                    CandidateResearchOutput,
                    tracker,
                    max_repair_attempts=max_repair_attempts,
                    max_transient_retries=max_transient_retries,
                    sleep_fn=sleep_fn,
                )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)
            total_http_requests += tracker.llm_call_count
            if tracker.reported_model:
                returned_models.add(tracker.reported_model)
            ok = tool_invoked and tool_usable
            fail_type = (
                "none"
                if ok
                else ("missing_tool_call" if not tool_invoked else "unusable_tool_arguments")
            )
            if not ok:
                error_counts[fail_type] = error_counts.get(fail_type, 0) + 1
            tool_rows.append(
                {
                    "id": probe["id"],
                    "agent_role": probe["agent_role"],
                    "expected_tool": probe["expected_tool"],
                    "tool_invoked": tool_invoked,
                    "tool_execution_usable": tool_usable,
                    "success": ok,
                    "failure_type": fail_type,
                    "http_requests": tracker.llm_call_count,
                    "latency_ms": round(elapsed_ms, 2),
                    "requested_model": model_id,
                    "returned_model": tracker.reported_model or None,
                }
            )
            if emit_progress:
                _progress(
                    f"  {model_id} {probe['id']}: tool_ok={ok} calls={tracker.llm_call_count} "
                    f"cand_used={cand_budget.used}/{cand_budget.max_requests}"
                )
        except ProviderExecutionError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            total_http_requests += tracker.llm_call_count
            error_counts[exc.category] = error_counts.get(exc.category, 0) + 1
            if exc.category in _ABORT_CANDIDATE_ERRORS:
                aborted_reason = exc.category
            tool_rows.append(
                {
                    "id": probe["id"],
                    "agent_role": probe["agent_role"],
                    "expected_tool": probe["expected_tool"],
                    "tool_invoked": tool_invoked,
                    "tool_execution_usable": tool_usable,
                    "success": False,
                    "failure_type": exc.category,
                    "error_message": redact_secrets(exc.safe_message),
                    "http_requests": tracker.llm_call_count,
                    "latency_ms": round(elapsed_ms, 2),
                    "requested_model": model_id,
                    "returned_model": tracker.reported_model or None,
                }
            )
            if emit_progress:
                _progress(
                    f"  {model_id} {probe['id']}: ERROR={exc.category} "
                    f"calls={tracker.llm_call_count} "
                    f"cand_used={cand_budget.used}/{cand_budget.max_requests}"
                )

    n_rt = len(routing_queries)
    n_tp = len(tool_probes)
    rt_correct = sum(1 for r in routing_rows if r["route_correct"])
    rt_first_valid = sum(1 for r in routing_rows if r["first_attempt_valid"])
    rt_post_repair = sum(1 for r in routing_rows if r["valid_after_repair"])
    tp_success = sum(1 for r in tool_rows if r["success"])

    _blocked_failures = _ABORT_CANDIDATE_ERRORS | {"rate_limited", "connection_error", "timeout"}
    rt_completed = sum(1 for r in routing_rows if r["failure_type"] not in _blocked_failures)
    tp_completed = sum(1 for r in tool_rows if r["failure_type"] not in _blocked_failures)

    if aborted_reason == "daily_quota_exhausted":
        availability = (
            "unevaluated_daily_quota"
            if rt_completed == 0 and tp_completed == 0
            else "partial_daily_quota"
        )
    elif aborted_reason in {
        "model_unavailable",
        "authentication_error",
        "insufficient_credits",
    }:
        availability = "unavailable"
    elif aborted_reason == "budget_exhausted":
        availability = "partial_budget_stop"
    else:
        availability = "available"

    return {
        "model_id": model_id,
        "kind": candidate.get("kind", "explicit_free"),
        "availability": availability,
        "aborted_reason": aborted_reason,
        "returned_models_observed": sorted(returned_models),
        "routing_accuracy": {
            "numerator": rt_correct,
            "denominator": n_rt,
            "rate": round(rt_correct / max(1, n_rt), 4),
        },
        "completed_routing_accuracy": {
            "numerator": rt_correct,
            "denominator": rt_completed,
            "rate": round(rt_correct / rt_completed, 4) if rt_completed > 0 else None,
        },
        "first_attempt_schema_valid": {
            "numerator": rt_first_valid,
            "denominator": n_rt,
            "rate": round(rt_first_valid / max(1, n_rt), 4),
        },
        "post_repair_schema_valid": {
            "numerator": rt_post_repair,
            "denominator": n_rt,
            "rate": round(rt_post_repair / max(1, n_rt), 4),
        },
        "tool_call_success": {
            "numerator": tp_success,
            "denominator": n_tp,
            "rate": round(tp_success / max(1, n_tp), 4),
        },
        "completed_tool_call_success": {
            "numerator": tp_success,
            "denominator": tp_completed,
            "rate": round(tp_success / tp_completed, 4) if tp_completed > 0 else None,
        },
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else None,
        "http_inference_requests": total_http_requests,
        "error_breakdown": error_counts,
        "routing_results": routing_rows,
        "tool_probe_results": tool_rows,
    }


def select_best_candidate(candidate_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the highest-ranked available candidate using the pre-declared priority order."""
    viable = [c for c in candidate_reports if c["availability"] == "available"]
    if not viable:
        return {
            "selected_model": None,
            "provisional": True,
            "reason": "No candidate model completed full available live evaluation.",
        }

    def _rank_key(c: dict[str, Any]) -> tuple[float, float, float, float, int, float]:
        med = c["median_latency_ms"] if c["median_latency_ms"] is not None else 1e9
        is_explicit = 1 if c["kind"] == "explicit_free" else 0
        return (
            float(c["routing_accuracy"]["rate"]),
            float(c["first_attempt_schema_valid"]["rate"]),
            float(c["post_repair_schema_valid"]["rate"]),
            float(c["tool_call_success"]["rate"]),
            is_explicit,
            -float(med),
        )

    best = max(viable, key=_rank_key)
    has_blocked = any(c["availability"] != "available" for c in candidate_reports)
    rt = best["routing_accuracy"]
    fs = best["first_attempt_schema_valid"]
    tp = best["tool_call_success"]
    prefix = "Provisionally selected" if has_blocked else "Selected"
    return {
        "selected_model": best["model_id"],
        "kind": best["kind"],
        "provisional": has_blocked,
        "reason": (
            f"{prefix} {best['model_id']} ({best['kind']}) by pre-declared priority: "
            f"routing={rt['numerator']}/{rt['denominator']}, "
            f"first_schema={fs['numerator']}/{fs['denominator']}, "
            f"tools={tp['numerator']}/{tp['denominator']}, "
            f"median_ms={best['median_latency_ms']}."
        ),
    }


def run_model_selection(
    *,
    provider: LLMProvider | None = None,
    model_id: str | None = None,
    dataset_path: Path = ROOT / "eval" / "model_selection_queries.json",
    docs_dir: Path = ROOT / "data" / "sample_docs",
    candidate_ids: list[str] | None = None,
    embedding_backend: Literal["bge", "fixture"] = "bge",
    local_files_only: bool | None = None,
    max_requests: int = 140,
    per_candidate_cap: int = 35,
    settings: Settings | None = None,
    model_factory_for_id: ModelFactoryForId | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    checkpoint_path: Path | None = None,
    emit_progress: bool = False,
) -> dict[str, Any]:
    """Execute bounded single-provider model-selection evaluation (never mixes providers)."""
    cfg = settings or get_settings()
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()

    fast_path_summary = evaluate_fast_paths(raw["fast_path_checks"])

    explicit_ids: list[str] | None = None
    if model_id is not None:
        explicit_ids = [model_id.strip()]
    elif candidate_ids is not None:
        explicit_ids = [m.strip() for m in candidate_ids]

    if provider is not None:
        norm_prov = provider.strip().lower()
        if norm_prov not in ALLOWED_LLM_PROVIDERS:
            raise ValueError(
                f"Unsupported provider {provider!r}. Allowed: {', '.join(ALLOWED_LLM_PROVIDERS)}."
            )
        chosen_provider: LLMProvider = norm_prov  # type: ignore[assignment]
    elif explicit_ids:
        all_groq = all(is_allowed_groq_free_model(m) for m in explicit_ids)
        all_or = all(is_allowed_free_model(m) for m in explicit_ids)
        if all_groq and not all_or:
            chosen_provider = "groq"
        elif all_or and not all_groq:
            chosen_provider = "openrouter"
        else:
            raise ValueError(
                "Candidate models violate free-only policy or mix providers; specify --provider "
                "and approved models for a single provider."
            )
    else:
        chosen_provider = "openrouter"

    locked_cfg = cfg.model_copy(
        update={
            "llm_provider": chosen_provider,
            "llm_fallback_order": [chosen_provider],
        }
    )

    if explicit_ids is not None:
        known = {c["id"]: c for c in raw["candidate_models"]}
        candidates: list[dict[str, Any]] = []
        for mid in explicit_ids:
            if not is_allowed_provider_model(chosen_provider, mid):
                raise ValueError(
                    f"Model {mid!r} violates the free-only policy for provider {chosen_provider!r}."
                )
            candidates.append(
                known.get(
                    mid,
                    {
                        "id": mid,
                        "kind": "dynamic_router" if mid == "openrouter/free" else "explicit_free",
                    },
                )
            )
    elif chosen_provider == "groq":
        candidates = [{"id": mid, "kind": "explicit_free"} for mid in GROQ_FREE_MODEL_ALLOWLIST]
    else:
        candidates = list(raw["candidate_models"])

    # Check live credential availability when no mock/scripted factory is injected.
    if model_factory_for_id is None:
        try:
            locked_cfg.require_provider_api_key(chosen_provider)
        except (ValueError, RuntimeError) as exc:
            return {
                "execution_status": "blocked_missing_api_key",
                "blocker": redact_secrets(str(exc)),
                "evaluated_commit": _git_commit(),
                "environment": _env_info(),
                "provider": chosen_provider,
                "model": candidates[0]["id"] if len(candidates) == 1 else None,
                "dataset_version": raw["dataset_version"],
                "dataset_sha256": dataset_sha256,
                "selection_criteria": raw["selection_criteria"],
                "budget": {
                    "max_requests": max_requests,
                    "per_candidate_cap": per_candidate_cap,
                    "used_requests": 0,
                },
                "fast_path_evaluation": fast_path_summary,
                "candidates": [
                    {
                        "provider": chosen_provider,
                        "model_id": c["id"],
                        "kind": c.get("kind", "explicit_free"),
                        "availability": "blocked_missing_api_key",
                        "routing_accuracy": "TBD",
                        "first_attempt_schema_valid": "TBD",
                        "post_repair_schema_valid": "TBD",
                        "tool_call_success": "TBD",
                        "median_latency_ms": "TBD",
                        "http_inference_requests": 0,
                    }
                    for c in candidates
                ],
                "selection_decision": {
                    "selected_model": None,
                    "reason": (
                        f"Blocked: API key for provider '{chosen_provider}' is not configured."
                    ),
                },
            }

    factory = model_factory_for_id or _make_live_factory(locked_cfg, chosen_provider)
    total_budget = InferenceBudget(max_requests=max_requests, label="model_selection_total")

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

    with tempfile.TemporaryDirectory() as tmp:
        with Store(
            Path(tmp) / "model_sel.duckdb",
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

            cand_reports: list[dict[str, Any]] = []
            run_abort_reason: str | None = None
            for idx, cand in enumerate(candidates, start=1):
                cand_reports.append(
                    _evaluate_candidate(
                        candidate=cand,
                        routing_queries=raw["routing_queries"],
                        tool_probes=raw["tool_probes"],
                        store=store,
                        embedder=embedder,
                        model_factory_for_id=factory,
                        total_budget=total_budget,
                        per_candidate_cap=per_candidate_cap,
                        max_repair_attempts=int(raw["budget_derivation"]["max_repair_attempts"]),
                        max_transient_retries=int(
                            raw["budget_derivation"]["max_transient_retries"]
                        ),
                        sleep_fn=sleep_fn,
                        emit_progress=emit_progress,
                        pre_aborted_reason=run_abort_reason,
                    )
                )
                c_done = cand_reports[-1]
                c_done["provider"] = chosen_provider
                if c_done.get("aborted_reason") in _ABORT_RUN_ERRORS:
                    run_abort_reason = str(c_done["aborted_reason"])
                if emit_progress:
                    rt = c_done["routing_accuracy"]
                    tp = c_done["tool_call_success"]
                    _progress(
                        f"DONE {idx}/{len(candidates)} {c_done['model_id']}: "
                        f"avail={c_done['availability']} "
                        f"route={rt['numerator']}/{rt['denominator']} "
                        f"tools={tp['numerator']}/{tp['denominator']} "
                        f"http={c_done['http_inference_requests']} "
                        f"total_used={total_budget.used}/{max_requests}"
                    )
                if checkpoint_path is not None:
                    partial_report = {
                        "execution_status": (
                            "in_progress" if idx < len(candidates) else "completed"
                        ),
                        "evaluated_commit": _git_commit(),
                        "environment": _env_info(),
                        "provider": chosen_provider,
                        "model": candidates[0]["id"] if len(candidates) == 1 else None,
                        "dataset_version": raw["dataset_version"],
                        "dataset_sha256": dataset_sha256,
                        "selection_criteria": raw["selection_criteria"],
                        "budget": {
                            "max_requests": max_requests,
                            "per_candidate_cap": per_candidate_cap,
                            "used_requests": total_budget.used,
                            "exhausted": total_budget.exhausted,
                        },
                        "fast_path_evaluation": fast_path_summary,
                        "candidates": cand_reports,
                        "selection_decision": select_best_candidate(cand_reports),
                    }
                    _write_json_atomic(checkpoint_path, partial_report)

    return {
        "execution_status": "completed",
        "evaluated_commit": _git_commit(),
        "environment": _env_info(),
        "provider": chosen_provider,
        "model": candidates[0]["id"] if len(candidates) == 1 else None,
        "dataset_version": raw["dataset_version"],
        "dataset_sha256": dataset_sha256,
        "selection_criteria": raw["selection_criteria"],
        "budget": {
            "max_requests": max_requests,
            "per_candidate_cap": per_candidate_cap,
            "used_requests": total_budget.used,
            "exhausted": total_budget.exhausted,
        },
        "fast_path_evaluation": fast_path_summary,
        "candidates": cand_reports,
        "selection_decision": select_best_candidate(cand_reports),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ResearchLens Phase 7B free-model selection.")
    parser.add_argument(
        "--provider",
        choices=ALLOWED_LLM_PROVIDERS,
        default=None,
        help="Lock evaluation to one free provider (groq or openrouter).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Evaluate a single approved free model ID for the selected provider.",
    )
    parser.add_argument("--candidates", nargs="+", default=None)
    parser.add_argument("--backend", choices=("bge", "fixture"), default="bge")
    parser.add_argument("--local-files-only", action="store_true", default=None)
    parser.add_argument("--max-requests", type=int, default=140)
    parser.add_argument("--per-candidate-cap", type=int, default=35)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "eval" / "results" / "model_selection.json",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.json:
        logging.getLogger("agno").setLevel(logging.WARNING)

    try:
        report = run_model_selection(
            provider=args.provider,
            model_id=args.model,
            candidate_ids=args.candidates,
            embedding_backend=args.backend,
            local_files_only=args.local_files_only,
            max_requests=args.max_requests,
            per_candidate_cap=args.per_candidate_cap,
            checkpoint_path=args.output,
            emit_progress=True,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.output is not None:
        _write_json_atomic(args.output, report)

    if args.json:
        print(json.dumps(report))
    else:
        print(f"MODEL_SELECTION_STATUS: {report['execution_status']}")
        if report["execution_status"] == "blocked_missing_api_key":
            print(f"BLOCKER: {report['blocker']}", file=sys.stderr)
        else:
            for c in report["candidates"]:
                rt = c["routing_accuracy"]
                fs = c["first_attempt_schema_valid"]
                tp = c["tool_call_success"]
                print(
                    f"  {c['model_id']} ({c['kind']}): avail={c['availability']} "
                    f"route={rt['numerator']}/{rt['denominator']} "
                    f"first_json={fs['numerator']}/{fs['denominator']} "
                    f"tools={tp['numerator']}/{tp['denominator']} "
                    f"med_ms={c['median_latency_ms']} http={c['http_inference_requests']}"
                )
            print(f"DECISION: {report['selection_decision']}")
    return 0 if report["execution_status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
