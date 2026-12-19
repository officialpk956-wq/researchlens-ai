"""Lightweight sanitized JSONL run-metrics logger for ResearchLens AI.

Design invariants:
- Writes exactly ONE sanitized JSON line per logical application run to an application-controlled
  path (default: ``runtime/runs.jsonl``, excluded from Git).
- Uses ``ExecutionMetrics`` as the sole source of truth (never fabricates metrics).
- Never logs API keys, Authorization headers, environment variables, raw user queries,
  or raw document text.
- Thread-safe file appends; logging failures never crash or lose the application answer.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.agents.provider import redact_secrets
from src.config import ROOT
from src.schemas import FinalResponse

logger = logging.getLogger(__name__)

DEFAULT_RUNS_LOG_PATH = ROOT / "runtime" / "runs.jsonl"
_WRITE_LOCK = threading.Lock()


def build_sanitized_run_record(
    response: FinalResponse,
    *,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Build a strictly sanitized, secret-free telemetry dictionary from a ``FinalResponse``."""
    m = response.execution_metrics
    return {
        "run_id": m.run_id,
        "session_id": session_id or "",
        "timestamp": datetime.now(UTC).isoformat(),
        "route": m.route or response.route.value,
        "status": response.status,
        "agents_used": list(response.agents_used),
        "workflow_steps": list(m.steps_executed),
        "tools_used": list(response.tools_used),
        "llm_call_count": m.llm_call_count,
        "retrieval_count": m.retrieval_count,
        "calculator_call_count": m.calculator_call_count,
        "lookup_call_count": m.lookup_call_count,
        "repair_count": m.repair_count,
        "provider_retry_count": m.provider_retry_count,
        "requested_model": redact_secrets(m.requested_model),
        "actual_model": redact_secrets(m.model_id),
        "retrieval_path": m.retrieval_path,
        "total_latency_ms": m.latency_ms,
        "error_category": m.provider_error_category,
    }


def record_run_metrics(
    response: FinalResponse,
    *,
    session_id: str | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Append one sanitized JSONL summary line for a completed workflow run.

    Failures are caught and logged as warnings so user answers are never lost.
    """
    record = build_sanitized_run_record(response, session_id=session_id)
    target = log_path or DEFAULT_RUNS_LOG_PATH
    try:
        line = redact_secrets(json.dumps(record, separators=(",", ":"), ensure_ascii=True))
        with _WRITE_LOCK:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except OSError as exc:
        logger.warning("Failed to append run metrics to %s: %s", target, exc)
    return record
