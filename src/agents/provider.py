"""OpenRouter provider integration, error classification, bounded retries, and LLM call counting.

Uses native Agno ``OpenRouter`` (``agno.models.openrouter.OpenRouter``) and enforces:
- Free-only OpenRouter policy (``openrouter/free`` or verified ``:free`` models).
- Never logs, returns, or embeds API keys in traces, prompts, or error messages.
- Explicit provider error taxonomy without retrying 401/402/403 authentication/billing failures.
- Bounded retries with backoff for transient 429/5xx/timeout failures within a request deadline.
- Accurate counting of actual ``Model.invoke()`` calls (tool turns, interpretation turns,
  structured-output repairs, and provider retries).
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from agno.agent import Agent
from agno.models.base import Model
from agno.models.openrouter import OpenRouter
from agno.models.response import ModelResponse
from agno.run.base import RunStatus
from pydantic import BaseModel, ValidationError

from src.config import Settings, get_settings

TModel = TypeVar("TModel", bound=BaseModel)

ProviderErrorCategory = Literal[
    "missing_api_key",
    "authentication_error",
    "insufficient_credits",
    "access_restricted",
    "daily_quota_exhausted",
    "rate_limited",
    "provider_server_error",
    "connection_error",
    "timeout",
    "model_unavailable",
    "unsupported_tool_calling",
    "invalid_structured_output",
    "budget_exhausted",
    "unknown_provider_error",
]

_NON_RETRYABLE_CATEGORIES: set[str] = {
    "missing_api_key",
    "authentication_error",
    "insufficient_credits",
    "access_restricted",
    "daily_quota_exhausted",
    "model_unavailable",
    "unsupported_tool_calling",
    "budget_exhausted",
}

_TRANSIENT_CATEGORIES: set[str] = {
    "rate_limited",
    "provider_server_error",
    "connection_error",
    "timeout",
}

_SECRET_PATTERN = re.compile(r"sk-or-[A-Za-z0-9_-]{8,}")


def redact_secrets(text: str) -> str:
    """Scrub any accidental OpenRouter key substrings before logging or returning errors."""
    return _SECRET_PATTERN.sub("[REDACTED]", text)


class ProviderExecutionError(RuntimeError):
    """Structured provider error carrying a machine-readable category and safe message."""

    def __init__(
        self,
        category: ProviderErrorCategory,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        safe_msg = redact_secrets(message)
        super().__init__(safe_msg)
        self.category: ProviderErrorCategory = category
        self.safe_message = safe_msg
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


def _is_daily_quota_exhausted(exc: Exception, low_msg: str) -> bool:
    """Detect confirmed account-level daily quota exhaustion without flagging transient 429s.

    Prefers structured provider error metadata (``error.metadata.limit_source``), with a
    narrowly scoped fallback for OpenRouter's documented ``free-models-per-day`` message when
    an upstream wrapper flattens the error body into a string.
    """
    body = getattr(exc, "body", None)
    if body is None:
        resp = getattr(exc, "response", None)
        if resp is not None and hasattr(resp, "json"):
            try:
                body = resp.json()
            except Exception:  # noqa: BLE001
                body = None
    if isinstance(body, dict):
        err_obj = body.get("error") if isinstance(body.get("error"), dict) else body
        if isinstance(err_obj, dict):
            meta = err_obj.get("metadata")
            if isinstance(meta, dict):
                limit_source = str(meta.get("limit_source") or "").lower()
                if limit_source == "openrouter_free_tier_daily":
                    return True
                headers = meta.get("headers")
                if isinstance(headers, dict):
                    rem = str(headers.get("X-RateLimit-Remaining", "")).strip()
                    lim = str(headers.get("X-RateLimit-Limit", "")).strip()
                    if rem == "0" and lim and "per-day" in str(err_obj.get("message", "")).lower():
                        return True
            err_msg = str(err_obj.get("message") or "").lower()
            if "free-models-per-day" in err_msg:
                return True

    return "openrouter_free_tier_daily" in low_msg or "free-models-per-day" in low_msg


def classify_provider_exception(exc: Exception) -> ProviderExecutionError:
    """Map raw Agno/HTTP/OpenRouter exceptions into explicit ProviderErrorCategory values."""
    if isinstance(exc, ProviderExecutionError):
        return exc

    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        resp = getattr(exc, "response", None)
        status_code = getattr(resp, "status_code", None)

    retry_after: float | None = None
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    if isinstance(headers, dict):
        raw_ra = headers.get("retry-after") or headers.get("Retry-After")
        if raw_ra is not None:
            try:
                retry_after = max(0.0, float(raw_ra))
            except ValueError:
                retry_after = None

    msg = redact_secrets(str(exc) or type(exc).__name__)
    low = msg.lower()

    if "budget exhausted" in low or "budget_exhausted" in low:
        return ProviderExecutionError("budget_exhausted", msg)
    if isinstance(exc, TimeoutError) or "timeout" in low or "timed out" in low:
        return ProviderExecutionError("timeout", f"Provider request timed out: {msg}")
    if any(
        tok in low
        for tok in (
            "connection error",
            "connecterror",
            "proxyerror",
            "socks",
            "remoteprotocolerror",
            "connection reset",
            "connection aborted",
            "network is unreachable",
            "name or service not known",
            "getaddrinfo failed",
        )
    ):
        return ProviderExecutionError("connection_error", f"Provider connectivity error: {msg}")
    if status_code == 401 or "401" in low or "unauthorized" in low or "invalid api key" in low:
        return ProviderExecutionError(
            "authentication_error",
            "OpenRouter authentication failed (HTTP 401). Verify OPENROUTER_API_KEY.",
            status_code=401,
        )
    if status_code == 402 or "402" in low or "insufficient credits" in low:
        return ProviderExecutionError(
            "insufficient_credits",
            "OpenRouter rejected the request due to insufficient credits (HTTP 402).",
            status_code=402,
        )
    if status_code == 403 or "403" in low or "forbidden" in low:
        return ProviderExecutionError(
            "access_restricted",
            "OpenRouter denied access to the requested resource (HTTP 403).",
            status_code=403,
        )
    if status_code == 429 or "429" in low or "rate limit" in low:
        if _is_daily_quota_exhausted(exc, low):
            return ProviderExecutionError(
                "daily_quota_exhausted",
                "OpenRouter free-tier daily quota exhausted (HTTP 429, non-retryable).",
                status_code=429,
                retry_after_seconds=retry_after,
            )
        return ProviderExecutionError(
            "rate_limited",
            f"OpenRouter rate limit exceeded (HTTP 429): {msg}",
            status_code=429,
            retry_after_seconds=retry_after,
        )
    if status_code is not None and 500 <= int(status_code) < 600:
        return ProviderExecutionError(
            "provider_server_error",
            f"OpenRouter server error (HTTP {status_code}): {msg}",
            status_code=int(status_code),
        )
    if "tool" in low and (
        "unsupported" in low or "not supported" in low or "does not support" in low
    ):
        return ProviderExecutionError(
            "unsupported_tool_calling",
            f"Selected free model does not support native tool calling: {msg}",
        )
    if "model" in low and ("unavailable" in low or "not found" in low or "404" in low):
        return ProviderExecutionError(
            "model_unavailable",
            f"Requested free OpenRouter model is unavailable: {msg}",
            status_code=404,
        )
    if any(
        tok in low
        for tok in (
            "500",
            "502",
            "503",
            "504",
            "internal server error",
            "bad gateway",
            "service unavailable",
            "gateway timeout",
        )
    ):
        return ProviderExecutionError(
            "provider_server_error",
            f"OpenRouter upstream server error: {msg}",
        )
    return ProviderExecutionError("unknown_provider_error", f"Provider error: {msg}")


@dataclass
class ModelCallTracker:
    """Per-request counter recording actual provider Model.invoke() calls and metadata."""

    llm_call_count: int = 0
    provider_retry_count: int = 0
    repair_count: int = 0
    requested_model: str = ""
    reported_model: str = ""
    native_tool_calling_used: bool = False
    deterministic_fallback_used: bool = False
    provider_error_category: ProviderErrorCategory | None = None
    invocations: list[dict[str, Any]] = field(default_factory=list)


class InferenceBudget:
    """Thread-safe hard cap on actual model inference invocations (tools, repairs, retries)."""

    def __init__(self, max_requests: int, *, label: str = "evaluation") -> None:
        if max_requests <= 0:
            raise ValueError(f"max_requests must be positive, got {max_requests}")
        self.max_requests = int(max_requests)
        self.label = label
        self._used = 0
        self._lock = threading.Lock()

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self.max_requests - self._used)

    @property
    def exhausted(self) -> bool:
        with self._lock:
            return self._used >= self.max_requests

    def consume(self, count: int = 1) -> int:
        """Reserve ``count`` inference request(s) or raise non-retryable ``budget_exhausted``."""
        with self._lock:
            if self._used + count > self.max_requests:
                raise ProviderExecutionError(
                    "budget_exhausted",
                    f"Hard inference budget exhausted for {self.label}: "
                    f"{self._used}/{self.max_requests} request(s) already used.",
                )
            self._used += count
            return self._used


def instrument_model_for_tracking(
    model: Model,
    tracker: ModelCallTracker,
    *,
    budget: InferenceBudget | None = None,
) -> Model:
    """Attach a per-request invoke wrapper onto ``model`` to count every actual LLM call."""
    if not tracker.requested_model:
        tracker.requested_model = getattr(model, "id", "") or ""

    original_invoke = model.invoke

    def tracked_invoke(*args: Any, **kwargs: Any) -> ModelResponse:
        if budget is not None:
            budget.consume(1)
        tracker.llm_call_count += 1
        t0 = time.perf_counter()
        response = original_invoke(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if getattr(response, "tool_calls", None):
            tracker.native_tool_calling_used = True
        provider_data = getattr(response, "provider_data", None)
        if isinstance(provider_data, dict) and provider_data.get("model"):
            reported = str(provider_data["model"])
            if reported != "openrouter/free":
                tracker.reported_model = reported
        elif not tracker.reported_model:
            model_id = str(getattr(model, "id", "") or "")
            if model_id and model_id != "openrouter/free":
                tracker.reported_model = model_id
        tracker.invocations.append(
            {
                "model_id": getattr(model, "id", ""),
                "latency_ms": round(elapsed_ms, 2),
                "has_tool_calls": bool(getattr(response, "tool_calls", None)),
            }
        )
        return response

    model.invoke = tracked_invoke  # type: ignore[method-assign]
    return model


def create_openrouter_model(
    settings: Settings | None = None,
    *,
    http_client: Any | None = None,
) -> OpenRouter:
    """Create a validated free-only Agno OpenRouter model instance for live inference.

    Disables BOTH Agno-level retries (``retries=0``) and underlying OpenAI SDK retries
    (``max_retries=0``; OpenAI SDK otherwise defaults to ``DEFAULT_MAX_RETRIES=2``) so that
    retry policy is owned exclusively by ``run_agent_for_schema`` and ``llm_call_count``
    matches actual HTTP inference requests 1:1.
    """
    cfg = settings or get_settings()
    try:
        api_key = cfg.require_openrouter_api_key()
    except (ValueError, RuntimeError) as exc:
        raise ProviderExecutionError("missing_api_key", str(exc)) from exc

    kwargs: dict[str, Any] = {
        "id": cfg.openrouter_model,
        "api_key": api_key,
        "base_url": cfg.openrouter_base_url,
        "timeout": float(cfg.request_timeout),
        "retries": 0,
        "max_retries": 0,
    }
    if http_client is not None:
        kwargs["http_client"] = http_client
    return OpenRouter(**kwargs)


def strip_json_fences(raw: str) -> str:
    """Strip common Markdown code fences around JSON output."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def run_agent_for_schema(
    agent: Agent,
    prompt: str,
    schema: type[TModel],
    tracker: ModelCallTracker,
    *,
    max_repair_attempts: int = 1,
    max_transient_retries: int = 2,
    deadline_monotonic: float | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[TModel, Any]:
    """Run an Agno Agent, enforce deadline/retries, and validate/repair structured Pydantic output.

    Returns ``(validated_model, last_run_output)``.
    """

    def _check_deadline() -> None:
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            err = ProviderExecutionError("timeout", "Overall request deadline exceeded.")
            tracker.provider_error_category = err.category
            raise err

    def _invoke_with_retries(message: str) -> Any:
        attempt = 0
        while True:
            _check_deadline()
            try:
                out = agent.run(message)
                if getattr(out, "status", None) == RunStatus.error:
                    err_text = str(getattr(out, "content", "") or "Agent run failed")
                    raise RuntimeError(err_text)
                return out
            except Exception as exc:  # noqa: BLE001
                classified = classify_provider_exception(exc)
                tracker.provider_error_category = classified.category
                if (
                    classified.category in _NON_RETRYABLE_CATEGORIES
                    or classified.category not in _TRANSIENT_CATEGORIES
                    or attempt >= max_transient_retries
                ):
                    raise classified from exc
                attempt += 1
                tracker.provider_retry_count += 1
                delay = (
                    min(classified.retry_after_seconds, 2.0)
                    if classified.retry_after_seconds is not None
                    else min(0.25 * (2 ** (attempt - 1)), 2.0)
                )
                if deadline_monotonic is not None:
                    remaining = deadline_monotonic - time.monotonic()
                    if remaining <= 0:
                        raise ProviderExecutionError(
                            "timeout", "Overall request deadline exceeded during retry."
                        ) from exc
                    delay = min(delay, max(0.0, remaining * 0.5))
                if delay > 0:
                    sleep_fn(delay)

    run_output = _invoke_with_retries(prompt)

    for repair_idx in range(max_repair_attempts + 1):
        content = getattr(run_output, "content", None)
        if isinstance(content, schema):
            return content, run_output

        raw_text = (
            content
            if isinstance(content, str)
            else json.dumps(content, default=str)
            if content is not None
            else ""
        )
        cleaned = strip_json_fences(raw_text)
        try:
            validated = schema.model_validate_json(cleaned)
            return validated, run_output
        except ValidationError as val_exc:
            if repair_idx >= max_repair_attempts:
                err = ProviderExecutionError(
                    "invalid_structured_output",
                    f"Malformed structured output for {schema.__name__} after "
                    f"{max_repair_attempts} repair attempt(s): {val_exc.error_count()} error(s).",
                )
                tracker.provider_error_category = err.category
                raise err from val_exc

            tracker.repair_count += 1
            compact_errors = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in val_exc.errors()[:4]
            )
            repair_prompt = (
                f"Your previous JSON failed {schema.__name__} validation ({compact_errors}).\n"
                f"Previous output:\n{cleaned[:800]}\n\n"
                "Return ONLY valid JSON matching the exact schema:\n"
                f"{json.dumps(schema.model_json_schema(), separators=(',', ':'))}"
            )
            run_output = _invoke_with_retries(repair_prompt)

    raise ProviderExecutionError(
        "invalid_structured_output",
        f"Failed to obtain valid {schema.__name__}.",
    )
