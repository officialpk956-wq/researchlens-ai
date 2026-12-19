"""Free-only Groq + OpenRouter provider integration, error taxonomy, retries, and accounting.

Uses native Agno ``Groq`` (``agno.models.groq.Groq``) and ``OpenRouter``
(``agno.models.openrouter.OpenRouter``) and enforces:
- Free-only policies for both providers (Groq allowlist; OpenRouter ``:free``/``openrouter/free``).
- Never logs, returns, or embeds API keys in traces, prompts, or error messages.
- Explicit provider error taxonomy without retrying 401/402/403 or daily-quota failures.
- Bounded retries with backoff for transient 429/5xx/timeout failures within a request deadline.
- Accurate counting of actual ``Model.invoke()`` calls per provider and in total.
- Availability-only fallback policy with loop prevention and independent per-provider budgets.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from agno.agent import Agent
from agno.models.base import Model
from agno.models.groq import Groq
from agno.models.openrouter import OpenRouter
from agno.models.response import ModelResponse
from agno.run.base import RunStatus
from pydantic import BaseModel, ValidationError

from src.config import (
    ALLOWED_LLM_PROVIDERS,
    GROQ_FREE_MODEL_ALLOWLIST,
    LLMProvider,
    Settings,
    get_settings,
    is_allowed_free_model,
    is_allowed_groq_free_model,
)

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

FALLBACK_ELIGIBLE_CATEGORIES: frozenset[str] = frozenset(
    {
        "missing_api_key",
        "daily_quota_exhausted",
        "rate_limited",
        "connection_error",
        "provider_server_error",
        "model_unavailable",
        "timeout",
    }
)

_SECRET_PATTERN = re.compile(r"(?:sk-or-[A-Za-z0-9_-]{8,}|gsk_[A-Za-z0-9_-]{8,})")
MAX_RETRY_AFTER_SECONDS = 30.0
_RETRY_AFTER_TEXT_RE = re.compile(
    r"(?:try\s+again\s+in|retry\s+after)\s+(\d+(?:\.\d+)?)\s*(ms|milliseconds?|s|sec|seconds?)?\b",
    re.IGNORECASE,
)


def _parse_retry_after_value(raw: object) -> float | None:
    """Parse a positive finite Retry-After numeric value in seconds; reject malformed values."""
    if raw is None:
        return None
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def _extract_retry_after_seconds(exc: Exception, msg: str) -> float | None:
    """Extract Retry-After seconds from HTTP headers (including wrapped __cause__) or body text."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        resp = getattr(cur, "response", None)
        headers = getattr(resp, "headers", None)
        if isinstance(headers, Mapping) or hasattr(headers, "get"):
            raw_ra = headers.get("retry-after") or headers.get("Retry-After")
            parsed = _parse_retry_after_value(raw_ra)
            if parsed is not None:
                return parsed
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)

    match = _RETRY_AFTER_TEXT_RE.search(msg)
    if match:
        val = _parse_retry_after_value(match.group(1))
        if val is not None:
            unit = (match.group(2) or "s").lower()
            if unit.startswith("ms") or unit.startswith("milli"):
                return val / 1000.0
            return val
    return None


def redact_secrets(text: str) -> str:
    """Scrub any accidental Groq or OpenRouter API key substrings before logging or returning."""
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

    Prefers structured provider error metadata (``error.metadata.limit_source`` for OpenRouter),
    with narrowly scoped fallbacks for OpenRouter's ``free-models-per-day`` and Groq's
    documented daily quota messages (``tokens per day`` / ``requests per day`` / ``TPD`` / ``RPD``).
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
            if any(
                marker in err_msg
                for marker in (
                    "free-models-per-day",
                    "tokens per day",
                    "requests per day",
                    "(tpd)",
                    "(rpd)",
                    "daily quota",
                    "daily limit",
                )
            ):
                return True

    return any(
        marker in low_msg
        for marker in (
            "openrouter_free_tier_daily",
            "free-models-per-day",
            "tokens per day",
            "requests per day",
            "(tpd)",
            "(rpd)",
            "daily quota",
            "daily limit",
        )
    )


def classify_provider_exception(
    exc: Exception,
    *,
    provider: str | None = None,
) -> ProviderExecutionError:
    """Map raw Agno/HTTP/Groq/OpenRouter exceptions into explicit ProviderErrorCategory values."""
    if isinstance(exc, ProviderExecutionError):
        return exc

    provider_label = (
        "Groq" if provider == "groq" else "OpenRouter" if provider == "openrouter" else "Provider"
    )
    key_env = (
        "GROQ_API_KEY"
        if provider == "groq"
        else "OPENROUTER_API_KEY"
        if provider == "openrouter"
        else "provider API key"
    )

    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        resp = getattr(exc, "response", None)
        status_code = getattr(resp, "status_code", None)

    msg = redact_secrets(str(exc) or type(exc).__name__)
    low = msg.lower()
    retry_after = _extract_retry_after_seconds(exc, msg)

    if "budget exhausted" in low or "budget_exhausted" in low:
        return ProviderExecutionError("budget_exhausted", msg)
    if isinstance(exc, TimeoutError) or "timeout" in low or "timed out" in low:
        return ProviderExecutionError("timeout", f"{provider_label} request timed out: {msg}")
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
        return ProviderExecutionError(
            "connection_error", f"{provider_label} connectivity error: {msg}"
        )
    if status_code == 401 or "401" in low or "unauthorized" in low or "invalid api key" in low:
        return ProviderExecutionError(
            "authentication_error",
            f"{provider_label} authentication failed (HTTP 401). Verify {key_env}.",
            status_code=401,
        )
    if status_code == 402 or "402" in low or "insufficient credits" in low:
        return ProviderExecutionError(
            "insufficient_credits",
            f"{provider_label} rejected the request due to insufficient credits (HTTP 402).",
            status_code=402,
        )
    if status_code == 403 or "403" in low or "forbidden" in low:
        return ProviderExecutionError(
            "access_restricted",
            f"{provider_label} denied access to the requested resource (HTTP 403).",
            status_code=403,
        )
    if _is_daily_quota_exhausted(exc, low):
        return ProviderExecutionError(
            "daily_quota_exhausted",
            f"{provider_label} free-tier daily quota exhausted (HTTP 429, non-retryable).",
            status_code=429,
            retry_after_seconds=retry_after,
        )
    if status_code == 429 or "429" in low or "rate limit" in low:
        return ProviderExecutionError(
            "rate_limited",
            f"{provider_label} rate limit exceeded (HTTP 429): {msg}",
            status_code=429,
            retry_after_seconds=retry_after,
        )
    if status_code is not None and 500 <= int(status_code) < 600:
        return ProviderExecutionError(
            "provider_server_error",
            f"{provider_label} server error (HTTP {status_code}): {msg}",
            status_code=int(status_code),
        )
    if "tool" in low and (
        "unsupported" in low
        or "not supported" in low
        or "does not support" in low
        or (
            "tool_use_failed" in low
            and any(
                marker in low
                for marker in (
                    "tool choice is none",
                    "failed to call a function",
                    "tool calling is unavailable",
                    "does not support tool",
                )
            )
            and not any(
                defect in low
                for defect in (
                    "not in request.tools",
                    "invalid argument",
                    "missing required",
                    "validation error",
                    "unauthorized",
                )
            )
        )
    ):
        return ProviderExecutionError(
            "unsupported_tool_calling",
            f"Selected free model does not support native tool calling: {msg}",
            status_code=400 if status_code == 400 else None,
        )
    if status_code == 404 or (
        "model" in low
        and (
            "unavailable" in low
            or "not found" in low
            or "404" in low
            or "decommissioned" in low
            or "does not exist" in low
        )
    ):
        return ProviderExecutionError(
            "model_unavailable",
            f"Requested free {provider_label} model is unavailable: {msg}",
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
            f"{provider_label} upstream server error: {msg}",
        )
    return ProviderExecutionError("unknown_provider_error", f"{provider_label} error: {msg}")


@dataclass
class ModelCallTracker:
    """Per-request counter recording actual provider Model.invoke() calls and metadata."""

    llm_call_count: int = 0
    provider_retry_count: int = 0
    repair_count: int = 0
    provider: str = ""
    requested_model: str = ""
    reported_model: str = ""
    native_tool_calling_used: bool = False
    deterministic_fallback_used: bool = False
    provider_fallback_used: bool = False
    provider_error_category: ProviderErrorCategory | None = None
    last_retry_after_seconds: float | None = None
    provider_http_calls: dict[str, int] = field(default_factory=dict)
    fallback_events: list[dict[str, Any]] = field(default_factory=list)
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


def _infer_provider_name(model: Model, explicit_provider: str | None = None) -> str:
    if explicit_provider:
        return explicit_provider.strip().lower()
    raw = str(getattr(model, "provider", "") or "").strip().lower()
    if raw in ALLOWED_LLM_PROVIDERS:
        return raw
    if isinstance(model, Groq):
        return "groq"
    if isinstance(model, OpenRouter):
        return "openrouter"
    return raw


def instrument_model_for_tracking(
    model: Model,
    tracker: ModelCallTracker,
    *,
    budget: InferenceBudget | None = None,
    provider: str | None = None,
    deadline_monotonic: float | None = None,
    max_llm_calls: int | None = None,
) -> Model:
    """Attach a per-request invoke wrapper onto ``model`` to count every actual LLM call."""
    provider_name = _infer_provider_name(model, provider)
    if provider_name:
        tracker.provider = provider_name
    model_id_val = str(getattr(model, "id", "") or "")
    if model_id_val:
        tracker.requested_model = model_id_val

    original_invoke = getattr(model, "_researchlens_raw_invoke", None) or model.invoke
    model._researchlens_raw_invoke = original_invoke  # type: ignore[attr-defined]

    def tracked_invoke(*args: Any, **kwargs: Any) -> ModelResponse:
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            err = ProviderExecutionError(
                "timeout",
                "Overall request deadline expired before model invocation.",
            )
            tracker.provider_error_category = err.category
            raise err
        if max_llm_calls is not None and tracker.llm_call_count >= max_llm_calls:
            err = ProviderExecutionError(
                "budget_exhausted",
                f"Request LLM call budget ({max_llm_calls}) exhausted.",
            )
            tracker.provider_error_category = err.category
            raise err
        if budget is not None:
            budget.consume(1)
        tracker.llm_call_count += 1
        tracker.last_retry_after_seconds = None
        if provider_name:
            tracker.provider_http_calls[provider_name] = (
                tracker.provider_http_calls.get(provider_name, 0) + 1
            )
        t0 = time.perf_counter()
        try:
            response = original_invoke(*args, **kwargs)
        except Exception as exc:
            ra = _extract_retry_after_seconds(exc, str(exc))
            if ra is not None:
                tracker.last_retry_after_seconds = ra
            raise
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if getattr(response, "tool_calls", None):
            tracker.native_tool_calling_used = True
        provider_data = getattr(response, "provider_data", None)
        if isinstance(provider_data, dict) and provider_data.get("model"):
            reported = str(provider_data["model"])
            if reported != "openrouter/free":
                tracker.reported_model = reported
        else:
            model_id = str(getattr(model, "id", "") or "")
            if model_id and model_id != "openrouter/free":
                tracker.reported_model = model_id
        tracker.invocations.append(
            {
                "provider": provider_name,
                "model_id": getattr(model, "id", ""),
                "latency_ms": round(elapsed_ms, 2),
                "has_tool_calls": bool(getattr(response, "tool_calls", None)),
            }
        )
        return response

    model.invoke = tracked_invoke  # type: ignore[method-assign]
    return model


def create_groq_model(
    settings: Settings | None = None,
    *,
    model_id: str | None = None,
    http_client: Any | None = None,
) -> Groq:
    """Create a validated free-only Agno Groq model instance for live inference.

    Enforces ``GROQ_FREE_MODEL_ALLOWLIST`` before any HTTP call, disables both Agno-level
    retries (``retries=0``) and Groq SDK retries (``max_retries=0``), and passes no
    OpenRouter-specific parameters.
    """
    cfg = settings or get_settings()
    chosen_model = (model_id or cfg.groq_model).strip()
    if not is_allowed_groq_free_model(chosen_model):
        raise ValueError(
            f"Groq model {chosen_model!r} violates the free-only allowlist. "
            f"Allowed Groq models: {', '.join(GROQ_FREE_MODEL_ALLOWLIST)}."
        )
    try:
        api_key = cfg.require_groq_api_key()
    except (ValueError, RuntimeError) as exc:
        raise ProviderExecutionError("missing_api_key", str(exc)) from exc

    kwargs: dict[str, Any] = {
        "id": chosen_model,
        "api_key": api_key,
        "timeout": int(cfg.request_timeout),
        "retries": 0,
        "max_retries": 0,
    }
    if http_client is not None:
        kwargs["http_client"] = http_client
    return Groq(**kwargs)


def create_openrouter_model(
    settings: Settings | None = None,
    *,
    model_id: str | None = None,
    http_client: Any | None = None,
) -> OpenRouter:
    """Create a validated free-only Agno OpenRouter model instance for live inference.

    Disables BOTH Agno-level retries (``retries=0``) and underlying OpenAI SDK retries
    (``max_retries=0``; OpenAI SDK otherwise defaults to ``DEFAULT_MAX_RETRIES=2``) so that
    retry policy is owned exclusively by ``run_agent_for_schema`` and ``llm_call_count``
    matches actual HTTP inference requests 1:1.
    """
    cfg = settings or get_settings()
    chosen_model = (model_id or cfg.openrouter_model).strip()
    if not is_allowed_free_model(chosen_model):
        raise ValueError(
            f"OpenRouter model {chosen_model!r} violates the free-only policy. "
            "Use 'openrouter/free' or a verified '<provider>/<model>:free' identifier."
        )
    try:
        api_key = cfg.require_openrouter_api_key()
    except (ValueError, RuntimeError) as exc:
        raise ProviderExecutionError("missing_api_key", str(exc)) from exc

    kwargs: dict[str, Any] = {
        "id": chosen_model,
        "api_key": api_key,
        "base_url": cfg.openrouter_base_url,
        "timeout": float(cfg.request_timeout),
        "retries": 0,
        "max_retries": 0,
    }
    if http_client is not None:
        kwargs["http_client"] = http_client
    return OpenRouter(**kwargs)


def create_llm_model(
    settings: Settings | None = None,
    *,
    provider: LLMProvider | None = None,
    model_id: str | None = None,
    is_fallback: bool = False,
    http_client: Any | None = None,
) -> Model:
    """Shared free-only Agno model factory for Groq and OpenRouter."""
    cfg = settings or get_settings()
    chosen_provider = (provider or cfg.llm_provider).strip().lower()
    if chosen_provider not in ALLOWED_LLM_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM provider {chosen_provider!r}. "
            f"Allowed providers: {', '.join(ALLOWED_LLM_PROVIDERS)}."
        )
    resolved_model = (
        model_id.strip()
        if model_id is not None and model_id.strip()
        else cfg.model_for_provider(chosen_provider, is_fallback=is_fallback)  # type: ignore[arg-type]
    )
    if chosen_provider == "groq":
        return create_groq_model(cfg, model_id=resolved_model, http_client=http_client)
    return create_openrouter_model(cfg, model_id=resolved_model, http_client=http_client)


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
    provider: str | None = None,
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
                classified = classify_provider_exception(exc, provider=provider)
                if (
                    classified.retry_after_seconds is None
                    and tracker.last_retry_after_seconds is not None
                ):
                    classified.retry_after_seconds = tracker.last_retry_after_seconds
                tracker.last_retry_after_seconds = None
                tracker.provider_error_category = classified.category
                if (
                    classified.category in _NON_RETRYABLE_CATEGORIES
                    or classified.category not in _TRANSIENT_CATEGORIES
                    or attempt >= max_transient_retries
                ):
                    raise classified from exc
                attempt += 1
                tracker.provider_retry_count += 1
                if classified.retry_after_seconds is not None:
                    delay = min(classified.retry_after_seconds, MAX_RETRY_AFTER_SECONDS)
                    if deadline_monotonic is not None:
                        remaining = deadline_monotonic - time.monotonic()
                        if remaining <= 0 or delay >= remaining:
                            timeout_err = ProviderExecutionError(
                                "timeout",
                                "Overall request deadline cannot accommodate provider "
                                f"Retry-After delay ({delay:.2f}s).",
                            )
                            tracker.provider_error_category = timeout_err.category
                            raise timeout_err from exc
                else:
                    delay = min(0.25 * (2 ** (attempt - 1)), 2.0)
                    if deadline_monotonic is not None:
                        remaining = deadline_monotonic - time.monotonic()
                        if remaining <= 0:
                            timeout_err = ProviderExecutionError(
                                "timeout", "Overall request deadline exceeded during retry."
                            )
                            tracker.provider_error_category = timeout_err.category
                            raise timeout_err from exc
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
