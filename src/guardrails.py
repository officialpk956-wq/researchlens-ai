"""Layer 4: Deterministic pre-execution, during-execution, and post-execution guardrails.

No LLM verifier agent is used. All guardrails are deterministic Python checks that record
sanitized names and rejection codes for ``FinalResponse.execution_metrics``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.agents.provider import redact_secrets
from src.config import Settings, is_allowed_provider_model
from src.schemas import ExecutionPolicy

MAX_QUERY_LENGTH = 4000

_WINDOWS_USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\s\"'<>]+")


@dataclass
class GuardrailTracker:
    """Per-request sanitized ledger of executed guardrails and rejection codes."""

    executed: list[str] = field(default_factory=list)
    rejection_codes: list[str] = field(default_factory=list)

    def mark(self, name: str) -> None:
        if name not in self.executed:
            self.executed.append(name)

    def reject(self, code: str) -> None:
        if code and code not in self.rejection_codes:
            self.rejection_codes.append(code)


def build_execution_policy(
    settings: Settings,
    *,
    max_transient_retries: int = 2,
    overall_timeout_seconds: float | None = None,
    maximum_llm_calls: int = 8,
    maximum_tool_calls: int = 6,
) -> ExecutionPolicy:
    """Build a validated request-scoped Layer 2 ExecutionPolicy from Settings."""
    timeout = float(
        overall_timeout_seconds if overall_timeout_seconds is not None else settings.request_timeout
    )
    return ExecutionPolicy(
        overall_timeout_seconds=timeout,
        provider_timeout_seconds=float(settings.request_timeout),
        maximum_llm_calls=maximum_llm_calls,
        maximum_retrieval_attempts=settings.max_retrieval_attempts,
        maximum_tool_calls=maximum_tool_calls,
        maximum_repairs=settings.max_output_repair_attempts,
        maximum_transient_retries=max_transient_retries,
    )


def validate_pre_execution_query(
    query: object,
    tracker: GuardrailTracker,
) -> tuple[str | None, str | None]:
    """Pre-execution guardrail: enforce non-empty string query within safe length bounds."""
    tracker.mark("pre:query_validation")
    if not isinstance(query, str):
        tracker.reject("INVALID_QUERY_TYPE")
        return None, "Query must be a string."
    cleaned = query.strip()
    if not cleaned:
        tracker.reject("EMPTY_QUERY")
        return None, "Query must not be empty."
    if len(cleaned) > MAX_QUERY_LENGTH:
        tracker.reject("QUERY_TOO_LONG")
        return None, f"Query exceeds maximum supported length ({MAX_QUERY_LENGTH} characters)."
    return cleaned, None


def validate_pre_execution_provider_policy(
    settings: Settings,
    tracker: GuardrailTracker,
) -> tuple[bool, str | None]:
    """Pre-execution guardrail: confirm active provider and model satisfy the free-only policy."""
    tracker.mark("pre:free_only_provider_policy")
    prov = settings.llm_provider
    model_id = settings.model_for_provider(prov)
    if not is_allowed_provider_model(prov, model_id):
        tracker.reject("DISALLOWED_MODEL_POLICY")
        return False, f"Model '{model_id}' is not permitted under free-only policy for '{prov}'."
    return True, None


def sanitize_output_text(text: str, tracker: GuardrailTracker) -> str:
    """Post-execution guardrail: scrub API keys and local user-profile paths before returning."""
    tracker.mark("post:secret_and_path_redaction")
    redacted = redact_secrets(text)
    return _WINDOWS_USER_PATH_RE.sub("[LOCAL_PATH]", redacted)
