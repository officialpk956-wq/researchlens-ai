"""Session-state helpers for the ResearchLens AI Streamlit UI.

Invariants:
- UI chat history is strictly separate from backend workflow sessions (stateless requests).
- No API keys, credentials, or raw uploaded document bytes are ever stored in session state.
- Duplicate concurrent submissions from repeated clicks are blocked deterministically.
"""

from __future__ import annotations

import uuid
from collections.abc import MutableMapping
from typing import Any

FORBIDDEN_STATE_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "groq_api_key",
        "openrouter_api_key",
        "authorization",
        "uploaded_bytes",
        "raw_uploads",
    }
)


def new_ui_request_id() -> str:
    """Return a safe opaque UI request identifier."""
    return f"ui-{uuid.uuid4().hex[:12]}"


def init_session_state(
    state: MutableMapping[str, Any],
    *,
    default_provider: str = "groq",
    default_model: str = "openai/gpt-oss-120b",
) -> None:
    """Initialize required UI session keys without touching credentials."""
    state.setdefault("ui_conversation_id", f"conv-{uuid.uuid4().hex[:10]}")
    state.setdefault("messages", [])
    state.setdefault("is_running", False)
    state.setdefault("active_request_id", None)
    state.setdefault("pending_query", None)
    state.setdefault("selected_provider", default_provider)
    state.setdefault("selected_model", default_model)
    state.setdefault("last_upload_results", [])
    state.setdefault("doc_inventory_version", 0)


def clear_conversation(state: MutableMapping[str, Any]) -> None:
    """Clear rendered UI messages while keeping current conversation ID and settings."""
    state["messages"] = []
    state["pending_query"] = None
    state["is_running"] = False
    state["active_request_id"] = None


def new_conversation(state: MutableMapping[str, Any]) -> str:
    """Start a fresh UI conversation with a new opaque conversation ID."""
    conv_id = f"conv-{uuid.uuid4().hex[:10]}"
    state["ui_conversation_id"] = conv_id
    state["messages"] = []
    state["pending_query"] = None
    state["is_running"] = False
    state["active_request_id"] = None
    return conv_id


def queue_query(state: MutableMapping[str, Any], query: str) -> str | None:
    """Queue a user query if no request is currently running.

    Returns a new UI request ID if accepted, or ``None`` if a request is already in flight
    (preventing duplicate concurrent executions from repeated button clicks).
    """
    cleaned = (query or "").strip()
    if not cleaned:
        return None
    if state.get("is_running"):
        return None
    req_id = new_ui_request_id()
    state["is_running"] = True
    state["active_request_id"] = req_id
    state["pending_query"] = cleaned
    return req_id


def complete_request(
    state: MutableMapping[str, Any],
    *,
    request_id: str,
    user_query: str,
    response_payload: dict[str, Any],
) -> bool:
    """Finalize an in-flight UI request and append the turn exactly once."""
    if state.get("active_request_id") != request_id:
        return False
    messages = list(state.get("messages", []))
    messages.append({"role": "user", "content": user_query, "request_id": request_id})
    messages.append(
        {
            "role": "assistant",
            "request_id": request_id,
            "response": response_payload,
        }
    )
    state["messages"] = messages
    state["is_running"] = False
    state["active_request_id"] = None
    state["pending_query"] = None
    return True


def release_request_lock(state: MutableMapping[str, Any]) -> None:
    """Always release the submission lock in a finally block."""
    state["is_running"] = False
    state["active_request_id"] = None
    state["pending_query"] = None


def assert_no_secrets_in_state(state: MutableMapping[str, Any]) -> None:
    """Safety check confirming no API keys or forbidden credential keys exist in state."""
    for key in state:
        low = str(key).lower()
        if low in FORBIDDEN_STATE_KEYS or "api_key" in low or "secret" in low:
            raise AssertionError(f"Forbidden secret key found in Streamlit state: {key!r}")
