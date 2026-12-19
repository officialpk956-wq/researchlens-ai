"""Deterministic Agno Model test double for native Workflow/Agent integration tests.

Subclasses the real ``agno.models.base.Model`` so tests execute the authentic Agno
Workflow, Router, Step, and Agent tool-calling runtime without network calls.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from agno.models.base import Model
from agno.models.message import Message
from agno.models.response import ModelResponse

ScriptItem = ModelResponse | Exception | Callable[[list[Message]], ModelResponse]


def json_response(
    payload: dict[str, Any] | str, *, model_id: str = "deterministic-test/free"
) -> ModelResponse:
    """Create a ModelResponse carrying a JSON string (or raw malformed string)."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return ModelResponse(
        role="assistant",
        content=text,
        provider_data={"model": model_id},
    )


def tool_call_response(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    call_id: str = "call_1",
    model_id: str = "deterministic-test/free",
) -> ModelResponse:
    """Create a ModelResponse requesting a native Agno tool execution."""
    return ModelResponse(
        role="assistant",
        content="",
        tool_calls=[
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": json.dumps(arguments),
                },
            }
        ],
        provider_data={"model": model_id},
    )


class ScriptedAgnoModel(Model):
    """Queue-backed deterministic Agno Model double."""

    def __init__(
        self,
        responses: Sequence[ScriptItem],
        *,
        id: str = "deterministic-test/free",
    ) -> None:
        super().__init__(id=id, name="ScriptedAgnoModel", provider="test")
        self._queue: list[ScriptItem] = list(responses)
        self.received_messages: list[list[Message]] = []

    def invoke(
        self,
        messages: list[Message],
        assistant_message: Message,
        response_format: Any = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        run_response: Any = None,
        compress_tool_results: bool = False,
    ) -> ModelResponse:
        self.received_messages.append(list(messages))
        if not self._queue:
            raise AssertionError("ScriptedAgnoModel ran out of scripted responses")
        nxt = self._queue.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        if callable(nxt):
            return nxt(messages)
        return nxt

    async def ainvoke(self, *args: Any, **kwargs: Any) -> ModelResponse:
        return self.invoke(*args, **kwargs)

    def invoke_stream(self, *args: Any, **kwargs: Any) -> Any:
        yield self.invoke(*args, **kwargs)

    async def ainvoke_stream(self, *args: Any, **kwargs: Any) -> Any:
        yield self.invoke(*args, **kwargs)

    def _parse_provider_response(self, response: Any, **kwargs: Any) -> ModelResponse:
        return response

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response


def first_chunk_id(store: Any, document_id: str) -> str:
    """Return the first chunk_id stored in DuckDB for ``document_id``."""
    row = store.db.execute(
        "SELECT chunk_id FROM chunks WHERE document_id = ? ORDER BY chunk_index LIMIT 1",
        [document_id],
    ).fetchone()
    assert row is not None, f"No chunks found for document_id={document_id}"
    return str(row[0])


def make_scripted_model_factory(
    scripts: Sequence[Sequence[ScriptItem]],
    *,
    model_id: str = "deterministic-test/free",
) -> Callable[[], Model]:
    """Return a ModelFactory that dispenses one ScriptedAgnoModel per agent invocation."""
    remaining = [list(s) for s in scripts]

    def factory() -> Model:
        if not remaining:
            raise AssertionError("make_scripted_model_factory ran out of scripted models")
        return ScriptedAgnoModel(remaining.pop(0), id=model_id)

    return factory
