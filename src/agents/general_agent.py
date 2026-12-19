"""ResearchLens General Agent (Agno-native specialist + legacy offline adapter)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from agno.agent import Agent
from agno.models.base import Model
from pydantic import BaseModel

from src.agents.prompts import GENERAL_AGENT_INSTRUCTIONS
from src.schemas import (
    ExtractedFact,
    GeneralAnswerOutput,
    HybridCalculationDecision,
)
from src.tools.calculator import Calculation, calculate
from src.tools.doc_lookup import Lookup, lookup


def create_general_agent(
    model: Model,
    *,
    tools: list[Callable[..., Any]] | None = None,
    tool_call_limit: int = 2,
) -> Agent:
    """Create the Agno General Agent with route-scoped tools (NEVER semantic retrieval)."""
    return Agent(
        name="GeneralAgent",
        model=model,
        instructions=list(GENERAL_AGENT_INSTRUCTIONS),
        tools=list(tools or []),
        tool_call_limit=max(1, tool_call_limit),
        markdown=False,
        telemetry=False,
    )


def build_general_prompt(query: str, *, allow_calculator: bool) -> str:
    """Build a concise prompt for general knowledge or natural-language arithmetic."""
    payload = {
        "user_query": query,
        "calculator_available": allow_calculator,
        "response_schema": GeneralAnswerOutput.model_json_schema(),
    }
    extra = (
        "Use the calculate tool for arithmetic and set calculation_expression to the evaluated "
        "expression."
        if allow_calculator
        else "Answer concisely using general knowledge without fabricating document facts."
    )
    return (
        f"{extra} Return ONLY valid JSON matching GeneralAnswerOutput.\n"
        f"{json.dumps(payload, separators=(',', ':'))}"
    )


def build_hybrid_plan_prompt(query: str, validated_facts: list[ExtractedFact]) -> str:
    """Build a prompt asking the General Agent to select an approved CalculationPlan."""
    serialized_facts = [
        {
            "name": f.name,
            "value": f.value,
            "unit": f.unit,
            "context": f.context,
            "source_chunk": f.source_chunk,
            "metric_direction": f.metric_direction,
        }
        for f in validated_facts
    ]
    payload = {
        "user_query": query,
        "validated_facts": serialized_facts,
        "approved_operations": [
            "absolute_difference",
            "relative_percentage_change",
            "addition",
            "subtraction",
            "ratio",
        ],
        "response_schema": HybridCalculationDecision.model_json_schema(),
    }
    return (
        "Select an approved mathematical operation and the exact two operand_names from "
        "'validated_facts'. Do not modify numerical values or invent new operands. "
        "Return ONLY valid JSON matching HybridCalculationDecision.\n"
        f"{json.dumps(payload, separators=(',', ':'))}"
    )


# ---------------------------------------------------------------------------
# Legacy compatibility adapter (retained solely for offline_test.py contract)
# ---------------------------------------------------------------------------


class Explanation(BaseModel):
    answer: str


class GeneralAgent:
    """Legacy Phase 0 adapter preserved for offline_test.py backward compatibility."""

    def __init__(self, client: Any, db: Any) -> None:
        self.client, self.db = client, db

    def run(self, query: str, route: str, argument: str) -> tuple[str, str | None]:
        if route == "calculation":
            value = calculate(Calculation(expression=argument)).value
            return f"{value:g}", "calculator"
        if route == "document_lookup":
            result = lookup(self.db, Lookup(operation=argument))
            return f"{result.count} documents " + ", ".join(result.filenames), "doc_lookup"
        answer = self.client.ask(
            Explanation, "Answer the general question briefly and accurately.", query
        )
        return answer.answer, None

    def improvement(self, facts: dict[str, float]) -> str:
        a, b = (facts[x] for x in ("baseline", "proposed"))
        expr = f"(({b}-{a})/{a})*100"
        result = calculate(Calculation(expression=expr))
        return (
            f"From {a:g}% to {b:g}%: {result.value:g}% relative improvement, "
            f"{b - a:g} percentage points."
        )
