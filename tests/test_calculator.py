"""Unit tests for the Phase 4 restricted AST Decimal calculator tool."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from src.schemas import CalculatorInput, CalculatorOutput
from src.tools.calculator import (
    MAX_EXPRESSION_LENGTH,
    Calculation,
    calculate,
    evaluate_expression,
    make_calculator_tool,
)


@pytest.mark.parametrize(
    ("expr", "expected_val", "expected_str"),
    [
        ("18 * 24 + 7", 439.0, "439"),
        ("2400 * 0.15", 360.0, "360"),
        ("((90 - 80) / 80) * 100", 12.5, "12.5"),
        ("(100 + 50) / 3", 50.0, "50"),
        ("-10 + 3", -7.0, "-7"),
        ("2 ** 8", 256.0, "256"),
        ("0.1 + 0.2", 0.3, "0.3"),
        ("+5 - -2", 7.0, "7"),
        ("2 + 3 * 4", 14.0, "14"),
        ("(2 + 3) * 4", 20.0, "20"),
    ],
)
def test_calculator_required_positive_examples(
    expr: str, expected_val: float, expected_str: str
) -> None:
    out = evaluate_expression(CalculatorInput(expression=expr))
    assert out.success is True
    assert out.value == pytest.approx(expected_val)
    assert out.formatted == expected_str
    assert out.error_code is None
    assert out.error_message is None


def test_calculator_precision_rounding_output_only() -> None:
    # 1 / 3 * 3 should stay 1 (intermediate arithmetic is not rounded prematurely).
    out = evaluate_expression(CalculatorInput(expression="(1 / 3) * 3", precision=2))
    assert out.success is True
    assert out.value == pytest.approx(1.0)
    assert out.formatted == "1"

    rounded = evaluate_expression(CalculatorInput(expression="10 / 3", precision=4))
    assert rounded.success is True
    assert rounded.formatted == "3.3333"
    assert rounded.value == pytest.approx(3.3333)

    # ROUND_HALF_UP check: 2.5 -> 3 at precision=0
    half_up = evaluate_expression(CalculatorInput(expression="2.5", precision=0))
    assert half_up.success is True
    assert half_up.formatted == "3"


@pytest.mark.parametrize(
    ("expr", "expected_code"),
    [
        ("10 / 0", "DIVISION_BY_ZERO"),
        ("0 ** -1", "DIVISION_BY_ZERO"),
        ("2 ** 500", "EXPONENT_TOO_LARGE"),
        ("2 ** -20", "EXPONENT_TOO_LARGE"),
        ("(10 ** 12) ** 2", "INTERMEDIATE_OUT_OF_RANGE"),
        ("(-4) ** 0.5", "COMPLEX_RESULT"),
        ("10 % 3", "UNSUPPORTED_SYNTAX"),
        ("2 + * 3", "INVALID_SYNTAX"),
        ("abs(-5)", "UNSUPPORTED_SYNTAX"),
        ("__import__('os').system('echo hi')", "UNSUPPORTED_SYNTAX"),
        ("x + 1", "UNSUPPORTED_SYNTAX"),
        ("'hello'", "UNSUPPORTED_CONSTANT"),
        ("True + 1", "UNSUPPORTED_CONSTANT"),
        ("[1, 2, 3]", "UNSUPPORTED_SYNTAX"),
        ("{'a': 1}", "UNSUPPORTED_SYNTAX"),
        ("[i for i in range(5)]", "UNSUPPORTED_SYNTAX"),
        ("(lambda x: x)(5)", "UNSUPPORTED_SYNTAX"),
        ("(x := 5)", "UNSUPPORTED_SYNTAX"),
        ("1e13", "LITERAL_OUT_OF_RANGE"),
        ("1e12 * 1e4", "INTERMEDIATE_OUT_OF_RANGE"),
    ],
)
def test_calculator_rejects_unsafe_and_invalid_expressions(expr: str, expected_code: str) -> None:
    out = evaluate_expression(CalculatorInput(expression=expr))
    assert out.success is False
    assert out.value is None
    assert out.formatted is None
    assert out.error_code == expected_code
    assert out.error_message


def test_calculator_resource_limits_length_nodes_depth() -> None:
    too_long = "1+" * (MAX_EXPRESSION_LENGTH // 2) + "1"
    with pytest.raises(ValidationError):
        CalculatorInput(expression=too_long)

    # Balanced tree with >64 AST nodes but shallow nesting depth (<16)
    pair = "(1+1)"
    quad = f"({pair}+{pair})"
    octa = f"({quad}+{quad})"
    many_nodes = f"({octa}+{octa})+({octa}+{octa})"
    out_nodes = evaluate_expression(CalculatorInput(expression=many_nodes))
    assert out_nodes.success is False
    assert out_nodes.error_code == "AST_NODE_LIMIT"

    # Deep nesting via chained unary minus
    deep_unary = "-" * 20 + "1"
    out_depth = evaluate_expression(CalculatorInput(expression=deep_unary))
    assert out_depth.success is False
    assert out_depth.error_code == "NESTING_DEPTH_LIMIT"


def test_calculator_input_and_output_contract_validation() -> None:
    with pytest.raises(ValidationError):
        CalculatorInput(expression="   ")

    with pytest.raises(ValidationError):
        CalculatorInput(expression="1 + 1", precision=-1)

    with pytest.raises(ValidationError):
        CalculatorInput(expression="1 + 1", precision=13)

    with pytest.raises(ValidationError):
        CalculatorInput(expression="1 + 1", extra_field="forbidden")  # type: ignore[call-arg]

    # Impossible output states must be rejected by Pydantic
    with pytest.raises(ValidationError):
        CalculatorOutput(success=True, expression="1+1", value=None, formatted="2")

    with pytest.raises(ValidationError):
        CalculatorOutput(success=True, expression="1+1", value=math.nan, formatted="nan")

    with pytest.raises(ValidationError):
        CalculatorOutput(
            success=False,
            expression="1/0",
            value=0.0,
            error_code="DIVISION_BY_ZERO",
            error_message="division by zero",
        )

    with pytest.raises(ValidationError):
        CalculatorOutput(success=False, expression="1/0", error_code=None, error_message=None)


def test_calculator_agno_tool_factory_and_legacy_adapter() -> None:
    tool_fn = make_calculator_tool()
    payload = tool_fn("((90 - 80) / 80) * 100", precision=2)
    assert isinstance(payload, dict)
    assert payload["success"] is True
    assert payload["value"] == pytest.approx(12.5)
    assert payload["formatted"] == "12.5"

    err_payload = tool_fn("1 / 0")
    assert err_payload["success"] is False
    assert err_payload["error_code"] == "DIVISION_BY_ZERO"

    # Legacy adapter used by offline_test.py
    legacy = calculate(Calculation(expression="18 * 24 + 7"))
    assert legacy.value == pytest.approx(439.0)
