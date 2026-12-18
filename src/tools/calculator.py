"""Restricted deterministic AST arithmetic calculator tool.

Precision design:
- Intermediate arithmetic uses Python ``decimal.Decimal`` (28 significant digits) so decimal
  inputs such as ``0.1 + 0.2`` evaluate exactly to ``0.3`` without binary IEEE-754 drift.
- Intermediate values are not rounded; optional ``precision`` is applied only at output
  formatting via ``ROUND_HALF_UP``.
- Resource limits (length, AST node count, nesting depth, literal magnitude, exponent bound,
  intermediate/output magnitudes) are enforced prior to expensive operations.
- Never uses ``eval()``, ``exec()``, dynamic imports, or arbitrary callables.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable
from decimal import ROUND_HALF_UP, Decimal, DivisionByZero, InvalidOperation, localcontext

from pydantic import BaseModel, Field

from src.schemas import CalculatorInput, CalculatorOutput

MAX_EXPRESSION_LENGTH = 200
MAX_AST_NODES = 64
MAX_NESTING_DEPTH = 16
MAX_EXPONENT = 12
MAX_LITERAL_MAGNITUDE = Decimal("1e12")
MAX_INTERMEDIATE_MAGNITUDE = Decimal("1e15")
MAX_OUTPUT_MAGNITUDE = Decimal("1e15")
DECIMAL_WORKING_PRECISION = 28

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)


class CalculatorExecutionError(ValueError):
    """Structured internal error carrying an explicit machine-readable error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _check_ast_limits(tree: ast.AST) -> None:
    """Enforce AST node count and nesting depth limits before evaluation."""
    node_count = 0

    def walk(node: ast.AST, depth: int) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > MAX_AST_NODES:
            raise CalculatorExecutionError(
                "AST_NODE_LIMIT",
                f"Expression exceeds maximum AST node limit ({MAX_AST_NODES}).",
            )
        if depth > MAX_NESTING_DEPTH:
            raise CalculatorExecutionError(
                "NESTING_DEPTH_LIMIT",
                f"Expression exceeds maximum nesting depth ({MAX_NESTING_DEPTH}).",
            )
        for child in ast.iter_child_nodes(node):
            walk(child, depth + 1)

    walk(tree, 0)


def _format_decimal(value: Decimal, precision: int | None) -> tuple[float, str]:
    """Convert a validated finite Decimal into a float and clean display string."""
    if not value.is_finite():
        raise CalculatorExecutionError(
            "NON_FINITE_RESULT", "Calculation produced non-finite value."
        )
    if abs(value) > MAX_OUTPUT_MAGNITUDE:
        raise CalculatorExecutionError(
            "OUTPUT_OUT_OF_RANGE",
            f"Calculation result exceeds maximum magnitude ({MAX_OUTPUT_MAGNITUDE}).",
        )

    if precision is not None:
        quant = Decimal("1") if precision == 0 else Decimal("1." + "0" * precision)
        display_dec = value.quantize(quant, rounding=ROUND_HALF_UP)
    else:
        display_dec = value

    # Normalize trailing fractional zeros (e.g. 12.5000 -> "12.5", 439.0 -> "439", -0 -> "0")
    if display_dec == 0:
        display_dec = Decimal("0")
    text = format(display_dec.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("", "-0"):
        text = "0"

    as_float = float(display_dec)
    if not math.isfinite(as_float):
        raise CalculatorExecutionError("NON_FINITE_RESULT", "Float conversion is non-finite.")
    return as_float, text


def _eval_decimal(node: ast.AST) -> Decimal:
    """Recursively evaluate a strictly whitelisted arithmetic AST using Decimal."""
    if isinstance(node, ast.Constant):
        # Explicitly reject booleans (subclass of int), strings, bytes, complex, None.
        if type(node.value) not in (int, float):
            raise CalculatorExecutionError(
                "UNSUPPORTED_CONSTANT",
                f"Unsupported constant type: {type(node.value).__name__}.",
            )
        try:
            dec = Decimal(str(node.value))
        except InvalidOperation as exc:
            raise CalculatorExecutionError("INVALID_LITERAL", "Invalid numeric literal.") from exc
        if not dec.is_finite():
            raise CalculatorExecutionError("NON_FINITE_LITERAL", "Non-finite numeric literal.")
        if abs(dec) > MAX_LITERAL_MAGNITUDE:
            raise CalculatorExecutionError(
                "LITERAL_OUT_OF_RANGE",
                f"Numeric literal exceeds maximum magnitude ({MAX_LITERAL_MAGNITUDE}).",
            )
        return dec

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, _ALLOWED_UNARYOPS):
        operand = _eval_decimal(node.operand)
        result = -operand if isinstance(node.op, ast.USub) else operand
    elif isinstance(node, ast.BinOp) and isinstance(node.op, _ALLOWED_BINOPS):
        left = _eval_decimal(node.left)
        right = _eval_decimal(node.right)
        if isinstance(node.op, ast.Add):
            result = left + right
        elif isinstance(node.op, ast.Sub):
            result = left - right
        elif isinstance(node.op, ast.Mult):
            result = left * right
        elif isinstance(node.op, ast.Div):
            if right == 0:
                raise CalculatorExecutionError("DIVISION_BY_ZERO", "Division by zero is undefined.")
            result = left / right
        elif isinstance(node.op, ast.Pow):
            if abs(right) > Decimal(MAX_EXPONENT):
                raise CalculatorExecutionError(
                    "EXPONENT_TOO_LARGE",
                    f"Exponent magnitude {abs(right)} exceeds maximum allowed ({MAX_EXPONENT}).",
                )
            if left == 0 and right < 0:
                raise CalculatorExecutionError(
                    "DIVISION_BY_ZERO",
                    "Zero cannot be raised to a negative exponent.",
                )
            if left < 0 and right != right.to_integral_value():
                raise CalculatorExecutionError(
                    "COMPLEX_RESULT",
                    "Negative base with fractional exponent produces a complex value.",
                )
            # Pre-check growth before computing a ** b to prevent expensive overflow.
            if abs(left) > 1 and right > 0:
                approx_log10 = float(right) * math.log10(float(abs(left)))
                if approx_log10 > 15.0:
                    raise CalculatorExecutionError(
                        "INTERMEDIATE_OUT_OF_RANGE",
                        "Exponentiation would exceed maximum intermediate magnitude.",
                    )
            try:
                if right == right.to_integral_value():
                    result = left ** int(right)
                else:
                    raw_pow = float(left) ** float(right)
                    if isinstance(raw_pow, complex) or not math.isfinite(raw_pow):
                        raise CalculatorExecutionError(
                            "NON_FINITE_RESULT", "Exponentiation produced non-finite value."
                        )
                    result = Decimal(str(raw_pow))
            except (OverflowError, InvalidOperation, DivisionByZero) as exc:
                raise CalculatorExecutionError(
                    "ARITHMETIC_ERROR", f"Exponentiation failed: {exc}"
                ) from exc
        else:  # pragma: no cover - guarded by _ALLOWED_BINOPS
            raise CalculatorExecutionError("UNSUPPORTED_OPERATOR", "Unsupported binary operator.")
    else:
        raise CalculatorExecutionError(
            "UNSUPPORTED_SYNTAX",
            f"Unsupported syntax element: {type(node).__name__}.",
        )

    if not result.is_finite():
        raise CalculatorExecutionError(
            "NON_FINITE_RESULT", "Intermediate calculation produced non-finite value."
        )
    if abs(result) > MAX_INTERMEDIATE_MAGNITUDE:
        raise CalculatorExecutionError(
            "INTERMEDIATE_OUT_OF_RANGE",
            f"Intermediate result exceeds maximum magnitude ({MAX_INTERMEDIATE_MAGNITUDE}).",
        )
    return result


def evaluate_expression(request: CalculatorInput) -> CalculatorOutput:
    """Evaluate a restricted arithmetic expression and return a structured CalculatorOutput."""
    expr = request.expression.strip()
    if len(expr) > MAX_EXPRESSION_LENGTH:
        return CalculatorOutput(
            success=False,
            expression=expr[:MAX_EXPRESSION_LENGTH],
            error_code="EXPRESSION_TOO_LONG",
            error_message=f"Expression exceeds {MAX_EXPRESSION_LENGTH} characters.",
        )

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        return CalculatorOutput(
            success=False,
            expression=expr,
            error_code="INVALID_SYNTAX",
            error_message=f"Invalid arithmetic syntax: {exc.msg}.",
        )

    try:
        _check_ast_limits(tree)
        with localcontext() as ctx:
            ctx.prec = DECIMAL_WORKING_PRECISION
            dec_value = _eval_decimal(tree.body)
        float_val, formatted = _format_decimal(dec_value, request.precision)
    except CalculatorExecutionError as exc:
        return CalculatorOutput(
            success=False,
            expression=expr,
            error_code=exc.code,
            error_message=exc.message,
        )

    return CalculatorOutput(
        success=True,
        expression=expr,
        value=float_val,
        formatted=formatted,
    )


def make_calculator_tool() -> Callable[..., dict[str, object]]:
    """Return a clean Agno-compatible calculator tool callable for General Agent registration."""

    def calculate_expression(
        expression: str,
        precision: int | None = None,
    ) -> dict[str, object]:
        """Evaluate a deterministic arithmetic expression (+, -, *, /, **, parentheses).

        Args:
            expression: Restricted arithmetic expression (no functions, variables, or % modulo).
            precision: Optional number of decimal places (0-12) for output rounding.

        Returns:
            JSON-serializable dictionary matching CalculatorOutput.
        """
        try:
            req = CalculatorInput(expression=expression, precision=precision)
        except Exception as exc:
            return CalculatorOutput(
                success=False,
                expression=expression.strip() or "<empty>",
                error_code="INVALID_INPUT",
                error_message=str(exc),
            ).model_dump(mode="json")
        return evaluate_expression(req).model_dump(mode="json")

    return calculate_expression


# ---------------------------------------------------------------------------
# Backward-compatible legacy Phase 0/1 adapters (preserved for offline_test.py
# and legacy GeneralAgent until Phase 5 migrates them).
# ---------------------------------------------------------------------------


class Calculation(BaseModel):
    expression: str = Field(min_length=1, max_length=MAX_EXPRESSION_LENGTH)


class Result(BaseModel):
    value: float = Field(allow_inf_nan=False)


def calculate(request: Calculation) -> Result:
    """Legacy adapter raising ValueError/ZeroDivisionError on invalid arithmetic."""
    output = evaluate_expression(CalculatorInput(expression=request.expression))
    if not output.success or output.value is None:
        if output.error_code == "DIVISION_BY_ZERO":
            raise ZeroDivisionError(output.error_message or "Division by zero")
        raise ValueError(output.error_message or "Unsupported arithmetic")
    return Result(value=output.value)
