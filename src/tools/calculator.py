import ast
import math
import operator

from pydantic import BaseModel, Field


class Calculation(BaseModel):
    expression: str = Field(min_length=1, max_length=120)


class Result(BaseModel):
    value: float = Field(allow_inf_nan=False)


OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def calculate(request: Calculation) -> Result:
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            x = node.value
        elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            x = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(b) > 12:
                raise ValueError("Exponent too large")
            x = OPS[type(node.op)](a, b)
        else:
            raise ValueError("Unsupported arithmetic")
        if isinstance(x, complex) or not math.isfinite(x) or abs(x) > 1e15:
            raise ValueError("Out of range")
        return x

    return Result(value=visit(ast.parse(request.expression.strip(), mode="eval").body))
