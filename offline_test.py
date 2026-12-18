"""Offline contract checks, never a substitute for live accuracy."""

from colab_runner import run
from src.tools.calculator import Calculation, calculate


class Fixture:
    calls = 0

    def ask(self, schema, instruction, data):
        self.calls += 1
        if schema.__name__ == "Decision":
            route = "general" if "bias" in data else "hybrid" if "relative" in data else "document"
            return schema(route=route)
        if schema.__name__ == "Explanation":
            return schema(
                answer="Bias is systematic error. Variance is sensitivity to the training sample."
            )
        q = data["question"]
        if "DuckDB" in q:
            keywords = ["DuckDB"]
        elif "relative" in q:
            keywords = ["80%", "90%"]
        elif "baseline" in q:
            keywords = ["80%"]
        elif "samples" in q:
            keywords = ["samples"]
        else:
            keywords = []
        return schema(
            evidence=[
                dict(chunk_id=k, quote=s)
                for k, values in data["passages"].items()
                for s in values
                if any(word in s for word in keywords)
            ]
        )


if __name__ == "__main__":
    for bad in ("foo()", "2**500", "1/0", "True", "().__class__"):
        try:
            calculate(Calculation(expression=bad))
        except (ValueError, ArithmeticError):
            continue
        raise AssertionError(bad)
    run(Fixture(), offline=True)
