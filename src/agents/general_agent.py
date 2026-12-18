from pydantic import BaseModel

from src.tools.calculator import Calculation, calculate
from src.tools.doc_lookup import Lookup, lookup


class Explanation(BaseModel):
    answer: str


class GeneralAgent:
    def __init__(self, client, db):
        self.client, self.db = client, db

    def run(self, query, route, argument):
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

    def improvement(self, facts):
        a, b = (facts[x] for x in ("baseline", "proposed"))
        expr = f"(({b}-{a})/{a})*100"
        result = calculate(Calculation(expression=expr))
        return (
            f"From {a:g}% to {b:g}%: {result.value:g}% relative improvement, "
            f"{b - a:g} percentage points."
        )
