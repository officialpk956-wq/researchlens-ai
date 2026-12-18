import re
from typing import Literal

from pydantic import BaseModel

from src.agents.general_agent import GeneralAgent
from src.agents.retriever_agent import RetrieverAgent, accuracy_facts


class Decision(BaseModel):
    route: Literal[
        "general", "document", "hybrid", "calculation", "document_lookup", "clarification"
    ]
    argument: str = ""


class Coordinator:
    def __init__(self, client, store):
        self.client = client
        self.general = GeneralAgent(client, store.db)
        self.research = RetrieverAgent(client, store)

    def decide(self, query):
        text = query.strip().lower().rstrip("?.")
        math = re.fullmatch(r"(?:(?:compute|calculate|what is)\s+)?([0-9+*/.() -]+)", text)
        if math and re.search(r"\d", math[1]):
            return Decision(route="calculation", argument=math[1].strip())
        lookup = re.fullmatch(
            r"(how many|which|list)(?: the)? (?:indexed |available )?"
            r"documents(?: are (?:indexed|available))?",
            text,
        )
        if lookup:
            arg = "count" if lookup[1] == "how many" else "list"
            return Decision(route="document_lookup", argument=arg)
        return self.client.ask(
            Decision,
            "Route generic knowledge to general. Route questions about our notes, papers, reports, "
            "documents or experimental dataset to document. For relative accuracy improvement "
            "from reports use hybrid. For other ambiguous document calculations use clarification. "
            "For standalone arithmetic supply expression in argument. For document_lookup "
            "supply list or count. Never answer here.",
            query,
        )

    def ask(self, query):
        before = self.client.calls
        decision = self.decide(query)
        route = decision.route
        rag = route in ("document", "hybrid")
        chunks, tools = [], []
        if rag:
            agent = "RetrieverAgent"
            chunks = self.research.run(query)
            tools.append("search_documents")
            facts = accuracy_facts(chunks) if route == "hybrid" else {}
            if not chunks or route == "hybrid" and len(facts) != 2:
                answer = "Insufficient evidence in the indexed documents."
            elif route == "hybrid":
                agent += " -> GeneralAgent"
                answer = self.general.improvement(facts)
                tools.append("calculator")
            else:
                answer = " ".join(c["quote"] for c in chunks)
            answer += "\nEvidence:\n" + (
                "\n".join(
                    f"[{c['id']}] {c['filename']} page={c['page'] or 'N/A'} "
                    f"section={c['section']} cosine={c['score']:.4f} | {c['quote']}"
                    for c in chunks
                )
                or "No supporting passages accepted."
            )
        elif route == "clarification":
            agent, answer = "Coordinator", "Which document and metric do you mean?"
        else:
            agent = "GeneralAgent"
            answer, tool = self.general.run(query, route, decision.argument)
            if tool:
                tools.append(tool)
        return dict(
            route=route,
            agent=agent,
            rag_used=rag,
            retrieved_chunks=chunks,
            answer=answer,
            tools=tools,
            llm_calls=self.client.calls - before,
        )
