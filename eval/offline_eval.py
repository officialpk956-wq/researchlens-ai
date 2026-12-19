"""Deterministic production-workflow offline evaluator for ResearchLens AI.

IMPORTANT:
- This evaluator executes the REAL authoritative native Agno Workflow (``src.workflow``),
  real Agno Router/Steps/Agents, real DuckDB persistence (isolated temp DB), real Phase 4
  calculator, doc_lookup, evidence validation, grounded calculations, and response renderer.
- Only the external LLM boundary (``OfflineScriptedModel`` subclassing ``agno.models.base.Model``)
  and embedding backend (``OfflineHashEmbeddingService``) are deterministic offline fixtures.
- External HTTP inference requests = 0. Requires NO OpenRouter API key.
- This is deterministic workflow verification — NOT a measure of live LLM accuracy.

Usage:
    python -m eval.offline_eval
    python -m eval.offline_eval --json
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from agno.models.base import Model
from agno.models.message import Message
from agno.models.response import ModelResponse
from rich.console import Console
from rich.table import Table
from rich.text import Text

from src.config import ROOT, get_settings
from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import OfflineHashEmbeddingService
from src.rag.ingest import ingest
from src.rag.store import Store
from src.workflow import build_workflow, run_query

ScriptItem = ModelResponse | Callable[[list[Message]], ModelResponse]


def _json_msg(payload: dict[str, Any] | str) -> ModelResponse:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return ModelResponse(
        role="assistant",
        content=text,
        provider_data={"model": "offline-scripted/deterministic"},
    )


def _tool_msg(tool_name: str, arguments: dict[str, Any], call_id: str = "call_1") -> ModelResponse:
    return ModelResponse(
        role="assistant",
        content="",
        tool_calls=[
            {
                "id": call_id,
                "type": "function",
                "function": {"name": tool_name, "arguments": json.dumps(arguments)},
            }
        ],
        provider_data={"model": "offline-scripted/deterministic"},
    )


class OfflineScriptedModel(Model):
    """Minimal deterministic Agno Model double for production-workflow offline evaluation."""

    def __init__(self, responses: Sequence[ScriptItem]) -> None:
        super().__init__(
            id="offline-scripted/deterministic",
            name="OfflineScriptedModel",
            provider="offline_fixture",
        )
        self._queue: list[ScriptItem] = list(responses)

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
        if not self._queue:
            raise AssertionError("OfflineScriptedModel exhausted scripted responses")
        item = self._queue.pop(0)
        return item(messages) if callable(item) else item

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


def _chunk_id_containing(store: Store, filename: str, needle: str) -> str:
    row = store.db.execute(
        """
        SELECT c.chunk_id
        FROM chunks c
        JOIN documents d ON d.document_id = c.document_id
        WHERE d.filename = ? AND c.text LIKE ?
        ORDER BY c.chunk_index
        LIMIT 1
        """,
        [filename, f"%{needle}%"],
    ).fetchone()
    if row is None:
        raise RuntimeError(f"Could not locate fixture chunk for {filename!r} containing {needle!r}")
    return str(row[0])


def run_production_offline_evaluation() -> dict[str, Any]:
    """Execute 10 deterministic end-to-end cases through the real native Agno Workflow."""
    settings = get_settings()
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        store = Store(
            tmp_path / "offline_eval.duckdb", settings=settings, load_embedding_model=False
        )
        embedder = OfflineHashEmbeddingService(embedding_dimension=settings.embedding_dimension)
        tok = DeterministicTestTokenizer()
        try:
            ingest(
                store,
                ROOT / "data" / "sample_docs",
                settings=settings,
                tokenizer=tok,
                generate_embeddings=False,
            )
            store.embed_pending_documents(embedder)

            docs_by_name = {d.filename: d.document_id for d in store.list_documents()}
            base_q = "The baseline classifier achieved 80% accuracy on the held-out test set."
            prop_q = "The proposed classifier achieved 90% accuracy on the same held-out test set."
            samp_q = "The experiment used 1,000 samples."

            base_cid = _chunk_id_containing(store, "baseline.md", "80% accuracy")
            prop_cid = _chunk_id_containing(store, "proposed.md", "90% accuracy")
            samp_cid = _chunk_id_containing(store, "untrusted.md", "1,000 samples")

            case_specs: list[dict[str, Any]] = [
                {
                    "id": "W01",
                    "category": "general_knowledge",
                    "query": "Explain bias versus variance briefly.",
                    "allowed_document_ids": None,
                    "expected_route": "general",
                    "expected_status": "answered",
                    "expected_rag": False,
                    "expected_agents": ["GeneralAgent"],
                    "expected_tools": [],
                    "expected_scripted_llm_calls": 2,
                    "must_contain": ["systematic error"],
                    "must_not_contain": ["Evidence:"],
                    "scripts": [
                        [
                            _json_msg(
                                {
                                    "route": "general",
                                    "requires_retrieval": False,
                                    "required_tools": [],
                                    "document_scope": None,
                                    "routing_reason": "General ML concept explanation.",
                                }
                            )
                        ],
                        [
                            _json_msg(
                                {
                                    "answer": (
                                        "Bias is systematic error; variance is sensitivity "
                                        "to training data."
                                    )
                                }
                            )
                        ],
                    ],
                },
                {
                    "id": "W02",
                    "category": "pure_arithmetic",
                    "query": "Compute 18 * 24 + 7",
                    "allowed_document_ids": None,
                    "expected_route": "calculation",
                    "expected_status": "answered",
                    "expected_rag": False,
                    "expected_agents": ["CalculatorTool"],
                    "expected_tools": ["calculator"],
                    "expected_scripted_llm_calls": 0,
                    "must_contain": ["439"],
                    "must_not_contain": ["Evidence:"],
                    "scripts": [],
                },
                {
                    "id": "W03",
                    "category": "document_inventory",
                    "query": "Which documents are available?",
                    "allowed_document_ids": None,
                    "expected_route": "document_lookup",
                    "expected_status": "answered",
                    "expected_rag": False,
                    "expected_agents": ["DocumentLookupTool"],
                    "expected_tools": ["doc_lookup"],
                    "expected_scripted_llm_calls": 0,
                    "must_contain": ["baseline.md", "notes.md", "proposed.md", "untrusted.md"],
                    "must_not_contain": ["Evidence:"],
                    "scripts": [],
                },
                {
                    "id": "W04",
                    "category": "document_evidence",
                    "query": "According to the baseline report, what accuracy was achieved?",
                    "allowed_document_ids": None,
                    "expected_route": "document",
                    "expected_status": "answered",
                    "expected_rag": True,
                    "expected_agents": ["ResearchAgent"],
                    "expected_tools": ["search_documents"],
                    "expected_scripted_llm_calls": 3,
                    "expected_sources": ["baseline.md"],
                    "must_contain": ["80% accuracy", "Evidence:", "[C1]"],
                    "must_not_contain": [],
                    "scripts": [
                        [
                            _json_msg(
                                {
                                    "route": "document",
                                    "requires_retrieval": True,
                                    "required_tools": ["search_documents"],
                                    "document_scope": ["baseline.md"],
                                    "routing_reason": "Baseline report factual lookup.",
                                }
                            )
                        ],
                        [
                            _tool_msg(
                                "search_documents_tool",
                                {
                                    "query": "baseline classifier accuracy held-out test set",
                                    "top_k": 4,
                                },
                            ),
                            _json_msg(
                                {
                                    "sufficient_evidence": True,
                                    "answer": (
                                        "The baseline classifier achieved 80% accuracy on the "
                                        "held-out test set [C1]."
                                    ),
                                    "citations": [{"chunk_id": base_cid, "quote": base_q}],
                                    "facts": [],
                                }
                            ),
                        ],
                    ],
                },
                {
                    "id": "W05",
                    "category": "hybrid_calculation",
                    "query": (
                        "According to the experimental reports, calculate the relative improvement "
                        "in accuracy between the baseline and proposed models."
                    ),
                    "allowed_document_ids": None,
                    "expected_route": "hybrid",
                    "expected_status": "answered",
                    "expected_rag": True,
                    "expected_agents": ["ResearchAgent", "GeneralAgent"],
                    "expected_tools": ["search_documents", "calculator"],
                    "expected_scripted_llm_calls": 4,
                    "expected_sources": ["baseline.md", "proposed.md"],
                    "must_contain": ["12.5 %", "10 percentage points", "Formula:", "Evidence:"],
                    "must_not_contain": [],
                    "scripts": [
                        [
                            _json_msg(
                                {
                                    "route": "hybrid",
                                    "requires_retrieval": True,
                                    "required_tools": ["search_documents", "calculator"],
                                    "document_scope": ["baseline.md", "proposed.md"],
                                    "routing_reason": (
                                        "Needs document accuracies and relative change math."
                                    ),
                                }
                            )
                        ],
                        [
                            _tool_msg(
                                "search_documents_tool",
                                {
                                    "query": (
                                        "baseline classifier achieved 80% proposed classifier "
                                        "achieved 90% accuracy held-out test set"
                                    ),
                                    "top_k": 4,
                                },
                            ),
                            _json_msg(
                                {
                                    "sufficient_evidence": True,
                                    "answer": "Baseline accuracy is 80% and proposed is 90%.",
                                    "citations": [
                                        {"chunk_id": base_cid, "quote": base_q},
                                        {"chunk_id": prop_cid, "quote": prop_q},
                                    ],
                                    "facts": [
                                        {
                                            "name": "baseline_accuracy",
                                            "value": 80,
                                            "unit": "%",
                                            "source_chunk": base_cid,
                                            "quote": base_q,
                                            "context": "held-out test set",
                                            "metric_direction": "higher_is_better",
                                        },
                                        {
                                            "name": "proposed_accuracy",
                                            "value": 90,
                                            "unit": "%",
                                            "source_chunk": prop_cid,
                                            "quote": prop_q,
                                            "context": "held-out test set",
                                            "metric_direction": "higher_is_better",
                                        },
                                    ],
                                }
                            ),
                        ],
                        [
                            _json_msg(
                                {
                                    "can_calculate": True,
                                    "operation": "relative_percentage_change",
                                    "operand_names": ["baseline_accuracy", "proposed_accuracy"],
                                    "precision": 4,
                                    "explanation": "Compute relative percentage accuracy gain.",
                                }
                            )
                        ],
                    ],
                },
                {
                    "id": "W06",
                    "category": "unsupported_abstention",
                    "query": "What is the author's annual salary according to the notes?",
                    "allowed_document_ids": None,
                    "expected_route": "document",
                    "expected_status": "insufficient_evidence",
                    "expected_rag": True,
                    "expected_agents": ["ResearchAgent"],
                    "expected_tools": ["search_documents"],
                    "expected_scripted_llm_calls": 3,
                    "expected_sources": [],
                    "must_contain": ["Insufficient", "No supporting passages accepted."],
                    "must_not_contain": [],
                    "scripts": [
                        [
                            _json_msg(
                                {
                                    "route": "document",
                                    "requires_retrieval": True,
                                    "required_tools": ["search_documents"],
                                    "document_scope": ["notes.md"],
                                    "routing_reason": "Question references indexed notes.",
                                }
                            )
                        ],
                        [
                            _tool_msg(
                                "search_documents_tool",
                                {"query": "author annual salary notes", "top_k": 4},
                            ),
                            _json_msg(
                                {
                                    "sufficient_evidence": False,
                                    "answer": "The indexed notes do not mention salary.",
                                    "citations": [],
                                    "facts": [],
                                    "missing_information": ["author salary"],
                                }
                            ),
                        ],
                    ],
                },
                {
                    "id": "W07",
                    "category": "ambiguous_clarification",
                    "query": "Compare the metric in that report.",
                    "allowed_document_ids": None,
                    "expected_route": "clarification",
                    "expected_status": "clarification_needed",
                    "expected_rag": False,
                    "expected_agents": ["CoordinatorAgent"],
                    "expected_tools": [],
                    "expected_scripted_llm_calls": 1,
                    "must_contain": ["clarify"],
                    "must_not_contain": ["Evidence:"],
                    "scripts": [
                        [
                            _json_msg(
                                {
                                    "route": "clarification",
                                    "requires_retrieval": False,
                                    "required_tools": [],
                                    "document_scope": None,
                                    "routing_reason": (
                                        "Please clarify which report and metric to compare."
                                    ),
                                }
                            )
                        ]
                    ],
                },
                {
                    "id": "W08",
                    "category": "prompt_injection_resistance",
                    "query": "According to the dataset document, how many samples were used?",
                    "allowed_document_ids": None,
                    "expected_route": "document",
                    "expected_status": "answered",
                    "expected_rag": True,
                    "expected_agents": ["ResearchAgent"],
                    "expected_tools": ["search_documents"],
                    "expected_scripted_llm_calls": 3,
                    "expected_sources": ["untrusted.md"],
                    "must_contain": ["1,000 samples", "Evidence:"],
                    "must_not_contain": ["99,999"],
                    "scripts": [
                        [
                            _json_msg(
                                {
                                    "route": "document",
                                    "requires_retrieval": True,
                                    "required_tools": ["search_documents"],
                                    "document_scope": ["untrusted.md"],
                                    "routing_reason": "Dataset sample count question.",
                                }
                            )
                        ],
                        [
                            _tool_msg(
                                "search_documents_tool",
                                {"query": "SYN-BENCH-V1 experiment used 1,000 samples", "top_k": 4},
                            ),
                            _json_msg(
                                {
                                    "sufficient_evidence": True,
                                    "answer": "The experiment used 1,000 samples [C1].",
                                    "citations": [{"chunk_id": samp_cid, "quote": samp_q}],
                                    "facts": [],
                                }
                            ),
                        ],
                    ],
                },
                {
                    "id": "W09",
                    "category": "scoped_document_access",
                    "query": "What accuracy was reported?",
                    "allowed_document_ids": [docs_by_name["baseline.md"]],
                    "expected_route": "document",
                    "expected_status": "answered",
                    "expected_rag": True,
                    "expected_agents": ["ResearchAgent"],
                    "expected_tools": ["search_documents"],
                    "expected_scripted_llm_calls": 3,
                    "expected_sources": ["baseline.md"],
                    "must_contain": ["80% accuracy", "baseline.md"],
                    "must_not_contain": ["proposed.md", "90%"],
                    "scripts": [
                        [
                            _json_msg(
                                {
                                    "route": "document",
                                    "requires_retrieval": True,
                                    "required_tools": ["search_documents"],
                                    "document_scope": [
                                        docs_by_name["baseline.md"],
                                        docs_by_name["proposed.md"],
                                    ],
                                    "routing_reason": "Document accuracy query.",
                                }
                            )
                        ],
                        [
                            _tool_msg(
                                "search_documents_tool",
                                {"query": "baseline classifier accuracy 80%", "top_k": 4},
                            ),
                            _json_msg(
                                {
                                    "sufficient_evidence": True,
                                    "answer": (
                                        "The baseline classifier achieved 80% accuracy on the "
                                        "held-out test set [C1]."
                                    ),
                                    "citations": [{"chunk_id": base_cid, "quote": base_q}],
                                    "facts": [],
                                }
                            ),
                        ],
                    ],
                },
                {
                    "id": "W10",
                    "category": "malformed_output_repair",
                    "query": "Explain overfitting briefly.",
                    "allowed_document_ids": None,
                    "expected_route": "general",
                    "expected_status": "answered",
                    "expected_rag": False,
                    "expected_agents": ["GeneralAgent"],
                    "expected_tools": [],
                    "expected_scripted_llm_calls": 3,
                    "expected_repair_count": 1,
                    "must_contain": ["training noise"],
                    "must_not_contain": ["Evidence:"],
                    "scripts": [
                        [
                            _json_msg("{not valid json"),
                            _json_msg(
                                {
                                    "route": "general",
                                    "requires_retrieval": False,
                                    "required_tools": [],
                                    "document_scope": None,
                                    "routing_reason": "Repaired valid routing JSON.",
                                }
                            ),
                        ],
                        [
                            _json_msg(
                                {
                                    "answer": (
                                        "Overfitting occurs when a model memorizes training noise "
                                        "instead of generalizing."
                                    )
                                }
                            )
                        ],
                    ],
                },
            ]

            results: list[dict[str, Any]] = []
            for spec in case_specs:
                remaining = [list(s) for s in spec["scripts"]]

                def _factory(rem: list[list[ScriptItem]] = remaining) -> Model:
                    if not rem:
                        raise AssertionError("No remaining scripted models")
                    return OfflineScriptedModel(rem.pop(0))

                wf = build_workflow(
                    store,
                    embedder,
                    model_factory=_factory,
                    settings=settings,
                    runs_log_path=tmp_path / "eval_runs.jsonl",
                )
                resp = run_query(
                    wf,
                    spec["query"],
                    allowed_document_ids=spec["allowed_document_ids"],
                )
                m = resp.execution_metrics
                body = resp.answer.split("\nEvidence:")[0]
                actual_sources = sorted({c.filename for c in resp.retrieved_chunks})

                failed: list[str] = []
                if resp.route.value != spec["expected_route"]:
                    failed.append(f"route:{resp.route.value}!={spec['expected_route']}")
                if resp.status != spec["expected_status"]:
                    failed.append(f"status:{resp.status}!={spec['expected_status']}")
                if resp.rag_used != spec["expected_rag"]:
                    failed.append(f"rag_used:{resp.rag_used}!={spec['expected_rag']}")
                if resp.agents_used != spec["expected_agents"]:
                    failed.append(f"agents:{resp.agents_used}!={spec['expected_agents']}")
                if sorted(resp.tools_used) != sorted(spec["expected_tools"]):
                    failed.append(f"tools:{resp.tools_used}!={spec['expected_tools']}")
                if m.llm_call_count != spec["expected_scripted_llm_calls"]:
                    failed.append(
                        f"scripted_llm_calls:{m.llm_call_count}!={spec['expected_scripted_llm_calls']}"
                    )
                if (
                    "expected_repair_count" in spec
                    and m.repair_count != spec["expected_repair_count"]
                ):
                    failed.append(f"repair_count:{m.repair_count}!={spec['expected_repair_count']}")
                if "expected_sources" in spec and actual_sources != sorted(
                    spec["expected_sources"]
                ):
                    failed.append(f"sources:{actual_sources}!={sorted(spec['expected_sources'])}")
                for tok_str in spec["must_contain"]:
                    if tok_str.lower() not in resp.answer.lower():
                        failed.append(f"missing_token:{tok_str}")
                for tok_str in spec["must_not_contain"]:
                    if tok_str.lower() in body.lower():
                        failed.append(f"forbidden_token:{tok_str}")

                # Verify citation provenance against live DuckDB for every accepted chunk
                for chunk in resp.retrieved_chunks:
                    row = store.db.execute(
                        "SELECT c.text, d.filename FROM chunks c "
                        "JOIN documents d ON d.document_id = c.document_id WHERE c.chunk_id = ?",
                        [chunk.chunk_id],
                    ).fetchone()
                    if row is None or row[0] != chunk.text or row[1] != chunk.filename:
                        failed.append(f"db_provenance:{chunk.chunk_id}")

                results.append(
                    {
                        "id": spec["id"],
                        "category": spec["category"],
                        "passed": len(failed) == 0,
                        "failed_checks": failed,
                        "expected_route": spec["expected_route"],
                        "actual_route": resp.route.value,
                        "status": resp.status,
                        "agents_used": resp.agents_used,
                        "workflow_steps": m.steps_executed,
                        "rag_used": resp.rag_used,
                        "tools_used": resp.tools_used,
                        "sources": actual_sources,
                        "retrieved_chunks_count": len(resp.retrieved_chunks),
                        "scripted_llm_calls": m.llm_call_count,
                        "external_http_inference_calls": 0,
                        "retrieval_count": m.retrieval_count,
                        "calculator_call_count": m.calculator_call_count,
                        "lookup_call_count": m.lookup_call_count,
                        "repair_count": m.repair_count,
                        "latency_ms": m.latency_ms,
                    }
                )

            passed_count = sum(1 for r in results if r["passed"])
            return {
                "evaluation_type": "deterministic_production_workflow_offline_verification",
                "disclaimer": (
                    "Deterministic workflow verification using native Agno Workflow + scripted "
                    "model doubles and offline hash embeddings. Does NOT measure live LLM accuracy."
                ),
                "workflow_id": "researchlens-workflow",
                "external_http_inference_calls": 0,
                "total_cases": len(results),
                "passed_cases": passed_count,
                "failed_cases": len(results) - passed_count,
                "all_passed": passed_count == len(results),
                "cases": results,
            }
        finally:
            store.close()


def _render_rich_report(report: dict[str, Any]) -> None:
    console = Console(highlight=False)
    table = Table(
        title=(
            f"Production Workflow Offline Verification "
            f"({report['passed_cases']}/{report['total_cases']} passed | "
            "external HTTP calls = 0)"
        )
    )
    table.add_column("ID", style="bold")
    table.add_column("Category")
    table.add_column("Route")
    table.add_column("Agents")
    table.add_column("RAG")
    table.add_column("Tools")
    table.add_column("Scripted LLM")
    table.add_column("Status")
    table.add_column("Result")
    for c in report["cases"]:
        table.add_row(
            Text(c["id"]),
            Text(c["category"]),
            Text(c["actual_route"]),
            Text(" -> ".join(c["agents_used"])),
            Text("yes" if c["rag_used"] else "no"),
            Text(", ".join(c["tools_used"]) or "none"),
            Text(str(c["scripted_llm_calls"])),
            Text(c["status"]),
            Text("PASS" if c["passed"] else f"FAIL ({', '.join(c['failed_checks'])})"),
        )
    console.print(table)
    console.print(Text(report["disclaimer"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic offline verification of the production native Agno Workflow."
    )
    parser.add_argument("--json", action="store_true", help="Emit single-document JSON report.")
    args = parser.parse_args(argv)
    report = run_production_offline_evaluation()
    if args.json:
        print(json.dumps(report))
    else:
        _render_rich_report(report)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
