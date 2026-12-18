"""Phase 1 Agno Framework Proof-of-Concept verification tests (no live LLM calls).

Verifies native Agno 3.3.4 primitives:
1. Workflow construction.
2. Router as the first workflow component.
3. Deterministic selector returning a single step (by step name and by Step object).
4. Deterministic selector returning multiple steps (list[Step]).
5. Sequential execution of multiple selected steps.
6. Structured Pydantic output handoff from step 1 to step 2 via StepInput.previous_step_content.
7. Custom step executors returning StepOutput.
8. AgentOS workflow registration and FastAPI ASGI app inspection.
9. SqliteDb operational persistence initialization and session/run storage.
10. Tracing initialization (AgentOS tracing=True and setup_tracing) writing trace/span tables.
11. Agent + OpenRouter construction with output_schema (offline instantiation only).
"""

from __future__ import annotations

from pathlib import Path

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.openrouter import OpenRouter
from agno.os import AgentOS
from agno.run.base import RunStatus
from agno.tracing import setup_tracing
from agno.workflow import Router, Step, StepInput, StepOutput, Workflow
from sqlalchemy import inspect as sqla_inspect

from src.schemas import (
    ExtractedFact,
    GeneralResult,
    ResearchResult,
    RetrievedChunk,
    RoutingDecision,
)

SAMPLE_SHA = "b" * 64


def _build_poc_workflow(db: SqliteDb, execution_log: list[str]) -> Workflow:
    """Build a minimal deterministic Agno Workflow mirroring the ResearchLens Router topology."""

    def calculator_executor(step_input: StepInput) -> StepOutput:
        execution_log.append("calculator_step")
        return StepOutput(
            content=GeneralResult(
                answer="439",
                tools_used=["calculator"],
                used_supplied_evidence=False,
                calculation_expression="18 * 24 + 7",
                calculation_result=439.0,
            )
        )

    def research_executor(step_input: StepInput) -> StepOutput:
        execution_log.append("research_step")
        chunks = [
            RetrievedChunk(
                chunk_id=f"{SAMPLE_SHA}:0",
                document_id=SAMPLE_SHA,
                filename="baseline.md",
                text="The baseline classifier achieved 80% accuracy.",
                score=0.95,
                score_type="cosine",
                quote="The baseline classifier achieved 80% accuracy.",
            ),
            RetrievedChunk(
                chunk_id=f"{SAMPLE_SHA}:1",
                document_id=SAMPLE_SHA,
                filename="proposed.md",
                text="The proposed classifier achieved 90% accuracy.",
                score=0.94,
                score_type="cosine",
                quote="The proposed classifier achieved 90% accuracy.",
            ),
        ]
        result = ResearchResult(
            query=step_input.get_input_as_string(),
            sufficient_evidence=True,
            answer="Baseline accuracy is 80% and proposed accuracy is 90%.",
            retrieved_chunks=chunks,
            extracted_facts=[
                ExtractedFact(
                    name="baseline", value=80.0, unit="%", source_chunk=f"{SAMPLE_SHA}:0"
                ),
                ExtractedFact(
                    name="proposed", value=90.0, unit="%", source_chunk=f"{SAMPLE_SHA}:1"
                ),
            ],
            citations=[f"{SAMPLE_SHA}:0", f"{SAMPLE_SHA}:1"],
        )
        return StepOutput(content=result)

    def general_hybrid_executor(step_input: StepInput) -> StepOutput:
        execution_log.append("general_step")
        prev = step_input.previous_step_content
        assert isinstance(prev, ResearchResult), (
            f"Expected ResearchResult from previous_step_content, got {type(prev).__name__}"
        )
        by_name = step_input.get_step_content("research_step")
        assert isinstance(by_name, ResearchResult)

        facts = {f.name: float(f.value) for f in prev.extracted_facts}
        rel = ((facts["proposed"] - facts["baseline"]) / facts["baseline"]) * 100.0
        return StepOutput(
            content=GeneralResult(
                answer=f"Relative improvement is {rel:g}%.",
                tools_used=["calculator"],
                used_supplied_evidence=True,
                calculation_expression="((90 - 80) / 80) * 100",
                calculation_result=rel,
            )
        )

    calc_step = Step(name="calculator_step", executor=calculator_executor)
    research_step = Step(name="research_step", executor=research_executor)
    general_step = Step(name="general_step", executor=general_hybrid_executor)

    def deterministic_selector(step_input: StepInput) -> str | Step | list[Step]:
        query = step_input.get_input_as_string().lower()
        if "relative" in query:
            return [research_step, general_step]
        if "compute" in query:
            return calc_step
        return "research_step"

    router = Router(
        name="researchlens_router",
        selector=deterministic_selector,
        choices=[calc_step, research_step, general_step],
    )

    return Workflow(
        id="researchlens-poc",
        name="ResearchLens PoC Workflow",
        description="Phase 1 deterministic verification of native Agno Workflow + Router.",
        db=db,
        steps=[router],
        telemetry=False,
    )


def test_agno_router_single_step_selection_by_object_and_name(tmp_path: Path) -> None:
    db = SqliteDb(db_file=str(tmp_path / "single.db"), id="single-db")
    try:
        log: list[str] = []
        workflow = _build_poc_workflow(db, log)

        # Single step returned as a Step object
        calc_run = workflow.run(input="Compute 18 * 24 + 7", session_id="sess-calc")
        assert calc_run.status == RunStatus.completed
        assert log == ["calculator_step"]
        assert isinstance(calc_run.content, GeneralResult)
        assert calc_run.content.answer == "439"
        assert calc_run.content.calculation_result == 439.0

        # Single step returned as a step-name string
        log.clear()
        doc_run = workflow.run(input="What was the baseline accuracy?", session_id="sess-doc")
        assert doc_run.status == RunStatus.completed
        assert log == ["research_step"]
        assert isinstance(doc_run.content, ResearchResult)
        assert doc_run.content.sufficient_evidence is True
        assert len(doc_run.content.extracted_facts) == 2
    finally:
        db.db_engine.dispose()


def test_agno_router_multi_step_sequential_structured_handoff(tmp_path: Path) -> None:
    db = SqliteDb(db_file=str(tmp_path / "hybrid.db"), id="hybrid-db")
    try:
        log: list[str] = []
        workflow = _build_poc_workflow(db, log)

        run_output = workflow.run(
            input="Calculate the relative accuracy improvement from baseline to proposed.",
            session_id="sess-hybrid",
        )

        assert run_output.status == RunStatus.completed
        assert log == ["research_step", "general_step"]
        assert isinstance(run_output.content, GeneralResult)
        assert run_output.content.used_supplied_evidence is True
        assert run_output.content.calculation_result == 12.5
        assert "12.5%" in run_output.content.answer

        # Router records every executed nested StepOutput in order
        assert run_output.step_results is not None
        assert len(run_output.step_results) == 1
        nested_steps = run_output.step_results[0].steps
        assert nested_steps is not None
        assert [step.step_name for step in nested_steps] == ["research_step", "general_step"]
        assert isinstance(nested_steps[0].content, ResearchResult)
        assert isinstance(nested_steps[1].content, GeneralResult)
    finally:
        db.db_engine.dispose()


def test_agno_sqlite_persistence_agentos_and_tracing(tmp_path: Path) -> None:
    db_path = tmp_path / "agentos_traces.db"
    db = SqliteDb(db_file=str(db_path), id="poc-agentos-db")
    try:
        log: list[str] = []
        workflow = _build_poc_workflow(db, log)

        # Initialize tracing and register workflow in AgentOS
        setup_tracing(db=db, batch_processing=False)
        agent_os = AgentOS(
            id="researchlens-os-poc",
            name="ResearchLens PoC OS",
            workflows=[workflow],
            db=db,
            tracing=True,
            telemetry=False,
        )

        assert agent_os.workflows is not None
        assert any(w.id == "researchlens-poc" for w in agent_os.workflows)

        app = agent_os.get_app()
        openapi_paths = set(app.openapi().get("paths", {}).keys())
        assert "/workflows" in openapi_paths
        assert any("/workflows/{workflow_id}" in path for path in openapi_paths)
        assert any("trace" in path for path in openapi_paths)

        # Execute workflow and verify SQLite operational + tracing tables exist
        run_output = workflow.run(
            input="Calculate the relative accuracy improvement.",
            session_id="sess-persisted",
        )
        assert run_output.status == RunStatus.completed
        assert db_path.exists()

        tables = set(sqla_inspect(db.db_engine).get_table_names())
        assert "agno_sessions" in tables
        assert "agno_runs" in tables
        assert "agno_traces" in tables
        assert "agno_spans" in tables
    finally:
        db.db_engine.dispose()


def test_agno_agent_and_openrouter_offline_construction() -> None:
    """Verify Agno Agent + OpenRouter + output_schema API signatures without network calls."""
    model = OpenRouter(
        id="openrouter/free",
        api_key="dummy-offline-construction-only",
        base_url="https://openrouter.ai/api/v1",
        timeout=60.0,
    )
    coordinator = Agent(
        id="coordinator-poc",
        name="CoordinatorAgent",
        model=model,
        instructions="Classify intent into RoutingDecision.",
        output_schema=RoutingDecision,
        use_json_mode=True,
    )

    assert coordinator.name == "CoordinatorAgent"
    assert coordinator.output_schema is RoutingDecision
    assert coordinator.use_json_mode is True
    assert coordinator.model.id == "openrouter/free"
