"""Regression tests for the Phase 6 production-workflow offline evaluator (eval/offline_eval.py)."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

import cli
from eval.offline_eval import run_production_offline_evaluation
from src.agents.coordinator import Coordinator


def test_offline_evaluator_uses_production_workflow_never_legacy_coordinator(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Prove `cli.py evaluate offline` runs native Agno Workflow, never legacy Coordinator."""
    with patch.object(
        Coordinator,
        "ask",
        side_effect=AssertionError("Legacy Coordinator.ask must NOT be called"),
    ):
        rc = cli.main(["evaluate", "offline", "--json"])

    assert rc == 0
    raw = capsys.readouterr().out
    report = json.loads(raw)
    assert report["evaluation_type"] == "deterministic_production_workflow_offline_verification"
    assert report["workflow_id"] == "researchlens-workflow"
    assert report["external_http_inference_calls"] == 0
    assert report["all_passed"] is True
    assert report["total_cases"] == 10
    assert report["passed_cases"] == 10
    assert report["failed_cases"] == 0

    by_id = {c["id"]: c for c in report["cases"]}
    # Fast paths must execute 0 scripted LLM calls and 0 retrievals
    assert by_id["W02"]["scripted_llm_calls"] == 0
    assert by_id["W02"]["retrieval_count"] == 0
    assert by_id["W03"]["scripted_llm_calls"] == 0
    assert by_id["W03"]["retrieval_count"] == 0
    # Hybrid case exercises ResearchAgent -> GeneralAgent with calculator
    assert by_id["W05"]["agents_used"] == ["ResearchAgent", "GeneralAgent"]
    assert by_id["W05"]["calculator_call_count"] == 1
    # Malformed JSON repair exercised
    assert by_id["W10"]["repair_count"] == 1


def test_offline_evaluator_returns_nonzero_exit_on_failure() -> None:
    """Verify non-zero exit code when any case fails."""
    from eval import offline_eval

    fake_fail = run_production_offline_evaluation()
    fake_fail["all_passed"] = False
    fake_fail["failed_cases"] = 1
    with patch.object(offline_eval, "run_production_offline_evaluation", return_value=fake_fail):
        assert offline_eval.main(["--json"]) == 1
