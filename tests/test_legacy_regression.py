"""Regression tests preserving existing Phase 0 calculator, lookup, and offline fixture checks."""

from __future__ import annotations

import json
import subprocess
import sys

import duckdb
import pytest

from colab_runner import verify
from offline_test import Fixture
from src.agents.coordinator import Coordinator
from src.config import ROOT
from src.rag.ingest import ingest
from src.rag.store import Store
from src.tools.calculator import Calculation, calculate
from src.tools.doc_lookup import Lookup, lookup


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("18 * 24 + 7", 439.0),
        ("((90 - 80) / 80) * 100", 12.5),
        ("-5 + 12.5", 7.5),
        ("2 ** 10", 1024.0),
        ("+(3 * (4 + 6)) / 5", 6.0),
    ],
)
def test_existing_calculator_valid_expressions(expression: str, expected: float) -> None:
    result = calculate(Calculation(expression=expression))
    assert result.value == pytest.approx(expected)


@pytest.mark.parametrize(
    "bad_expression",
    [
        "foo()",
        "2**500",
        "1/0",
        "True",
        "().__class__",
        "__import__('os').system('echo hi')",
        "10 ** 12 * 10 ** 12",
    ],
)
def test_existing_calculator_rejects_unsafe_or_invalid_expressions(bad_expression: str) -> None:
    with pytest.raises((ValueError, ArithmeticError)):
        calculate(Calculation(expression=bad_expression))


def test_existing_doc_lookup_count_and_list() -> None:
    db = duckdb.connect(":memory:")
    try:
        db.execute("CREATE TABLE documents (id VARCHAR PRIMARY KEY, filename VARCHAR)")
        db.execute("INSERT INTO documents VALUES ('1', 'b.md'), ('2', 'a.md')")

        count_res = lookup(db, Lookup(operation="count"))
        assert count_res.count == 2
        assert count_res.filenames == []

        list_res = lookup(db, Lookup(operation="list"))
        assert list_res.count == 2
        assert list_res.filenames == ["a.md", "b.md"]
    finally:
        db.close()


def test_existing_offline_9_query_regression() -> None:
    store = Store(":memory:", offline=True)
    try:
        ingest(store, ROOT / "data" / "sample_docs")
        coordinator = Coordinator(Fixture(), store)
        cases = json.loads((ROOT / "eval" / "queries.json").read_text(encoding="utf-8"))

        assert len(cases) == 9
        for case in cases:
            response = coordinator.ask(case["query"])
            failed = verify(case, response, store.db)
            assert failed == [], f"Case {case['id']} failed checks: {failed} | response={response}"
    finally:
        store.db.close()


def test_sync_colab_local_check_preserved() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "sync_colab.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SYNC_OK " in proc.stdout
