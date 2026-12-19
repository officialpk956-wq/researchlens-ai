"""Automated tests for the Phase 6 Rich CLI (cli.py)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

import cli
from src.config import Settings
from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import OfflineHashEmbeddingService
from src.rag.ingest import ingest_file
from src.rag.store import Store
from tests.agno_test_helpers import (
    first_chunk_id,
    json_response,
    make_scripted_model_factory,
    tool_call_response,
)


def _seed_db(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    kb_path = tmp_path / "cli_kb.duckdb"
    os_path = tmp_path / "cli_os.db"
    store = Store(kb_path, load_embedding_model=False)
    embedder = OfflineHashEmbeddingService(embedding_dimension=384)
    tok = DeterministicTestTokenizer()
    try:
        files = {
            "baseline": (
                "baseline.md",
                (
                    "# Baseline\n\n"
                    "The baseline classifier achieved 80% accuracy on the held-out test set "
                    "(α = 0.05, [bold red]literal[/bold red]).\n"
                ),
            ),
            "proposed": (
                "proposed.md",
                (
                    "# Proposed\n\n"
                    "The proposed classifier achieved 90% accuracy on the same held-out test set.\n"
                ),
            ),
        }
        ids: dict[str, str] = {}
        for k, (name, text) in files.items():
            p = tmp_path / name
            p.write_text(text, encoding="utf-8")
            r = ingest_file(store, p, tokenizer=tok, generate_embeddings=False)
            assert r.document_id is not None
            ids[k] = r.document_id
        store.embed_pending_documents(embedder)
        ids["baseline_cid"] = first_chunk_id(store, ids["baseline"])
        ids["proposed_cid"] = first_chunk_id(store, ids["proposed"])
    finally:
        store.close()
    return kb_path, os_path, ids


def test_cli_help_and_doctor(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    help_out = capsys.readouterr().out
    assert "ingest" in help_out and "documents" in help_out and "doctor" in help_out

    rc = cli.main(
        [
            "doctor",
            "--json",
            "--db-path",
            str(tmp_path / "missing.duckdb"),
            "--agno-db-path",
            str(tmp_path / "os.db"),
        ],
        settings=Settings(openrouter_api_key=None),
    )
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    by_name = {c["component"]: c for c in parsed["checks"]}
    assert by_name["DuckDB"]["status"] == "READY"
    assert by_name["OpenRouter key"]["status"] == "MISSING"
    assert by_name["Offline calculator & inventory"]["status"] == "READY"


def test_cli_ingest_and_documents_empty_and_populated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kb_path = tmp_path / "ing.duckdb"
    # Empty DB
    rc_empty = cli.main(["documents", "--json", "--db-path", str(kb_path)])
    assert rc_empty == 0
    assert json.loads(capsys.readouterr().out)["count"] == 0

    # Ingest single file without embeddings -> awaiting_embeddings
    doc = tmp_path / "sample.md"
    doc.write_text("# Sample\n\nAccuracy was 88%.\n", encoding="utf-8")
    rc_noemb = cli.main(
        [
            "ingest",
            str(doc),
            "--backend",
            "fixture",
            "--no-embeddings",
            "--json",
            "--db-path",
            str(kb_path),
        ]
    )
    assert rc_noemb == 0
    out_noemb = json.loads(capsys.readouterr().out)
    assert out_noemb["results"][0]["readiness"] == "awaiting_embeddings"

    # Ingest with fixture embeddings -> indexed
    rc_ing = cli.main(
        ["ingest", str(doc), "--backend", "fixture", "--json", "--db-path", str(kb_path)]
    )
    assert rc_ing == 0
    out_ing = json.loads(capsys.readouterr().out)
    assert out_ing["results"][0]["readiness"] == "indexed"

    # Documents list + filename filter + unknown filter
    rc_list = cli.main(["documents", "--json", "--db-path", str(kb_path)])
    assert rc_list == 0
    assert json.loads(capsys.readouterr().out)["filenames"] == ["sample.md"]

    rc_unk = cli.main(
        ["documents", "--document", "nonexistent.pdf", "--json", "--db-path", str(kb_path)]
    )
    assert rc_unk == 0
    assert json.loads(capsys.readouterr().out)["count"] == 0


def test_cli_ask_arithmetic_inventory_json_markup_unicode_and_missing_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kb_path, os_path, ids = _seed_db(tmp_path)
    runs_log = tmp_path / "cli_runs.jsonl"

    # 1. Pure arithmetic JSON output -> exact single JSON document, zero ANSI
    rc_calc = cli.main(
        [
            "ask",
            "Compute 18 * 24 + 7",
            "--json",
            "--backend",
            "fixture",
            "--db-path",
            str(kb_path),
            "--agno-db-path",
            str(os_path),
            "--runs-log-path",
            str(runs_log),
        ],
        settings=Settings(openrouter_api_key=None),
    )
    assert rc_calc == 0
    raw_json = capsys.readouterr().out
    assert "\x1b[" not in raw_json
    data = json.loads(raw_json)
    assert data["answer"] == "439"
    assert data["execution_metrics"]["llm_call_count"] == 0

    # 2. Inventory without credentials
    rc_inv = cli.main(
        [
            "ask",
            "Which documents are available?",
            "--json",
            "--backend",
            "fixture",
            "--db-path",
            str(kb_path),
            "--agno-db-path",
            str(os_path),
        ],
        settings=Settings(openrouter_api_key=None),
    )
    assert rc_inv == 0
    inv_data = json.loads(capsys.readouterr().out)
    assert "baseline.md" in inv_data["answer"]
    assert inv_data["execution_metrics"]["llm_call_count"] == 0

    # 3. Missing credentials on LLM query -> controlled exit code 1, no traceback
    rc_nokey = cli.main(
        [
            "ask",
            "Explain overfitting.",
            "--backend",
            "fixture",
            "--db-path",
            str(kb_path),
            "--agno-db-path",
            str(os_path),
        ],
        settings=Settings(_env_file=None, groq_api_key=None, openrouter_api_key=None),
    )
    assert rc_nokey == 1
    out_nokey = capsys.readouterr().out
    assert "Traceback" not in out_nokey
    assert "missing_api_key" in out_nokey

    # 4. Rich markup escaping + Unicode + Evidence rendered once + --show-trace
    quote = (
        "The baseline classifier achieved 80% accuracy on the held-out test set "
        "(α = 0.05, [bold red]literal[/bold red])."
    )
    mf = make_scripted_model_factory(
        [
            [
                json_response(
                    {
                        "route": "document",
                        "requires_retrieval": True,
                        "required_tools": ["search_documents"],
                        "document_scope": None,
                        "routing_reason": "Document lookup.",
                    }
                )
            ],
            [
                tool_call_response("search_documents", {"query": "baseline accuracy"}),
                json_response(
                    {
                        "sufficient_evidence": True,
                        "answer": (
                            "Baseline achieved 80% accuracy "
                            "(α = 0.05, [bold red]literal[/bold red]) [C1]."
                        ),
                        "citations": [{"chunk_id": ids["baseline_cid"], "quote": quote}],
                        "facts": [],
                    }
                ),
            ],
        ]
    )
    rc_doc = cli.main(
        [
            "ask",
            "What accuracy did [bold]baseline[/bold] achieve?",
            "--document",
            "baseline.md",
            "--show-trace",
            "--backend",
            "fixture",
            "--db-path",
            str(kb_path),
            "--agno-db-path",
            str(os_path),
        ],
        model_factory=mf,
    )
    assert rc_doc == 0
    doc_out = capsys.readouterr().out
    assert "[bold red]literal[/bold red]" in doc_out
    assert "α = 0.05" in doc_out
    assert doc_out.count("Evidence:") == 1
    assert "Workflow steps" in doc_out

    # 5. Unknown --document must NOT broaden scope
    mf_unk = make_scripted_model_factory(
        [
            [
                json_response(
                    {
                        "route": "document",
                        "requires_retrieval": True,
                        "required_tools": ["search_documents"],
                        "document_scope": None,
                        "routing_reason": "Document query.",
                    }
                )
            ]
        ]
    )
    rc_unk_doc = cli.main(
        [
            "ask",
            "What accuracy was achieved?",
            "--document",
            "does_not_exist.md",
            "--json",
            "--backend",
            "fixture",
            "--db-path",
            str(kb_path),
            "--agno-db-path",
            str(os_path),
        ],
        model_factory=mf_unk,
    )
    assert rc_unk_doc == 0
    unk_data = json.loads(capsys.readouterr().out)
    assert unk_data["status"] == "clarification_needed"
    assert unk_data["execution_metrics"]["retrieval_count"] == 0


def test_cli_chat_exit_ctrl_c_and_redaction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kb_path, os_path, _ = _seed_db(tmp_path)

    # Interactive exit + documents + arithmetic
    with patch("builtins.input", side_effect=["documents", "Compute 10 + 5", "exit"]):
        rc = cli.main(
            [
                "chat",
                "--backend",
                "fixture",
                "--db-path",
                str(kb_path),
                "--agno-db-path",
                str(os_path),
            ],
            model_factory=make_scripted_model_factory([]),
        )
    assert rc == 0
    out = capsys.readouterr().out
    assert "baseline.md" in out
    assert "15" in out

    # Graceful Ctrl+C
    with patch("builtins.input", side_effect=KeyboardInterrupt):
        rc_int = cli.main(
            [
                "chat",
                "--backend",
                "fixture",
                "--db-path",
                str(kb_path),
                "--agno-db-path",
                str(os_path),
            ],
            model_factory=make_scripted_model_factory([]),
        )
    assert rc_int == 0

    # Secret redaction in CLI output
    rc_red = cli.main(
        [
            "ask",
            "Compute 2 + 2",
            "--json",
            "--backend",
            "fixture",
            "--db-path",
            str(kb_path),
            "--agno-db-path",
            str(os_path),
        ],
        settings=Settings(openrouter_api_key="sk-or-v1-supersecretkeyvalue123456"),
    )
    assert rc_red == 0
    assert "sk-or-v1-supersecretkeyvalue123456" not in capsys.readouterr().out


def test_cli_evaluate_offline_and_retrieval_fixture() -> None:
    assert cli.main(["evaluate", "offline"]) == 0
    assert cli.main(["evaluate", "retrieval", "--backend", "fixture", "--final-top-k", "4"]) == 0


def test_cli_ingest_bge_passes_expected_dimension_and_local_files_only(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove cli.py ingest --backend bge passes expected_dimension (never embedding_dimension)."""
    from src.rag.chunking import DeterministicTestTokenizer
    from src.rag.embeddings import OfflineHashEmbeddingService
    from src.runtime import LazyEmbeddingService

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "sample.md").write_text("# Sample\n\nBaseline accuracy was 80%.\n", encoding="utf-8")
    kb_path = tmp_path / "bge_spy.duckdb"

    captured_bge_kwargs: list[dict[str, object]] = []
    captured_tok_kwargs: list[dict[str, object]] = []

    def _fake_bge(**kwargs: object) -> OfflineHashEmbeddingService:
        captured_bge_kwargs.append(dict(kwargs))
        assert "embedding_dimension" not in kwargs
        assert kwargs.get("expected_dimension") == 384
        assert kwargs.get("local_files_only") is True
        return OfflineHashEmbeddingService(embedding_dimension=384)

    def _fake_tok(model_name: str, *, local_files_only: bool = False) -> DeterministicTestTokenizer:
        captured_tok_kwargs.append({"model_name": model_name, "local_files_only": local_files_only})
        return DeterministicTestTokenizer()

    monkeypatch.setattr(cli, "BGEEmbeddingService", _fake_bge)
    monkeypatch.setattr(cli, "load_hf_tokenizer", _fake_tok)

    rc = cli.main(
        [
            "ingest",
            str(docs),
            "--backend",
            "bge",
            "--local-files-only",
            "--json",
            "--db-path",
            str(kb_path),
        ],
        settings=Settings(_env_file=None),
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "bge"
    assert len(payload["results"]) == 1
    assert payload["results"][0]["readiness"] == "indexed"
    assert payload["results"][0]["embeddings_pending"] == 0
    assert len(captured_bge_kwargs) == 1
    assert captured_tok_kwargs == [
        {"model_name": "BAAI/bge-small-en-v1.5", "local_files_only": True}
    ]

    # Also verify LazyEmbeddingService forwards expected_dimension (not embedding_dimension)
    import src.runtime as runtime_mod

    runtime_bge_kwargs: list[dict[str, object]] = []

    def _fake_runtime_bge(**kwargs: object) -> OfflineHashEmbeddingService:
        runtime_bge_kwargs.append(dict(kwargs))
        assert "embedding_dimension" not in kwargs
        assert kwargs.get("expected_dimension") == 384
        return OfflineHashEmbeddingService(embedding_dimension=384)

    monkeypatch.setattr(runtime_mod, "BGEEmbeddingService", _fake_runtime_bge)
    lazy = LazyEmbeddingService(backend="bge", embedding_dimension=384, local_files_only=True)
    lazy.encode_query("baseline accuracy")
    assert len(runtime_bge_kwargs) == 1
    assert runtime_bge_kwargs[0]["local_files_only"] is True


def test_cli_ingest_real_cached_bge_sample_docs_and_vector_query(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Cached real-BGE integration test: ingest 4 sample docs and retrieve baseline.md."""
    from src.config import ROOT
    from src.rag.retrieve import retrieve
    from src.rag.store import Store
    from src.runtime import LazyEmbeddingService
    from src.schemas import DocumentLookupInput, RetrievalRequest
    from src.tools.doc_lookup import lookup_documents

    kb_path = tmp_path / "real_bge_cli.duckdb"
    cfg = Settings(_env_file=None, database_path=kb_path)

    rc = cli.main(
        [
            "ingest",
            str(ROOT / "data" / "sample_docs"),
            "--backend",
            "bge",
            "--local-files-only",
            "--json",
            "--db-path",
            str(kb_path),
        ],
        settings=cfg,
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "bge"
    assert len(payload["results"]) == 4
    assert all(r["readiness"] == "indexed" for r in payload["results"])
    assert all(r["embeddings_pending"] == 0 for r in payload["results"])

    with Store(kb_path, settings=cfg, load_embedding_model=False) as store:
        inv = lookup_documents(store, DocumentLookupInput(operation="list"))
        assert inv.total_count == 4
        assert inv.ready_count == 4
        assert inv.awaiting_embeddings_count == 0

        embedder = LazyEmbeddingService(
            backend="bge",
            model_name=cfg.embedding_model,
            embedding_dimension=cfg.embedding_dimension,
            local_files_only=True,
        )
        res = retrieve(
            store,
            RetrievalRequest(
                query="What accuracy did the baseline model achieve on the held-out test set?",
                final_top_k=4,
            ),
            embedder,
        )
        assert res.status == "ok"
        assert any(c.filename == "baseline.md" for c in res.selected_chunks)
