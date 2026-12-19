"""Lightweight Rich CLI for ResearchLens AI.

All query commands invoke the exact same authoritative native Agno Workflow used by AgentOS
(``src.runtime.ResearchLensRuntime`` + ``src.workflow.run_query``).

Exit codes:
    0 - Success (answered, clarification_needed, insufficient_evidence, or diagnostics OK).
    1 - Controlled runtime, ingestion, or provider error.
    2 - Invalid CLI arguments or blocked prerequisite.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import logging
import platform
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.agents.provider import redact_secrets
from src.config import Settings, get_settings
from src.rag.chunking import DeterministicTestTokenizer, load_hf_tokenizer
from src.rag.embeddings import BGEEmbeddingService, OfflineHashEmbeddingService
from src.rag.ingest import ingest, ingest_file
from src.runtime import DatabaseBusyError, ResearchLensRuntime, open_knowledge_store
from src.schemas import DocumentLookupInput, FinalResponse, IngestionResult
from src.tools.doc_lookup import lookup_documents
from src.workflow import ModelFactory, run_query


def _make_console(*, stderr: bool = False) -> Console:
    return Console(stderr=stderr, highlight=False, soft_wrap=True)


def _check_bge_cache(model_name: str) -> tuple[str, str]:
    """Check whether BGE model weights exist in the local HF cache without downloading."""
    try:
        from huggingface_hub import try_to_load_from_cache

        found = try_to_load_from_cache(repo_id=model_name, filename="config.json")
        if isinstance(found, str) and Path(found).exists():
            return "READY", f"Cached locally ({model_name})"
        return "MISSING", f"Not cached locally ({model_name}); run ingest or online eval once"
    except Exception as exc:  # noqa: BLE001
        return "WARNING", f"Cache check unavailable ({exc})"


def _collect_doctor_checks(
    settings: Settings,
    *,
    knowledge_db_path: Path,
    agno_db_path: Path,
) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = [
        {"component": "Python", "status": "READY", "detail": platform.python_version()}
    ]
    for label, mod_name in [
        ("Agno", "agno"),
        ("DuckDB", "duckdb"),
        ("Sentence Transformers", "sentence_transformers"),
        ("PyTorch", "torch"),
    ]:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            checks.append({"component": label, "status": "READY", "detail": str(ver)})
        except Exception as exc:  # noqa: BLE001
            checks.append({"component": label, "status": "MISSING", "detail": str(exc)})

    cache_status, cache_detail = _check_bge_cache(settings.embedding_model)
    checks.append({"component": "Embedding cache", "status": cache_status, "detail": cache_detail})

    if knowledge_db_path.exists():
        try:
            store = open_knowledge_store(knowledge_db_path, settings=settings)
            try:
                inv = lookup_documents(store, DocumentLookupInput(operation="list"))
                doc_status = "READY" if inv.ready_count > 0 else "WARNING"
                checks.append(
                    {
                        "component": "Knowledge DuckDB",
                        "status": "READY",
                        "detail": str(knowledge_db_path),
                    }
                )
                checks.append(
                    {
                        "component": "Knowledge documents",
                        "status": doc_status,
                        "detail": (
                            f"{inv.total_count} total, {inv.ready_count} retrieval-ready, "
                            f"{inv.awaiting_embeddings_count} awaiting embeddings"
                        ),
                    }
                )
            finally:
                store.close()
        except DatabaseBusyError as exc:
            checks.append(
                {"component": "Knowledge DuckDB", "status": "BLOCKED", "detail": str(exc)}
            )
        except Exception as exc:  # noqa: BLE001
            checks.append(
                {"component": "Knowledge DuckDB", "status": "WARNING", "detail": str(exc)}
            )
    else:
        checks.append(
            {
                "component": "Knowledge DuckDB",
                "status": "WARNING",
                "detail": (
                    f"Not initialized yet ({knowledge_db_path}); "
                    "run `cli.py ingest data/sample_docs`"
                ),
            }
        )

    checks.append(
        {
            "component": "Agno SQLite config",
            "status": "READY",
            "detail": str(agno_db_path),
        }
    )
    checks.append(
        {
            "component": "Configured LLM model",
            "status": "READY",
            "detail": settings.openrouter_model,
        }
    )

    has_key = False
    try:
        settings.require_openrouter_api_key()
        has_key = True
    except (ValueError, RuntimeError):
        has_key = False

    checks.append(
        {
            "component": "OpenRouter key",
            "status": "READY" if has_key else "MISSING",
            "detail": (
                "Configured (value redacted)"
                if has_key
                else "Not set (offline calculator, inventory, retrieval & tests still READY)"
            ),
        }
    )
    checks.append(
        {
            "component": "Offline calculator & inventory",
            "status": "READY",
            "detail": "Available without OpenRouter credentials",
        }
    )
    return checks


def _render_response_rich(
    console: Console,
    response: FinalResponse,
    *,
    show_trace: bool = False,
) -> None:
    """Render a FinalResponse safely using Rich without interpreting untrusted markup."""
    # Never interpret user query or document text as Rich markup.
    header_text = Text()
    header_text.append("Query: ", style="bold")
    header_text.append(redact_secrets(response.query))
    console.print(Panel(header_text, title="ResearchLens AI", border_style="cyan"))

    answer_text = Text(redact_secrets(response.answer))
    border = (
        "green"
        if response.status == "answered"
        else "yellow"
        if response.status in ("insufficient_evidence", "clarification_needed")
        else "red"
    )
    console.print(Panel(answer_text, title=f"Answer ({response.status})", border_style=border))

    m = response.execution_metrics
    meta = Table(show_header=False, box=None, padding=(0, 2))
    meta.add_column("Field", style="bold")
    meta.add_column("Value")
    meta.add_row("Route", response.route.value)
    meta.add_row("Agents", ", ".join(response.agents_used))
    meta.add_row("Tools", ", ".join(response.tools_used) if response.tools_used else "none")
    meta.add_row(
        "Retrieval",
        f"used ({len(response.retrieved_chunks)} accepted)" if response.rag_used else "not used",
    )
    meta.add_row(
        "Metrics",
        (
            f"run_id={m.run_id} | llm_calls={m.llm_call_count} | "
            f"retrievals={m.retrieval_count} | calc={m.calculator_call_count} | "
            f"lookup={m.lookup_call_count} | repairs={m.repair_count} | "
            f"retries={m.provider_retry_count} | latency={m.latency_ms:.1f}ms"
        ),
    )
    if show_trace:
        meta.add_row("Workflow steps", " -> ".join(m.steps_executed) or "none")
        meta.add_row("Model", m.model_id or m.requested_model or "none (deterministic)")
        if m.provider_error_category:
            meta.add_row("Error category", m.provider_error_category)
        if m.tool_records:
            rec_lines = [
                f"{r.tool_name}: ok={r.success} ({r.latency_ms:.1f}ms) {r.summary}"
                for r in m.tool_records
            ]
            meta.add_row("Tool records", "\n".join(rec_lines))
    console.print(meta)


def _resolve_document_filter(
    runtime: ResearchLensRuntime,
    requested_docs: list[str] | None,
) -> list[str] | None:
    """Resolve CLI --document values (filename or ID) into document_ids without broadening."""
    if requested_docs is None:
        return None
    all_docs = runtime.store.list_documents()
    by_id = {d.document_id: d.document_id for d in all_docs}
    by_name = {d.filename.lower(): d.document_id for d in all_docs}
    resolved: list[str] = []
    for ref in requested_docs:
        cleaned = ref.strip()
        if not cleaned:
            continue
        match = by_id.get(cleaned) or by_name.get(cleaned.lower())
        if match and match not in resolved:
            resolved.append(match)
    # Empty list stays [] (never broadened to None!)
    return resolved


def _cmd_doctor(args: argparse.Namespace, settings: Settings) -> int:
    kb_path = Path(args.db_path) if args.db_path else Path(settings.database_path)
    os_path = Path(args.agno_db_path) if args.agno_db_path else Path(settings.agno_database_path)
    checks = _collect_doctor_checks(settings, knowledge_db_path=kb_path, agno_db_path=os_path)
    if args.json:
        print(json.dumps({"checks": checks}, indent=2))
        return 0
    console = _make_console()
    table = Table(title="ResearchLens AI Doctor")
    table.add_column("Component", style="bold")
    table.add_column("Status")
    table.add_column("Details")
    for item in checks:
        table.add_row(Text(item["component"]), Text(item["status"]), Text(item["detail"]))
    console.print(table)
    return 0


def _cmd_documents(args: argparse.Namespace, settings: Settings) -> int:
    kb_path = Path(args.db_path) if args.db_path else Path(settings.database_path)
    store = open_knowledge_store(kb_path, settings=settings)
    try:
        out = lookup_documents(
            store,
            DocumentLookupInput(
                operation="list",
                filename_filter=args.document[0] if args.document else None,
            ),
        )
    finally:
        store.close()

    if args.json:
        print(out.model_dump_json())
        return 0

    console = _make_console()
    if not out.documents:
        console.print(Text("No indexed documents found."))
        return 0

    table = Table(
        title=(
            f"Indexed Documents ({out.total_count} total, "
            f"{out.ready_count} ready, {out.awaiting_embeddings_count} awaiting embeddings)"
        )
    )
    table.add_column("Filename", style="bold")
    table.add_column("Doc ID")
    table.add_column("Type")
    table.add_column("Pages")
    table.add_column("Chunks")
    table.add_column("Status")
    for doc in out.documents:
        table.add_row(
            Text(doc.filename),
            Text(doc.document_id[:12]),
            Text(doc.file_type),
            Text(str(doc.page_count) if doc.page_count is not None else "N/A"),
            Text(str(doc.chunk_count)),
            Text(doc.ingestion_status),
        )
    console.print(table)
    return 0


def _cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    target = Path(args.path)
    if not target.exists():
        _make_console(stderr=True).print(Text(f"Error: path does not exist: {target}"))
        return 1

    kb_path = Path(args.db_path) if args.db_path else Path(settings.database_path)
    store = open_knowledge_store(kb_path, settings=settings)
    try:
        if args.backend == "fixture":
            tokenizer = DeterministicTestTokenizer()
            embedder = OfflineHashEmbeddingService(embedding_dimension=settings.embedding_dimension)
        else:
            tokenizer = load_hf_tokenizer(
                settings.embedding_model, local_files_only=args.local_files_only
            )
            embedder = BGEEmbeddingService(
                model_name=settings.embedding_model,
                embedding_dimension=settings.embedding_dimension,
                local_files_only=args.local_files_only,
            )

        if target.is_dir():
            results: list[IngestionResult] = ingest(
                store,
                target,
                settings=settings,
                tokenizer=tokenizer,
                generate_embeddings=False,
            )
        else:
            results = [
                ingest_file(
                    store,
                    target,
                    settings=settings,
                    tokenizer=tokenizer,
                    generate_embeddings=False,
                )
            ]

        embed_summary: dict[str, Any] = {}
        if not args.no_embeddings:
            embed_summary = store.embed_pending_documents(embedder)
            # Refresh statuses for reporting
            docs_by_name = {d.filename: d for d in store.list_documents()}
            refreshed: list[IngestionResult] = []
            for res in results:
                doc = docs_by_name.get(res.filename)
                if doc is not None and doc.ingestion_status == "indexed":
                    refreshed.append(
                        res.model_copy(
                            update={
                                "status": (
                                    "indexed" if res.status == "awaiting_embeddings" else res.status
                                ),
                                "readiness": "indexed",
                                "embeddings_created": res.chunks_created,
                                "embeddings_pending": 0,
                            }
                        )
                    )
                else:
                    refreshed.append(res)
            results = refreshed
    finally:
        store.close()

    if args.json:
        payload = {
            "backend": args.backend,
            "results": [r.model_dump(mode="json") for r in results],
            "embedding_summary": embed_summary,
        }
        print(json.dumps(payload))
        return 0 if all(r.status != "failed" for r in results) else 1

    console = _make_console()
    table = Table(title=f"Ingestion Results ({args.backend})")
    table.add_column("Filename", style="bold")
    table.add_column("Status")
    table.add_column("Readiness")
    table.add_column("Chunks")
    table.add_column("Embedded")
    table.add_column("Duplicate")
    table.add_column("Notes")
    for r in results:
        notes = "; ".join([*r.warnings, *r.errors]) or "-"
        table.add_row(
            Text(r.filename),
            Text(r.status),
            Text(r.readiness),
            Text(str(r.chunks_created or r.chunks_reused)),
            Text(str(r.embeddings_created)),
            Text("yes" if r.duplicate_detected else "no"),
            Text(notes),
        )
    console.print(table)
    return 0 if all(r.status != "failed" for r in results) else 1


def _cmd_ask(
    args: argparse.Namespace,
    settings: Settings,
    *,
    model_factory: ModelFactory | None = None,
) -> int:
    kb_path = Path(args.db_path) if args.db_path else Path(settings.database_path)
    os_path = Path(args.agno_db_path) if args.agno_db_path else Path(settings.agno_database_path)
    runs_log = Path(args.runs_log_path) if args.runs_log_path else None

    if args.json:
        # Prevent Agno's RichHandler (which binds stdout at import time) from polluting JSON stdout.
        logging.getLogger("agno").setLevel(logging.WARNING)
    stdout_guard = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with stdout_guard:
        with ResearchLensRuntime(
            settings=settings,
            knowledge_db_path=kb_path,
            agno_db_path=os_path,
            runs_log_path=runs_log,
            embedding_backend=args.backend,
            local_files_only=args.local_files_only,
            model_factory=model_factory,
            enable_tracing=True,
        ) as runtime:
            allowed_ids = _resolve_document_filter(runtime, args.document)
            resp = run_query(
                runtime.workflow,
                args.question,
                allowed_document_ids=allowed_ids,
                session_id=args.session_id,
            )

    if args.json:
        # Strictly one clean JSON document on stdout, zero Rich/ANSI noise, secrets redacted.
        print(redact_secrets(resp.model_dump_json()))
        return 0 if resp.status != "error" else 1

    _render_response_rich(_make_console(), resp, show_trace=args.show_trace)
    return 0 if resp.status != "error" else 1


def _cmd_chat(
    args: argparse.Namespace,
    settings: Settings,
    *,
    model_factory: ModelFactory | None = None,
) -> int:
    kb_path = Path(args.db_path) if args.db_path else Path(settings.database_path)
    os_path = Path(args.agno_db_path) if args.agno_db_path else Path(settings.agno_database_path)
    session_id = args.session_id or f"chat-{uuid.uuid4().hex[:10]}"
    console = _make_console()

    with ResearchLensRuntime(
        settings=settings,
        knowledge_db_path=kb_path,
        agno_db_path=os_path,
        embedding_backend=args.backend,
        local_files_only=args.local_files_only,
        model_factory=model_factory,
        enable_tracing=True,
    ) as runtime:
        allowed_ids = _resolve_document_filter(runtime, args.document)
        console.print(
            Text(
                f"ResearchLens AI interactive chat (session={session_id}). "
                "Type 'documents', 'help', or 'exit'/'quit' to stop."
            )
        )
        while True:
            try:
                raw = input("researchlens> ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print(Text("\nExiting chat."))
                return 0
            if not raw:
                continue
            low = raw.lower()
            if low in ("exit", "quit", ":q"):
                console.print(Text("Goodbye."))
                return 0
            if low == "help":
                console.print(
                    Text("Commands: documents | exit | quit | or enter any research question.")
                )
                continue
            if low == "documents":
                inv = lookup_documents(runtime.store, DocumentLookupInput(operation="list"))
                names = ", ".join(inv.filenames) if inv.filenames else "(none)"
                console.print(Text(f"Indexed documents ({inv.total_count}): {names}"))
                continue

            resp = run_query(
                runtime.workflow,
                raw,
                allowed_document_ids=allowed_ids,
                session_id=session_id,
            )
            _render_response_rich(console, resp, show_trace=args.show_trace)


def _cmd_evaluate(args: argparse.Namespace) -> int:
    if args.suite == "offline":
        from eval.offline_eval import main as offline_eval_main

        eval_argv = ["--json"] if getattr(args, "json", False) else []
        return int(offline_eval_main(eval_argv))

    if args.compare_all or args.mode != "vector" or args.chunk_size is not None or args.json:
        from eval.retrieval_comparison import main as comparison_main

        argv = ["--backend", args.backend, "--final-top-k", str(args.final_top_k)]
        argv += ["--mode", args.mode]
        if args.compare_all:
            argv.append("--compare-all")
        if args.chunk_size is not None:
            argv += ["--chunk-size", str(args.chunk_size)]
        if args.local_files_only:
            argv.append("--local-files-only")
        if args.json:
            argv.append("--json")
        if args.output_dir:
            argv += ["--output-dir", args.output_dir]
        return int(comparison_main(argv))

    cmd = [
        sys.executable,
        "-m",
        "eval.retrieval_eval",
        "--backend",
        args.backend,
        "--final-top-k",
        str(args.final_top_k),
    ]
    if args.local_files_only:
        cmd.append("--local-files-only")
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


def _cmd_serve(args: argparse.Namespace) -> int:
    from app import serve_agentos

    serve_agentos(
        host=args.host,
        port=args.port,
        local_files_only=args.local_files_only,
        embedding_backend=args.backend,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="ResearchLens AI — Evidence-grounded multi-agent research assistant CLI.",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Show tracebacks on unexpected errors."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_db_opts(p: argparse.ArgumentParser) -> None:
        p.add_argument("--db-path", default=None, help="Override DuckDB knowledge database path.")
        p.add_argument("--agno-db-path", default=None, help="Override Agno SQLite database path.")
        p.add_argument("--runs-log-path", default=None, help="Override JSONL run log path.")

    p_doc = sub.add_parser("doctor", help="Check local environment and readiness.")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output.")
    _add_db_opts(p_doc)

    p_docs = sub.add_parser("documents", help="List indexed documents and readiness metadata.")
    p_docs.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_docs.add_argument("--document", action="append", default=None, help="Filter by filename.")
    _add_db_opts(p_docs)

    p_ing = sub.add_parser("ingest", help="Ingest a document or directory into DuckDB.")
    p_ing.add_argument("path", help="File or directory path to ingest.")
    p_ing.add_argument("--backend", choices=("bge", "fixture"), default="bge")
    p_ing.add_argument("--local-files-only", action="store_true")
    p_ing.add_argument("--no-embeddings", action="store_true")
    p_ing.add_argument("--json", action="store_true")
    _add_db_opts(p_ing)

    p_ask = sub.add_parser("ask", help="Ask a single question through the native Agno workflow.")
    p_ask.add_argument("question", help="User question.")
    p_ask.add_argument("--json", action="store_true", help="Emit machine-readable FinalResponse.")
    p_ask.add_argument("--show-trace", action="store_true", help="Show workflow steps & tool logs.")
    p_ask.add_argument("--document", action="append", default=None, help="Restrict to document.")
    p_ask.add_argument("--backend", choices=("bge", "fixture"), default="bge")
    p_ask.add_argument("--local-files-only", action="store_true")
    p_ask.add_argument("--session-id", default=None)
    _add_db_opts(p_ask)

    p_chat = sub.add_parser("chat", help="Start an interactive stateless chat session.")
    p_chat.add_argument("--show-trace", action="store_true")
    p_chat.add_argument("--document", action="append", default=None)
    p_chat.add_argument("--backend", choices=("bge", "fixture"), default="bge")
    p_chat.add_argument("--local-files-only", action="store_true")
    p_chat.add_argument("--session-id", default=None)
    _add_db_opts(p_chat)

    p_eval = sub.add_parser("evaluate", help="Run retrieval or offline workflow evaluation.")
    p_eval.add_argument("suite", choices=("retrieval", "offline"))
    p_eval.add_argument("--backend", choices=("bge", "fixture"), default="bge")
    p_eval.add_argument("--local-files-only", action="store_true")
    p_eval.add_argument("--final-top-k", type=int, default=4)
    p_eval.add_argument("--json", action="store_true", help="Emit a single JSON document.")
    p_eval.add_argument("--mode", choices=("vector", "bm25", "hybrid"), default="vector")
    p_eval.add_argument("--chunk-size", type=int, default=None)
    p_eval.add_argument("--compare-all", action="store_true", help="Run 3 sizes x 3 modes.")
    p_eval.add_argument("--output-dir", default=None, help="Write comparison JSON and CSV.")

    p_srv = sub.add_parser("serve", help="Start the local Agno AgentOS HTTP server.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=7777)
    p_srv.add_argument("--backend", choices=("bge", "fixture"), default="bge")
    p_srv.add_argument("--local-files-only", action="store_true")

    return parser


def main(
    argv: list[str] | None = None,
    *,
    settings: Settings | None = None,
    model_factory: ModelFactory | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = settings or get_settings()

    try:
        if args.command == "doctor":
            return _cmd_doctor(args, cfg)
        if args.command == "documents":
            return _cmd_documents(args, cfg)
        if args.command == "ingest":
            return _cmd_ingest(args, cfg)
        if args.command == "ask":
            return _cmd_ask(args, cfg, model_factory=model_factory)
        if args.command == "chat":
            return _cmd_chat(args, cfg, model_factory=model_factory)
        if args.command == "evaluate":
            return _cmd_evaluate(args)
        if args.command == "serve":
            return _cmd_serve(args)
        return 2
    except DatabaseBusyError as exc:
        _make_console(stderr=True).print(Text(f"Database busy: {exc}"))
        return 1
    except Exception as exc:  # noqa: BLE001
        if args.debug:
            raise
        _make_console(stderr=True).print(Text(f"Error: {redact_secrets(str(exc))}"))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
