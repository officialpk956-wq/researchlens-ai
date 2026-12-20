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
from src.config import (
    ALLOWED_LLM_PROVIDERS,
    Settings,
    get_settings,
    is_allowed_provider_model,
)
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

    selected_provider = settings.llm_provider
    selected_model = settings.model_for_provider(selected_provider)
    fallback_chain = " -> ".join(settings.effective_fallback_order())
    model_permitted = is_allowed_provider_model(selected_provider, selected_model)

    adapter_ok = False
    adapter_detail = ""
    try:
        if selected_provider == "groq":
            importlib.import_module("agno.models.groq")
            groq_mod = importlib.import_module("groq")
            adapter_ok = True
            adapter_detail = f"agno.models.groq.Groq (groq {getattr(groq_mod, '__version__', '')})"
        else:
            importlib.import_module("agno.models.openrouter")
            adapter_ok = True
            adapter_detail = "agno.models.openrouter.OpenRouter"
    except Exception as exc:  # noqa: BLE001
        adapter_ok = False
        adapter_detail = redact_secrets(str(exc))

    has_selected_key = settings.resolve_provider_api_key(selected_provider) is not None
    has_groq_key = settings.resolve_groq_api_key() is not None
    has_or_key = settings.resolve_openrouter_api_key() is not None
    provider_ready = adapter_ok and model_permitted and has_selected_key

    checks.append(
        {
            "component": "Provider selected",
            "status": "READY",
            "detail": f"{selected_provider} (fallback order: {fallback_chain})",
        }
    )
    checks.append(
        {
            "component": "Model permitted",
            "status": "READY" if model_permitted else "BLOCKED",
            "detail": (
                f"{selected_model} (free-only policy compliant)"
                if model_permitted
                else f"{selected_model} (rejected by free-only policy)"
            ),
        }
    )
    checks.append(
        {
            "component": "Adapter import",
            "status": "READY" if adapter_ok else "MISSING",
            "detail": adapter_detail,
        }
    )
    checks.append(
        {
            "component": "Provider key",
            "status": "READY" if has_selected_key else "MISSING",
            "detail": (
                f"{selected_provider.upper()}_API_KEY configured (value redacted)"
                if has_selected_key
                else f"{selected_provider.upper()}_API_KEY not set (offline paths still READY)"
            ),
        }
    )
    checks.append(
        {
            "component": "Provider ready",
            "status": "READY" if provider_ready else "MISSING",
            "detail": (
                f"{selected_provider}/{selected_model} ready for live inference"
                if provider_ready
                else f"{selected_provider}/{selected_model} not ready "
                f"(key={has_selected_key}, model_ok={model_permitted}, adapter_ok={adapter_ok})"
            ),
        }
    )
    checks.append(
        {
            "component": "Groq key",
            "status": "READY" if has_groq_key else "MISSING",
            "detail": (
                "Configured (value redacted)"
                if has_groq_key
                else "Not set (fallback or offline paths available)"
            ),
        }
    )
    checks.append(
        {
            "component": "OpenRouter key",
            "status": "READY" if has_or_key else "MISSING",
            "detail": (
                "Configured (value redacted)"
                if has_or_key
                else "Not set (offline calculator, inventory, retrieval & tests still READY)"
            ),
        }
    )
    checks.append(
        {
            "component": "Offline calculator & inventory",
            "status": "READY",
            "detail": "Available without external LLM credentials",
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
                expected_dimension=settings.embedding_dimension,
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

    if args.suite == "e2e":
        from eval.end_to_end_eval import main as e2e_main

        argv = ["--backend", args.backend]
        if args.provider:
            argv += ["--provider", args.provider]
        if args.model:
            argv += ["--model", args.model]
        if args.local_files_only:
            argv.append("--local-files-only")
        if args.json:
            argv.append("--json")
        return int(e2e_main(argv))

    if args.suite == "model-selection":
        from eval.model_selection_eval import main as ms_main

        argv = ["--backend", args.backend]
        if args.provider:
            argv += ["--provider", args.provider]
        if args.model:
            argv += ["--model", args.model]
        if args.local_files_only:
            argv.append("--local-files-only")
        if args.json:
            argv.append("--json")
        return int(ms_main(argv))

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


def _cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    from app import serve_agentos

    serve_agentos(
        host=args.host,
        port=args.port,
        local_files_only=args.local_files_only,
        embedding_backend=args.backend,
        settings=settings,
    )
    return 0


def _cmd_ui(args: argparse.Namespace, settings: Settings) -> int:
    """Launch the local Streamlit workspace bound to localhost without mutating .env."""
    import os

    app_path = Path(__file__).resolve().parent / "streamlit_app.py"
    env = os.environ.copy()
    env["RESEARCHLENS_UI_PROVIDER"] = settings.llm_provider
    env["RESEARCHLENS_UI_MODEL"] = settings.model_for_provider(settings.llm_provider)
    env["RESEARCHLENS_UI_BACKEND"] = args.backend
    env["RESEARCHLENS_UI_LOCAL_FILES_ONLY"] = "1" if args.local_files_only else "0"
    env.setdefault("AGNO_TELEMETRY", "false")
    env.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.address",
        args.host,
        "--server.port",
        str(args.port),
    ]
    if args.headless:
        cmd += ["--server.headless", "true"]
    proc = subprocess.run(cmd, env=env, check=False)
    return int(proc.returncode)


def _apply_provider_overrides(
    settings: Settings,
    provider: str | None,
    model_id: str | None,
) -> Settings:
    if not provider and not model_id:
        return settings
    chosen_provider = (provider or settings.llm_provider).strip().lower()
    if chosen_provider not in ALLOWED_LLM_PROVIDERS:
        raise ValueError(
            f"Unsupported provider {chosen_provider!r}. "
            f"Allowed: {', '.join(ALLOWED_LLM_PROVIDERS)}."
        )
    updates: dict[str, Any] = {"llm_provider": chosen_provider}
    if model_id is not None:
        cleaned_model = model_id.strip()
        if not is_allowed_provider_model(chosen_provider, cleaned_model):
            raise ValueError(
                f"Model {cleaned_model!r} violates the free-only policy for "
                f"provider {chosen_provider!r}."
            )
        if chosen_provider == "groq":
            updates["groq_model"] = cleaned_model
        else:
            updates["openrouter_model"] = cleaned_model
    return settings.model_copy(update=updates)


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

    def _add_provider_opts(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--provider",
            choices=ALLOWED_LLM_PROVIDERS,
            default=None,
            help="Select free LLM provider (groq or openrouter).",
        )
        p.add_argument(
            "--model",
            default=None,
            help="Select approved free model ID for the chosen provider.",
        )

    p_doc = sub.add_parser("doctor", help="Check local environment and readiness.")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output.")
    _add_provider_opts(p_doc)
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
    _add_provider_opts(p_ask)
    _add_db_opts(p_ask)

    p_chat = sub.add_parser("chat", help="Start an interactive stateless chat session.")
    p_chat.add_argument("--show-trace", action="store_true")
    p_chat.add_argument("--document", action="append", default=None)
    p_chat.add_argument("--backend", choices=("bge", "fixture"), default="bge")
    p_chat.add_argument("--local-files-only", action="store_true")
    p_chat.add_argument("--session-id", default=None)
    _add_provider_opts(p_chat)
    _add_db_opts(p_chat)

    p_eval = sub.add_parser("evaluate", help="Run retrieval, offline, or provider-locked evals.")
    p_eval.add_argument("suite", choices=("retrieval", "offline", "e2e", "model-selection"))
    p_eval.add_argument("--backend", choices=("bge", "fixture"), default="bge")
    p_eval.add_argument("--local-files-only", action="store_true")
    p_eval.add_argument("--final-top-k", type=int, default=4)
    p_eval.add_argument("--json", action="store_true", help="Emit a single JSON document.")
    p_eval.add_argument("--mode", choices=("vector", "bm25", "hybrid"), default="vector")
    p_eval.add_argument("--chunk-size", type=int, default=None)
    p_eval.add_argument("--compare-all", action="store_true", help="Run 3 sizes x 3 modes.")
    p_eval.add_argument("--output-dir", default=None, help="Write comparison JSON and CSV.")
    _add_provider_opts(p_eval)

    p_srv = sub.add_parser("serve", help="Start the local Agno AgentOS HTTP server.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=7777)
    p_srv.add_argument("--backend", choices=("bge", "fixture"), default="bge")
    p_srv.add_argument("--local-files-only", action="store_true")
    _add_provider_opts(p_srv)

    p_ui = sub.add_parser("ui", help="Start the local Streamlit research workspace.")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8501)
    p_ui.add_argument("--backend", choices=("bge", "fixture"), default="bge")
    p_ui.add_argument("--local-files-only", action="store_true")
    p_ui.add_argument("--headless", action="store_true")
    _add_provider_opts(p_ui)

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
        cfg = _apply_provider_overrides(
            cfg,
            getattr(args, "provider", None),
            getattr(args, "model", None),
        )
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
            return _cmd_serve(args, cfg)
        if args.command == "ui":
            return _cmd_ui(args, cfg)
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
