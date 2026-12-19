"""Agno AgentOS runtime bootstrap for ResearchLens AI.

Design invariants:
- Registers ONLY the authoritative ``researchlens-workflow`` (never exposes raw specialist
  agents directly so callers cannot bypass document authorization, Phase 4 evidence
  validation, or grounded calculation provenance).
- Uses ``ResearchLensRuntime`` for shared DuckDB (knowledge), SQLite (sessions & traces),
  lazy embeddings, and sanitized JSONL run logging.
- Binds to localhost (``127.0.0.1:7777``) by default and closes DuckDB/SQLite cleanly on
  FastAPI lifespan shutdown.
"""

from __future__ import annotations

import argparse
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from agno.os import AgentOS
from fastapi import FastAPI

from src.config import (
    ALLOWED_LLM_PROVIDERS,
    Settings,
    get_settings,
    is_allowed_provider_model,
)
from src.rag.embeddings import EmbeddingService
from src.runtime import ResearchLensRuntime
from src.workflow import ModelFactory


def create_agent_os(
    runtime: ResearchLensRuntime,
    *,
    close_on_shutdown: bool = True,
    tracing: bool = True,
) -> AgentOS:
    """Create the Agno AgentOS instance exposing the production ResearchLens Workflow."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if close_on_shutdown:
                runtime.close()

    return AgentOS(
        id="researchlens-os",
        name="ResearchLens AI",
        description=(
            "Evidence-grounded multi-agent AI research assistant built on native Agno "
            "Workflow, DuckDB exact cosine retrieval, and deterministic verification."
        ),
        workflows=[runtime.workflow],
        db=runtime.agno_db,
        tracing=tracing,
        telemetry=False,
        lifespan=lifespan,
    )


def create_app(
    *,
    settings: Settings | None = None,
    knowledge_db_path: str | Path | None = None,
    agno_db_path: str | Path | None = None,
    runs_log_path: Path | None = None,
    embedding_service: EmbeddingService | None = None,
    embedding_backend: str = "bge",
    local_files_only: bool = False,
    model_factory: ModelFactory | None = None,
    allowed_document_ids: list[str] | None = None,
    close_on_shutdown: bool = True,
    enable_tracing: bool = True,
) -> tuple[FastAPI, ResearchLensRuntime]:
    """Build a complete FastAPI ASGI application and its owning ResearchLensRuntime."""
    runtime = ResearchLensRuntime(
        settings=settings,
        knowledge_db_path=knowledge_db_path,
        agno_db_path=agno_db_path,
        runs_log_path=runs_log_path,
        embedding_service=embedding_service,
        embedding_backend=embedding_backend,
        local_files_only=local_files_only,
        model_factory=model_factory,
        allowed_document_ids=allowed_document_ids,
        enable_tracing=enable_tracing,
    )
    agent_os = create_agent_os(runtime, close_on_shutdown=close_on_shutdown, tracing=enable_tracing)
    return agent_os.get_app(), runtime


def serve_agentos(
    *,
    host: str = "127.0.0.1",
    port: int = 7777,
    local_files_only: bool = False,
    embedding_backend: str = "bge",
    settings: Settings | None = None,
) -> None:
    """Serve the local AgentOS FastAPI application on localhost."""
    fastapi_app, runtime = create_app(
        settings=settings,
        local_files_only=local_files_only,
        embedding_backend=embedding_backend,
        close_on_shutdown=True,
    )
    try:
        uvicorn.run(fastapi_app, host=host, port=port, log_level="info")
    finally:
        runtime.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve ResearchLens AI via Agno AgentOS.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7777, help="Port to bind (default: 7777).")
    parser.add_argument(
        "--provider",
        choices=ALLOWED_LLM_PROVIDERS,
        default=None,
        help="Primary free LLM provider (groq or openrouter).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Approved free model ID for the selected provider.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load cached BGE weights without contacting Hugging Face Hub.",
    )
    parser.add_argument(
        "--backend",
        choices=("bge", "fixture"),
        default="bge",
        help="Embedding backend (default: bge).",
    )
    args: Any = parser.parse_args(argv)
    cfg = get_settings()
    if args.provider or args.model:
        chosen_provider = args.provider or cfg.llm_provider
        updates: dict[str, Any] = {"llm_provider": chosen_provider}
        if args.model:
            if not is_allowed_provider_model(chosen_provider, args.model):
                raise ValueError(
                    f"Model {args.model!r} violates the free-only policy for {chosen_provider!r}."
                )
            if chosen_provider == "groq":
                updates["groq_model"] = args.model
            else:
                updates["openrouter_model"] = args.model
        cfg = cfg.model_copy(update=updates)
    serve_agentos(
        host=args.host,
        port=args.port,
        local_files_only=args.local_files_only,
        embedding_backend=args.backend,
        settings=cfg,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
