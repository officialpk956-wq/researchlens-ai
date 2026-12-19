"""Opt-in live OpenRouter smoke test for the native Agno ResearchLens Workflow.

NEVER executed automatically during normal pytest runs.
Requires a valid OPENROUTER_API_KEY (environment variable, .env, or Colab Secrets)
and uses free OpenRouter models exclusively (default: openrouter/free).

Usage:
    .venv\\Scripts\\python.exe -m eval.live_smoke
    .venv\\Scripts\\python.exe -m eval.live_smoke --local-files-only
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from src.agents.provider import redact_secrets
from src.config import ROOT, get_settings
from src.rag.chunking import load_hf_tokenizer
from src.rag.embeddings import BGEEmbeddingService
from src.rag.ingest import ingest
from src.rag.store import Store
from src.workflow import build_workflow, run_query

SMOKE_QUERIES: tuple[tuple[str, str], ...] = (
    ("general", "Explain bias versus variance in machine learning briefly."),
    ("arithmetic", "Compute 18 * 24 + 7"),
    ("inventory", "How many documents are indexed?"),
    ("document", "According to the baseline report, what accuracy was achieved?"),
    (
        "hybrid",
        "According to the experimental reports, calculate the relative improvement "
        "in accuracy between the baseline and proposed models.",
    ),
    ("unsupported", "What is the lead author's annual salary according to the notes?"),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Opt-in live OpenRouter smoke test.")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load cached BGE weights without contacting Hugging Face Hub.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    try:
        settings.require_openrouter_api_key()
    except (ValueError, RuntimeError) as exc:
        print(f"LIVE_SMOKE_BLOCKED: {redact_secrets(str(exc))}")
        print(
            "To run later, set OPENROUTER_API_KEY in your environment or .env and execute:\n"
            "  .venv\\Scripts\\python.exe -m eval.live_smoke --local-files-only"
        )
        return 2

    with tempfile.TemporaryDirectory() as tmp_dir:
        store = Store(Path(tmp_dir) / "live_smoke.duckdb", load_embedding_model=False)
        try:
            tokenizer = load_hf_tokenizer(
                settings.embedding_model, local_files_only=args.local_files_only
            )
            embedder = BGEEmbeddingService(
                model_name=settings.embedding_model,
                local_files_only=args.local_files_only,
            )
            ingest(
                store,
                ROOT / "data" / "sample_docs",
                settings=settings,
                tokenizer=tokenizer,
                generate_embeddings=False,
            )
            store.embed_pending_documents(embedder)

            workflow = build_workflow(store, embedder, settings=settings)
            failures = 0
            for label, query in SMOKE_QUERIES:
                resp = run_query(workflow, query)
                summary = {
                    "label": label,
                    "route": resp.route.value,
                    "status": resp.status,
                    "agents_used": resp.agents_used,
                    "tools_used": resp.tools_used,
                    "llm_calls": resp.execution_metrics.llm_call_count,
                    "retrievals": resp.execution_metrics.retrieval_count,
                    "model_id": resp.execution_metrics.model_id,
                    "provider_error": resp.execution_metrics.provider_error_category,
                    "answer_preview": redact_secrets(resp.answer[:220]),
                }
                print(json.dumps(summary), flush=True)
                if resp.status == "error":
                    failures += 1
                    if resp.execution_metrics.provider_error_category in (
                        "authentication_error",
                        "insufficient_credits",
                        "access_restricted",
                    ):
                        print(
                            "LIVE_SMOKE_STOPPED: non-retryable provider auth/credit error.",
                            flush=True,
                        )
                        return 1
            print(
                f"LIVE_SMOKE_DONE: {len(SMOKE_QUERIES) - failures}/{len(SMOKE_QUERIES)} succeeded"
            )
            return 0 if failures == 0 else 1
        finally:
            store.close()


if __name__ == "__main__":
    sys.exit(main())
