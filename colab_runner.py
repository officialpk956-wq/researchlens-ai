"""Unified runner for offline contract checks and native Agno Workflow live execution."""

from __future__ import annotations

import argparse
import json

from src.agents.coordinator import Coordinator
from src.config import ROOT, get_settings
from src.rag.chunking import load_hf_tokenizer
from src.rag.embeddings import BGEEmbeddingService
from src.rag.ingest import ingest
from src.rag.store import Store
from src.workflow import build_workflow, run_query


def verify(case, response, db):
    route = case["route"]
    rag = route in ("document", "hybrid")
    agent = {
        "document": "RetrieverAgent",
        "hybrid": "RetrieverAgent -> GeneralAgent",
    }.get(route, "GeneralAgent")
    chunks = response["retrieved_chunks"]
    answer = response["answer"].split("\nEvidence:")[0].strip().lower()
    tools = {
        "document": ["search_documents"],
        "hybrid": ["search_documents", "calculator"],
        "calculation": ["calculator"],
        "document_lookup": ["doc_lookup"],
    }.get(route, [])
    checks = {
        "route": response["route"] == route,
        "agent": response["agent"] == agent,
        "rag": response["rag_used"] == rag,
        "tools": response["tools"] == tools,
        "sources": sorted(c["filename"] for c in chunks) == sorted(case.get("sources", [])),
        "answer": bool(answer)
        and all(t.lower() in answer for t in case.get("contains", []))
        and answer == case.get("exact", answer)
        and not any(t in response["answer"] for t in case.get("exclude", [])),
        "evidence": ("\nEvidence:" in response["answer"]) == rag,
        "fast": route not in ("calculation", "document_lookup") or response["llm_calls"] == 0,
    }
    for c in chunks:
        row = db.execute(
            "SELECT c.text, d.filename FROM chunks c "
            "JOIN documents d ON c.document_id = d.document_id WHERE c.chunk_id = ?",
            [c["id"]],
        ).fetchone()
        checks["chunk-" + c["id"]] = bool(
            row
            and row == (c["text"], c["filename"])
            and c["quote"] in c["text"]
            and c["id"] in response["answer"]
            and -1.001 <= c["score"] <= 1.001
        )
    return [k for k, ok in checks.items() if not ok]


def run(client, offline=False, question=None):
    """Preserve offline_test.py contract runner when called with Fixture(offline=True)."""
    print("Loading vector store", flush=True)
    store = Store(":memory:" if offline else ROOT / "knowledge.duckdb", offline)
    try:
        print("Indexing sample documents", flush=True)
        ingest(store, ROOT / "data/sample_docs")
        coordinator = Coordinator(client, store)
        if question:
            print(json.dumps(coordinator.ask(question), indent=2))
            return
        cases = json.loads((ROOT / "eval/queries.json").read_text(encoding="utf-8"))
        failures = 0
        for case in cases:
            print("QUERY", case["id"], case["query"], flush=True)
            try:
                response = coordinator.ask(case["query"])
                errors = verify(case, response, store.db)
                payload = dict(id=case["id"], query=case["query"], failed_checks=errors, **response)
                print(json.dumps(payload), flush=True)
            except Exception as exc:
                errors = [type(exc).__name__]
                import traceback

                traceback.print_exc(limit=5)
                print(case["id"], "ERROR", errors, getattr(exc, "code", ""), flush=True)
            failures += bool(errors)
        label = "OFFLINE FIXTURE" if offline else "LIVE"
        print(label, len(cases) - failures, "/", len(cases), "passed")
        if failures:
            raise SystemExit(1)
    finally:
        store.db.close()


def run_live_workflow(question: str | None = None, *, local_files_only: bool = False) -> None:
    """Execute live queries through the authoritative native Agno Workflow."""
    settings = get_settings()
    print("Loading DuckDB store and BGE embeddings", flush=True)
    store = Store(ROOT / "knowledge.duckdb", load_embedding_model=False)
    try:
        tokenizer = load_hf_tokenizer(settings.embedding_model, local_files_only=local_files_only)
        embedder = BGEEmbeddingService(
            model_name=settings.embedding_model,
            local_files_only=local_files_only,
        )
        print("Indexing sample documents", flush=True)
        ingest(
            store,
            ROOT / "data" / "sample_docs",
            settings=settings,
            tokenizer=tokenizer,
            generate_embeddings=False,
        )
        store.embed_pending_documents(embedder)

        workflow = build_workflow(store, embedder, settings=settings)
        if question:
            resp = run_query(workflow, question)
            print(resp.model_dump_json(indent=2), flush=True)
            return

        cases = json.loads((ROOT / "eval/queries.json").read_text(encoding="utf-8"))
        for case in cases:
            print("QUERY", case["id"], case["query"], flush=True)
            resp = run_query(workflow, case["query"])
            print(resp.model_dump_json(), flush=True)
    finally:
        store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ask", help="Run a single query through the native Agno workflow.")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load cached BGE weights without contacting Hugging Face Hub.",
    )
    args = parser.parse_args()
    run_live_workflow(question=args.ask, local_files_only=args.local_files_only)
