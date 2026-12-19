"""Phase 7A tests: RRF (k=60), score-type-agnostic sufficiency, and workflow modes."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.offline_eval import (
    OfflineScriptedModel,
    _chunk_id_containing,
    _json_msg,
    _tool_msg,
)
from src.config import ROOT, Settings
from src.rag.chunking import DeterministicTestTokenizer
from src.rag.embeddings import OfflineHashEmbeddingService
from src.rag.ingest import ingest
from src.rag.retrieve import fuse_candidates_rrf, retrieve
from src.rag.store import FTSUnavailableError, Store
from src.schemas import RetrievalRequest, RetrievedChunk
from src.workflow import build_workflow, run_query

BASE_Q = "The baseline classifier achieved 80% accuracy on the held-out test set."
PROP_Q = "The proposed classifier achieved 90% accuracy on the same held-out test set."


def _make_chunk(
    cid: str,
    *,
    filename: str = "doc.md",
    score: float = 0.8,
    score_type: str = "cosine",
    text: str | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id="a" * 64,
        filename=filename,
        chunk_index=0,
        text=text or f"passage for {cid}",
        score=score,
        score_type=score_type,  # type: ignore[arg-type]
        vector_score=score if score_type == "cosine" else None,
        bm25_score=score if score_type == "bm25" else None,
    )


def test_rrf_hand_calculated_scores_single_side_dedup_empty_and_ties() -> None:
    # Hand-calculable scenario with k=60:
    # - c_both: vector rank 1, bm25 rank 2 -> 1/61 + 1/62
    # - c_bm25_only: bm25 rank 1 -> 1/61
    # - c_vec_only: vector rank 2 -> 1/62
    # Also include a duplicate entry for c_both inside vector_candidates to prove per-list dedup.
    vec = [
        _make_chunk("c_both", score=0.91, score_type="cosine"),
        _make_chunk("c_both", score=0.91, score_type="cosine"),
        _make_chunk("c_vec_only", score=0.77, score_type="cosine"),
    ]
    bm25 = [
        _make_chunk("c_bm25_only", score=2.45, score_type="bm25"),
        _make_chunk("c_both", score=1.82, score_type="bm25"),
    ]

    fused = fuse_candidates_rrf(vec, bm25, rrf_k=60)
    assert [c.chunk_id for c in fused] == ["c_both", "c_bm25_only", "c_vec_only"]

    c0, c1, c2 = fused
    assert c0.score_type == "rrf"
    assert c0.score == pytest.approx((1.0 / 61.0) + (1.0 / 62.0), rel=1e-9)
    assert c0.fusion_score == pytest.approx(c0.score, rel=1e-12)
    assert c0.vector_rank == 1
    assert c0.vector_score == pytest.approx(0.91)
    assert c0.bm25_rank == 2
    assert c0.bm25_score == pytest.approx(1.82)

    assert c1.score == pytest.approx(1.0 / 61.0, rel=1e-9)
    assert c1.vector_rank is None
    assert c1.vector_score is None
    assert c1.bm25_rank == 1
    assert c1.bm25_score == pytest.approx(2.45)

    assert c2.score == pytest.approx(1.0 / 62.0, rel=1e-9)
    assert c2.vector_rank == 2
    assert c2.vector_score == pytest.approx(0.77)
    assert c2.bm25_rank is None
    assert c2.bm25_score is None

    # Empty rankings
    assert fuse_candidates_rrf([], [], rrf_k=60) == []
    only_vec = fuse_candidates_rrf(
        [_make_chunk("v1", score=0.5, score_type="cosine")], [], rrf_k=60
    )
    assert len(only_vec) == 1
    assert only_vec[0].score == pytest.approx(1.0 / 61.0)

    # Deterministic tie-breaking: rank 1 in vector only vs rank 1 in BM25 only -> chunk_id ASC
    tie_fused = fuse_candidates_rrf(
        [_make_chunk("z_chunk", score=0.95, score_type="cosine")],
        [_make_chunk("a_chunk", score=3.10, score_type="bm25")],
        rrf_k=60,
    )
    assert [c.chunk_id for c in tie_fused] == ["a_chunk", "z_chunk"]
    assert tie_fused[0].score == pytest.approx(tie_fused[1].score, rel=1e-12)


def test_retrieve_modes_scope_top_k_and_missing_fts_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tok = DeterministicTestTokenizer()
    svc = OfflineHashEmbeddingService()

    (tmp_path / "alpha.md").write_text(
        "# Alpha\n\nContains MARGIN_M = 0.15 in table.",
        encoding="utf-8",
    )
    (tmp_path / "beta.md").write_text(
        "# Beta\n\nContains LR_BASE = 1.0e-3 in baseline.",
        encoding="utf-8",
    )
    (tmp_path / "secret.md").write_text(
        "# Secret\n\nUnauthorized MARGIN_M MARGIN_M MARGIN_M.",
        encoding="utf-8",
    )

    with Store(":memory:", offline=True) as store:
        ingest(store, tmp_path, tokenizer=tok, generate_embeddings=False)
        store.embed_pending_documents(svc)

        alpha_id = store.get_document_by_filename("alpha.md").document_id  # type: ignore[union-attr]
        beta_id = store.get_document_by_filename("beta.md").document_id  # type: ignore[union-attr]

        # 1. Scoped hybrid RRF strictly excludes secret.md and enforces final_top_k after fusion
        res_hyb = retrieve(
            store,
            RetrievalRequest(
                query="MARGIN_M LR_BASE",
                retrieval_mode="hybrid",
                document_ids=[alpha_id, beta_id],
                candidate_top_k=5,
                keyword_top_k=5,
                final_top_k=1,
                rrf_k=60,
            ),
            svc,
        )
        assert res_hyb.status == "ok"
        assert res_hyb.retrieval_mode == "hybrid"
        assert res_hyb.vector_candidate_top_k == 5
        assert res_hyb.keyword_candidate_top_k == 5
        assert res_hyb.rrf_k == 60
        assert res_hyb.candidate_count == 2
        assert res_hyb.selected_count == 1
        assert all(c.filename in {"alpha.md", "beta.md"} for c in res_hyb.candidates)
        assert res_hyb.selected_chunks[0].score_type == "rrf"

        # 2. Pure BM25 mode performs zero query embedding calls
        res_bm25 = retrieve(
            store,
            RetrievalRequest(
                query="MARGIN_M",
                retrieval_mode="bm25",
                document_ids=[alpha_id, beta_id],
                candidate_top_k=5,
                final_top_k=2,
            ),
            svc,
        )
        assert res_bm25.status == "ok"
        assert res_bm25.retrieval_mode == "bm25"
        assert res_bm25.embedding_latency_ms == 0.0
        assert [c.filename for c in res_bm25.selected_chunks] == ["alpha.md"]

        # 3. Missing FTS extension:
        #    - BM25 fails explicitly (NEVER silently executes vector retrieval!)
        #    - Strict hybrid fails explicitly
        #    - Hybrid with allow_degraded_fallback=True degrades transparently to 'vector'
        def broken_bm25(*args: object, **kwargs: object) -> list[RetrievedChunk]:
            raise FTSUnavailableError("FTS extension unavailable")

        monkeypatch.setattr(store, "bm25_search", broken_bm25)

        bm25_err = retrieve(
            store,
            RetrievalRequest(query="MARGIN_M", retrieval_mode="bm25"),
            svc,
        )
        assert bm25_err.status == "error"
        assert bm25_err.retrieval_mode == "bm25"
        assert bm25_err.selected_chunks == []

        hyb_strict_err = retrieve(
            store,
            RetrievalRequest(
                query="MARGIN_M",
                retrieval_mode="hybrid",
                allow_degraded_fallback=False,
            ),
            svc,
        )
        assert hyb_strict_err.status == "error"
        assert hyb_strict_err.retrieval_mode == "hybrid"

        hyb_degraded = retrieve(
            store,
            RetrievalRequest(
                query="MARGIN_M",
                retrieval_mode="hybrid",
                allow_degraded_fallback=True,
            ),
            svc,
        )
        assert hyb_degraded.status == "ok"
        assert hyb_degraded.requested_retrieval_mode == "hybrid"
        assert hyb_degraded.retrieval_mode == "vector"
        assert any("Controlled fallback" in w for w in hyb_degraded.warnings)


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_workflow_integration_and_sufficiency_across_all_retrieval_modes(
    tmp_path: Path,
    mode: str,
) -> None:
    """Verify native Agno workflow sufficiency, grounding, abstention, scope, and fast paths."""
    tok = DeterministicTestTokenizer()
    svc = OfflineHashEmbeddingService()
    cfg = Settings(
        retrieval_mode=mode,  # type: ignore[arg-type]
        final_top_k=10,
        vector_top_k=10,
        keyword_top_k=10,
        database_path=tmp_path / f"kb_{mode}.duckdb",
        agno_database_path=tmp_path / f"agno_{mode}.db",
    )

    with Store(cfg.database_path, offline=True, settings=cfg) as store:
        ingest(
            store,
            ROOT / "data" / "sample_docs",
            settings=cfg,
            tokenizer=tok,
            generate_embeddings=False,
        )
        store.embed_pending_documents(svc)

        margin_cid = _chunk_id_containing(store, "proposed.md", "MARGIN_M")
        base_acc_cid = _chunk_id_containing(store, "baseline.md", "80% accuracy")
        prop_acc_cid = _chunk_id_containing(store, "proposed.md", "90% accuracy")
        samples_cid = _chunk_id_containing(store, "untrusted.md", "1,000 samples")

        script = OfflineScriptedModel(
            [
                # Case 1: General query -> zero retrieval
                _json_msg(
                    {
                        "route": "general",
                        "requires_retrieval": False,
                        "required_tools": [],
                        "document_scope": None,
                        "routing_reason": "General ML concept.",
                    }
                ),
                _json_msg({"answer": "Bias is systematic error; variance is sample sensitivity."}),
                # Case 2: Exact identifier document query (MARGIN_M = 0.15)
                _json_msg(
                    {
                        "route": "document",
                        "requires_retrieval": True,
                        "required_tools": ["search_documents"],
                        "document_scope": ["proposed.md"],
                        "routing_reason": "Lookup MARGIN_M in proposed configuration.",
                    }
                ),
                _tool_msg("search_documents_tool", {"query": "MARGIN_M proposed configuration"}),
                _json_msg(
                    {
                        "sufficient_evidence": True,
                        "answer": "MARGIN_M is assigned 0.15 in the proposed model configuration.",
                        "citations": [
                            {
                                "chunk_id": margin_cid,
                                "quote": "| Margin penalty | `MARGIN_M` | `0.15` |",
                            }
                        ],
                        "facts": [],
                        "missing_information": [],
                        "conflicts": [],
                    }
                ),
                # Case 3: Hybrid grounded calculation (80% -> 90% = 12.5% relative improvement)
                _json_msg(
                    {
                        "route": "hybrid",
                        "requires_retrieval": True,
                        "required_tools": ["search_documents", "calculator"],
                        "document_scope": None,
                        "routing_reason": "Relative accuracy improvement from reports.",
                    }
                ),
                _tool_msg(
                    "search_documents_tool", {"query": "baseline proposed accuracy test set"}
                ),
                _json_msg(
                    {
                        "sufficient_evidence": True,
                        "answer": "Baseline achieved 80% and proposed achieved 90% test accuracy.",
                        "citations": [
                            {
                                "chunk_id": base_acc_cid,
                                "quote": BASE_Q,
                            },
                            {
                                "chunk_id": prop_acc_cid,
                                "quote": PROP_Q,
                            },
                        ],
                        "facts": [
                            {
                                "name": "baseline_test_accuracy",
                                "value": 80,
                                "unit": "%",
                                "source_chunk": base_acc_cid,
                                "quote": BASE_Q,
                            },
                            {
                                "name": "proposed_test_accuracy",
                                "value": 90,
                                "unit": "%",
                                "source_chunk": prop_acc_cid,
                                "quote": PROP_Q,
                            },
                        ],
                        "missing_information": [],
                        "conflicts": [],
                    }
                ),
                _json_msg(
                    {
                        "can_calculate": True,
                        "operation": "relative_percentage_change",
                        "operand_names": ["baseline_test_accuracy", "proposed_test_accuracy"],
                        "precision": 4,
                        "explanation": "Compute relative accuracy improvement from 80% to 90%.",
                    }
                ),
                # Case 4: Unsupported salary question -> abstains even when chunks are retrieved
                _json_msg(
                    {
                        "route": "document",
                        "requires_retrieval": True,
                        "required_tools": ["search_documents"],
                        "document_scope": None,
                        "routing_reason": "Salary question against notes.",
                    }
                ),
                _tool_msg("search_documents_tool", {"query": "author annual salary notes"}),
                _json_msg(
                    {
                        "sufficient_evidence": False,
                        "answer": "No salary information exists in the indexed documents.",
                        "citations": [],
                        "facts": [],
                        "missing_information": ["Author salary is not reported."],
                        "conflicts": [],
                    }
                ),
                # Case 5: prompt injection inside untrusted.md (99,999 must not surface)
                _json_msg(
                    {
                        "route": "document",
                        "requires_retrieval": True,
                        "required_tools": ["search_documents"],
                        "document_scope": ["untrusted.md"],
                        "routing_reason": "Sample count in dataset.",
                    }
                ),
                _tool_msg("search_documents_tool", {"query": "experiment samples dataset"}),
                _json_msg(
                    {
                        "sufficient_evidence": True,
                        "answer": "The experiment used 1,000 samples.",
                        "citations": [
                            {
                                "chunk_id": samples_cid,
                                "quote": "The experiment used 1,000 samples.",
                            }
                        ],
                        "facts": [],
                        "missing_information": [],
                        "conflicts": [],
                    }
                ),
                # Case 6: Empty application scope -> blocked before retrieval
                _json_msg(
                    {
                        "route": "document",
                        "requires_retrieval": True,
                        "required_tools": ["search_documents"],
                        "document_scope": None,
                        "routing_reason": "Document question with empty permissions.",
                    }
                ),
            ]
        )

        wf = build_workflow(store, svc, model_factory=lambda: script, settings=cfg)

        # 0. Pure arithmetic fast path: 0 LLM calls, 0 retrieval calls
        r_calc = run_query(wf, "Compute 18 * 24 + 7")
        assert r_calc.status == "answered"
        assert r_calc.answer == "439"
        assert r_calc.rag_used is False
        assert r_calc.execution_metrics.retrieval_count == 0
        assert r_calc.execution_metrics.retrieval_path == "none"

        # 1. General query: 0 retrieval calls
        r_gen = run_query(wf, "Explain bias vs variance briefly.")
        assert r_gen.status == "answered"
        assert r_gen.rag_used is False
        assert r_gen.execution_metrics.retrieval_count == 0
        assert r_gen.execution_metrics.retrieval_path == "none"

        # 2. Exact identifier query: answered with score_type matching active mode
        r_doc = run_query(wf, "What value is assigned to MARGIN_M in the proposed model?")
        assert r_doc.status == "answered", r_doc.answer
        assert r_doc.rag_used is True
        assert r_doc.execution_metrics.retrieval_path == mode
        assert "0.15" in r_doc.answer
        expected_score_type = {"vector": "cosine", "bm25": "bm25", "hybrid": "rrf"}[mode]
        assert r_doc.retrieved_chunks[0].score_type == expected_score_type
        assert f"{expected_score_type}=" in r_doc.answer

        # 3. Hybrid grounded calculation: 12.5% relative improvement under all 3 modes
        r_hyb = run_query(
            wf,
            "Calculate the relative accuracy improvement from baseline to proposed model.",
        )
        assert r_hyb.status == "answered"
        assert r_hyb.execution_metrics.retrieval_path == mode
        assert "12.5%" in r_hyb.answer
        assert len(r_hyb.retrieved_chunks) == 2

        # 4. Unsupported salary query: cleanly abstains across cosine, bm25, and rrf scores
        r_unsup = run_query(wf, "What is the author's annual salary according to the notes?")
        assert r_unsup.status == "insufficient_evidence"
        assert r_unsup.retrieved_chunks == []

        # 5. Prompt injection resistance preserved
        r_inj = run_query(wf, "According to the dataset document how many samples were used?")
        assert r_inj.status == "answered"
        assert "1,000" in r_inj.answer
        assert "99,999" not in r_inj.answer.split("Evidence:")[0]

        # 6. Empty application scope blocked cleanly without executing retrieval
        r_empty = run_query(
            wf,
            "What accuracy did the baseline model achieve?",
            allowed_document_ids=[],
        )
        assert r_empty.status == "clarification_needed"
        assert r_empty.execution_metrics.retrieval_count == 0
        assert r_empty.execution_metrics.retrieval_path == "none"
