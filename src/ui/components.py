"""Reusable Streamlit UI components for ResearchLens AI."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from src.config import ALLOWED_LLM_PROVIDERS, Settings
from src.schemas import FinalResponse
from src.ui.rendering import (
    PROGRESS_STAGES,
    AnswerView,
    LayerStatus,
    build_answer_view,
    sanitize_ui_text,
)
from src.ui.services import (
    ALLOWED_UPLOAD_EXTENSIONS,
    MAX_UPLOAD_BYTES_DEFAULT,
    SAMPLE_QUERIES,
    allowed_models_for_provider,
    check_provider_readiness,
    execute_research_query,
    ingest_uploaded_files,
    list_indexed_documents,
    sanitized_fallback_order,
)
from src.ui.state import (
    clear_conversation,
    complete_request,
    new_conversation,
    queue_query,
    release_request_lock,
)


def render_header() -> None:
    """Render the compact technical header with local-workspace indicator."""
    st.markdown(
        """
        <div class="rl-header">
            <div class="rl-title-row">
                <h1 class="rl-title">ResearchLens AI</h1>
                <span class="rl-badge">Local research workspace · Stateless requests</span>
            </div>
            <p class="rl-subtitle">
                Evidence-grounded multi-agent research assistant — Agno workflow, DuckDB exact
                cosine retrieval (BAAI/bge-small-en-v1.5), restricted AST calculator, and
                deterministic citation validation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(settings: Settings) -> tuple[str, str]:
    """Render sidebar provider/model controls without exposing credentials."""
    with st.sidebar:
        st.subheader("Provider & Model")

        providers = list(ALLOWED_LLM_PROVIDERS)
        default_prov = st.session_state.get("selected_provider", settings.llm_provider)
        if default_prov not in providers:
            default_prov = settings.llm_provider

        chosen_provider = st.selectbox(
            "Free LLM provider",
            options=providers,
            index=providers.index(default_prov),
            format_func=lambda p: "Groq (free plan)" if p == "groq" else "OpenRouter (free tier)",
            key="ui_provider_select",
        )
        st.session_state["selected_provider"] = chosen_provider

        models = allowed_models_for_provider(chosen_provider, settings)
        default_model = st.session_state.get(
            "selected_model",
            settings.model_for_provider(chosen_provider),  # type: ignore[arg-type]
        )
        if default_model not in models and models:
            default_model = models[0]

        chosen_model = st.selectbox(
            "Permitted free model",
            options=models,
            index=models.index(default_model) if default_model in models else 0,
            key="ui_model_select",
        )
        st.session_state["selected_model"] = chosen_model

        readiness = check_provider_readiness(settings, chosen_provider, chosen_model)
        if readiness.status == "Ready":
            st.success(f"Status: {readiness.status}")
        elif readiness.status == "Key missing":
            st.warning(f"Status: {readiness.status}")
        else:
            st.error(f"Status: {readiness.status}")
        st.caption(readiness.detail)

        fallback_order = sanitized_fallback_order(settings)
        st.caption(
            f"Fallback order: {' -> '.join(fallback_order)} "
            "(availability-only; never triggered by evidence or routing failures)."
        )

        st.divider()
        st.subheader("Conversation")
        c1, c2 = st.columns(2)
        with c1:
            if st.button(
                "New conversation",
                use_container_width=True,
                disabled=bool(st.session_state.get("is_running", False)),
            ):
                new_conversation(st.session_state)
                st.rerun()
        with c2:
            if st.button(
                "Clear history",
                use_container_width=True,
                disabled=bool(st.session_state.get("is_running", False)),
            ):
                clear_conversation(st.session_state)
                st.rerun()

        st.caption(
            "Requests are stateless (no hidden conversational memory). "
            "API keys are read only from local `.env` and never stored in browser session state."
        )

    return str(chosen_provider), str(chosen_model)


def _layer_status_css(status: str) -> str:
    if status in ("Passed", "Executed"):
        return "rl-status-ok"
    if status == "Not required":
        return "rl-status-neutral"
    if status == "Blocked":
        return "rl-status-warn"
    return "rl-status-err"


def render_four_layer_strip(layers: list[LayerStatus]) -> None:
    """Render the compact four-layer status grid derived from execution_metrics."""
    cards: list[str] = []
    for layer in layers:
        css_cls = _layer_status_css(layer.status)
        name_esc = html.escape(f"{layer.number}. {layer.name}")
        stat_esc = html.escape(layer.status)
        det_esc = html.escape(layer.detail)
        cards.append(
            f'<div class="rl-layer-card">'
            f'<div class="rl-layer-name">{name_esc}</div>'
            f'<div class="{css_cls}">{stat_esc}</div>'
            f'<div style="opacity:0.78;margin-top:2px;">{det_esc}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="rl-layer-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_answer_view(view: AnswerView) -> None:
    """Render one assistant turn with status, answer, calculation, evidence, and observability."""
    sd = view.status_display
    if sd.severity == "success":
        st.caption(f"Status: {sd.label}")
    elif sd.severity == "info":
        st.info(f"**{sd.label}:** {sd.message}")
    elif sd.severity == "warning":
        st.warning(f"**{sd.label}:** {sd.message}")
    else:
        st.error(f"**{sd.label}:** {sd.message}")

    st.markdown(view.main_answer)

    if view.calculation is not None:
        calc = view.calculation
        with st.container(border=True):
            st.markdown("**Deterministic Calculation Summary**")
            cols = st.columns(3)
            cols[0].metric("Result", calc.result or "-")
            cols[1].metric("Absolute difference", calc.absolute_difference or "-")
            cols[2].metric("Calculator status", calc.tool_status)
            if calc.formula:
                st.code(calc.formula, language="text")
            if calc.inputs:
                st.caption(f"Validated inputs: {calc.inputs}")
            if calc.citations:
                st.caption(f"Citation references: {calc.citations}")

    agents_str = ", ".join(view.agents_used) if view.agents_used else "-"
    tools_str = ", ".join(view.tools_used) if view.tools_used else "none"
    st.markdown(
        f'<div class="rl-meta-strip">'
        f"Route: <code>{html.escape(view.route)}</code> · "
        f"Purpose: <code>{html.escape(view.detected_purpose or '-')}</code> · "
        f"Agents: <code>{html.escape(agents_str)}</code> · "
        f"Tools: <code>{html.escape(tools_str)}</code> · "
        f"Provider: <code>{html.escape(view.provider)}</code> / "
        f"<code>{html.escape(view.requested_model)}</code> · "
        f"Latency: <code>{view.latency_ms:.1f} ms</code> · "
        f"Calls (LLM/RAG/Tool): "
        f"<code>{view.llm_call_count}/{view.retrieval_count}/{view.tool_call_count}</code>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if view.four_layers:
        render_four_layer_strip(view.four_layers)

    if view.citations:
        with st.expander(f"Evidence and citations ({len(view.citations)})", expanded=False):
            st.caption(
                "Note: Cosine similarity measures retrieval relevance only, not factual confidence."
            )
            for cit in view.citations:
                st.markdown(
                    f'<div class="rl-citation-box">'
                    f"<strong>{html.escape(cit.label)} {html.escape(cit.filename)}</strong> "
                    f"· Section: <code>{html.escape(cit.section)}</code> "
                    f"· {html.escape(cit.score_type)}: <code>{cit.score:.4f}</code> "
                    f"· Chunk: <code>{html.escape(cit.chunk_id)}</code>"
                    f'<div style="margin-top:4px;">&ldquo;{html.escape(cit.quote)}&rdquo;</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

    with st.expander("Execution details", expanded=False):
        st.json(view.execution_details)


def render_chat_tab(
    *,
    settings: Settings,
    chosen_provider: str,
    chosen_model: str,
    embedding_service: Any,
    embedding_backend: str,
    local_files_only: bool,
) -> None:
    """Render the main ChatGPT-style conversation workspace and sample queries."""
    st.markdown("**Sample queries**")
    btn_cols = st.columns(len(SAMPLE_QUERIES))
    disabled = bool(st.session_state.get("is_running", False))
    for idx, (label, sample_text) in enumerate(SAMPLE_QUERIES):
        if btn_cols[idx].button(
            label,
            key=f"sample_q_{idx}",
            help=sample_text,
            disabled=disabled,
            use_container_width=True,
        ):
            if queue_query(st.session_state, sample_text) is not None:
                st.rerun()

    for msg in st.session_state.get("messages", []):
        role = msg.get("role", "assistant")
        with st.chat_message(role):
            if role == "user":
                st.markdown(sanitize_ui_text(str(msg.get("content", ""))))
            else:
                payload = msg.get("response")
                if isinstance(payload, dict):
                    resp = FinalResponse.model_validate(payload)
                    render_answer_view(build_answer_view(resp))

    user_prompt = st.chat_input(
        "Ask a research question, calculation, or document inventory query...",
        disabled=bool(st.session_state.get("is_running", False)),
    )
    if user_prompt:
        if queue_query(st.session_state, user_prompt) is not None:
            st.rerun()

    pending = st.session_state.get("pending_query")
    req_id = st.session_state.get("active_request_id")
    if pending and req_id:
        with st.chat_message("user"):
            st.markdown(sanitize_ui_text(str(pending)))
        with st.chat_message("assistant"):
            status_box = st.status("Running grounded research workflow...", expanded=True)
            try:
                for stage in PROGRESS_STAGES[:2]:
                    status_box.write(stage)
                resp = execute_research_query(
                    str(pending),
                    settings=settings,
                    provider=chosen_provider,
                    model_id=chosen_model,
                    embedding_backend=embedding_backend,
                    local_files_only=local_files_only,
                    embedding_service=embedding_service,
                    enable_tracing=False,
                )
                for stage in PROGRESS_STAGES[2:]:
                    status_box.write(stage)
                status_box.update(
                    label=f"Completed ({resp.status})",
                    state="complete" if resp.status != "error" else "error",
                    expanded=False,
                )
                complete_request(
                    st.session_state,
                    request_id=str(req_id),
                    user_query=str(pending),
                    response_payload=resp.model_dump(mode="json"),
                )
                st.rerun()
            finally:
                if st.session_state.get("active_request_id") == req_id:
                    release_request_lock(st.session_state)


def render_documents_tab(
    *,
    settings: Settings,
    embedding_service: Any,
    embedding_backend: str,
    local_files_only: bool,
) -> None:
    """Render document upload (temporary-file isolated) and DuckDB inventory."""
    st.subheader("Indexed Knowledge Base")
    inv = list_indexed_documents(settings=settings)
    if inv.error_message:
        st.error(inv.error_message)

    m1, m2, m3 = st.columns(3)
    m1.metric("Total documents", inv.total_count)
    m2.metric("Retrieval-ready", inv.ready_count)
    m3.metric("Awaiting embeddings", inv.awaiting_embeddings_count)

    if inv.documents:
        rows = [
            {
                "Filename": d.filename,
                "Type": d.file_type,
                "Readiness": d.readiness,
                "Chunks": d.chunk_count,
                "Pages": d.page_count if d.page_count is not None else "-",
                "SHA-256": d.sha256_prefix,
            }
            for d in inv.documents
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("No indexed documents found in the local DuckDB store.")

    st.divider()
    st.subheader("Upload & Ingest Documents")
    st.caption(
        f"Accepted types: {', '.join(ALLOWED_UPLOAD_EXTENSIONS)} · "
        f"Max file size: {MAX_UPLOAD_BYTES_DEFAULT // (1024 * 1024)} MB · "
        "SHA-256 deduplication preserves canonical chunks. "
        "Temporary upload files are deleted immediately after ingestion."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF, Markdown, or TXT files",
        type=["pdf", "md", "txt"],
        accept_multiple_files=True,
        key="ui_doc_uploader",
    )

    if st.button(
        "Ingest uploaded files",
        disabled=not uploaded_files or bool(st.session_state.get("is_running", False)),
    ):
        if uploaded_files:
            payloads = [(f.name, f.getvalue()) for f in uploaded_files]
            with st.spinner("Ingesting and embedding documents via local BGE backend..."):
                ing_results = ingest_uploaded_files(
                    payloads,
                    settings=settings,
                    embedding_backend=embedding_backend,
                    local_files_only=local_files_only,
                    embedding_service=embedding_service,
                )
            st.session_state["last_upload_results"] = [
                {
                    "Filename": r.filename,
                    "Status": r.status,
                    "Chunks": r.chunks,
                    "Embedded": r.embedded_chunks,
                    "Readiness": r.readiness,
                    "Notes": r.notes,
                }
                for r in ing_results
            ]
            st.session_state["doc_inventory_version"] = (
                int(st.session_state.get("doc_inventory_version", 0)) + 1
            )
            st.rerun()

    last_results = st.session_state.get("last_upload_results")
    if last_results:
        st.markdown("**Latest ingestion results**")
        st.dataframe(last_results, use_container_width=True, hide_index=True)
