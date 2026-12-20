"""Thin Streamlit entry point for ResearchLens AI.

Launch locally via:
    .venv\\Scripts\\python.exe cli.py ui --provider groq --local-files-only
or:
    .venv\\Scripts\\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1
"""

from __future__ import annotations

import os

import streamlit as st

from src.config import Settings, get_settings
from src.runtime import LazyEmbeddingService
from src.ui.components import (
    render_chat_tab,
    render_documents_tab,
    render_header,
    render_sidebar,
)
from src.ui.services import build_request_settings
from src.ui.state import init_session_state
from src.ui.styles import CUSTOM_CSS


@st.cache_resource(show_spinner=False)
def _get_cached_embedding_service(
    backend: str,
    model_name: str,
    embedding_dimension: int,
    local_files_only: bool,
) -> LazyEmbeddingService:
    """Cache only the immutable lazy embedding service wrapper (never user data or answers)."""
    return LazyEmbeddingService(
        backend=backend,
        model_name=model_name,
        embedding_dimension=embedding_dimension,
        local_files_only=local_files_only,
    )


def _resolve_initial_settings() -> tuple[Settings, str, bool]:
    base = get_settings()
    env_provider = os.getenv("RESEARCHLENS_UI_PROVIDER", "").strip()
    env_model = os.getenv("RESEARCHLENS_UI_MODEL", "").strip()
    backend = os.getenv("RESEARCHLENS_UI_BACKEND", "bge").strip().lower() or "bge"
    local_only = os.getenv("RESEARCHLENS_UI_LOCAL_FILES_ONLY", "1").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    if env_provider or env_model:
        chosen_prov = env_provider or base.llm_provider
        chosen_model = env_model or base.model_for_provider(chosen_prov)  # type: ignore[arg-type]
        try:
            base = build_request_settings(base, provider=chosen_prov, model_id=chosen_model)
        except ValueError:
            pass
    return base, backend, local_only


def main() -> None:
    st.set_page_config(
        page_title="ResearchLens AI — Local Research Workspace",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    settings, backend, local_only = _resolve_initial_settings()
    init_session_state(
        st.session_state,
        default_provider=settings.llm_provider,
        default_model=settings.model_for_provider(settings.llm_provider),
    )

    render_header()
    chosen_provider, chosen_model = render_sidebar(settings)
    embedder = _get_cached_embedding_service(
        backend=backend,
        model_name=settings.embedding_model,
        embedding_dimension=settings.embedding_dimension,
        local_files_only=local_only,
    )

    tab_chat, tab_docs = st.tabs(["Research Chat", "Documents"])
    with tab_chat:
        render_chat_tab(
            settings=settings,
            chosen_provider=chosen_provider,
            chosen_model=chosen_model,
            embedding_service=embedder,
            embedding_backend=backend,
            local_files_only=local_only,
        )
    with tab_docs:
        render_documents_tab(
            settings=settings,
            embedding_service=embedder,
            embedding_backend=backend,
            local_files_only=local_only,
        )


if __name__ == "__main__":
    main()
