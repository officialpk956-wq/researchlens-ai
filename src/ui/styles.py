"""Restrained, accessible styling for the ResearchLens AI Streamlit workspace."""

from __future__ import annotations

CUSTOM_CSS = """
<style>
/* Clean technical hierarchy and accessible contrast */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1200px;
}

.rl-header {
    border-bottom: 1px solid rgba(128, 128, 128, 0.25);
    padding-bottom: 0.75rem;
    margin-bottom: 1rem;
}

.rl-title-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
}

.rl-title {
    font-size: 1.65rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.01em;
}

.rl-subtitle {
    font-size: 0.95rem;
    opacity: 0.82;
    margin-top: 0.25rem;
    margin-bottom: 0;
}

.rl-badge {
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 4px;
    border: 1px solid rgba(128, 128, 128, 0.35);
    background-color: rgba(128, 128, 128, 0.08);
}

.rl-layer-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.5rem;
    margin: 0.65rem 0 0.85rem 0;
}

@media (max-width: 768px) {
    .rl-layer-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

.rl-layer-card {
    border: 1px solid rgba(128, 128, 128, 0.28);
    border-radius: 6px;
    padding: 0.45rem 0.6rem;
    font-size: 0.82rem;
}

.rl-layer-name {
    font-weight: 600;
    margin-bottom: 0.15rem;
}

.rl-status-ok { color: #1b7f46; font-weight: 600; }
.rl-status-neutral { color: #4a5568; font-weight: 600; }
.rl-status-warn { color: #b45309; font-weight: 600; }
.rl-status-err { color: #b91c1c; font-weight: 600; }

.rl-meta-strip {
    font-size: 0.82rem;
    opacity: 0.82;
    margin-top: 0.35rem;
}

.rl-citation-box {
    border-left: 3px solid rgba(100, 116, 139, 0.55);
    padding: 0.45rem 0.75rem;
    margin-bottom: 0.6rem;
    background-color: rgba(128, 128, 128, 0.05);
    border-radius: 0 4px 4px 0;
    font-size: 0.88rem;
}
</style>
"""
