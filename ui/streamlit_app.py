"""HelpDesk AI — Streamlit frontend for the Qdrant Help-desk Agent."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
import streamlit as st

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from app.main import handle_query

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle SaaS styling for status badges and source cards
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 960px;
    }
    .status-pill {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .pill-demo {
        background-color: rgba(245, 158, 11, 0.15);
        color: #b45309;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .pill-grounded {
        background-color: rgba(16, 185, 129, 0.15);
        color: #047857;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .pill-retry {
        background-color: rgba(59, 130, 246, 0.15);
        color: #1d4ed8;
        border: 1px solid rgba(59, 130, 246, 0.35);
    }
    .pill-neutral {
        background-color: rgba(107, 114, 128, 0.12);
        color: #374151;
        border: 1px solid rgba(107, 114, 128, 0.25);
    }
    .source-card {
        padding: 0.75rem 1rem;
        border-radius: 0.5rem;
        border: 1px solid rgba(128, 128, 128, 0.2);
        margin-bottom: 0.5rem;
        background-color: rgba(128, 128, 128, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_helpdesk_response(query: str) -> dict[str, Any]:
    """Call the Help-desk agent + Qdrant retriever via `app.main.handle_query`."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Query cannot be empty.")
    return handle_query(cleaned)


def init_session_state() -> None:
    """Initialize conversation history in session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []


def render_sidebar() -> None:
    """Render sidebar with branding, system status, and chat controls."""
    with st.sidebar:
        st.title("💬 HelpDesk AI")
        st.caption("Qdrant Retriever Sprint • Problem 01")
        st.divider()

        st.subheader("System Status")
        st.success("Agent & Qdrant Retriever Connected", icon="✅")
        st.caption(
            "Connected to `app.agent` and `app.retriever` via `app.main.handle_query`."
        )

        st.divider()
        st.subheader("Conversation")
        msg_count = len(st.session_state.messages)
        st.caption(f"Messages in session: **{msg_count}**")

        if st.button("🗑️ Clear Chat", use_container_width=True, disabled=msg_count == 0):
            st.session_state.messages = []
            st.rerun()


def render_assistant_metadata(meta: dict[str, Any]) -> None:
    """Render retrieval status indicators and expandable source documents."""
    sources = meta.get("sources") or []
    doc_count = len(sources)
    retried = meta.get("retried", False)
    attempts = meta.get("retrieval_attempts", meta.get("attempts", 0))
    grounded = meta.get("grounded", False)
    error = meta.get("error")

    pills = []
    if grounded:
        pills.append('<span class="status-pill pill-grounded">Grounded</span>')
    else:
        pills.append('<span class="status-pill pill-neutral">Fallback</span>')

    pills.append(f'<span class="status-pill pill-neutral">Docs: {doc_count}</span>')
    if retried:
        pills.append(f'<span class="status-pill pill-retry">Retried ({attempts} attempts)</span>')
    elif attempts > 0:
        pills.append('<span class="status-pill pill-neutral">1st Pass</span>')
    else:
        pills.append('<span class="status-pill pill-demo">No Retrieval</span>')

    st.markdown(" ".join(pills), unsafe_allow_html=True)

    with st.expander(f"Retrieved Knowledge ({doc_count} sources)", expanded=False):
        if error:
            st.caption(f"Retrieval status: {error}")
        if not sources:
            st.caption("No supporting documents were retrieved for this query.")
            return
        for idx, src in enumerate(sources, start=1):
            title = src.get("title", f"Document {idx}")
            snippet = src.get("snippet", "")
            score = src.get("score")
            score_text = f" • Score: `{score:.2f}`" if isinstance(score, (int, float)) else ""
            st.markdown(
                f"""
                <div class="source-card">
                    <strong>{idx}. {title}</strong>{score_text}<br/>
                    <span style="font-size: 0.9rem; opacity: 0.85;">{snippet}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_chat_history() -> None:
    """Render all messages in the current session."""
    if not st.session_state.messages:
        st.info(
            "Ask a customer-support question below to preview the HelpDesk AI interface.",
            icon="💡",
        )
        return

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "meta" in message:
                render_assistant_metadata(message["meta"])


def main() -> None:
    """Run the HelpDesk AI Streamlit application."""
    init_session_state()
    render_sidebar()

    st.header("HelpDesk AI")
    st.caption("Intelligent customer-support assistant powered by Qdrant retrieval.")

    render_chat_history()

    if prompt := st.chat_input("Ask a customer-support question..."):
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            st.warning("Please enter a non-empty question.")
            return

        st.session_state.messages.append({"role": "user", "content": cleaned_prompt})
        with st.chat_message("user"):
            st.markdown(cleaned_prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching knowledge base..."):
                    response = get_helpdesk_response(cleaned_prompt)
                st.markdown(response["answer"])
                render_assistant_metadata(response)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response["answer"],
                        "meta": response,
                    }
                )
            except Exception as exc:
                error_msg = f"Unable to process request: {exc}"
                st.error(error_msg)


if __name__ == "__main__":
    main()
