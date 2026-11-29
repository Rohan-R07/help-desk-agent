"""HelpDesk AI — Streamlit frontend for the Qdrant Help-desk Agent."""

from __future__ import annotations

from typing import Any
import streamlit as st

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
    """Temporary demo handler for previewing the UI before backend integration.

    Replace this function's body with a call to `app.main` once the retriever
    and agent modules are ready.
    """
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Query cannot be empty.")

    # Simulated retry behavior when query is short/ambiguous
    needs_retry = len(cleaned.split()) < 4
    return {
        "answer": (
            f"**[Demo Mode]** This is a placeholder response for: *\"{cleaned}\"*\n\n"
            "Once the Qdrant retriever and Help-Desk agent are connected via `app.main`, "
            "this area will display a grounded answer synthesized from retrieved support notes."
        ),
        "sources": [
            {
                "title": "Sample Support Note — Account & Access",
                "snippet": "Placeholder excerpt demonstrating how retrieved Qdrant support documents will appear.",
                "score": 0.89,
            },
            {
                "title": "Sample Support Note — Troubleshooting",
                "snippet": "Secondary placeholder excerpt showing relevance score and source metadata.",
                "score": 0.76,
            },
        ],
        "attempts": 2 if needs_retry else 1,
        "retried": needs_retry,
        "grounded": True,
        "is_demo": True,
    }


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
        st.warning("Demo Mode Active", icon="⚠️")
        st.caption(
            "Backend integration (`app.main`) is pending. Responses are simulated "
            "locally to preview the chat and source-inspection workflow."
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
    attempts = meta.get("attempts", 1)
    grounded = meta.get("grounded", False)
    is_demo = meta.get("is_demo", False)

    pills = []
    if is_demo:
        pills.append('<span class="status-pill pill-demo">Demo Response</span>')
    if grounded:
        pills.append('<span class="status-pill pill-grounded">Grounded</span>')
    else:
        pills.append('<span class="status-pill pill-neutral">Fallback</span>')

    pills.append(f'<span class="status-pill pill-neutral">Docs: {doc_count}</span>')
    if retried:
        pills.append(f'<span class="status-pill pill-retry">Retried ({attempts} attempts)</span>')
    else:
        pills.append(f'<span class="status-pill pill-neutral">1st Pass</span>')

    st.markdown(" ".join(pills), unsafe_allow_html=True)

    with st.expander(f"Retrieved Knowledge ({doc_count} sources)", expanded=False):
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
