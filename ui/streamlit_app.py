"""Streamlit UI for the Help-desk Agent."""

import streamlit as st

from app.agent import answer_customer_question
from app.retriever import RetrievalError, ensure_collection_and_ingest

st.set_page_config(page_title="Help-Desk Agent", page_icon="💬", layout="centered")

st.title("Help-Desk Agent")
st.caption("Semantic Qdrant retrieval with automatic query refinement on weak results.")


@st.cache_resource
def _init_kb() -> int:
    return ensure_collection_and_ingest()


try:
    _init_kb()
except RetrievalError as exc:
    st.error(f"Knowledge base initialization failed: {exc}")

user_query = st.text_input("Ask a support question", placeholder="e.g., How do I reset my password?")
if st.button("Submit", disabled=not user_query):
    response = answer_customer_question(user_query)
    st.subheader("Answer")
    st.write(response["answer"])

    if response["retried"]:
        st.info(
            f"Initial search was weak. Retried with refined query: "
            f"`{response['rewritten_query']}`"
        )

    sources = response.get("sources", [])
    if sources:
        with st.expander(f"Retrieved Notes ({len(sources)})"):
            for idx, doc in enumerate(sources, start=1):
                meta = doc.get("metadata", {})
                score = doc.get("score")
                score_str = f"{score:.4f}" if isinstance(score, (int, float)) else "n/a"
                st.markdown(
                    f"**{idx}. [{meta.get('category', 'general')}]** "
                    f"(score: `{score_str}`)\n\n{doc['text']}"
                )
