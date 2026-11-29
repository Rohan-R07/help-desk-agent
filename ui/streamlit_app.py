"""Streamlit UI for the Help-desk Agent."""

import streamlit as st

from app.agent import answer_query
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
    try:
        response = answer_query(user_query)
        st.subheader("Answer")
        st.write(response["answer"])

        if response["was_retried"]:
            st.info(
                f"Initial search was weak ({response['weak_reason']}). "
                f"Retried with refined query: `{response['final_query']}`"
            )

        with st.expander(f"Retrieved Notes ({len(response['results'])})"):
            for idx, doc in enumerate(response["results"], start=1):
                st.markdown(
                    f"**{idx}. [{doc['metadata'].get('category', 'general')}]** "
                    f"(score: `{doc['score']:.4f}`)\n\n{doc['text']}"
                )
    except RetrievalError as exc:
        st.error(f"Retrieval error: {exc}")
