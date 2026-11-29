"""Minimal Streamlit placeholder UI for the Help-desk Agent."""

import streamlit as st

st.set_page_config(page_title="Help-Desk Agent", page_icon="💬", layout="centered")

st.title("Help-Desk Agent")
st.info("Backend integration is pending. Retriever and agent modules are not connected yet.")

user_query = st.text_input("Ask a support question", placeholder="e.g., How do I reset my password?")
if st.button("Submit", disabled=not user_query):
    st.warning("Placeholder response: backend retriever and agent are not implemented yet.")
