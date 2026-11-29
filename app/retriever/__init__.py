"""Qdrant retriever module (owned by Member 1)."""

from app.retriever.ingest import HELP_DESK_NOTES, VECTOR_SIZE, ensure_collection_and_ingest
from app.retriever.qdrant_retriever import (
    RetrievalError,
    embed_query,
    embed_texts,
    get_qdrant_client,
    reset_clients,
    retrieve,
)

__all__ = [
    "HELP_DESK_NOTES",
    "RetrievalError",
    "VECTOR_SIZE",
    "embed_query",
    "embed_texts",
    "ensure_collection_and_ingest",
    "get_qdrant_client",
    "reset_clients",
    "retrieve",
]
