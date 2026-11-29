"""Qdrant retrieval module (Member 1: Qdrant Retrieval Engineer).

Public contract:
    retrieve(query: str, top_k: int = 5) -> list[dict[str, Any]]

Each item in the returned list has:
    {
        "text": str,
        "metadata": {
            "note_id": str,
            "category": str,
            "source": str,
        },
        "score": float,
    }
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from typing import Any

from qdrant_client import QdrantClient

from app.config import settings
from app.retriever.ingest import VECTOR_SIZE

logger = logging.getLogger(__name__)

EMBED_MODEL_NAME = os.getenv("HELPDESK_EMBED_MODEL", "all-MiniLM-L6-v2")

_qdrant_client: QdrantClient | None = None
_embedding_model: Any = None
_use_fallback_embedder: bool = False

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Lightweight semantic synonym groups used only by the fallback embedder
# when sentence-transformers is not installed in the current environment.
_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("password", "passcode", "credentials", "pin", "secret"),
    ("reset", "forgot", "recover", "restore", "change"),
    ("login", "signin", "sign", "access", "account", "locked", "lockout"),
    ("email", "mail", "address", "profile"),
    ("subscription", "plan", "billing", "cancel", "upgrade", "downgrade", "charge", "refund"),
    ("support", "help", "contact", "chat", "agent", "specialist"),
    ("slow", "loading", "browser", "cache", "cookies", "error"),
    ("2fa", "two", "factor", "authentication", "security", "authenticator", "sms"),
)
_SYNONYM_MAP: dict[str, tuple[str, ...]] = {
    word: group for group in _SYNONYM_GROUPS for word in group
}


class RetrievalError(RuntimeError):
    """Controlled error raised when embedding or Qdrant retrieval fails."""


def _fallback_embed(text: str, dim: int = VECTOR_SIZE) -> list[float]:
    """Deterministic 384-d normalized vector fallback when sentence-transformers is absent."""
    vec = [0.0] * dim
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec

    expanded: list[tuple[str, float]] = []
    for tok in tokens:
        expanded.append((tok, 1.0))
        for syn in _SYNONYM_MAP.get(tok, ()):
            if syn != tok:
                expanded.append((syn, 0.55))
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                expanded.append((f"3g:{tok[i:i+3]}", 0.35))

    for term, weight in expanded:
        digest = hashlib.sha256(term.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def _get_embedding_model() -> Any:
    """Return cached SentenceTransformer model, or None if using fallback."""
    global _embedding_model, _use_fallback_embedder
    if _use_fallback_embedder:
        return None
    if _embedding_model is None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            logger.info("Loading embedding model '%s'...", EMBED_MODEL_NAME)
            _embedding_model = SentenceTransformer(EMBED_MODEL_NAME)
        except ImportError:
            logger.warning(
                "sentence-transformers is not installed; using built-in 384-d fallback embedder."
            )
            _use_fallback_embedder = True
            return None
        except Exception as exc:
            raise RetrievalError(f"Failed to load embedding model '{EMBED_MODEL_NAME}': {exc}") from exc
    return _embedding_model


def get_qdrant_client() -> QdrantClient:
    """Return a cached QdrantClient configured from app.config.settings."""
    global _qdrant_client
    if _qdrant_client is None:
        url = (settings.qdrant_url or "").strip()
        if not url or url == ":memory:":
            logger.info("Initializing in-memory QdrantClient.")
            _qdrant_client = QdrantClient(":memory:")
        else:
            kwargs: dict[str, Any] = {"url": url}
            if settings.qdrant_api_key:
                kwargs["api_key"] = settings.qdrant_api_key
            logger.info("Connecting QdrantClient to %s.", url)
            _qdrant_client = QdrantClient(**kwargs)
    return _qdrant_client


def reset_clients() -> None:
    """Reset cached clients (useful for testing)."""
    global _qdrant_client, _embedding_model, _use_fallback_embedder
    _qdrant_client = None
    _embedding_model = None
    _use_fallback_embedder = False


def embed_query(query: str) -> list[float]:
    """Convert a single query string into a 384-d vector."""
    if not query or not query.strip():
        raise ValueError("Cannot embed an empty query.")
    model = _get_embedding_model()
    if model is None:
        return _fallback_embed(query.strip())
    try:
        vector = model.encode(query.strip())
        return vector.tolist() if hasattr(vector, "tolist") else list(vector)
    except Exception as exc:
        raise RetrievalError(f"Query embedding failed: {exc}") from exc


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-encode a list of document texts into 384-d vectors."""
    model = _get_embedding_model()
    if model is None:
        return [_fallback_embed(t) for t in texts]
    try:
        vectors = model.encode(texts, show_progress_bar=False)
        return [v.tolist() if hasattr(v, "tolist") else list(v) for v in vectors]
    except Exception as exc:
        raise RetrievalError(f"Batch embedding failed: {exc}") from exc


def retrieve(
    query: str,
    top_k: int = 5,
    *,
    client: QdrantClient | None = None,
    collection_name: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve the top-K most relevant help-desk notes from Qdrant.

    Returns a list of dicts:
        [{"text": str, "metadata": {...}, "score": float}, ...]
    """
    if not isinstance(query, str) or not query.strip():
        return []
    if top_k <= 0:
        return []

    query_vector = embed_query(query)
    if len(query_vector) != VECTOR_SIZE:
        raise RetrievalError(
            f"Embedding dimension mismatch: expected {VECTOR_SIZE}, got {len(query_vector)}."
        )

    qdrant = client or get_qdrant_client()
    target_collection = collection_name or settings.qdrant_collection

    try:
        response = qdrant.query_points(
            collection_name=target_collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        points = getattr(response, "points", response) or []
    except Exception as exc:
        logger.exception("Qdrant query failed on collection '%s': %s", target_collection, exc)
        raise RetrievalError(f"Qdrant search failed: {exc}") from exc

    results: list[dict[str, Any]] = []
    for point in points:
        payload = getattr(point, "payload", None)
        if not isinstance(payload, dict):
            payload = {}

        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            logger.warning("Skipping Qdrant point id=%s due to missing text.", getattr(point, "id", "?"))
            continue

        raw_metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
        metadata = {
            "note_id": str(payload.get("note_id") or raw_metadata.get("note_id") or getattr(point, "id", "")),
            "category": str(payload.get("category") or raw_metadata.get("category") or "general"),
            "source": str(payload.get("source") or raw_metadata.get("source") or "helpdesk_notes"),
        }
        score = float(getattr(point, "score", 0.0) or 0.0)
        results.append(
            {
                "text": text,
                "metadata": metadata,
                "score": round(score, 4),
            }
        )

    return results
