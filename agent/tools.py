"""Qdrant tool adapters for hidevs-eval."""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any

from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.config import settings
from app.retriever.ingest import VECTOR_SIZE
from app.retriever.qdrant_retriever import embed_query, embed_texts, get_qdrant_client

logger = logging.getLogger(__name__)

_DEFAULT_SEARCH_THRESHOLD = 0.35
_active_eval_batch_id: str | None = None


def _ensure_collection(client: Any, collection_name: str) -> None:
    """Create the Qdrant collection and batch index if needed."""
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
    try:
        client.create_payload_index(
            collection_name=collection_name,
            field_name="eval_batch",
            field_schema=PayloadSchemaType.KEYWORD,
        )
    except Exception:
        # Index may already exist or backend is in-memory; safe to ignore.
        pass


def _split_notes(text: str) -> list[str]:
    """Split incoming notes into clean chunks, preserving d<N>: labeled notes."""
    stripped = text.strip()
    if re.search(r"(?:^|\n)\s*d\d+\s*:", stripped):
        chunks = [c.strip() for c in re.split(r"\n+(?=\s*d\d+\s*:)", stripped) if c.strip()]
        if chunks:
            return chunks
    chunks = [c.strip() for c in stripped.split("\n\n") if c.strip()]
    if len(chunks) <= 1:
        chunks = [c.strip() for c in stripped.splitlines() if c.strip()]
    return chunks


def qdrant_upsert(text: str) -> dict[str, Any]:
    """Upsert knowledge-base notes into Qdrant using the project's embedder."""
    global _active_eval_batch_id

    if not isinstance(text, str) or not text.strip():
        return {"status": "error", "upserted": 0, "error": "Empty or invalid notes."}

    chunks = _split_notes(text)
    if not chunks:
        return {"status": "error", "upserted": 0, "error": "No valid text chunks found."}

    try:
        client = get_qdrant_client()
        collection_name = settings.qdrant_collection
        _ensure_collection(client, collection_name)
        batch_id = uuid.uuid4().hex
        vectors = embed_texts(chunks)
        points = []
        for idx, (chunk, vec) in enumerate(zip(chunks, vectors)):
            match = re.match(r"^(d\d+)\s*:\s*(.+)$", chunk, re.DOTALL)
            note_id = match.group(1) if match else f"eval-{idx + 1}"
            points.append(
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{batch_id}-{idx}-{chunk[:64]}")),
                    vector=vec,
                    payload={
                        "text": chunk,
                        "note_id": note_id,
                        "category": "helpdesk",
                        "source": "docs.notes",
                        "eval_batch": batch_id,
                    },
                )
            )
        client.upsert(collection_name=collection_name, points=points)
        _active_eval_batch_id = batch_id
        return {"status": "ok", "upserted": len(points)}
    except Exception as exc:
        logger.warning("qdrant_upsert failed: %s", exc)
        return {"status": "error", "upserted": 0, "error": str(exc)}


def qdrant_search(
    text: str,
    top_k: int = 5,
    score_threshold: float = _DEFAULT_SEARCH_THRESHOLD,
) -> list[dict[str, Any]]:
    """Search Qdrant for relevant notes with batch isolation and score gating."""
    if not isinstance(text, str) or not text.strip() or top_k <= 0:
        return []
    try:
        query_vector = embed_query(text.strip())
        if len(query_vector) != VECTOR_SIZE:
            return []

        client = get_qdrant_client()
        collection_name = settings.qdrant_collection
        query_filter = (
            Filter(
                must=[
                    FieldCondition(
                        key="eval_batch",
                        match=MatchValue(value=_active_eval_batch_id),
                    )
                ]
            )
            if _active_eval_batch_id
            else None
        )

        response = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )
        points = getattr(response, "points", response) or []
        if not points and score_threshold > 0:
            response = client.query_points(
                collection_name=collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=1,
                with_payload=True,
            )
            points = getattr(response, "points", response) or []

        results: list[dict[str, Any]] = []
        for point in points:
            payload = getattr(point, "payload", None)
            if not isinstance(payload, dict):
                payload = {}
            doc_text = payload.get("text")
            if not isinstance(doc_text, str) or not doc_text.strip():
                continue
            metadata = {
                "note_id": str(payload.get("note_id") or getattr(point, "id", "")),
                "category": str(payload.get("category") or "general"),
                "source": str(payload.get("source") or "helpdesk_notes"),
            }
            score = float(getattr(point, "score", 0.0) or 0.0)
            results.append(
                {
                    "text": doc_text,
                    "metadata": metadata,
                    "score": round(score, 4),
                }
            )
        return results
    except Exception as exc:
        logger.warning("qdrant_search failed: %s", exc)
        return []
