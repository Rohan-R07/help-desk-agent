"""Knowledge base notes and Qdrant ingestion helper (Member 1)."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import settings

logger = logging.getLogger(__name__)

VECTOR_SIZE = 384

HELP_DESK_NOTES: list[dict[str, str]] = [
    {
        "note_id": "note-001",
        "text": (
            "How to reset your account password: Go to the login page and click "
            "'Forgot Password'. Enter your registered email address to receive a "
            "password reset link. The link expires in 30 minutes. Check your spam "
            "folder if you do not see the email."
        ),
        "category": "account_support",
        "source": "helpdesk_notes",
    },
    {
        "note_id": "note-002",
        "text": (
            "Account lockout and login access issues: If you cannot access your "
            "account after multiple failed login attempts, wait 15 minutes and try "
            "again, or use 'Forgot Password' to reset your login credentials. If "
            "still locked out, contact customer support with your account email."
        ),
        "category": "account_support",
        "source": "helpdesk_notes",
    },
    {
        "note_id": "note-003",
        "text": (
            "How to update your email address: Sign in to your account, open "
            "Account Settings > Profile, and select 'Change Email'. Verify the "
            "new email address via the confirmation link before it becomes active."
        ),
        "category": "account_support",
        "source": "helpdesk_notes",
    },
    {
        "note_id": "note-004",
        "text": (
            "How to change or cancel your subscription: Navigate to Account "
            "Settings > Subscription to upgrade, downgrade, or cancel your plan. "
            "Cancellations remain active until the end of the current billing cycle."
        ),
        "category": "billing",
        "source": "helpdesk_notes",
    },
    {
        "note_id": "note-005",
        "text": (
            "Billing errors and refund requests: If you notice an unexpected charge "
            "or duplicate invoice, email billing@example.com with your invoice ID. "
            "Approved refunds are processed within 5 to 7 business days."
        ),
        "category": "billing",
        "source": "helpdesk_notes",
    },
    {
        "note_id": "note-006",
        "text": (
            "How to contact customer support: Live chat is available Monday through "
            "Friday from 9 AM to 6 PM EST. You can also email support@example.com "
            "and a support specialist will respond within 24 hours."
        ),
        "category": "general_support",
        "source": "helpdesk_notes",
    },
    {
        "note_id": "note-007",
        "text": (
            "Troubleshooting slow loading or browser errors: Clear your browser "
            "cache and cookies, reload the page, or try an incognito window. "
            "Disabling conflicting browser extensions can also resolve UI issues."
        ),
        "category": "technical_support",
        "source": "helpdesk_notes",
    },
    {
        "note_id": "note-008",
        "text": (
            "Two-factor authentication (2FA) setup: Enable 2FA under Account "
            "Settings > Security using an authenticator app or SMS verification "
            "codes to protect your login credentials."
        ),
        "category": "account_support",
        "source": "helpdesk_notes",
    },
]


def ensure_collection_and_ingest(
    client: QdrantClient | None = None,
    collection_name: str | None = None,
    notes: list[dict[str, str]] | None = None,
    force_recreate: bool = False,
) -> int:
    """Ensure the Qdrant collection exists and upsert help-desk notes.

    Returns the number of ingested points.
    """
    from app.retriever.qdrant_retriever import embed_texts, get_qdrant_client

    qdrant = client or get_qdrant_client()
    target_collection = collection_name or settings.qdrant_collection
    records = notes if notes is not None else HELP_DESK_NOTES

    existing = {col.name for col in qdrant.get_collections().collections}
    if force_recreate and target_collection in existing:
        qdrant.delete_collection(collection_name=target_collection)
        existing.remove(target_collection)

    if target_collection not in existing:
        qdrant.create_collection(
            collection_name=target_collection,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        logger.info("Created Qdrant collection '%s' (dim=%d).", target_collection, VECTOR_SIZE)
    else:
        info = qdrant.get_collection(collection_name=target_collection)
        if (info.points_count or 0) > 0 and not force_recreate:
            logger.info(
                "Collection '%s' already has %d points; skipping ingest.",
                target_collection,
                info.points_count,
            )
            return 0

    if not records:
        return 0

    vectors = embed_texts([note["text"] for note in records])
    points: list[PointStruct] = []
    for note, vector in zip(records, vectors):
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, note.get("note_id", note["text"])))
        payload: dict[str, Any] = {
            "text": note["text"],
            "note_id": note.get("note_id", point_id),
            "category": note.get("category", "general"),
            "source": note.get("source", "helpdesk_notes"),
        }
        points.append(PointStruct(id=point_id, vector=vector, payload=payload))

    qdrant.upsert(collection_name=target_collection, points=points)
    logger.info("Ingested %d notes into '%s'.", len(points), target_collection)
    return len(points)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ensure_collection_and_ingest(force_recreate=True)
