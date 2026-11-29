"""Integration entrypoint for the Help-desk Agent."""

from __future__ import annotations

import sys
from typing import Any

from app.agent import answer_customer_question
from app.config import settings
from app.retriever import ensure_collection_and_ingest


def get_status() -> dict[str, str]:
    """Return basic foundation status without invoking retriever or agent logic."""
    return {
        "status": "foundation_ready",
        "environment": settings.app_env,
        "qdrant_collection": settings.qdrant_collection,
    }


def initialize_knowledge_base(force_recreate: bool = False) -> int:
    """Ensure the Qdrant collection is created and populated with help-desk notes."""
    return ensure_collection_and_ingest(force_recreate=force_recreate)


def handle_query(query: str, top_k: int = 5) -> dict[str, Any]:
    """Run one customer query through the integrated retriever + agent pipeline."""
    return answer_customer_question(query, top_k=top_k)


def main(argv: list[str] | None = None) -> None:
    """Run the CLI integration entrypoint."""
    args = sys.argv[1:] if argv is None else argv
    status = get_status()
    print(f"Help-desk Agent: {status['status']} ({status['environment']})")
    print(f"Configured Qdrant collection: {status['qdrant_collection']}")

    ingested = initialize_knowledge_base()
    print(f"Knowledge base initialized (new notes ingested: {ingested}).")

    queries = (
        [" ".join(args)]
        if args
        else [
            "I cannot reset my account password. What should I do?",
            "I forgot my login credentials",
            "How do I cancel my subscription?",
        ]
    )

    for q in queries:
        print(f"\nQuery: {q}")
        response = handle_query(q)
        print(f"Status: {response['status']} | Retried: {response['retried']}")
        if response["rewritten_query"]:
            print(f"Rewritten Query: {response['rewritten_query']!r}")
        print(f"Answer: {response['answer']}")


if __name__ == "__main__":
    main()
