"""Integration entrypoint for the Help-desk Agent."""

from app.config import settings


def get_status() -> dict[str, str]:
    """Return basic foundation status without invoking retriever or agent logic."""
    return {
        "status": "foundation_ready",
        "environment": settings.app_env,
        "qdrant_collection": settings.qdrant_collection,
    }


def main() -> None:
    """Run the CLI integration entrypoint."""
    status = get_status()
    print(f"Help-desk Agent Foundation: {status['status']} ({status['environment']})")
    print(f"Configured Qdrant collection: {status['qdrant_collection']}")
    print("Retriever and agent modules are pending implementation.")


if __name__ == "__main__":
    main()
