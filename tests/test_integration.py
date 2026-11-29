"""Basic integration tests verifying the project foundation."""

import importlib


def test_package_imports() -> None:
    """Verify that core foundation modules can be imported."""
    assert importlib.import_module("app") is not None
    assert importlib.import_module("app.config") is not None
    assert importlib.import_module("app.main") is not None
    assert importlib.import_module("app.retriever") is not None
    assert importlib.import_module("app.agent") is not None


def test_foundation_status() -> None:
    """Verify the integration entrypoint returns expected foundation status."""
    from app.main import get_status

    status = get_status()
    assert status["status"] == "foundation_ready"
    assert "qdrant_collection" in status
