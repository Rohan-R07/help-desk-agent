"""Unit and semantic retrieval tests for Member 1's Qdrant retriever."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app import config
from app.retriever import (
    RetrievalError,
    VECTOR_SIZE,
    embed_query,
    ensure_collection_and_ingest,
    reset_clients,
    retrieve,
)


@pytest.fixture(autouse=True)
def in_memory_qdrant(monkeypatch: pytest.MonkeyPatch):
    """Use an isolated in-memory Qdrant instance for each test session."""
    reset_clients()
    monkeypatch.setattr(
        config,
        "settings",
        config.Settings(qdrant_url=":memory:", qdrant_collection="helpdesk_notes"),
    )
    # Also update settings reference inside retriever modules
    import app.retriever.ingest as ingest_mod
    import app.retriever.qdrant_retriever as ret_mod

    monkeypatch.setattr(ingest_mod, "settings", config.settings)
    monkeypatch.setattr(ret_mod, "settings", config.settings)
    ensure_collection_and_ingest(force_recreate=True)
    yield
    reset_clients()


def test_embedding_dimension_matches_collection() -> None:
    vec = embed_query("How do I reset my password?")
    assert len(vec) == VECTOR_SIZE


def test_exact_query_password_reset() -> None:
    results = retrieve("Password reset")
    assert results
    assert results[0]["score"] > 0
    assert "password" in results[0]["text"].lower()
    assert set(results[0].keys()) == {"text", "metadata", "score"}
    assert "category" in results[0]["metadata"]
    assert "source" in results[0]["metadata"]


def test_semantic_query_cannot_access_account() -> None:
    results = retrieve("Cannot access my account")
    assert results
    combined = " ".join(r["text"].lower() for r in results[:3])
    assert "account" in combined or "login" in combined or "password" in combined


def test_different_wording_forgot_login_credentials() -> None:
    results = retrieve("I forgot my login credentials")
    assert results
    combined = " ".join(r["text"].lower() for r in results[:3])
    assert "password" in combined or "login" in combined


def test_empty_query_returns_empty_list() -> None:
    assert retrieve("") == []
    assert retrieve("   ") == []


def test_unrelated_query_has_low_score() -> None:
    results = retrieve("What is the boiling point of liquid nitrogen?")
    if results:
        assert results[0]["score"] < 0.35


def test_top_k_limit_respected() -> None:
    results = retrieve("account support", top_k=3)
    assert len(results) <= 3


def test_missing_metadata_handled_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    sparse_point = MagicMock()
    sparse_point.id = "sparse-1"
    sparse_point.score = 0.78
    sparse_point.payload = {"text": "Reset your password via Forgot Password."}

    bad_point = MagicMock()
    bad_point.id = "bad-2"
    bad_point.score = 0.65
    bad_point.payload = None  # missing payload

    mock_response = MagicMock()
    mock_response.points = [sparse_point, bad_point]

    mock_client = MagicMock()
    mock_client.query_points.return_value = mock_response

    results = retrieve("password", top_k=2, client=mock_client)
    assert len(results) == 1
    assert results[0]["metadata"]["category"] == "general"
    assert results[0]["metadata"]["source"] == "helpdesk_notes"


def test_qdrant_unavailable_raises_controlled_error() -> None:
    failing_client = MagicMock()
    failing_client.query_points.side_effect = ConnectionError("Qdrant connection refused")

    with pytest.raises(RetrievalError, match="Qdrant search failed"):
        retrieve("How do I reset my password?", client=failing_client)
