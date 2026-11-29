"""Integration tests verifying the Help-desk Agent foundation and end-to-end flow."""

import importlib

import pytest

from app import config
from app.retriever import reset_clients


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


def test_end_to_end_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Member 3's main.py integrates Member 1's retriever and Member 2's agent."""
    reset_clients()
    in_mem_settings = config.Settings(qdrant_url=":memory:", qdrant_collection="helpdesk_notes")
    monkeypatch.setattr(config, "settings", in_mem_settings)
    import app.retriever.ingest as ingest_mod
    import app.retriever.qdrant_retriever as ret_mod

    monkeypatch.setattr(ingest_mod, "settings", in_mem_settings)
    monkeypatch.setattr(ret_mod, "settings", in_mem_settings)

    from app.main import handle_query, initialize_knowledge_base

    ingested = initialize_knowledge_base(force_recreate=True)
    assert ingested > 0

    response = handle_query("I cannot reset my account password. What should I do?")
    assert response["status"] == "answered"
    assert response["grounded"] is True
    assert "password" in response["answer"].lower()
    assert response["sources"]
    reset_clients()


def test_eval_agent_cancellation_and_unanswerable_in_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MyAgent isolates eval batches, cites d2, and safely abstains on absent topics."""
    reset_clients()
    in_mem_settings = config.Settings(qdrant_url=":memory:", qdrant_collection="helpdesk_notes")
    monkeypatch.setattr(config, "settings", in_mem_settings)
    import agent.tools as tools_mod
    import app.retriever.qdrant_retriever as ret_mod

    monkeypatch.setattr(tools_mod, "settings", in_mem_settings)
    monkeypatch.setattr(ret_mod, "settings", in_mem_settings)
    monkeypatch.setattr(tools_mod, "_active_eval_batch_id", None)

    from agent.my_agent import MyAgent

    agent = MyAgent()
    notes = (
        "d1: Returns are accepted within 7 days if the item is unused and in its original box.\n"
        "d2: Orders can be cancelled until they are shipped, from the My Orders page."
    )
    cancel_res = agent.run(notes=notes, text="Can I cancel my order?")
    assert cancel_res["status"] == "ok"
    assert cancel_res["source"] == "d2"
    assert "cancelled" in cancel_res["answer"].lower() or "my orders" in cancel_res["answer"].lower()
    assert {"name": "qdrant.upsert"} in cancel_res["trajectory"]
    assert {"name": "qdrant.search"} in cancel_res["trajectory"]

    discount_notes = (
        "d1: Refunds are available within 14 days of purchase on annual plans.\n"
        "d2: Support is open Monday to Friday, 9 am to 6 pm IST."
    )
    absent_res = agent.run(notes=discount_notes, text="Do students get discounts?")
    assert absent_res["status"] == "ok"
    assert absent_res["source"] == "none"

    empty_res = agent.run(notes=discount_notes, text="   ")
    assert empty_res["status"] == "error"
    assert empty_res["source"] == "none"
    reset_clients()
