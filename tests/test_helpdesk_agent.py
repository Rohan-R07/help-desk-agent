"""Focused unit tests for the help-desk agent workflow (Member 2)."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from app.agent import (
    INVALID_INPUT_MESSAGE,
    NO_ANSWER_FALLBACK,
    answer_customer_question,
    evaluate_retrieval_quality,
    generate_grounded_answer,
    rewrite_query,
)


def test_relevant_documents_initial_retrieval() -> None:
    calls: list[tuple[str, int]] = []

    def mock_retriever(query: str, top_k: int = 5):
        calls.append((query, top_k))
        return [
            {
                "text": "Full refunds are issued within 5 business days of approval.",
                "score": 0.86,
                "metadata": {"source": "refund_policy.md"},
            },
            {
                "text": "Cafeteria hours are 9am to 5pm.",
                "score": 0.21,
                "metadata": {"source": "office.md"},
            },
        ]

    result = answer_customer_question("How long do refunds take?", retriever=mock_retriever)

    assert len(calls) == 1
    assert result["status"] == "answered"
    assert result["grounded"] is True
    assert result["retried"] is False
    assert result["retrieval_attempts"] == 1
    assert result["rewritten_query"] is None
    assert "5 business days" in result["answer"]
    assert len(result["sources"]) == 1
    assert result["sources"][0]["metadata"]["source"] == "refund_policy.md"


def test_query_rewrite_and_single_retry_succeeds() -> None:
    queries_seen: list[str] = []

    def mock_retriever(query: str, top_k: int = 5):
        queries_seen.append(query)
        if len(queries_seen) == 1:
            return [{"text": "General welcome guide.", "score": 0.22, "metadata": {"id": 1}}]
        return [
            {
                "text": "Reset your password under Account Settings > Security > Reset Password.",
                "score": 0.84,
                "metadata": {"source": "auth_faq.md"},
            }
        ]

    result = answer_customer_question(
        "Hi there, could you please help me understand how to reset my account password?",
        retriever=mock_retriever,
    )

    assert len(queries_seen) == 2
    assert result["status"] == "answered"
    assert result["grounded"] is True
    assert result["retried"] is True
    assert result["retrieval_attempts"] == 2
    assert result["rewritten_query"] == "reset account password"
    assert "Account Settings > Security" in result["answer"]


def test_weak_results_after_retry_enforces_single_retry_and_fallback() -> None:
    calls = 0

    def weak_retriever(query: str):
        nonlocal calls
        calls += 1
        return [{"text": "Unrelated company newsletter.", "score": 0.18, "metadata": {}}]

    result = answer_customer_question("What is the SLA for enterprise support?", retriever=weak_retriever)

    assert calls == 2  # 1 initial + max 1 retry
    assert result["status"] == "no_answer"
    assert result["grounded"] is False
    assert result["retried"] is True
    assert result["retrieval_attempts"] == 2
    assert result["sources"] == []
    assert result["answer"] == NO_ANSWER_FALLBACK


def test_no_documents_retrieved_and_abstains() -> None:
    calls = 0

    def empty_retriever(query: str):
        nonlocal calls
        calls += 1
        return []

    result = answer_customer_question("How do I cancel my subscription?", retriever=empty_retriever)

    assert calls == 2
    assert result["status"] == "no_answer"
    assert result["grounded"] is False
    assert result["answer"] == NO_ANSWER_FALLBACK


def test_distance_scoring_respects_lower_is_better() -> None:
    # Larger distance (0.85) is weak even though numerically high; 0.20 is strong.
    weak_eval = evaluate_retrieval_quality(
        [{"text": "Billing contact details.", "distance": 0.85}],
        query="billing contact",
        score_threshold=0.5,
    )
    assert weak_eval["is_sufficient"] is False
    assert weak_eval["score_type"] == "distance"

    strong_eval = evaluate_retrieval_quality(
        [{"text": "Billing contact details.", "distance": 0.20}],
        query="billing contact",
        score_threshold=0.5,
    )
    assert strong_eval["is_sufficient"] is True
    assert strong_eval["score_type"] == "distance"


def test_missing_text_and_missing_scores_handled_safely() -> None:
    # High score with missing text must NOT count as sufficient evidence.
    empty_text_eval = evaluate_retrieval_quality(
        [{"text": "   ", "score": 0.99}, {"text": None, "score": 0.95}],
        query="refund policy",
    )
    assert empty_text_eval["is_sufficient"] is False
    assert empty_text_eval["usable_documents"] == []

    # Missing score falls back to keyword overlap without crashing.
    qdrant_like_points = [
        SimpleNamespace(
            payload={"text": "Two-factor authentication can be enabled in Security settings.", "category": "security"},
            score=None,
        )
    ]
    result = answer_customer_question(
        "How do I enable two-factor authentication?",
        retriever=lambda q: qdrant_like_points,
    )
    assert result["status"] == "answered"
    assert result["grounded"] is True
    assert "Security settings" in result["answer"]


def test_empty_and_invalid_queries() -> None:
    for bad_query in ["", "   \n\t ", None, 12345, ["refund"], "???"]:
        result = answer_customer_question(bad_query)  # type: ignore[arg-type]
        assert result["status"] == "invalid_input"
        assert result["grounded"] is False
        assert result["retrieval_attempts"] == 0
        assert result["answer"] == INVALID_INPUT_MESSAGE


def test_retriever_exception_handled_safely() -> None:
    calls = 0

    def broken_retriever(query: str):
        nonlocal calls
        calls += 1
        raise RuntimeError("Qdrant connection refused")

    result = answer_customer_question("Where is my invoice?", retriever=broken_retriever)

    assert calls == 2
    assert result["status"] == "no_answer"
    assert result["grounded"] is False
    assert result["answer"] == NO_ANSWER_FALLBACK
    assert "Qdrant connection refused" in (result["error"] or "")


def test_missing_or_invalid_response_context_and_llm_grounding() -> None:
    assert generate_grounded_answer("refund?", [])["answer"] == NO_ANSWER_FALLBACK
    assert generate_grounded_answer("refund?", None)["grounded"] is False
    assert generate_grounded_answer("refund?", [{"text": "  "}])["used_fallback"] is True

    # Mock LLM confirming it refuses when context doesn't answer the question.
    def strict_llm(prompt: str) -> str:
        return NO_ANSWER_FALLBACK

    res = answer_customer_question(
        "What is the CEO's phone number?",
        retriever=lambda q: [{"text": "Support hours are Monday to Friday 9am-5pm.", "score": 0.65}],
        llm_fn=strict_llm,
    )
    assert res["status"] == "no_answer"
    assert res["grounded"] is False
    assert res["answer"] == NO_ANSWER_FALLBACK


def test_missing_qdrant_module_handled_without_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate Member 1's retriever module being unavailable regardless of local Qdrant state.
    monkeypatch.setattr("app.agent.helpdesk_agent._safe_import", lambda name: None)
    result = answer_customer_question("How do I export my data?")
    assert result["status"] == "no_answer"
    assert result["grounded"] is False
    assert result["answer"] == NO_ANSWER_FALLBACK
    assert result["error"] is not None


def test_rewrite_query_preserves_intent_and_strips_filler() -> None:
    rewritten = rewrite_query("Hello, can you please tell me why my payment card was declined?")
    assert "payment" in rewritten
    assert "card" in rewritten
    assert "declined" in rewritten
    assert "hello" not in rewritten.lower()
    assert "please" not in rewritten.lower()


def test_dynamic_module_integration_with_config_and_qdrant_retriever(monkeypatch) -> None:
    fake_config = ModuleType("app.config")
    fake_config.SIMILARITY_THRESHOLD = 0.75

    fake_retriever = ModuleType("app.retriever.qdrant_retriever")
    fake_retriever.retrieve = lambda query, top_k=5: [
        {
            "text": "Export your account data from Settings > Privacy > Export.",
            "score": 0.80,
            "metadata": {"source": "privacy.md"},
        }
    ]

    monkeypatch.setitem(sys.modules, "app.config", fake_config)
    monkeypatch.setitem(sys.modules, "app.retriever.qdrant_retriever", fake_retriever)

    result = answer_customer_question("How do I export my account data?")
    assert result["status"] == "answered"
    assert result["grounded"] is True
    assert "Settings > Privacy > Export" in result["answer"]

