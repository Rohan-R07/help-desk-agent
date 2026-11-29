"""Unit tests for Member 2's help-desk agent (weak evaluation, rewrite, retry)."""

from __future__ import annotations

from app.agent import answer_query, evaluate_results, refine_query


def test_evaluate_results_flags_empty() -> None:
    is_weak, reason = evaluate_results("reset password", [])
    assert is_weak is True
    assert "no documents" in reason


def test_evaluate_results_flags_low_score() -> None:
    docs = [{"text": "Reset your password.", "metadata": {}, "score": 0.12}]
    is_weak, reason = evaluate_results("reset password", docs, score_threshold=0.35)
    assert is_weak is True
    assert "low confidence" in reason


def test_evaluate_results_flags_missing_keywords() -> None:
    docs = [{"text": "Clear browser cache and cookies.", "metadata": {}, "score": 0.80}]
    is_weak, reason = evaluate_results("cancel subscription", docs, score_threshold=0.35)
    assert is_weak is True
    assert "missing query keywords" in reason


def test_evaluate_results_accepts_strong_match() -> None:
    docs = [
        {
            "text": "How to reset your account password: click Forgot Password.",
            "metadata": {"category": "account_support"},
            "score": 0.88,
        }
    ]
    is_weak, reason = evaluate_results("How do I reset my password?", docs)
    assert is_weak is False
    assert reason == ""


def test_refine_query_expands_domain_terms() -> None:
    refined = refine_query("I forgot my login credentials")
    assert "password" in refined or "login" in refined


def test_answer_query_retries_when_first_search_is_weak() -> None:
    calls: list[str] = []

    def fake_retriever(query: str, top_k: int = 5):
        calls.append(query)
        if len(calls) == 1:
            return []  # weak first search
        return [
            {
                "text": "How to reset your account password: click Forgot Password.",
                "metadata": {"category": "account_support", "source": "helpdesk_notes"},
                "score": 0.85,
            }
        ]

    response = answer_query("I forgot my login credentials", retriever_fn=fake_retriever)
    assert len(calls) == 2
    assert response["was_retried"] is True
    assert "Forgot Password" in response["answer"]
    assert response["confidence"] == 0.85


def test_answer_query_empty_input() -> None:
    response = answer_query("")
    assert response["was_retried"] is False
    assert response["results"] == []
    assert response["answer"]
