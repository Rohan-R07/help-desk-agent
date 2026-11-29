"""Help-desk agent module (owned by Member 2).

Implements the core agent workflow:
1. Initial Qdrant search via `app.retriever.retrieve`
2. Quality evaluation (`evaluate_results`) checking confidence score,
   keyword overlap, and specificity
3. Query refinement (`refine_query`) + retry when the first search is weak
4. Grounded answer generation (`answer_query`)
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Callable

from app.config import settings
from app.retriever import retrieve

logger = logging.getLogger(__name__)

SCORE_THRESHOLD = float(os.getenv("HELPDESK_SCORE_THRESHOLD", "0.35"))
MIN_KEYWORD_OVERLAP = int(os.getenv("HELPDESK_MIN_KEYWORD_OVERLAP", "1"))

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "help", "how",
    "i", "if", "in", "is", "it", "its", "me", "my", "need", "no", "not", "of",
    "on", "or", "our", "please", "should", "so", "that", "the", "their",
    "then", "these", "this", "those", "to", "was", "we", "were", "what",
    "when", "where", "which", "who", "will", "with", "would", "you", "your",
}

_QUERY_EXPANSIONS: dict[str, str] = {
    "credentials": "password login account reset",
    "locked": "account lockout failed login attempts",
    "lockout": "account lockout failed login attempts",
    "access": "login account password reset",
    "signin": "login account password",
    "passcode": "password reset",
    "cancel": "cancel subscription billing plan",
    "unsubscribe": "cancel subscription billing plan",
    "refund": "billing charge refund invoice",
    "charged": "billing charge refund invoice",
    "2fa": "two factor authentication security",
    "mfa": "two factor authentication security",
    "slow": "slow loading browser cache cookies",
    "crash": "troubleshooting browser error cache",
}


def _extract_keywords(text: str) -> set[str]:
    return {
        tok for tok in _TOKEN_RE.findall((text or "").lower())
        if tok not in _STOPWORDS and len(tok) > 1
    }


def evaluate_results(
    query: str,
    results: list[dict[str, Any]],
    score_threshold: float = SCORE_THRESHOLD,
    min_keyword_overlap: int = MIN_KEYWORD_OVERLAP,
) -> tuple[bool, str]:
    """Return ``(is_weak, reason)`` for a retrieval result list.

    Criteria for a weak result:
    1. No documents returned.
    2. Top confidence score is below ``score_threshold``.
    3. Missing keywords / lack of specificity: top-3 documents do not share
       at least ``min_keyword_overlap`` non-stopword terms with the query.
    """
    if not results:
        return True, "no documents returned"

    top_score = float(results[0].get("score", 0.0) or 0.0)
    if top_score < score_threshold:
        return True, f"low confidence score ({top_score:.3f} < {score_threshold:.3f})"

    query_keywords = _extract_keywords(query)
    if query_keywords:
        top_slice = results[:3]
        max_overlap = max(
            len(query_keywords & _extract_keywords(doc.get("text", "")))
            for doc in top_slice
        )
        if max_overlap < min_keyword_overlap:
            return True, "missing query keywords in top results"

    return False, ""


def refine_query(query: str) -> str:
    """Generate a more targeted search query when the initial search is weak."""
    if not query or not query.strip():
        return ""

    if settings.llm_api_key:
        llm_refined = _refine_with_llm(query)
        if llm_refined:
            return llm_refined

    keywords = _extract_keywords(query)
    if not keywords:
        return query.strip()

    expanded_terms: list[str] = sorted(keywords, key=len, reverse=True)
    seen = set(expanded_terms)
    for kw in list(keywords):
        extra = _QUERY_EXPANSIONS.get(kw)
        if extra:
            for term in extra.split():
                if term not in seen:
                    seen.add(term)
                    expanded_terms.append(term)

    return " ".join(expanded_terms[:8])


def _refine_with_llm(query: str) -> str:
    """Optional LLM-based query rewriter when LLM_API_KEY is configured."""
    prompt = (
        "Rewrite the customer help-desk question into a concise, keyword-rich "
        "search query for a support knowledge base. Return ONLY the rewritten query.\n\n"
        f"Question: {query}"
    )
    try:
        from openai import OpenAI  # type: ignore

        client = OpenAI(api_key=settings.llm_api_key)
        model = settings.llm_model or "gpt-4o-mini"
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=60,
            temperature=0.0,
        )
        text = (resp.choices[0].message.content or "").strip()
        if text:
            return text
    except Exception as exc:
        logger.warning("LLM query refinement unavailable (%s); using local fallback.", exc)
    return ""


def _generate_answer(query: str, results: list[dict[str, Any]]) -> str:
    """Generate a grounded customer-facing answer from retrieved notes."""
    if not results:
        return (
            "I could not find a matching help-desk note for your question. "
            "Please contact customer support at support@example.com for further assistance."
        )

    if settings.llm_api_key:
        try:
            from openai import OpenAI  # type: ignore

            context = "\n\n".join(
                f"[{doc.get('metadata', {}).get('category', 'support')}] {doc['text']}"
                for doc in results[:3]
            )
            client = OpenAI(api_key=settings.llm_api_key)
            model = settings.llm_model or "gpt-4o-mini"
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a concise help-desk assistant. Answer using only "
                            "the provided support notes."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Support Notes:\n{context}\n\nQuestion: {query}",
                    },
                ],
                max_tokens=250,
                temperature=0.2,
            )
            text = (resp.choices[0].message.content or "").strip()
            if text:
                return text
        except Exception as exc:
            logger.warning("LLM answer generation unavailable (%s); using grounded note.", exc)

    best_text = results[0]["text"]
    if len(results) > 1 and float(results[1].get("score", 0.0)) >= SCORE_THRESHOLD:
        best_score = float(results[0].get("score", 0.0))
        second_score = float(results[1].get("score", 0.0))
        if best_score - second_score <= 0.08:
            return f"{best_text}\n\nRelated note: {results[1]['text']}"
    return best_text


def answer_query(
    query: str,
    top_k: int = 5,
    retriever_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run the full help-desk agent pipeline for a customer query."""
    if not query or not query.strip():
        return {
            "query": query,
            "final_query": "",
            "answer": "Please enter a support question so I can look up the relevant help-desk notes.",
            "results": [],
            "was_retried": False,
            "weak_reason": "empty query",
            "confidence": 0.0,
        }

    search = retriever_fn or retrieve
    results = search(query, top_k=top_k)
    is_weak, weak_reason = evaluate_results(query, results)

    final_query = query
    was_retried = False

    if is_weak:
        refined = refine_query(query)
        if refined and refined.lower() != query.strip().lower():
            retry_results = search(refined, top_k=top_k)
            was_retried = True
            final_query = refined
            initial_top = float(results[0]["score"]) if results else -1.0
            retry_top = float(retry_results[0]["score"]) if retry_results else -1.0
            if retry_results and retry_top >= initial_top:
                results = retry_results

    top_confidence = float(results[0]["score"]) if results else 0.0
    answer = _generate_answer(query, results)

    return {
        "query": query,
        "final_query": final_query,
        "answer": answer,
        "results": results,
        "was_retried": was_retried,
        "weak_reason": weak_reason,
        "confidence": round(top_confidence, 4),
    }
