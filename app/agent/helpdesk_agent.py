"""Help-desk RAG agent workflow with retrieval quality checks, single-retry query rewriting, and grounded answering."""

from __future__ import annotations

import importlib
import inspect
import logging
import math
import os
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 5
DEFAULT_SIMILARITY_THRESHOLD = 0.5
DEFAULT_DISTANCE_THRESHOLD = 0.5
DEFAULT_KEYWORD_OVERLAP_THRESHOLD = 0.3
MAX_RETRIES = 1
MAX_QUERY_LENGTH = 2000
MAX_CONTEXT_DOCS = 3

NO_ANSWER_FALLBACK = (
    "I couldn't find reliable information about this in our help-desk knowledge base. "
    "Please contact customer support for further assistance."
)

INVALID_INPUT_MESSAGE = (
    "Please provide a valid help-desk question so I can look it up for you."
)

_DISTANCE_METRICS = frozenset(
    {
        "distance",
        "euclid",
        "euclidean",
        "l2",
        "manhattan",
        "l1",
        "cosine_distance",
    }
)

_SIMILARITY_METRICS = frozenset(
    {
        "similarity",
        "cosine",
        "cosine_similarity",
        "dot",
        "ip",
        "inner_product",
    }
)

_STOP_WORDS = frozenset(
    {
        "a",
        "about",
        "actually",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "basically",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "for",
        "from",
        "get",
        "got",
        "had",
        "has",
        "have",
        "hello",
        "help",
        "hey",
        "hi",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "know",
        "like",
        "me",
        "my",
        "need",
        "of",
        "on",
        "or",
        "our",
        "please",
        "possible",
        "should",
        "so",
        "some",
        "tell",
        "thank",
        "thanks",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "to",
        "um",
        "understand",
        "us",
        "want",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "wondering",
        "would",
        "you",
        "your",
    }
)

_CONVERSATIONAL_PREFIXES = (
    r"^(?:hi|hello|hey)(?:\s+there)?[,!\s]*",
    r"^(?:could\s+you\s+(?:please\s+)?)?(?:tell\s+me|let\s+me\s+know|explain|help\s+me(?:\s+understand)?)\s+",
    r"^(?:can\s+you\s+(?:please\s+)?)?(?:tell\s+me|let\s+me\s+know|explain|help\s+me(?:\s+understand)?)\s+",
    r"^i\s+(?:was\s+wondering|would\s+like\s+to\s+know|want\s+to\s+know|need\s+to\s+know)\s+",
    r"^please\s+",
)


@dataclass(frozen=True)
class AgentSettings:
    """Resolved runtime thresholds and score metric settings."""

    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD
    score_type: str = "auto"
    top_k: int = DEFAULT_TOP_K


def _safe_load_dotenv() -> None:
    """Load environment variables from .env if python-dotenv is installed."""
    dotenv_mod = _safe_import("dotenv")
    if dotenv_mod is not None and callable(getattr(dotenv_mod, "load_dotenv", None)):
        try:
            dotenv_mod.load_dotenv()
        except Exception as exc:
            logger.debug("Ignoring dotenv load failure: %s", exc)


def _safe_import(module_name: str) -> Any | None:
    """Import an optional project module without failing if absent."""
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def _read_attr(source: Any, names: Iterable[str]) -> Any:
    """Read the first non-None attribute from a module or its settings object."""
    if source is None:
        return None
    candidates = [source]
    settings_obj = getattr(source, "settings", None)
    if settings_obj is not None:
        candidates.append(settings_obj)

    for obj in candidates:
        for name in names:
            val = getattr(obj, name, None)
            if val is not None:
                return val
    return None


def _parse_float(value: Any) -> float | None:
    """Convert numeric values (excluding bool) to finite float, or return None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, str):
        try:
            num = float(value.strip())
            return num if math.isfinite(num) else None
        except ValueError:
            return None
    return None


def _normalize_score_type(raw_metric: Any) -> str:
    """Map metric/score-type hints to 'similarity', 'distance', or 'auto'."""
    if not isinstance(raw_metric, str):
        return "auto"
    cleaned = raw_metric.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in _DISTANCE_METRICS or "distance" in cleaned:
        return "distance"
    if cleaned in _SIMILARITY_METRICS or "similarity" in cleaned:
        return "similarity"
    return "auto"


def _load_agent_settings(
    retriever_module: Any | None = None,
    score_threshold: float | None = None,
    score_type: str = "auto",
    top_k: int = DEFAULT_TOP_K,
) -> AgentSettings:
    """Resolve thresholds and score semantics from overrides, config, or retriever."""
    config_module = _safe_import("app.config")
    if retriever_module is None:
        retriever_module = _safe_import("app.retriever.qdrant_retriever")

    resolved_type = _normalize_score_type(score_type)
    if resolved_type == "auto":
        for source in (retriever_module, config_module):
            hint = _read_attr(
                source,
                ("SCORE_TYPE", "QDRANT_DISTANCE", "DISTANCE_METRIC", "SIMILARITY_METRIC"),
            )
            inferred = _normalize_score_type(hint)
            if inferred != "auto":
                resolved_type = inferred
                break

    sim_threshold = DEFAULT_SIMILARITY_THRESHOLD
    dist_threshold = DEFAULT_DISTANCE_THRESHOLD

    for source in (config_module, retriever_module):
        cfg_sim = _parse_float(
            _read_attr(
                source,
                ("SIMILARITY_THRESHOLD", "RELEVANCE_THRESHOLD", "RETRIEVAL_SCORE_THRESHOLD", "SCORE_THRESHOLD"),
            )
        )
        if cfg_sim is not None:
            sim_threshold = cfg_sim
            break

    for source in (config_module, retriever_module):
        cfg_dist = _parse_float(
            _read_attr(
                source,
                ("DISTANCE_THRESHOLD", "MAX_DISTANCE", "RETRIEVAL_DISTANCE_THRESHOLD"),
            )
        )
        if cfg_dist is not None:
            dist_threshold = cfg_dist
            break

    override_threshold = _parse_float(score_threshold)
    if override_threshold is not None:
        if resolved_type == "distance":
            dist_threshold = override_threshold
        else:
            sim_threshold = override_threshold

    resolved_top_k = top_k if isinstance(top_k, int) and not isinstance(top_k, bool) and top_k > 0 else DEFAULT_TOP_K
    return AgentSettings(
        similarity_threshold=sim_threshold,
        distance_threshold=dist_threshold,
        score_type=resolved_type,
        top_k=resolved_top_k,
    )


def validate_query(query: Any) -> tuple[bool, str, str | None]:
    """Validate and sanitize a customer query without raising exceptions.

    Returns:
        (is_valid, sanitized_query, error_message)
    """
    if not isinstance(query, str):
        return False, "", INVALID_INPUT_MESSAGE

    # Strip control characters while keeping normal spaces/newlines collapsed cleanly.
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", query)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned:
        return False, "", INVALID_INPUT_MESSAGE

    if len(cleaned) > MAX_QUERY_LENGTH:
        return False, "", f"Query is too long (maximum {MAX_QUERY_LENGTH} characters)."

    # Require at least 2 alphanumeric characters so punctuation-only inputs are rejected.
    alnum_chars = re.findall(r"[A-Za-z0-9]", cleaned)
    if len(alnum_chars) < 2:
        return False, "", INVALID_INPUT_MESSAGE

    return True, cleaned, None


def _resolve_retriever(retriever: Any | None) -> tuple[Any | None, Any | None, str | None]:
    """Resolve a callable or object retriever and return (target, module, error)."""
    if retriever is not None:
        return retriever, None, None

    module = _safe_import("app.retriever.qdrant_retriever")
    if module is None:
        return None, None, "Retriever module 'app.retriever.qdrant_retriever' is not available."

    for fn_name in ("retrieve", "retrieve_documents", "search", "search_documents", "query", "get_relevant_documents"):
        fn = getattr(module, fn_name, None)
        if callable(fn):
            return fn, module, None

    retriever_cls = getattr(module, "QdrantRetriever", None)
    if isinstance(retriever_cls, type):
        try:
            instance = retriever_cls()
            return instance, module, None
        except Exception as exc:
            return None, module, f"Failed to initialize QdrantRetriever: {exc}"

    return None, module, "No supported retrieval function found in 'app.retriever.qdrant_retriever'."


def _invoke_retriever(target: Any, query: str, top_k: int) -> Any:
    """Invoke a function or object retriever matching its parameter signature."""
    fn = target
    if not callable(target):
        for method_name in ("retrieve", "retrieve_documents", "search", "search_documents", "query", "get_relevant_documents"):
            candidate = getattr(target, method_name, None)
            if callable(candidate):
                fn = candidate
                break

    if not callable(fn):
        raise TypeError("Provided retriever is not callable and has no supported search method.")

    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        if "top_k" in params:
            return fn(query, top_k=top_k)
        if "limit" in params:
            return fn(query, limit=top_k)
        if "k" in params:
            return fn(query, k=top_k)
        return fn(query)
    except (ValueError, TypeError):
        return fn(query)


def _extract_raw_items(raw_results: Any) -> list[Any]:
    """Extract a flat list of candidate items from common retriever return shapes."""
    if raw_results is None:
        return []
    if isinstance(raw_results, dict):
        for key in ("results", "documents", "docs", "hits", "matches", "items", "points"):
            nested = raw_results.get(key)
            if isinstance(nested, list):
                return nested
        return [raw_results]
    if isinstance(raw_results, (list, tuple)):
        return list(raw_results)
    return []


def _normalize_document(item: Any, default_score_type: str = "auto") -> dict[str, Any] | None:
    """Normalize a retrieved item (dict, tuple, or object) into text, metadata, and score."""
    if item is None:
        return None

    text: Any = ""
    metadata: dict[str, Any] = {}
    score: float | None = None
    inferred_type = default_score_type

    if isinstance(item, tuple) and len(item) == 2:
        doc_part, score_part = item
        normalized = _normalize_document(doc_part, default_score_type=default_score_type)
        if normalized is None:
            return None
        parsed_score = _parse_float(score_part)
        if parsed_score is not None:
            normalized["score"] = parsed_score
        return normalized

    if isinstance(item, str):
        text = item
    elif isinstance(item, dict):
        payload = item.get("payload") if isinstance(item.get("payload"), dict) else {}
        text = (
            item.get("text")
            or item.get("content")
            or item.get("page_content")
            or item.get("document")
            or item.get("body")
            or item.get("note")
            or payload.get("text")
            or payload.get("content")
            or payload.get("page_content")
            or payload.get("document")
            or payload.get("body")
            or payload.get("note")
            or ""
        )

        raw_meta = item.get("metadata")
        if isinstance(raw_meta, dict):
            metadata = dict(raw_meta)
        elif payload:
            metadata = {
                k: v
                for k, v in payload.items()
                if k not in {"text", "content", "page_content", "document", "body", "note"}
            }
        else:
            metadata = {
                k: v
                for k, v in item.items()
                if k not in {
                    "text",
                    "content",
                    "page_content",
                    "document",
                    "body",
                    "note",
                    "score",
                    "similarity",
                    "distance",
                    "score_type",
                    "metric",
                    "distance_metric",
                    "payload",
                    "metadata",
                }
            }

        metric_hint = (
            item.get("score_type")
            or item.get("metric")
            or item.get("distance_metric")
            or metadata.get("score_type")
            or metadata.get("metric")
            or metadata.get("distance_metric")
        )
        hint_type = _normalize_score_type(metric_hint)
        if hint_type != "auto":
            inferred_type = hint_type

        if "distance" in item and item.get("distance") is not None:
            score = _parse_float(item.get("distance"))
            if inferred_type == "auto":
                inferred_type = "distance"
        elif "similarity" in item and item.get("similarity") is not None:
            score = _parse_float(item.get("similarity"))
            if inferred_type == "auto":
                inferred_type = "similarity"
        elif "score" in item:
            score = _parse_float(item.get("score"))
    else:
        payload = getattr(item, "payload", None)
        payload_dict = dict(payload) if isinstance(payload, dict) else {}
        text = (
            getattr(item, "text", None)
            or getattr(item, "content", None)
            or getattr(item, "page_content", None)
            or payload_dict.get("text")
            or payload_dict.get("content")
            or payload_dict.get("page_content")
            or payload_dict.get("document")
            or ""
        )
        raw_meta = getattr(item, "metadata", None)
        if isinstance(raw_meta, dict):
            metadata = dict(raw_meta)
        elif payload_dict:
            metadata = {
                k: v
                for k, v in payload_dict.items()
                if k not in {"text", "content", "page_content", "document"}
            }

        metric_hint = (
            getattr(item, "score_type", None)
            or getattr(item, "metric", None)
            or metadata.get("score_type")
            or metadata.get("metric")
        )
        hint_type = _normalize_score_type(metric_hint)
        if hint_type != "auto":
            inferred_type = hint_type

        raw_distance = getattr(item, "distance", None)
        if raw_distance is not None:
            score = _parse_float(raw_distance)
            if inferred_type == "auto":
                inferred_type = "distance"
        else:
            score = _parse_float(getattr(item, "score", None))
            if score is None:
                score = _parse_float(getattr(item, "similarity", None))

    clean_text = text.strip() if isinstance(text, str) else ""
    return {
        "text": clean_text,
        "metadata": metadata,
        "score": score,
        "score_type": inferred_type if inferred_type != "auto" else "similarity",
    }


def retrieve_helpdesk_notes(
    query: str,
    retriever: Any | None = None,
    top_k: int = DEFAULT_TOP_K,
    score_type: str = "auto",
) -> dict[str, Any]:
    """Retrieve and normalize help-desk documents using Member 1's retriever safely."""
    target, module, resolve_error = _resolve_retriever(retriever)
    if target is None:
        return {
            "documents": [],
            "error": resolve_error,
            "score_type": score_type,
            "retriever_available": False,
        }

    settings = _load_agent_settings(
        retriever_module=module or target,
        score_type=score_type,
        top_k=top_k,
    )

    try:
        raw_results = _invoke_retriever(target, query, settings.top_k)
    except Exception as exc:
        logger.warning("Retriever call failed: %s", exc)
        return {
            "documents": [],
            "error": f"Retriever error: {exc}",
            "score_type": settings.score_type,
            "retriever_available": True,
        }

    raw_items = _extract_raw_items(raw_results)
    normalized: list[dict[str, Any]] = []
    for item in raw_items:
        doc = _normalize_document(item, default_score_type=settings.score_type)
        if doc is not None:
            normalized.append(doc)

    return {
        "documents": normalized,
        "error": None,
        "score_type": settings.score_type,
        "retriever_available": True,
    }


def _tokenize_keywords(text: str) -> list[str]:
    """Extract meaningful lowercase alphanumeric keywords excluding stop words."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [tok for tok in tokens if len(tok) >= 2 and tok not in _STOP_WORDS]


def _keyword_overlap_score(query: str, text: str) -> float:
    """Compute fraction of unique query keywords appearing in document text."""
    q_tokens = set(_tokenize_keywords(query))
    if not q_tokens:
        q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
    if not q_tokens:
        return 0.0
    doc_tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    return len(q_tokens & doc_tokens) / len(q_tokens)


def evaluate_retrieval_quality(
    documents: list[dict[str, Any]] | None,
    query: str = "",
    score_threshold: float | None = None,
    score_type: str = "auto",
) -> dict[str, Any]:
    """Evaluate whether retrieved documents contain sufficient relevant evidence.

    Handles both similarity scores (higher is better) and distance scores
    (lower is better), filters out documents with missing/empty text, and falls
    back to keyword overlap when numeric scores are missing.
    """
    if not isinstance(documents, list) or not documents:
        return {
            "is_sufficient": False,
            "reason": "No documents retrieved.",
            "usable_documents": [],
            "best_score": None,
            "score_type": score_type if score_type != "auto" else "similarity",
        }

    settings = _load_agent_settings(score_threshold=score_threshold, score_type=score_type)
    normalized_input = [
        _normalize_document(doc, default_score_type=settings.score_type)
        for doc in documents
    ]
    usable = [
        doc
        for doc in normalized_input
        if doc is not None and isinstance(doc.get("text"), str) and doc["text"].strip()
    ]

    if not usable:
        return {
            "is_sufficient": False,
            "reason": "Retrieved documents contained no usable text.",
            "usable_documents": [],
            "best_score": None,
            "score_type": settings.score_type if settings.score_type != "auto" else "similarity",
        }

    effective_type = settings.score_type
    if effective_type == "auto":
        doc_types = {doc.get("score_type") for doc in usable if doc.get("score_type") in {"similarity", "distance"}}
        effective_type = "distance" if doc_types == {"distance"} else "similarity"

    override_threshold = _parse_float(score_threshold)
    scored_docs = [doc for doc in usable if _parse_float(doc.get("score")) is not None]

    if scored_docs:
        if effective_type == "distance":
            valid_scored = [doc for doc in scored_docs if float(doc["score"]) >= 0.0]
            if not valid_scored:
                return {
                    "is_sufficient": False,
                    "reason": "All distance scores were invalid (negative).",
                    "usable_documents": [],
                    "best_score": None,
                    "score_type": "distance",
                }
            sorted_docs = sorted(valid_scored, key=lambda d: float(d["score"]))
            best_score = float(sorted_docs[0]["score"])
            threshold = override_threshold if override_threshold is not None else settings.distance_threshold
            passing = [doc for doc in sorted_docs if float(doc["score"]) <= threshold]
            is_sufficient = best_score <= threshold
            return {
                "is_sufficient": is_sufficient,
                "reason": (
                    f"Best distance {best_score:.3f} <= threshold {threshold:.3f}."
                    if is_sufficient
                    else f"Best distance {best_score:.3f} > threshold {threshold:.3f}."
                ),
                "usable_documents": passing if is_sufficient else sorted_docs,
                "best_score": best_score,
                "score_type": "distance",
            }

        sorted_docs = sorted(scored_docs, key=lambda d: float(d["score"]), reverse=True)
        best_score = float(sorted_docs[0]["score"])
        threshold = override_threshold if override_threshold is not None else settings.similarity_threshold
        passing = [doc for doc in sorted_docs if float(doc["score"]) >= threshold]
        is_sufficient = best_score >= threshold
        return {
            "is_sufficient": is_sufficient,
            "reason": (
                f"Best similarity {best_score:.3f} >= threshold {threshold:.3f}."
                if is_sufficient
                else f"Best similarity {best_score:.3f} < threshold {threshold:.3f}."
            ),
            "usable_documents": passing if is_sufficient else sorted_docs,
            "best_score": best_score,
            "score_type": "similarity",
        }

    # Scores are missing across all usable documents: evaluate lexical keyword relevance.
    if not query or not query.strip():
        return {
            "is_sufficient": False,
            "reason": "Relevance scores are missing and query is empty.",
            "usable_documents": usable,
            "best_score": None,
            "score_type": effective_type,
        }

    ranked_by_overlap = sorted(
        usable,
        key=lambda doc: _keyword_overlap_score(query, doc["text"]),
        reverse=True,
    )
    best_overlap = _keyword_overlap_score(query, ranked_by_overlap[0]["text"])
    passing_overlap = [
        doc
        for doc in ranked_by_overlap
        if _keyword_overlap_score(query, doc["text"]) >= DEFAULT_KEYWORD_OVERLAP_THRESHOLD
    ]
    is_sufficient = best_overlap >= DEFAULT_KEYWORD_OVERLAP_THRESHOLD

    return {
        "is_sufficient": is_sufficient,
        "reason": (
            f"Scores missing; keyword overlap {best_overlap:.2f} >= {DEFAULT_KEYWORD_OVERLAP_THRESHOLD:.2f}."
            if is_sufficient
            else f"Scores missing; keyword overlap {best_overlap:.2f} < {DEFAULT_KEYWORD_OVERLAP_THRESHOLD:.2f}."
        ),
        "usable_documents": passing_overlap if is_sufficient else ranked_by_overlap,
        "best_score": None,
        "score_type": effective_type,
    }


def _read_nonempty_str(source: Any, names: Iterable[str]) -> str:
    """Read the first non-empty string attribute from a module or its settings object."""
    val = _read_attr(source, names)
    if isinstance(val, str):
        return val.strip()
    return ""


def _call_configured_llm(prompt: str, system_prompt: str) -> str | None:
    """Invoke an already-configured LLM provider (OpenAI or Google GenAI) if keys exist."""
    _safe_load_dotenv()
    config_module = _safe_import("app.config")

    generic_key = _read_nonempty_str(config_module, ("LLM_API_KEY", "llm_api_key")) or os.getenv("LLM_API_KEY", "").strip()
    generic_model = _read_nonempty_str(config_module, ("LLM_MODEL", "llm_model")) or os.getenv("LLM_MODEL", "").strip()

    openai_key = _read_nonempty_str(config_module, ("OPENAI_API_KEY", "openai_api_key")) or os.getenv("OPENAI_API_KEY", "").strip()
    gemini_key = (
        _read_nonempty_str(config_module, ("GEMINI_API_KEY", "GOOGLE_API_KEY", "gemini_api_key", "google_api_key"))
        or os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
    )

    if generic_key and not openai_key and not gemini_key:
        if generic_model.lower().startswith("gemini") or generic_key.startswith("AIza"):
            gemini_key = generic_key
        else:
            openai_key = generic_key

    if openai_key:
        openai_mod = _safe_import("openai")
        if openai_mod is not None and hasattr(openai_mod, "OpenAI"):
            model = (
                _read_nonempty_str(config_module, ("OPENAI_MODEL", "openai_model"))
                or generic_model
                or os.getenv("OPENAI_MODEL", "").strip()
                or "gpt-4o-mini"
            )
            try:
                client = openai_mod.OpenAI(api_key=openai_key)
                response = client.chat.completions.create(
                    model=model,
                    temperature=0,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                )
                content = response.choices[0].message.content if response and response.choices else None
                if isinstance(content, str) and content.strip():
                    return content.strip()
            except Exception as exc:
                logger.warning("OpenAI call failed: %s", exc)

    if gemini_key:
        genai_mod = _safe_import("google.genai")
        if genai_mod is not None and hasattr(genai_mod, "Client"):
            model = (
                _read_nonempty_str(config_module, ("GEMINI_MODEL", "gemini_model"))
                or generic_model
                or os.getenv("GEMINI_MODEL", "").strip()
                or "gemini-2.5-flash"
            )
            try:
                client = genai_mod.Client(api_key=gemini_key)
                response = client.models.generate_content(
                    model=model,
                    contents=f"{system_prompt}\n\n{prompt}",
                )
                text = getattr(response, "text", None)
                if isinstance(text, str) and text.strip():
                    return text.strip()
            except Exception as exc:
                logger.warning("Gemini call failed: %s", exc)

    return None


def _invoke_llm(
    prompt: str,
    system_prompt: str,
    llm_fn: Callable[[str], str] | None = None,
) -> str | None:
    """Invoke an injected LLM callable/client or fall back to configured providers."""
    if llm_fn is not None:
        try:
            sig = inspect.signature(llm_fn)
            if "system_prompt" in sig.parameters:
                result = llm_fn(prompt, system_prompt=system_prompt)
            else:
                result = llm_fn(f"{system_prompt}\n\n{prompt}")
            if isinstance(result, str) and result.strip():
                return result.strip()
            return None
        except Exception as exc:
            logger.warning("Injected llm_fn failed: %s", exc)
            return None

    return _call_configured_llm(prompt, system_prompt)


def rewrite_query(original_query: str, llm_fn: Callable[[str], str] | None = None) -> str:
    """Rewrite a customer question into a concise, keyword-rich search query."""
    is_valid, cleaned, _ = validate_query(original_query)
    if not is_valid:
        return ""

    system_prompt = (
        "You rewrite customer help-desk questions into short, clear knowledge-base search queries. "
        "Preserve the exact intent, remove conversational filler, and keep important keywords. "
        "Return only the rewritten search query text, with no quotes or explanation."
    )
    llm_rewrite = _invoke_llm(f"Original question: {cleaned}", system_prompt, llm_fn=llm_fn)
    if llm_rewrite:
        candidate = re.sub(r'^[\'"`]+|[\'"`]+$', "", llm_rewrite).strip()
        candidate = re.sub(r"\s+", " ", candidate)
        ok, valid_candidate, _ = validate_query(candidate)
        if ok:
            return valid_candidate

    # Deterministic fallback: strip conversational prefixes and stop words while preserving order.
    stripped = cleaned
    for pattern in _CONVERSATIONAL_PREFIXES:
        stripped = re.sub(pattern, "", stripped, flags=re.IGNORECASE).strip()

    keywords = _tokenize_keywords(stripped)
    seen: set[str] = set()
    unique_keywords: list[str] = []
    for kw in keywords:
        if kw not in seen:
            seen.add(kw)
            unique_keywords.append(kw)

    if unique_keywords:
        return " ".join(unique_keywords)

    fallback = re.sub(r"[^\w\s-]", " ", cleaned)
    fallback = re.sub(r"\s+", " ", fallback).strip()
    return fallback or cleaned


def _format_context(documents: list[dict[str, Any]]) -> str:
    """Format validated retrieved documents into labeled context snippets."""
    blocks: list[str] = []
    for idx, doc in enumerate(documents[:MAX_CONTEXT_DOCS], start=1):
        text = doc["text"].strip()
        metadata = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
        source_label = metadata.get("title") or metadata.get("source") or metadata.get("category")
        header = f"[Note {idx}]" if not source_label else f"[Note {idx} - {source_label}]"
        blocks.append(f"{header}\n{text}")
    return "\n\n".join(blocks)


def _synthesize_extractive_answer(query: str, documents: list[dict[str, Any]]) -> str:
    """Produce a clear, strictly grounded answer directly from retrieved snippets."""
    passages: list[str] = []
    seen_snippets: set[str] = set()

    for doc in documents[:MAX_CONTEXT_DOCS]:
        raw_text = doc["text"].strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw_text) if s.strip()]
        if not sentences:
            continue

        scored_sentences = sorted(
            enumerate(sentences),
            key=lambda pair: (_keyword_overlap_score(query, pair[1]), -pair[0]),
            reverse=True,
        )
        # Keep top relevant sentences in their original order to preserve readability.
        chosen_indices = sorted(idx for idx, _ in scored_sentences[:3])
        selected = " ".join(sentences[idx] for idx in chosen_indices).strip()
        if selected and selected not in seen_snippets:
            seen_snippets.add(selected)
            passages.append(selected)

    if not passages:
        return NO_ANSWER_FALLBACK

    if len(passages) == 1:
        return passages[0]
    return "\n".join(f"- {p}" for p in passages)


def generate_grounded_answer(
    query: str,
    documents: list[dict[str, Any]] | None,
    llm_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Generate an answer grounded strictly in the provided retrieved documents."""
    is_valid, cleaned_query, _ = validate_query(query)
    if not is_valid or not isinstance(documents, list) or not documents:
        return {"answer": NO_ANSWER_FALLBACK, "grounded": False, "used_fallback": True}

    usable_docs = [
        doc
        for doc in documents
        if isinstance(doc, dict) and isinstance(doc.get("text"), str) and doc["text"].strip()
    ]
    if not usable_docs:
        return {"answer": NO_ANSWER_FALLBACK, "grounded": False, "used_fallback": True}

    context_block = _format_context(usable_docs)
    if not context_block.strip():
        return {"answer": NO_ANSWER_FALLBACK, "grounded": False, "used_fallback": True}

    system_prompt = (
        "You are a customer support help-desk assistant. "
        "Answer the customer's question using ONLY the provided help-desk notes. "
        "Do not invent policies, prices, procedures, timelines, or contact details. "
        f"If the provided notes do not contain enough information to answer reliably, respond ONLY with:\n{NO_ANSWER_FALLBACK}"
    )
    user_prompt = f"Help-desk notes:\n{context_block}\n\nCustomer question: {cleaned_query}"

    llm_answer = _invoke_llm(user_prompt, system_prompt, llm_fn=llm_fn)
    if llm_answer is not None:
        normalized_fallback = NO_ANSWER_FALLBACK.lower()
        if (
            normalized_fallback in llm_answer.lower()
            or "couldn't find reliable information" in llm_answer.lower()
            or "could not find reliable information" in llm_answer.lower()
        ):
            return {"answer": NO_ANSWER_FALLBACK, "grounded": False, "used_fallback": True}
        return {"answer": llm_answer, "grounded": True, "used_fallback": False}

    extractive = _synthesize_extractive_answer(cleaned_query, usable_docs)
    if extractive == NO_ANSWER_FALLBACK:
        return {"answer": NO_ANSWER_FALLBACK, "grounded": False, "used_fallback": True}
    return {"answer": extractive, "grounded": True, "used_fallback": False}


def answer_customer_question(
    query: str,
    retriever: Any | None = None,
    llm_fn: Callable[[str], str] | None = None,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float | None = None,
    score_type: str = "auto",
) -> dict[str, Any]:
    """Run the full help-desk RAG workflow for a customer question.

    Steps:
        1. Validate and sanitize the input query.
        2. Run initial retrieval against Member 1's Qdrant retriever.
        3. Evaluate retrieval quality (handling similarity vs distance and missing scores).
        4. If initial retrieval is weak, rewrite the query and retry at most ONCE.
        5. Generate a grounded answer from sufficient evidence, or return a safe fallback.
    """
    is_valid, cleaned_query, validation_error = validate_query(query)
    if not is_valid:
        return {
            "answer": validation_error or INVALID_INPUT_MESSAGE,
            "status": "invalid_input",
            "query": "",
            "rewritten_query": None,
            "retried": False,
            "retrieval_attempts": 0,
            "grounded": False,
            "sources": [],
            "error": validation_error,
        }

    # Step 1: Initial retrieval
    attempt_1 = retrieve_helpdesk_notes(
        cleaned_query,
        retriever=retriever,
        top_k=top_k,
        score_type=score_type,
    )
    eval_1 = evaluate_retrieval_quality(
        attempt_1["documents"],
        query=cleaned_query,
        score_threshold=score_threshold,
        score_type=attempt_1.get("score_type", score_type),
    )

    if eval_1["is_sufficient"]:
        gen = generate_grounded_answer(cleaned_query, eval_1["usable_documents"], llm_fn=llm_fn)
        return {
            "answer": gen["answer"],
            "status": "answered" if gen["grounded"] else "no_answer",
            "query": cleaned_query,
            "rewritten_query": None,
            "retried": False,
            "retrieval_attempts": 1,
            "grounded": gen["grounded"],
            "sources": eval_1["usable_documents"] if gen["grounded"] else [],
            "error": None,
        }

    if not attempt_1.get("retriever_available", True):
        return {
            "answer": NO_ANSWER_FALLBACK,
            "status": "no_answer",
            "query": cleaned_query,
            "rewritten_query": None,
            "retried": False,
            "retrieval_attempts": 0,
            "grounded": False,
            "sources": [],
            "error": attempt_1.get("error"),
        }

    # Step 2: Query rewriting and single bounded retry (MAX_RETRIES = 1)
    rewritten_query = rewrite_query(cleaned_query, llm_fn=llm_fn)
    if not rewritten_query:
        return {
            "answer": NO_ANSWER_FALLBACK,
            "status": "no_answer",
            "query": cleaned_query,
            "rewritten_query": None,
            "retried": False,
            "retrieval_attempts": 1,
            "grounded": False,
            "sources": [],
            "error": attempt_1.get("error"),
        }

    attempt_2 = retrieve_helpdesk_notes(
        rewritten_query,
        retriever=retriever,
        top_k=top_k,
        score_type=score_type,
    )
    eval_2 = evaluate_retrieval_quality(
        attempt_2["documents"],
        query=rewritten_query,
        score_threshold=score_threshold,
        score_type=attempt_2.get("score_type", score_type),
    )

    if eval_2["is_sufficient"]:
        gen = generate_grounded_answer(cleaned_query, eval_2["usable_documents"], llm_fn=llm_fn)
        return {
            "answer": gen["answer"],
            "status": "answered" if gen["grounded"] else "no_answer",
            "query": cleaned_query,
            "rewritten_query": rewritten_query,
            "retried": True,
            "retrieval_attempts": 2,
            "grounded": gen["grounded"],
            "sources": eval_2["usable_documents"] if gen["grounded"] else [],
            "error": None,
        }

    # Step 3: Safe abstention when neither initial retrieval nor retry succeeds
    final_error = attempt_2.get("error") or attempt_1.get("error")
    return {
        "answer": NO_ANSWER_FALLBACK,
        "status": "no_answer",
        "query": cleaned_query,
        "rewritten_query": rewritten_query,
        "retried": True,
        "retrieval_attempts": 2,
        "grounded": False,
        "sources": [],
        "error": final_error,
    }
