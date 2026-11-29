"""Evaluator-compatible agent entrypoint delegating to app.agent."""

from __future__ import annotations

from typing import Any

from agent.tools import qdrant_search, qdrant_upsert
from app.agent import answer_customer_question


class MyAgent:
    """Compatibility wrapper exposing `run(notes, text)` for hidevs-eval."""

    def run(self, notes: str = "", text: str = "") -> dict[str, Any]:
        """Execute upsert (if notes provided), retrieval, and grounded answering."""
        trajectory: list[dict[str, str]] = []
        try:
            if not isinstance(text, str) or not text.strip():
                return {
                    "status": "error",
                    "answer": "",
                    "source": "none",
                    "trajectory": trajectory,
                }

            if isinstance(notes, str) and notes.strip():
                upsert_res = qdrant_upsert(notes)
                if upsert_res.get("status") == "ok":
                    trajectory.append({"name": "qdrant.upsert"})

            def _tracked_retriever(query: str, top_k: int = 5) -> list[dict[str, Any]]:
                trajectory.append({"name": "qdrant.search"})
                return qdrant_search(query, top_k=top_k)

            result = answer_customer_question(
                text,
                retriever=_tracked_retriever,
                score_threshold=0.35,
            )
            sources = []
            for s in result.get("sources") or []:
                if isinstance(s, dict):
                    note_id = (s.get("metadata") or {}).get("note_id")
                    if note_id and note_id not in sources:
                        sources.append(note_id)
            status = "error" if result.get("status") == "invalid_input" else "ok"
            return {
                "status": status,
                "answer": result.get("answer", ""),
                "source": sources[0] if sources else "none",
                "trajectory": trajectory,
            }
        except Exception:
            return {
                "status": "error",
                "answer": "",
                "source": "none",
                "trajectory": trajectory,
            }
