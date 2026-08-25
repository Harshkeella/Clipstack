"""
Cross-encoder reranking.

Fusion produces a good candidate pool cheaply; it does not produce a good
*ordering*. Dense retrieval compares two independently-computed vectors, so it
never actually reads the query and the passage together. A cross-encoder does:
one forward pass over the concatenated pair, which is far slower per item and
much better at telling "mentions RAG" from "explains why RAG fails".

That trade only works because it runs on ~40 candidates rather than the whole
corpus. This is the last stage before context construction, so precision here
is what the answer is built from.

The model is swappable via SIG_RERANK_MODEL. Loading is deferred to first use
and the instance is cached, so the API boots without paying for it.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

from ..config.settings import get_settings, tuned

log = logging.getLogger("siglum.rerank")

_model: Any = None
_failed = False


def _load() -> Any:
    """Load the cross-encoder once. Returns None if unavailable."""
    global _model, _failed
    if _model is not None or _failed:
        return _model

    name = get_settings().rerank_model
    try:
        from sentence_transformers import CrossEncoder
        log.info("loading reranker %s (first run downloads it)", name)
        _model = CrossEncoder(name, max_length=512)
    except Exception as exc:
        # A missing reranker degrades ranking; it must not take the API down.
        log.error("reranker %s unavailable, falling back to fused order: %s", name, exc)
        _failed = True
    return _model


def available() -> bool:
    return _load() is not None


def _pair_text(item: dict[str, Any]) -> str:
    """What the reranker reads for a candidate.

    Graph facts are one line ("OpenAI --DEVELOPED--> GPT-4"), which a
    cross-encoder trained on passages scores poorly. Giving it the path plus
    its evidence sentence puts it on comparable footing with a text chunk.
    """
    if item.get("kind") == "graph_fact":
        evidence = item.get("evidence") or []
        support = evidence[0].get("text", "") if evidence else ""
        return f"{item.get('path', '')}. {support}".strip()

    heading = " > ".join(item.get("heading_path") or [])
    text = item.get("text", "")
    return f"{heading}\n{text}".strip() if heading else text


def rerank(query: str, candidates: Sequence[dict[str, Any]],
           top_k: int | None = None) -> list[dict[str, Any]]:
    """Score candidates against the query and return the best.

    Falls back to the fused order if the model could not load — a worse
    ranking is recoverable, no answer is not.
    """
    if not candidates:
        return []

    top_k = top_k or tuned("retrieval.final_evidence", 10)
    model = _load()

    if model is None:
        out = list(candidates)[:top_k]
        for item in out:
            item["rerank_score"] = None
            item["reranked"] = False
        return out

    pairs = [(query, _pair_text(c)) for c in candidates]
    try:
        scores = model.predict(pairs, show_progress_bar=False)
    except Exception as exc:
        log.error("rerank failed, keeping fused order: %s", exc)
        return list(candidates)[:top_k]

    scored = list(candidates)
    for item, score in zip(scored, scores):
        item["rerank_score"] = float(score)
        item["reranked"] = True

    scored.sort(key=lambda i: i["rerank_score"], reverse=True)
    for position, item in enumerate(scored, start=1):
        item["final_rank"] = position
    return scored[:top_k]
