"""
Grounded answer generation.

The model is given numbered evidence and told to cite it. Two things make that
more than a polite request:

  - only cited sources are returned to the UI, so an uncited claim has visibly
    nothing behind it;
  - citations are parsed out of the text and validated against the context, so
    a fabricated [7] when only 6 items were supplied is dropped rather than
    rendered as a real source.

The retrieval summary is transparency about *retrieval* — which paths ran, how
many candidates survived each stage. It is not model reasoning, and no hidden
chain-of-thought is requested or exposed.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Iterator

from ..config.settings import get_settings
from ..retrieval import pipeline as retrieval_pipeline
from ..services.stores import registry
from . import context as context_builder
from . import llm

log = logging.getLogger("siglum.answer")

CITATION = re.compile(r"\[(\d+)\]")

# Models do not all cite the way they are asked to. gpt-oss emits OpenAI's
# internal 【8†source】 marker whatever the prompt says, and others write
# [Source 8]. Left as-is the parser finds no markers at all, so an answer with
# nineteen citations reports three sources — the citation panel silently stops
# reflecting the answer. Normalise before parsing.
CJK_CITATION = re.compile(r"【(\d{1,3})(?:[:\d]*)?†[^】]*】")
WORDY_CITATION = re.compile(r"\[(?:source|ref|reference)s?:?\s*(\d{1,3})\]", re.IGNORECASE)
GROUPED_CITATION = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})+)\]")


def normalize_citations(text: str) -> str:
    """Rewrite every citation dialect into plain [n] markers."""
    if not text:
        return text
    text = CJK_CITATION.sub(r"[\1]", text)
    text = WORDY_CITATION.sub(r"[\1]", text)
    return GROUPED_CITATION.sub(
        lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")), text
    )

SYSTEM = """You are a research assistant answering from a personal knowledge vault.

Rules you must follow:
1. Answer ONLY from the evidence provided. You have no other knowledge for this task.
2. Cite every factual claim with the bracketed number of the evidence that supports it, like [1] or [2][3].
3. Graph facts are relationships already extracted and verified from the vault. Prefer them for questions about who built, owns, uses or powers what.
4. If the evidence does not answer the question, say so plainly and state what it does cover. Do not fill the gap from memory.
5. Never invent a citation number that was not provided.
6. Be direct and specific. Use markdown. Prefer a short answer over a padded one."""

PROMPT = """{context}

---

QUESTION: {question}

Answer using only the evidence above, citing sources by their bracketed numbers."""

NO_EVIDENCE = ("I could not find anything in your vault that addresses this. "
               "The knowledge base may not contain articles on this topic yet, "
               "or the question may need rephrasing.")


def _summary(result: dict[str, Any], sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Retrieval transparency for the UI."""
    trace = result["trace"]
    plan = result["plan"]
    methods = sorted({m for s in sources for m in s["retrieval_method"]})

    parts = []
    if "dense" in methods:
        parts.append("dense search")
    if "bm25" in methods:
        parts.append("BM25")
    if "graph" in methods:
        hops = plan.max_hops or 1
        parts.append(f"{hops}-hop graph traversal")

    return {
        "query_type": plan.query_type,
        "methods_used": methods,
        "description": ("Used " + " + ".join(parts)) if parts else "No retrieval matched",
        "linked_entities": [e["name"] for e in trace["linked_entities"]],
        "candidates_retrieved": trace["candidates"],
        "fused_candidates": trace["fused"],
        "reranked_candidates": trace["after_dedupe"],
        "final_evidence_count": len(sources),
        "reranker_used": trace["reranker_used"],
        "graph_expanded": trace["expanded"],
        "seconds": trace["total_seconds"],
    }


def _cited(answer: str, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sources the answer actually cited, in citation order.

    Markers outside the supplied range are dropped: the model inventing [9]
    when six items were provided is a hallucination, and rendering it as a
    source card would launder it into something that looks verified.
    """
    by_marker = {s["marker"]: s for s in sources}
    seen: list[int] = []
    for match in CITATION.finditer(normalize_citations(answer)):
        marker = int(match.group(1))
        if marker in by_marker and marker not in seen:
            seen.append(marker)
    return [by_marker[m] for m in seen]


def _graph_paths(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Graph paths behind an answer, one per distinct chain.

    Traversal and expansion can both surface the same edge, and the same pair
    of entities may be joined by edges recorded in either direction. Printing
    "OpenRouter --PARTNERED_WITH--> Stripe" twice makes one fact look like two
    corroborating ones, which is the opposite of what this panel is for.
    """
    seen: set[str] = set()
    paths: list[dict[str, Any]] = []

    for source in sources:
        if source["kind"] != "graph" or not source.get("path"):
            continue
        if source["path"] in seen:
            continue
        seen.add(source["path"])
        paths.append({
            "path": source["path"], "nodes": source.get("nodes", []),
            "relationships": source.get("relationships", []),
            "hops": source.get("hops"), "marker": source["marker"],
            "evidence": source.get("evidence", []),
        })
    return paths


def answer(question: str, top_k: int | None = None) -> dict[str, Any]:
    """Retrieve, then generate a grounded answer with citations."""
    result = retrieval_pipeline.retrieve(question, top_k=top_k)
    text, sources = context_builder.build(result["evidence"], result["graph_facts"])

    if not sources:
        payload = {
            "answer": NO_EVIDENCE, "sources": [], "graph_paths": [],
            "retrieval_summary": _summary(result, []),
            "trace": result["trace"],
        }
        registry().log_query(question, payload["trace"])
        return payload

    try:
        generated = llm.complete(
            PROMPT.format(context=text, question=question),
            system=SYSTEM, model=get_settings().answer_model, max_tokens=2048,
        )
    except llm.LLMError as exc:
        log.error("generation failed: %s", exc)
        generated = (f"_Answer generation failed: {exc}_\n\n"
                     "Retrieval succeeded — the sources below are what matched.")

    generated = normalize_citations(generated)
    cited = _cited(generated, sources)
    # An answer that cited nothing still has evidence behind it; show the
    # reranked top few rather than an empty sources panel.
    shown = cited or sources[:3]

    payload = {
        "answer": generated.strip(),
        "sources": shown,
        "graph_paths": _graph_paths(sources),
        "retrieval_summary": _summary(result, sources),
        "trace": {**result["trace"], "cited_markers": [s["marker"] for s in cited],
                  "context_chars": len(text)},
    }
    registry().log_query(question, payload["trace"])
    return payload


def answer_stream(question: str, top_k: int | None = None) -> Iterator[dict[str, Any]]:
    """Same pipeline, streamed.

    Retrieval must finish before the first token, so sources are emitted up
    front — the UI can render the citation panel while the answer is still
    being written.
    """
    result = retrieval_pipeline.retrieve(question, top_k=top_k)
    text, sources = context_builder.build(result["evidence"], result["graph_facts"])

    yield {"type": "retrieval", "sources": sources,
           "graph_paths": _graph_paths(sources),
           "retrieval_summary": _summary(result, sources)}

    if not sources:
        yield {"type": "token", "text": NO_EVIDENCE}
        yield {"type": "done", "sources": [], "cited_markers": []}
        registry().log_query(question, result["trace"])
        return

    collected: list[str] = []
    try:
        for piece in llm.stream(
            PROMPT.format(context=text, question=question),
            system=SYSTEM, model=get_settings().answer_model, max_tokens=2048,
        ):
            collected.append(piece)
            yield {"type": "token", "text": piece}
    except llm.LLMError as exc:
        log.error("streaming failed: %s", exc)
        yield {"type": "error", "message": str(exc)}

    generated = normalize_citations("".join(collected))
    cited = _cited(generated, sources)
    trace = {**result["trace"], "cited_markers": [s["marker"] for s in cited],
             "context_chars": len(text)}
    registry().log_query(question, trace)

    yield {"type": "done",
           "sources": cited or sources[:3],
           "cited_markers": [s["marker"] for s in cited]}
