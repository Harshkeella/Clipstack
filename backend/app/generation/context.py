"""
Context construction.

Concatenating the top chunks throws away the two things the answer needs most:
which source said what, and which statements are graph facts versus prose.

So the context is built in two labelled blocks. Graph facts go first — they
are short, high-precision, and set up the entities the prose then elaborates
on. Every item is numbered, and that number is the citation handle the model
is told to use, which is what makes the returned `sources` list verifiable
rather than decorative.

The budget is enforced by dropping whole items from the bottom, never by
truncating one mid-sentence: half a quote is worse than no quote, because it
can invert the claim it was supporting.
"""

from __future__ import annotations

from typing import Any

from ..config.settings import tuned


def build(evidence: list[dict[str, Any]], graph_facts: list[dict[str, Any]],
          max_chars: int | None = None) -> tuple[str, list[dict[str, Any]]]:
    """Build the context block and the ordered source list it cites.

    Returns (context_text, sources). `sources[i]` corresponds to citation
    marker [i+1] in the context, so mapping an answer's citations back to
    documents is an index lookup rather than a guess.
    """
    max_chars = max_chars or tuned("generation.max_context_chars", 12000)
    sources: list[dict[str, Any]] = []
    lines: list[str] = []
    used = 0

    # -- graph facts ------------------------------------------------------
    if graph_facts:
        lines.append("[GRAPH FACTS]")
        lines.append("Relationships extracted from your vault, with the source "
                     "sentence that established each one.")
        for fact in graph_facts:
            marker = len(sources) + 1
            evidence_entries = fact.get("evidence") or []
            support = evidence_entries[0].get("text", "") if evidence_entries else ""

            block = f"[{marker}] {fact.get('path', fact.get('text', ''))}"
            if support:
                block += f'\n     evidence: "{support}"'
            if evidence_entries:
                first = evidence_entries[0]
                block += f"\n     from: {first.get('document_title', 'unknown')}"
                if len(evidence_entries) > 1:
                    block += f" (+{len(evidence_entries) - 1} more source"
                    block += "s)" if len(evidence_entries) > 2 else ")"

            if used + len(block) > max_chars:
                break
            lines.append(block)
            used += len(block)
            sources.append(_source_record(fact, marker, kind="graph"))
        lines.append("")

    # -- textual evidence -------------------------------------------------
    if evidence:
        lines.append("[TEXTUAL EVIDENCE]")
        for item in evidence:
            marker = len(sources) + 1
            heading = " > ".join(item.get("heading_path") or [])
            header = f"[{marker}] {item.get('title', 'Untitled')}"
            if heading:
                header += f" — {heading}"

            text = (item.get("text") or "").strip()
            block = f"{header}\n{text}"

            if used + len(block) > max_chars:
                break
            lines.append(block)
            lines.append("")
            used += len(block)
            sources.append(_source_record(item, marker, kind="text"))

    return "\n".join(lines).strip(), sources


def _source_record(item: dict[str, Any], marker: int, kind: str) -> dict[str, Any]:
    """The citation record returned to the UI for one context item."""
    methods = item.get("retrieval_sources") or ([item["method"]]
                                                if item.get("method") else [])
    record: dict[str, Any] = {
        "marker": marker,
        "kind": kind,
        "chunk_id": item.get("chunk_id", ""),
        "document_id": item.get("document_id", ""),
        "title": item.get("title", ""),
        "url": item.get("source_url", ""),
        "heading": item.get("heading", ""),
        "heading_path": item.get("heading_path", []),
        "excerpt": _excerpt(item),
        "retrieval_method": methods,
        "rerank_score": item.get("rerank_score"),
        "rrf_score": round(item.get("rrf_score", 0.0), 5),
        "source_ranks": item.get("source_ranks", {}),
    }
    if kind == "graph":
        record["path"] = item.get("path", "")
        record["nodes"] = item.get("nodes", [])
        record["relationships"] = item.get("relationships", [])
        record["hops"] = item.get("hops")
        record["evidence"] = item.get("evidence", [])
    return record


def _excerpt(item: dict[str, Any], limit: int = 320) -> str:
    """A short, whole-word preview for the source card."""
    if item.get("kind") == "graph_fact":
        entries = item.get("evidence") or []
        text = entries[0].get("text", "") if entries else item.get("path", "")
    else:
        text = item.get("text", "")

    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[:text.rfind(" ", 0, limit) or limit] + "…"
