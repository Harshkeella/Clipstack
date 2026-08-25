"""
Reciprocal Rank Fusion.

Dense similarity is a cosine in [0,1]. BM25 is an unbounded corpus-dependent
score — the earlier smoke test showed 4.1 and 6.1 for two different terms.
Graph confidence is an extraction artefact. Averaging those three numbers is
meaningless, and normalising them per-query just hides the problem: min-max
scaling makes the top hit of a bad result set look identical to the top hit of
a good one.

RRF ignores scores and uses rank position, which is the only thing the three
systems agree on the meaning of:

    score(d) = sum over sources of  weight_s / (k + rank_s(d))

k damps the head of each list, so being 1st rather than 3rd matters but does
not dominate. A document that ranks moderately well in all three sources beats
one that ranks 1st in a single source — which is the behaviour you want,
because agreement across independent retrievers is real evidence.

Provenance is preserved: every fused result keeps which sources found it, at
what rank, with what original score.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from ..config.settings import tuned


def fuse(
    result_sets: dict[str, Sequence[dict[str, Any]]],
    weights: dict[str, float] | None = None,
    k: int | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Fuse ranked lists keyed by source name.

    Args:
        result_sets: {"dense": [...], "bm25": [...], "graph": [...]}
        weights: per-source multiplier. Missing sources default to 1.0.
        k: RRF damping constant.
        limit: how many fused results to return.
    """
    k = k if k is not None else tuned("retrieval.rrf_k", 60)
    weights = weights or {}
    fused: dict[str, dict[str, Any]] = {}

    for source, results in result_sets.items():
        weight = float(weights.get(source, 1.0))
        if weight <= 0:
            continue

        for rank, item in enumerate(results, start=1):
            key = item.get("chunk_id") or item.get("id")
            if not key:
                continue

            contribution = weight / (k + rank)
            entry = fused.get(key)

            if entry is None:
                entry = dict(item)
                entry["rrf_score"] = 0.0
                entry["retrieval_sources"] = []
                entry["source_ranks"] = {}
                entry["source_scores"] = {}
                fused[key] = entry

            entry["rrf_score"] += contribution
            if source not in entry["retrieval_sources"]:
                entry["retrieval_sources"].append(source)
            # Keep the best rank if a source somehow returns a key twice.
            previous = entry["source_ranks"].get(source)
            if previous is None or rank < previous:
                entry["source_ranks"][source] = rank
                entry["source_scores"][source] = item.get("score")

            # Graph hits carry path and evidence the text hits do not. If the
            # same key arrives from two sources, keep whichever has them.
            for field in ("path", "nodes", "relationships", "evidence", "hops"):
                if field in item and field not in entry:
                    entry[field] = item[field]

    ranked = sorted(fused.values(), key=lambda e: e["rrf_score"], reverse=True)
    for position, entry in enumerate(ranked, start=1):
        entry["fused_rank"] = position
    return ranked[:limit]


def dedupe(results: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop near-identical text.

    Vault articles get re-clipped, so the same paragraph legitimately exists
    under two document ids. Sending both to the reranker wastes a slot and
    makes the answer cite the same sentence twice.
    """
    seen: set[str] = set()
    out: list[dict[str, Any]] = []

    for item in results:
        text = (item.get("text") or "").strip()
        fingerprint = " ".join(text.lower().split())[:300]
        if fingerprint and fingerprint in seen:
            continue
        if fingerprint:
            seen.add(fingerprint)
        out.append(item)
    return out


def demo() -> None:
    """Self-check: cross-source agreement must beat a single-source win."""
    dense = [{"chunk_id": "a", "score": 0.9}, {"chunk_id": "b", "score": 0.8},
             {"chunk_id": "c", "score": 0.7}]
    bm25 = [{"chunk_id": "c", "score": 9.1}, {"chunk_id": "d", "score": 4.0}]
    graph = [{"chunk_id": "c", "score": 0.95, "path": "X --USES--> Y"}]

    fused = fuse({"dense": dense, "bm25": bm25, "graph": graph}, k=10)
    top = fused[0]

    assert top["chunk_id"] == "c", [f["chunk_id"] for f in fused]
    assert set(top["retrieval_sources"]) == {"dense", "bm25", "graph"}
    assert top["source_ranks"] == {"dense": 3, "bm25": 1, "graph": 1}
    assert top["source_scores"]["bm25"] == 9.1      # original scores preserved
    assert top["path"] == "X --USES--> Y"           # graph fields carried over
    assert [f["fused_rank"] for f in fused] == list(range(1, len(fused) + 1))

    # Weighting a source to zero removes its exclusive results.
    weighted = fuse({"dense": dense, "bm25": bm25}, weights={"bm25": 0.0}, k=10)
    assert "d" not in {f["chunk_id"] for f in weighted}

    # Dedupe collapses re-clipped duplicates, keeping the first.
    duped = dedupe([{"chunk_id": "1", "text": "Same  text here"},
                    {"chunk_id": "2", "text": "same text here"},
                    {"chunk_id": "3", "text": "different"}])
    assert [d["chunk_id"] for d in duped] == ["1", "3"]

    print("fusion ok")


if __name__ == "__main__":
    demo()
