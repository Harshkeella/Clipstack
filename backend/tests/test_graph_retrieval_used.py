"""Prove the graph actually contributes to retrieval.

"Hybrid retrieval" is unfalsifiable from the outside: once an answer is prose,
a graph-assisted one and a Qdrant-only one read identically. This runs the
retrieval pipeline — no generation, so it costs no answer tokens — and prints
the per-method candidate counts, then asserts the graph leg genuinely fired.

An entity-style question is used on purpose: the router weights dense/BM25/graph
per query type, and a vague question is *supposed* to route mostly to vectors.
Asserting the graph fires on a question that should not use it would be pinning
the wrong behaviour.

Run:  python -m backend.tests.test_graph_retrieval_used
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.graph import store  # noqa: E402
from backend.app.retrieval import graph_retrieval, pipeline  # noqa: E402


def _pick_entity() -> str | None:
    """A node name that is actually in the graph, so linking can succeed."""
    overview = store.overview(min_degree=1, limit=25)
    nodes = overview.get("nodes") or []
    if not nodes:
        return None
    # Highest degree: the best chance of a traversal returning something.
    return max(nodes, key=lambda n: n.get("degree") or 0)["name"]


def test_graph_leg_contributes() -> None:
    stats = store.stats()
    print(f"  graph holds {stats['nodes']} nodes, {stats['relationships']} relationships")
    if not stats["relationships"]:
        print("  SKIP: graph has no relationships — run a graph build first")
        return

    name = _pick_entity()
    assert name, "graph reports relationships but overview returned no nodes"

    question = f"What does {name} connect to?"
    print(f"  question: {question!r}")

    linked = graph_retrieval.link_entities(question)
    print(f"  linked entities: {[e['name'] for e in linked]}")
    assert linked, (
        f"entity linking found nothing for {name!r}, a name taken straight from "
        "the graph — linking is broken, so the graph leg can never fire"
    )

    result = pipeline.retrieve(question)
    trace = result["trace"]
    counts = trace["candidates"]
    print(f"  query type    : {trace['plan'].get('query_type')}")
    print(f"  candidates    : {counts}")
    print(f"  graph facts   : {len(result['graph_facts'])}")
    print(f"  expanded      : {trace['expanded']}")

    graph_contribution = (
        counts.get("graph", 0) + len(result["graph_facts"]) + trace["expanded"]
    )
    assert graph_contribution > 0, (
        "the graph leg returned nothing for an entity question — retrieval is "
        f"running on Qdrant and BM25 alone (candidates={counts})"
    )

    # The point is hybrid, not graph-only: the text legs must still be alive,
    # or this "confirmation" would be hiding a regression in the other half.
    assert counts.get("dense", 0) > 0, f"dense leg returned nothing (candidates={counts})"

    print(f"  -> graph contributed {graph_contribution} items")


if __name__ == "__main__":
    test_graph_leg_contributes()
    print("ok")
