"""The graph view must show source documents as roots, and where they meet.

Two things are pinned:

1. `include_documents` puts every source file in the payload as a root node
   with its MENTIONS edges, so the plate can be read as "this article
   introduced these entities".

2. Provenance is labelled separately from fact. A MENTIONS edge is not an
   assertion the article made, and counting it as one inflates the graph with
   edges nobody extracted — on this vault the provenance edges outnumber the
   real relationships, so conflating them would bury the knowledge entirely.

Needs a populated Neo4j; skips itself otherwise. No LLM calls.

Run:  python -m backend.tests.test_source_roots
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.graph import store  # noqa: E402


def test_documents_appear_as_roots() -> None:
    stats = store.stats()
    if not stats["nodes"]:
        print("  SKIP: empty graph")
        return

    without = store.overview(min_degree=0, limit=500)
    with_docs = store.overview(min_degree=0, limit=500, include_documents=True)

    plain_docs = [n for n in without["nodes"] if n["entity_type"] == "Document"]
    root_docs = [n for n in with_docs["nodes"] if n["entity_type"] == "Document"]

    assert not plain_docs, "documents leaked into the default entity view"
    assert root_docs, "include_documents returned no source roots"
    print(f"  {len(root_docs)} source roots: {[d['name'][:34] for d in root_docs]}")

    # Every root must be named by something readable, never a bare hash — the
    # node is the label the reader navigates by.
    for doc in root_docs:
        assert doc["name"] and doc["name"] != doc["id"], f"unnamed source node: {doc}"


def test_provenance_is_separated_from_fact() -> None:
    if not store.stats()["nodes"]:
        print("  SKIP: empty graph")
        return

    payload = store.overview(min_degree=0, limit=500, include_documents=True)
    provenance = [e for e in payload["edges"] if e.get("provenance")]
    facts = [e for e in payload["edges"] if not e.get("provenance")]

    assert provenance, "no MENTIONS edges — sources are roots of nothing"
    assert all(e["relation"] == "MENTIONS" for e in provenance)
    # A fact edge must never be a MENTIONS edge wearing another label.
    assert all(e["relation"] != "MENTIONS" for e in facts)
    print(f"  {len(facts)} fact edges, {len(provenance)} provenance edges, kept distinct")


def test_shared_entities_bridge_documents() -> None:
    payload = store.overview(min_degree=0, limit=500, include_documents=True)
    entities = [n for n in payload["nodes"] if n["entity_type"] != "Document"]
    if len(payload["nodes"]) - len(entities) < 2:
        print("  SKIP: needs at least two source documents")
        return

    shared = [n for n in entities if n.get("shared")]
    # `shared` must agree with the membership it is derived from, or the ring
    # drawn on the plate is decoration rather than a claim about the data.
    for node in entities:
        expected = len(set(node.get("document_ids") or [])) > 1
        assert bool(node.get("shared")) == expected, f"shared flag wrong on {node['name']!r}"

    print(f"  {len(shared)} entities bridge more than one document"
          + (f": {[n['name'] for n in shared[:5]]}" if shared else ""))


if __name__ == "__main__":
    for check in (test_documents_appear_as_roots,
                  test_provenance_is_separated_from_fact,
                  test_shared_entities_bridge_documents):
        check()
    print("ok")
