"""The extractor must return edges, not just a pile of nodes.

A graph with no relationships is a list, and the whole retrieval story rests on
having some. The prompt is easy to over-tune in either direction: too loose and
it invents generic nouns like "retrieval" and "relevance" that connect to
nothing, too strict and it returns empty lists. This pins both ends against a
passage whose facts are unambiguous.

Costs one API call. Skips itself when no key is configured.

Run:  python -m backend.tests.test_extraction_edges
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.extraction import extractor  # noqa: E402
from backend.app.generation import llm  # noqa: E402
from backend.app.models.schemas import Chunk  # noqa: E402

PASSAGE = """
Anthropic developed Claude, a family of large language models. Claude Opus is
built on the Claude architecture. Anthropic is headquartered in San Francisco.
The Claude models are served through Amazon Bedrock, and Anthropic partnered
with Amazon Web Services to run them. Qdrant supports HNSW indexing, and many
retrieval systems store their vectors in Qdrant while keeping metadata in
PostgreSQL.
"""

# Generic nouns the loose prompt used to emit. None of these is a named thing,
# and each one arrives with no relationship attached.
JUNK = {"retrieval", "relevance", "classification", "embedding model",
        "small model", "large model", "reranker", "query rewriting"}


def _chunk() -> Chunk:
    return Chunk(
        chunk_id="test-1", document_id="test-doc", title="Test passage",
        heading="Models and infrastructure",
        heading_path=["Test passage", "Models and infrastructure"],
        text=PASSAGE.strip(), position=0,
    )


def test_extractor_finds_relationships() -> None:
    if not llm.available():
        print("  SKIP: no LLM key configured")
        return

    result = extractor.extract_window([_chunk()])

    print(f"  entities={len(result.entities)} relationships={len(result.relationships)} "
          f"rejected={len(result.rejected)}")
    for rel in result.relationships:
        print(f"    R {rel.source} -{rel.relation}-> {rel.target}")
    for entity in result.entities:
        print(f"    E {entity.name} ({entity.type})")
    for reason in result.rejected[:5]:
        print(f"    X {reason[:140]}")

    assert result.entities, "no entities from a passage naming Anthropic, Claude and Qdrant"
    assert result.relationships, (
        "no relationships from a passage that states them outright — the prompt "
        "has drifted too strict, or the model is refusing to emit edges"
    )

    names = {e.name.lower() for e in result.entities}
    assert not (names & JUNK), f"generic nouns came back as entities: {names & JUNK}"

    # Every edge must land on entities the model actually declared, or the
    # pipeline cannot type-check it against the ontology.
    for rel in result.relationships:
        assert rel.source.lower() in names, f"edge source {rel.source!r} was never declared"
        assert rel.target.lower() in names, f"edge target {rel.target!r} was never declared"
        assert rel.evidence, f"{rel.relation} arrived with no evidence sentence"

    # Placeholder identifiers mean the model gave up on naming things.
    for entity in result.entities:
        assert not (len(entity.name) <= 3 and entity.name[0].isupper() and entity.name[-1].isdigit()), \
            f"placeholder entity name: {entity.name!r}"


if __name__ == "__main__":
    test_extractor_finds_relationships()
    print("ok")
