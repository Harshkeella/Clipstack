"""Phase 4 check: ontology validation, graph upsert, provenance, idempotency.

The Neo4j half runs without an API key by feeding a hand-built Extraction
through the same path the LLM output takes. Real extraction runs only if
GROQ_API_KEY is set.

Run:  python -m backend.tests.test_phase4
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.config.settings import get_settings  # noqa: E402
from backend.app.extraction.models import Extraction  # noqa: E402
from backend.app.generation import llm  # noqa: E402
from backend.app.graph import pipeline as graph_pipeline, store  # noqa: E402
from backend.app.models.schemas import Chunk, DocumentMeta  # noqa: E402
from backend.app.ontology import schema  # noqa: E402
from backend.app.services.stores import LABEL, neo4j  # noqa: E402

DOC = DocumentMeta(document_id="testdoc", path="test.md", title="Test Article",
                   url="https://example.com/a", content_hash="h")


def test_ontology() -> None:
    assert schema.validate("Organization", "DEVELOPED", "AI_Model")[0]
    assert schema.validate("AI_Model", "POWERS", "AI_Product")[0]
    assert schema.validate("Person", "FOUNDED", "Organization")[0]

    # The point of having a schema at all.
    assert not schema.validate("AI_Model", "DEVELOPED", "Organization")[0]
    assert not schema.validate("Software", "TRAINED_ON", "Location")[0]
    assert not schema.validate("Organization", "INVENTED", "AI_Model")[0]
    assert not schema.validate("Wizard", "DEVELOPED", "AI_Model")[0]

    described = schema.describe()
    assert len(described["relationship_types"]) == len(schema.RELATIONSHIPS)
    outgoing = {o["relation"] for o in schema.outgoing_for("Organization")}
    assert {"DEVELOPED", "ACQUIRED", "HEADQUARTERED_IN"} <= outgoing
    print(f"  ontology ok     {len(schema.ENTITY_TYPES)} types, "
          f"{len(schema.RELATIONSHIPS)} relationships")


def test_validation_drops_junk() -> None:
    """Bad items are dropped individually; good ones in the same payload survive."""
    raw = {
        "entities": [
            {"name": "OpenAI", "type": "Organization"},
            {"name": "GPT-4", "type": "AI_Model"},
            {"name": "Paris", "type": "Location"},
            {"name": "Gandalf", "type": "Wizard"},                  # bad type
            {"name": "x" * 200, "type": "Organization"},            # absurd name
        ],
        "relationships": [
            {"source": "OpenAI", "relation": "DEVELOPED", "target": "GPT-4",
             "confidence": 0.97, "evidence": "OpenAI developed GPT-4."},
            {"source": "GPT-4", "relation": "DEVELOPED", "target": "OpenAI",
             "confidence": 0.9, "evidence": "backwards"},           # domain/range
            {"source": "OpenAI", "relation": "INVENTED", "target": "GPT-4",
             "confidence": 0.9, "evidence": "made up relation"},    # bad relation
            {"source": "OpenAI", "relation": "ACQUIRED", "target": "Atlantis",
             "confidence": 0.9, "evidence": "undeclared endpoint"},
            {"source": "OpenAI", "relation": "PARTNERED_WITH", "target": "OpenAI",
             "confidence": 0.9, "evidence": ""},                    # no evidence
        ],
    }
    result = Extraction.from_raw(raw)
    assert {e.name for e in result.entities} == {"OpenAI", "GPT-4", "Paris"}
    assert len(result.relationships) == 1
    assert result.relationships[0].relation == "DEVELOPED"
    assert len(result.rejected) == 6, result.rejected
    print(f"  validation ok   kept 3/5 entities, 1/5 relationships, "
          f"{len(result.rejected)} rejects explained")


def _fake_extraction() -> tuple[Extraction, list[Chunk]]:
    chunk = Chunk(chunk_id="testdoc::0000", document_id="testdoc", position=0,
                  heading="Models", heading_path=["Models"],
                  text="OpenAI developed GPT-4, which powers ChatGPT.",
                  word_count=8, title=DOC.title, source_url=DOC.url)
    raw = {
        "entities": [
            {"name": "OpenAI", "type": "Organization", "aliases": ["Open AI"]},
            {"name": "GPT-4", "type": "AI_Model"},
            {"name": "ChatGPT", "type": "AI_Product"},
        ],
        "relationships": [
            {"source": "OpenAI", "relation": "DEVELOPED", "target": "GPT-4",
             "confidence": 0.97, "evidence": "OpenAI developed GPT-4."},
            {"source": "GPT-4", "relation": "POWERS", "target": "ChatGPT",
             "confidence": 0.95, "evidence": "GPT-4 powers ChatGPT."},
        ],
    }
    return Extraction.from_raw(raw), [chunk]


def _write_fake() -> dict:
    """Push a fixed extraction through the real resolution + upsert path."""
    from backend.app.extraction import extractor

    extraction, chunks = _fake_extraction()
    original = extractor.extract_document
    extractor.extract_document = lambda cs: (extraction, [(extraction, list(cs))])
    try:
        return graph_pipeline.build_document(DOC, chunks, store.load_resolver())
    finally:
        extractor.extract_document = original


def test_graph_upsert_and_provenance() -> None:
    store.wipe()
    report = _write_fake()
    assert report["entities_written"] == 3, report
    assert report["relationships_written"] == 2, report

    with neo4j().session() as session:
        row = session.run(
            f"MATCH (o:{LABEL}:Organization {{name:'OpenAI'}})-[r:DEVELOPED]->"
            f"(m:{LABEL}:AI_Model {{name:'GPT-4'}}) "
            "RETURN r.confidence AS c, r.evidence AS e, r.source_documents AS d, "
            "o.aliases AS aliases"
        ).single()
        assert row, "DEVELOPED edge not found"
        assert row["c"] == 0.97
        assert row["d"] == ["testdoc"]
        assert "Open AI" in (row["aliases"] or [])

        evidence = json.loads(row["e"][0])
        assert evidence["text"] == "OpenAI developed GPT-4."
        assert evidence["chunk_id"] == "testdoc::0000"
        assert evidence["document_title"] == "Test Article"
        assert evidence["url"] == "https://example.com/a"
        print(f"  provenance ok   evidence carries chunk, doc, url, confidence")


def test_graph_idempotent() -> None:
    """Re-extracting the same document must not duplicate anything."""
    before = store.stats()
    _write_fake()
    after = store.stats()
    assert before["nodes"] == after["nodes"], f"{before} -> {after}"
    assert before["relationships"] == after["relationships"], f"{before} -> {after}"

    with neo4j().session() as session:
        count = session.run(
            f"MATCH (:{LABEL})-[r:DEVELOPED]->(:{LABEL}) RETURN size(r.evidence) AS n"
        ).single()["n"]
    assert count == 1, f"evidence duplicated on re-run: {count} entries"
    print(f"  idempotent ok   {after['nodes']} nodes, {after['relationships']} rels, "
          "evidence not duplicated")


def test_live_extraction() -> None:
    if not llm.available():
        print("  SKIP live extraction — GROQ_API_KEY not set in .env")
        return

    from backend.app.ingestion import chunker, vault
    v = get_settings().vault
    target = next((p for p in vault.scan(v)
                   if vault.wants_graph(vault.read(v, p)[0])), None)
    assert target, "no graph-eligible document in vault"

    meta, body = vault.read(v, target)
    chunks = chunker.chunk(meta, body)[:4]
    report = graph_pipeline.build_document(meta, chunks)
    print(f"  live extract ok {meta.title[:40]!r}")
    print(f"     entities {report['entities_written']}, "
          f"relationships {report['relationships_written']}, "
          f"ontology rejects {report['rejected_by_ontology']}, {report['seconds']}s")
    for sample in report["samples"]["rejected"][:3]:
        print(f"     rejected: {sample}")
    assert report["entities_written"] > 0, "live extraction produced no entities"


if __name__ == "__main__":
    print("phase 4")
    test_ontology()
    test_validation_drops_junk()
    test_graph_upsert_and_provenance()
    test_graph_idempotent()
    test_live_extraction()
    print("PASS")
