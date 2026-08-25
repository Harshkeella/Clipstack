"""Ontology first, open triples as the fallback — and neither reaches Cypher raw.

Two rules are pinned here.

1. A predicate the ontology names is domain/range checked. One it does not name
   is kept anyway, as a plain subject-predicate-object triple, because throwing
   away a sourced fact for want of a vocabulary entry was losing real content.

2. A predicate becomes a Neo4j relationship type, and relationship types cannot
   be parameterised in Cypher — the string is interpolated into the query. The
   allow-list is the whole defence, so it is tested as the trust boundary it is.

No API calls. Run:  python -m backend.tests.test_open_triples
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.app.extraction.models import Extraction  # noqa: E402
from backend.app.ontology import schema  # noqa: E402


def test_ontology_predicate_is_type_checked() -> None:
    # DEVELOPED is Organization -> tech. Pointing it at a Location is illegal
    # and must still be rejected: the fallback is for unknown predicates, not
    # an amnesty for known ones used wrongly.
    payload = {
        "entities": [
            {"name": "Anthropic", "type": "Organization"},
            {"name": "San Francisco", "type": "Location"},
        ],
        "relationships": [
            {"source": "Anthropic", "relation": "DEVELOPED", "target": "San Francisco",
             "confidence": 0.9, "evidence": "Anthropic is in San Francisco."},
        ],
    }
    result = Extraction.from_raw(payload)
    assert not result.relationships, "an illegal ontology triple survived validation"
    assert result.rejected, "illegal triple was dropped without a reason"
    print("  ontology predicate still domain/range checked")


def test_unknown_predicate_becomes_an_open_triple() -> None:
    payload = {
        "entities": [
            {"name": "Sharding", "type": "Method"},
            {"name": "Qdrant", "type": "Database"},
        ],
        "relationships": [
            {"source": "Sharding", "relation": "MITIGATES", "target": "Qdrant",
             "confidence": 0.8, "evidence": "Sharding mitigates load on Qdrant."},
        ],
    }
    result = Extraction.from_raw(payload)
    assert len(result.relationships) == 1, f"open triple was dropped: {result.rejected}"
    rel = result.relationships[0]
    assert rel.relation == "MITIGATES"
    assert not rel.in_ontology, "MITIGATES is not in the ontology and must be flagged open"
    print(f"  open triple kept: {rel.source} -{rel.relation}-> {rel.target}")


def test_open_triple_still_needs_evidence() -> None:
    payload = {
        "entities": [{"name": "Kafka", "type": "Software"},
                     {"name": "Qdrant", "type": "Database"}],
        "relationships": [
            {"source": "Kafka", "relation": "SCALES_WITH", "target": "Qdrant",
             "confidence": 0.9, "evidence": ""},
        ],
    }
    result = Extraction.from_raw(payload)
    assert not result.relationships, "an unsourced open triple was kept"
    print("  open triple without evidence rejected")


def test_empty_predicates_are_refused() -> None:
    for junk in ("IS", "HAS", "OF", "IS_A"):
        assert not schema.is_safe_predicate(junk), f"{junk} should not be usable"
    print("  contentless predicates refused")


def test_predicate_cannot_inject_cypher() -> None:
    hostile = [
        "DROP`]-()-[:X",
        "USES]->(x) DETACH DELETE x //",
        "A B`",
        "rel'; MATCH (n) DETACH DELETE n; //",
        "",
        "   ",
        "123",
        "lower_case",
    ]
    for raw in hostile:
        folded = schema.normalize_predicate(raw)
        # Whatever survives folding must be a bare uppercase identifier, so
        # there is no character left that could terminate the Cypher token.
        if schema.is_safe_predicate(folded):
            assert folded.replace("_", "").isalnum(), f"unsafe token accepted: {folded!r}"
            assert folded.isupper(), f"non-uppercase token accepted: {folded!r}"
            assert "`" not in folded and "]" not in folded and ";" not in folded
    print("  hostile predicates fold to inert identifiers or are refused")


def test_extraction_rejects_unusable_predicate() -> None:
    # Folding leaves nothing usable, so the triple must not silently vanish
    # into a malformed edge — it is rejected with a reason.
    payload = {
        "entities": [{"name": "Kafka", "type": "Software"},
                     {"name": "Qdrant", "type": "Database"}],
        "relationships": [
            {"source": "Kafka", "relation": "!!!", "target": "Qdrant",
             "confidence": 0.9, "evidence": "Kafka feeds Qdrant."},
        ],
    }
    result = Extraction.from_raw(payload)
    assert not result.relationships
    assert result.rejected, "unusable predicate dropped without a reason"
    print("  unusable predicate rejected with a reason")


if __name__ == "__main__":
    for check in (test_ontology_predicate_is_type_checked,
                  test_unknown_predicate_becomes_an_open_triple,
                  test_open_triple_still_needs_evidence,
                  test_empty_predicates_are_refused,
                  test_predicate_cannot_inject_cypher,
                  test_extraction_rejects_unusable_predicate):
        check()
    print("ok")
