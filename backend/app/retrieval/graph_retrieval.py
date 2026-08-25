"""
Graph retrieval: entity linking, then bounded traversal.

Three stages, per the design:

  1. link entities mentioned in the query to nodes in the graph
  2. decide which relationship types are plausible from the query's wording
  3. traverse, bounded

Every traversal is bounded on all four axes that can blow up: hop count,
relationship types, result count, and revisits. Neo4j's variable-length path
syntax already refuses to repeat a relationship within one path, which handles
cycles; the rest is explicit. An unbounded traversal from a hub node like
"OpenAI" would return most of the graph and drown the reranker.

Returned facts are shaped like retrieval hits so they can enter the same RRF
pool as dense and BM25 results.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from ..config.settings import tuned
from ..ontology import schema
from ..services.stores import LABEL, neo4j
from .query import RetrievalPlan, keywords
from ..graph.resolver import normalize

log = logging.getLogger("siglum.graph.retrieval")


def link_entities(query: str, limit: int = 8) -> list[dict[str, Any]]:
    """Find graph nodes the query mentions.

    Longest n-grams first, so "Hugging Face" links as one entity rather than
    matching "Face" on its own. Matching is against normalised names and
    aliases, which is the same normalisation entity resolution used to create
    the nodes — so the two agree by construction.
    """
    tokens = keywords(query)
    if not tokens:
        return []

    # Candidate surface forms: every contiguous 1-4 word window.
    candidates: list[str] = []
    for size in range(min(4, len(tokens)), 0, -1):
        for start in range(len(tokens) - size + 1):
            candidates.append(" ".join(tokens[start:start + size]))

    normalized = list(dict.fromkeys(normalize(c) for c in candidates if c.strip()))
    if not normalized:
        return []

    cypher = f"""
    UNWIND $names AS name
    MATCH (n:{LABEL})
    WHERE n.entity_type <> 'Document'
      AND (n.normalized_name = name OR any(a IN coalesce(n.aliases, [])
                                           WHERE toLower(a) = name))
    RETURN DISTINCT n.id AS id, n.name AS name, n.entity_type AS entity_type,
           n.description AS description, size(name) AS matched_length
    ORDER BY matched_length DESC
    LIMIT $limit
    """
    with neo4j().session() as session:
        rows = [dict(r) for r in session.run(cypher, names=normalized, limit=limit)]

    # Drop a match wholly contained in a longer one: if "Hugging Face" linked,
    # "Face" is noise.
    kept: list[dict[str, Any]] = []
    claimed: list[str] = []
    for row in sorted(rows, key=lambda r: -r["matched_length"]):
        lowered = row["name"].lower()
        if any(lowered in c for c in claimed):
            continue
        claimed.append(lowered)
        kept.append(row)

    log.debug("linked %d entities from %r", len(kept), query)
    return kept


def _allowed_relations(plan: RetrievalPlan) -> list[str]:
    """Relationship types worth traversing for this query.

    When the query names relations explicitly, follow those plus their common
    inverses — "who developed the model that powers ChatGPT" starts at ChatGPT
    and has to walk POWERS backwards. When it names none, allow everything
    except the weak catch-alls, which otherwise dominate a hub node's edges.
    """
    # A long chain passes through relations the question never names: "which
    # GPU vendor is linked to the founder of X" says FOUNDED, but the path also
    # walks DEVELOPED, USES and RUNS_ON. Restricting the walk to the cued
    # relations alone cut every multi-hop path at its first unnamed edge, so the
    # cues are a hint, not a whitelist — they are widened for a deep traversal.
    strong = [r for r in schema.RELATIONSHIP_TYPES if r not in schema.WEAK_RELATIONSHIPS]
    if plan.relations and (plan.max_hops or 1) <= 2:
        return plan.relations
    if plan.relations:
        return list(dict.fromkeys(plan.relations + strong))
    return strong


def traverse(entity_ids: list[str], plan: RetrievalPlan,
             limit: int | None = None) -> list[dict[str, Any]]:
    """Bounded neighbourhood walk from the linked entities."""
    if not entity_ids:
        return []

    max_hops = max(1, min(plan.max_hops or 1, tuned("graph.max_hops", 2)))
    limit = limit or tuned("retrieval.graph_top_k", 20)
    relations = _allowed_relations(plan)
    min_confidence = tuned("graph.min_confidence", 0.55)

    # Relationship types are interpolated, not parameterised — Cypher has no
    # parameter slot for them. Safe: every value comes from the ontology's own
    # constant tuple, never from user input.
    rel_filter = "|".join(r for r in relations if schema.is_relationship(r))
    if not rel_filter:
        return []

    cypher = f"""
    MATCH (start:{LABEL}) WHERE start.id IN $ids
    MATCH path = (start)-[rels:{rel_filter}*1..{max_hops}]-(end:{LABEL})
    WHERE end.entity_type <> 'Document'
      AND all(r IN rels WHERE coalesce(r.confidence, 1.0) >= $min_confidence)
    WITH path, rels, start, end, length(path) AS hops
    ORDER BY hops ASC, reduce(s = 0.0, r IN rels | s + coalesce(r.confidence, 0.5)) DESC
    LIMIT $limit
    RETURN start.name AS start_name, start.id AS start_id,
           end.name   AS end_name,   end.id   AS end_id,
           end.entity_type AS end_type, end.description AS end_description,
           hops,
           [n IN nodes(path) | n.name] AS node_names,
           [r IN rels | type(r)] AS relation_types,
           [r IN rels | coalesce(r.confidence, 0.5)] AS confidences,
           [r IN rels | coalesce(r.evidence, [])] AS evidence
    """
    with neo4j().session() as session:
        rows = [dict(r) for r in session.run(
            cypher, ids=entity_ids, min_confidence=min_confidence, limit=limit)]

    return [_as_fact(row, rank) for rank, row in enumerate(rows, start=1)]


def _as_fact(row: dict[str, Any], rank: int) -> dict[str, Any]:
    """Shape a traversal row like a retrieval hit so RRF can fuse it."""
    names = row["node_names"]
    relations = row["relation_types"]

    readable = names[0]
    for relation, name in zip(relations, names[1:]):
        readable += f" --{relation}--> {name}"

    # Provenance: the evidence entries stored on each edge of the path.
    evidence: list[dict[str, Any]] = []
    for entries in row["evidence"]:
        for entry in entries or []:
            try:
                evidence.append(json.loads(entry))
            except (json.JSONDecodeError, TypeError):
                continue

    confidences = row["confidences"] or [0.5]
    return {
        "kind": "graph_fact",
        "chunk_id": f"graph::{row['start_id']}::{row['end_id']}::{'-'.join(relations)}",
        "document_id": evidence[0]["document_id"] if evidence else "",
        "title": evidence[0].get("document_title", "") if evidence else "",
        "source_url": evidence[0].get("url", "") if evidence else "",
        "heading": "",
        "text": readable,
        "path": readable,
        "nodes": names,
        "relationships": relations,
        "hops": row["hops"],
        "score": min(confidences),
        "rank": rank,
        "method": "graph",
        "evidence": evidence[:4],
        "end_entity": {"id": row["end_id"], "name": row["end_name"],
                       "type": row["end_type"], "description": row["end_description"]},
    }


def expand(entity_names: list[str], hops: int = 1,
           limit: int = 15) -> list[dict[str, Any]]:
    """Pull the immediate neighbourhood of entities found in retrieved text.

    This is the "GPT-4 powers ChatGPT" -> "and OpenAI developed GPT-4" step.
    Only called when the plan asks for it, and only for entities that actually
    linked, so it does not fire on every retrieved chunk.
    """
    if not entity_names:
        return []

    normalized = [normalize(n) for n in entity_names]
    hops = max(1, min(hops, tuned("graph.max_hops", 2)))
    rel_filter = "|".join(r for r in schema.RELATIONSHIP_TYPES
                          if r not in schema.WEAK_RELATIONSHIPS)

    cypher = f"""
    MATCH (start:{LABEL}) WHERE start.normalized_name IN $names
    MATCH path = (start)-[rels:{rel_filter}*1..{hops}]-(end:{LABEL})
    WHERE end.entity_type <> 'Document'
    WITH path, rels, length(path) AS hops
    ORDER BY hops ASC
    LIMIT $limit
    RETURN [n IN nodes(path) | n.name] AS node_names,
           [r IN rels | type(r)] AS relation_types,
           [r IN rels | coalesce(r.confidence, 0.5)] AS confidences,
           [r IN rels | coalesce(r.evidence, [])] AS evidence,
           nodes(path)[0].name AS start_name, nodes(path)[0].id AS start_id,
           last(nodes(path)).name AS end_name, last(nodes(path)).id AS end_id,
           last(nodes(path)).entity_type AS end_type,
           last(nodes(path)).description AS end_description, hops AS h
    """
    with neo4j().session() as session:
        rows = [dict(r) for r in session.run(cypher, names=normalized, limit=limit)]

    return [_as_fact({**row, "hops": row["h"]}, rank)
            for rank, row in enumerate(rows, start=1)]


def neighbourhood(entity_id: str, hops: int = 1, limit: int = 60) -> dict[str, Any]:
    """Nodes and edges around one entity. Feeds the graph page."""
    hops = max(1, min(hops, 3))
    cypher = f"""
    MATCH (center:{LABEL} {{id: $id}})
    OPTIONAL MATCH path = (center)-[*1..{hops}]-(other:{LABEL})
    WHERE other.entity_type <> 'Document'
    WITH collect(path) AS paths, center
    UNWIND (CASE WHEN size(paths) = 0 THEN [null] ELSE paths END) AS path
    WITH center, path
    LIMIT $limit
    RETURN center {{.id, .name, .entity_type, .description, .aliases}} AS center,
           [n IN coalesce(nodes(path), []) |
              n {{.id, .name, .entity_type, .description}}] AS nodes,
           [r IN coalesce(relationships(path), []) | {{
              type: type(r),
              source: startNode(r).id,
              target: endNode(r).id,
              confidence: coalesce(r.confidence, 0.5),
              source_documents: coalesce(r.source_documents, [])
           }}] AS edges
    """
    nodes: dict[str, dict] = {}
    edges: dict[tuple, dict] = {}
    center: dict[str, Any] = {}

    with neo4j().session() as session:
        for row in session.run(cypher, id=entity_id, limit=limit):
            center = dict(row["center"]) if row["center"] else center
            for node in row["nodes"] or []:
                if node and node.get("id"):
                    nodes[node["id"]] = dict(node)
            for edge in row["edges"] or []:
                key = (edge["source"], edge["type"], edge["target"])
                edges[key] = dict(edge)

    if center:
        nodes.setdefault(center["id"], center)
    return {"center": center, "nodes": list(nodes.values()),
            "edges": list(edges.values())}
