"""
Neo4j writes and reads.

Two rules shape this module:

Idempotency. Node ids are deterministic (type + normalised name), so MERGE on
id means re-ingesting an article updates nodes instead of duplicating them.
Relationships MERGE on (source, type, target), and evidence is keyed by chunk
id, so the same sentence re-extracted replaces its own entry rather than
appending a second copy.

Provenance. A relationship keeps a list of evidence entries, not one. When
three articles independently say Microsoft invested in OpenAI, that is three
entries on one edge — collapsing them to the newest would throw away exactly
the corroboration that makes the fact trustworthy. Neo4j only stores lists of
primitives, so each entry is a JSON string; the alternative, reifying every
edge into a node, triples the graph size to buy query ergonomics nothing here
needs.

Every node carries the `:LABEL` marker label so Siglum shares the database with
whatever else lives in it without collisions.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Sequence

from ..config.settings import tuned
from ..extraction.models import Extraction
from ..models.schemas import Chunk, DocumentMeta
from ..ontology import schema
from ..services.stores import LABEL, neo4j
from .resolver import Resolver, normalize

log = logging.getLogger("siglum.graph")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_resolver() -> Resolver:
    """Seed a resolver from every entity already in the graph."""
    query = f"""
    MATCH (n:{LABEL}) WHERE n.entity_type IS NOT NULL
    RETURN n.id AS id, n.name AS name, n.entity_type AS entity_type,
           n.normalized_name AS normalized_name, n.aliases AS aliases
    """
    with neo4j().session() as session:
        return Resolver([dict(r) for r in session.run(query)])


def upsert_document(meta: DocumentMeta) -> None:
    """The Document node every extracted fact ultimately hangs off."""
    query = f"""
    MERGE (d:{LABEL}:Document {{id: $id}})
    SET d.title = $title, d.url = $url, d.path = $path,
        d.source = $source, d.published_date = $published,
        d.category = $category, d.subcategory = $subcategory,
        d.entity_type = 'Document', d.updated_at = $now,
        d.created_at = coalesce(d.created_at, $now)
    """
    with neo4j().session() as session:
        session.run(query, id=meta.document_id, title=meta.title, url=meta.url,
                    path=meta.path, source=meta.source, published=meta.published_date,
                    category=meta.category, subcategory=meta.subcategory, now=_now())


def upsert_hierarchy(meta: DocumentMeta) -> int:
    """Hang the document under its category path. Costs no LLM tokens.

    The clipper already writes `category`, `subcategory` and `tags` into the
    frontmatter, so the taxonomy is sitting in metadata waiting to be used —
    asking a model to invent one would be paying tokens for a worse answer.

    Topics chain, so the path generalises beyond two levels: a third
    frontmatter level would extend the same chain rather than need new code.
    Tags hang off the document directly; they are labels, not a hierarchy, and
    pretending otherwise would invent a taxonomy the vault does not have.
    """
    levels = [value.strip() for value in (meta.category, meta.subcategory) if value.strip()]
    if not levels and not meta.tags:
        return 0

    now = _now()
    written = 0
    with neo4j().session() as session:
        parent_id = None
        for depth, name in enumerate(levels):
            # Path-scoped id: "AI" under "Work" is a different node from "AI"
            # under "Personal", and collapsing them would merge two taxonomies.
            topic_id = "topic:" + "/".join(levels[: depth + 1]).lower()
            session.run(
                f"""
                MERGE (t:{LABEL}:Topic {{id: $id}})
                SET t.name = $name, t.entity_type = 'Topic', t.depth = $depth,
                    t.updated_at = $now, t.created_at = coalesce(t.created_at, $now)
                """,
                id=topic_id, name=name, depth=depth, now=now,
            )
            if parent_id:
                session.run(
                    f"""
                    MATCH (p:{LABEL}:Topic {{id: $parent}})
                    MATCH (c:{LABEL}:Topic {{id: $child}})
                    MERGE (p)-[r:HAS_SUBTOPIC]->(c)
                    SET r.in_ontology = true, r.updated_at = $now
                    """,
                    parent=parent_id, child=topic_id, now=now,
                )
            parent_id = topic_id
            written += 1

        if parent_id:
            session.run(
                f"""
                MATCH (t:{LABEL}:Topic {{id: $topic}})
                MATCH (d:{LABEL}:Document {{id: $document}})
                MERGE (t)-[r:HAS_DOCUMENT]->(d)
                SET r.in_ontology = true, r.updated_at = $now
                """,
                topic=parent_id, document=meta.document_id, now=now,
            )

        for tag in {t.strip().lower() for t in meta.tags if t.strip()}:
            session.run(
                f"""
                MERGE (g:{LABEL}:Tag {{id: $id}})
                SET g.name = $name, g.entity_type = 'Tag', g.updated_at = $now,
                    g.created_at = coalesce(g.created_at, $now)
                WITH g
                MATCH (d:{LABEL}:Document {{id: $document}})
                MERGE (d)-[r:TAGGED]->(g)
                SET r.in_ontology = true, r.updated_at = $now
                """,
                id=f"tag:{tag}", name=tag, document=meta.document_id, now=now,
            )
            written += 1

    return written


def upsert_entities(resolutions: Sequence[tuple[Any, Any]]) -> int:
    """Write resolved entities. `resolutions` is (Resolution, ExtractedEntity).

    Aliases accumulate: every surface form seen for a node is kept, which is
    what makes the alias rung of resolution get better over time.
    """
    if not resolutions:
        return 0

    rows = []
    for resolution, candidate in resolutions:
        aliases = {a.strip() for a in (candidate.aliases or []) if a.strip()}
        if candidate.name != resolution.name:
            aliases.add(candidate.name)
        rows.append({
            "id": resolution.id,
            "name": resolution.name,
            "entity_type": resolution.entity_type,
            "normalized_name": resolution.normalized,
            "aliases": sorted(aliases),
            "description": (candidate.description or "")[:500],
            "resolution": resolution.explain(),
        })

    # The label has to be interpolated because Cypher cannot parameterise one.
    # It is safe: entity_type was validated against the ontology before it got
    # here, so the value is always one of a fixed, known set of identifiers.
    by_type: dict[str, list[dict]] = {}
    for row in rows:
        by_type.setdefault(row["entity_type"], []).append(row)

    written = 0
    with neo4j().session() as session:
        for entity_type, batch in by_type.items():
            if not schema.is_entity_type(entity_type):
                continue
            # `reduce` does the distinct-union inline. APOC is not installed on
            # Community by default and this is the only thing we would want it
            # for, so it is not worth the plugin.
            session.run(
                f"""
                UNWIND $rows AS row
                MERGE (n:{LABEL} {{id: row.id}})
                  ON CREATE SET n.created_at = $now
                SET n:{entity_type},
                    n.name = row.name,
                    n.entity_type = row.entity_type,
                    n.normalized_name = row.normalized_name,
                    n.description = CASE
                        WHEN row.description <> '' AND
                             (n.description IS NULL OR n.description = '')
                        THEN row.description ELSE n.description END,
                    n.resolution = row.resolution,
                    n.updated_at = $now,
                    n.aliases = reduce(
                        acc = [], x IN coalesce(n.aliases, []) + row.aliases |
                        CASE WHEN x IN acc OR x = row.name THEN acc ELSE acc + x END)
                """,
                rows=batch, now=_now(),
            )
            written += len(batch)
    return written


def upsert_relationships(
    edges: Sequence[tuple[str, str, str, Any, Any]],
    meta: DocumentMeta,
) -> int:
    """Write relationships with provenance.

    `edges` is (source_id, relation, target_id, ExtractedRelationship, Chunk).
    Each edge gains one evidence entry per source chunk. Re-extracting the
    same chunk replaces that chunk's entry instead of adding a duplicate.
    """
    min_confidence = tuned("graph.min_confidence", 0.55)
    now = _now()

    by_relation: dict[str, list[dict]] = {}
    for source_id, relation, target_id, extracted, chunk in edges:
        if extracted.confidence < min_confidence:
            continue
        evidence = {
            "document_id": meta.document_id,
            "document_title": meta.title,
            "url": meta.url,
            "chunk_id": chunk.chunk_id if chunk else "",
            "heading": chunk.heading if chunk else "",
            "text": extracted.evidence,
            "confidence": extracted.confidence,
            "extracted_at": now,
        }
        by_relation.setdefault(relation, []).append({
            "source_id": source_id,
            "target_id": target_id,
            "confidence": extracted.confidence,
            "evidence_key": f"{meta.document_id}:{evidence['chunk_id']}",
            "evidence_json": json.dumps(evidence, ensure_ascii=False),
        })

    written = 0
    with neo4j().session() as session:
        for relation, rows in by_relation.items():
            # An ontology relation is a known token. An open predicate is not,
            # so it must clear the allow-list before it can be interpolated —
            # this is the only place a model-authored string reaches Cypher as
            # syntax rather than as a parameter.
            in_ontology = schema.is_relationship(relation)
            if not in_ontology and not schema.is_safe_predicate(relation):
                log.warning("refusing unsafe predicate %r", relation[:60])
                continue
            session.run(
                f"""
                UNWIND $rows AS row
                MATCH (a:{LABEL} {{id: row.source_id}})
                MATCH (b:{LABEL} {{id: row.target_id}})
                MERGE (a)-[r:{relation}]->(b)
                  ON CREATE SET r.created_at = $now
                SET r.updated_at = $now,
                    r.in_ontology = $in_ontology,
                    r.evidence_keys = CASE
                        WHEN row.evidence_key IN coalesce(r.evidence_keys, [])
                        THEN r.evidence_keys
                        ELSE coalesce(r.evidence_keys, []) + row.evidence_key END,
                    r.evidence = CASE
                        WHEN row.evidence_key IN coalesce(r.evidence_keys, [])
                        THEN [i IN range(0, size(coalesce(r.evidence, [])) - 1) |
                              CASE WHEN r.evidence_keys[i] = row.evidence_key
                                   THEN row.evidence_json ELSE r.evidence[i] END]
                        ELSE coalesce(r.evidence, []) + row.evidence_json END,
                    r.source_documents = CASE
                        WHEN $document_id IN coalesce(r.source_documents, [])
                        THEN r.source_documents
                        ELSE coalesce(r.source_documents, []) + $document_id END,
                    r.confidence = CASE
                        WHEN coalesce(r.confidence, 0) > row.confidence
                        THEN r.confidence ELSE row.confidence END
                """,
                rows=rows, now=now, document_id=meta.document_id,
                in_ontology=in_ontology,
            )
            written += len(rows)
    return written


def link_document(entity_ids: Sequence[str], document_id: str) -> None:
    """MENTIONED_IN edges, so a node can list the articles it came from."""
    if not entity_ids:
        return
    with neo4j().session() as session:
        session.run(
            f"""
            MATCH (d:{LABEL}:Document {{id: $document_id}})
            UNWIND $ids AS id
            MATCH (n:{LABEL} {{id: id}})
            MERGE (n)-[m:MENTIONED_IN]->(d)
            SET m.updated_at = $now
            """,
            ids=list(set(entity_ids)), document_id=document_id, now=_now(),
        )


def delete_document_facts(document_id: str) -> None:
    """Withdraw one document's contribution to the graph.

    Evidence entries from this document are stripped from every edge. An edge
    left with no evidence at all had no other support, so it goes too. This
    document's MENTIONED_IN links go with them, because a re-extraction
    proposes its own entity set and `link_document` puts back whatever it
    still claims. Nodes orphaned by all of that are removed only if nothing
    else references them — a node mentioned by another article stays.

    Withdrawing the MENTIONED_IN links is what makes a rebuild idempotent. Left
    in place they are the one edge every stale entity keeps, so the orphan
    sweep below never collects anything and the graph silently accumulates the
    output of every prompt version it has ever run under.
    """
    with neo4j().session() as session:
        session.run(
            f"""
            MATCH (:{LABEL})-[r]->(:{LABEL})
            WHERE $document_id IN coalesce(r.source_documents, [])
            WITH r, [i IN range(0, size(r.evidence_keys) - 1)
                     WHERE NOT r.evidence_keys[i] STARTS WITH $prefix | i] AS keep
            SET r.evidence      = [i IN keep | r.evidence[i]],
                r.evidence_keys = [i IN keep | r.evidence_keys[i]],
                r.source_documents = [d IN r.source_documents WHERE d <> $document_id]
            """,
            document_id=document_id, prefix=f"{document_id}:",
        )
        session.run(
            f"MATCH (:{LABEL})-[r]->(:{LABEL}) "
            "WHERE r.evidence IS NOT NULL AND size(r.evidence) = 0 DELETE r"
        )
        session.run(
            f"""
            MATCH (:{LABEL})-[m:MENTIONED_IN]->(d:{LABEL}:Document {{id: $document_id}})
            DELETE m
            """,
            document_id=document_id,
        )
        session.run(
            f"""
            MATCH (n:{LABEL}) WHERE n.entity_type <> 'Document'
              AND NOT (n)--() DELETE n
            """
        )


def stats() -> dict[str, Any]:
    with neo4j().session() as session:
        nodes = session.run(
            f"MATCH (n:{LABEL}) WHERE n.entity_type <> 'Document' RETURN count(n) AS c"
        ).single()["c"]
        rels = session.run(
            f"MATCH (:{LABEL})-[r]->(:{LABEL}) WHERE type(r) <> 'MENTIONED_IN' "
            "RETURN count(r) AS c"
        ).single()["c"]
        by_type = {
            r["t"]: r["c"] for r in session.run(
                f"MATCH (n:{LABEL}) WHERE n.entity_type IS NOT NULL "
                "RETURN n.entity_type AS t, count(*) AS c ORDER BY c DESC"
            )
        }
        by_relation = {
            r["t"]: r["c"] for r in session.run(
                f"MATCH (:{LABEL})-[r]->(:{LABEL}) WHERE type(r) <> 'MENTIONED_IN' "
                "RETURN type(r) AS t, count(*) AS c ORDER BY c DESC"
            )
        }
    return {"nodes": nodes, "relationships": rels,
            "by_type": by_type, "by_relation": by_relation}


def wipe() -> None:
    """Delete every Siglum node. Leaves other tools' data in the database."""
    with neo4j().session() as session:
        session.run(f"MATCH (n:{LABEL}) DETACH DELETE n")


# ---------------------------------------------------------------------------
# Reads for the graph page
# ---------------------------------------------------------------------------

def get_node(entity_id: str) -> dict[str, Any] | None:
    """One entity with its aliases, description and source documents."""
    query = f"""
    MATCH (n:{LABEL} {{id: $id}})
    OPTIONAL MATCH (n)-[:MENTIONED_IN]->(d:{LABEL}:Document)
    WITH n, collect(DISTINCT d {{.id, .title, .url, .path}}) AS documents
    OPTIONAL MATCH (n)-[r]-(:{LABEL}) WHERE type(r) <> 'MENTIONED_IN'
    RETURN n {{.id, .name, .entity_type, .description, .aliases,
               .normalized_name, .resolution, .created_at, .updated_at}} AS node,
           documents, count(r) AS degree
    """
    with neo4j().session() as session:
        row = session.run(query, id=entity_id).single()
    if not row or not row["node"]:
        return None
    return {**dict(row["node"]), "documents": [dict(d) for d in row["documents"] if d],
            "degree": row["degree"]}


def get_edge(source_id: str, relation: str, target_id: str) -> dict[str, Any] | None:
    """One relationship with every evidence entry that supports it."""
    if not schema.is_relationship(relation):
        return None
    query = f"""
    MATCH (a:{LABEL} {{id: $source}})-[r:{relation}]->(b:{LABEL} {{id: $target}})
    RETURN a {{.id, .name, .entity_type}} AS source,
           b {{.id, .name, .entity_type}} AS target,
           r.confidence AS confidence, r.evidence AS evidence,
           r.source_documents AS source_documents,
           r.created_at AS created_at, r.updated_at AS updated_at
    """
    with neo4j().session() as session:
        row = session.run(query, source=source_id, target=target_id).single()
    if not row:
        return None

    evidence = []
    for entry in row["evidence"] or []:
        try:
            evidence.append(json.loads(entry))
        except (json.JSONDecodeError, TypeError):
            continue

    return {
        "source": dict(row["source"]), "target": dict(row["target"]),
        "relation": relation, "confidence": row["confidence"],
        "evidence": evidence, "source_documents": row["source_documents"] or [],
        "created_at": row["created_at"], "updated_at": row["updated_at"],
    }


# Taxonomy scaffolding, not extracted facts. Kept off the plate by default:
# mixed in unasked they outnumber the entities on a small vault and turn the
# graph into a file tree.
HIERARCHY_TYPES = ("Topic", "Tag")


def overview(node_types: list[str] | None = None,
             relation_types: list[str] | None = None,
             document_id: str | None = None,
             search: str | None = None,
             min_degree: int = 1,
             limit: int = 250,
             include_hierarchy: bool = False,
             include_documents: bool = False) -> dict[str, Any]:
    """A filtered slice of the graph for the visualisation.

    Capped and ordered by degree so the canvas gets the structurally important
    nodes rather than an arbitrary 250. Rendering the whole graph unfiltered is
    the thing the spec explicitly rules out.
    """
    conditions = ["n.entity_type <> 'Document'"]
    if not include_hierarchy:
        conditions.append("NOT n.entity_type IN $hierarchy_types")
    params: dict[str, Any] = {"limit": limit, "hierarchy_types": list(HIERARCHY_TYPES)}

    if node_types:
        conditions.append("n.entity_type IN $node_types")
        params["node_types"] = node_types
    if search:
        conditions.append("(toLower(n.name) CONTAINS toLower($search) OR "
                          "any(a IN coalesce(n.aliases, []) "
                          "WHERE toLower(a) CONTAINS toLower($search)))")
        params["search"] = search
    if document_id:
        conditions.append("EXISTS { MATCH (n)-[:MENTIONED_IN]->(:Document {id: $document_id}) }")
        params["document_id"] = document_id

    where = " AND ".join(conditions)
    # Entities with no relationships are real extractions, but they are noise on
    # a plate: they carry no structure, and dozens of them scattered by the
    # charge force squeeze the connected core into an illegible knot. They stay
    # reachable through search, which passes min_degree=0.
    params["min_degree"] = min_degree
    node_query = f"""
    MATCH (n:{LABEL}) WHERE {where}
    OPTIONAL MATCH (n)-[r]-(:{LABEL}) WHERE type(r) <> 'MENTIONED_IN'
    WITH n, count(r) AS degree
    WHERE degree >= $min_degree
    ORDER BY degree DESC
    LIMIT $limit
    RETURN n {{.id, .name, .entity_type, .description, .aliases}} AS node, degree,
           [(n)-[:MENTIONED_IN]->(d:{LABEL}:Document) | d.id] AS document_ids
    """
    with neo4j().session() as session:
        nodes = [{**dict(r["node"]), "degree": r["degree"],
                  "document_ids": r["document_ids"] or []}
                 for r in session.run(node_query, **params)]
        ids = [n["id"] for n in nodes]

        edges = []
        if ids:
            rel_filter = ""
            edge_params: dict[str, Any] = {"ids": ids}
            if relation_types:
                allowed = [r for r in relation_types if schema.is_relationship(r)]
                if not allowed:
                    return {"nodes": nodes, "edges": []}
                rel_filter = ":" + "|".join(allowed)

            edge_query = f"""
            MATCH (a:{LABEL})-[r{rel_filter}]->(b:{LABEL})
            WHERE a.id IN $ids AND b.id IN $ids AND type(r) <> 'MENTIONED_IN'
            RETURN a.id AS source, b.id AS target, type(r) AS relation,
                   coalesce(r.confidence, 0.5) AS confidence,
                   size(coalesce(r.evidence, [])) AS evidence_count,
                   coalesce(r.source_documents, []) AS source_documents
            """
            edges = [dict(r) for r in session.run(edge_query, **edge_params)]

        # An edge is cross-document when its endpoints share no source file.
        # That is the join the reader is looking for: the place where something
        # said in one article connects to something said in another.
        # An entity in more than one document is where two articles actually
        # meet. Entity resolution merged them into one node, so the join is the
        # node itself, not an edge between two per-document copies — which is
        # why `cross_document` below is usually empty on a well-resolved graph
        # and this flag is the one worth looking at.
        for node in nodes:
            node["shared"] = len(set(node["document_ids"])) > 1

        membership = {n["id"]: set(n["document_ids"]) for n in nodes}
        for edge in edges:
            left = membership.get(edge["source"], set())
            right = membership.get(edge["target"], set())
            edge["cross_document"] = bool(left and right and not (left & right))

        if include_documents:
            # Source nodes are the roots, so they are fetched unconditionally —
            # a degree filter tuned for entities would drop the very thing the
            # view is organised around.
            doc_rows = session.run(
                f"""
                MATCH (d:{LABEL}:Document)
                RETURN d {{.id, .title, .path, .url, .source, .published_date,
                          .category, .subcategory}} AS doc,
                       count {{ (d)<-[:MENTIONED_IN]-(:{LABEL}) }} AS mentions
                """
            )
            documents = [dict(r["doc"]) | {"mentions": r["mentions"]} for r in doc_rows]
            nodes += [{
                "id": d["id"],
                "name": d.get("title") or d.get("path") or d["id"],
                "entity_type": "Document",
                "description": d.get("path", ""),
                "aliases": [],
                "degree": d["mentions"],
                "document_ids": [d["id"]],
            } for d in documents]

            if ids:
                doc_ids = [d["id"] for d in documents]
                mention_rows = session.run(
                    f"""
                    MATCH (n:{LABEL})-[:MENTIONED_IN]->(d:{LABEL}:Document)
                    WHERE n.id IN $ids AND d.id IN $doc_ids
                    RETURN d.id AS source, n.id AS target
                    """,
                    ids=ids, doc_ids=doc_ids,
                )
                edges += [{
                    "source": r["source"], "target": r["target"],
                    "relation": "MENTIONS", "confidence": 1.0,
                    "evidence_count": 0, "source_documents": [r["source"]],
                    "cross_document": False, "provenance": True,
                } for r in mention_rows]

    for edge in edges:
        edge.setdefault("provenance", False)

    return {"nodes": nodes, "edges": edges,
            "truncated": len(nodes) >= limit}


def search_entities(term: str, limit: int = 20) -> list[dict[str, Any]]:
    """Entity search for the graph page's search box."""
    query = f"""
    MATCH (n:{LABEL}) WHERE n.entity_type <> 'Document'
      AND (toLower(n.name) CONTAINS toLower($term)
           OR any(a IN coalesce(n.aliases, []) WHERE toLower(a) CONTAINS toLower($term)))
    OPTIONAL MATCH (n)-[r]-(:{LABEL}) WHERE type(r) <> 'MENTIONED_IN'
    WITH n, count(r) AS degree
    ORDER BY degree DESC
    LIMIT $limit
    RETURN n {{.id, .name, .entity_type, .description, .aliases}} AS node, degree
    """
    with neo4j().session() as session:
        return [{**dict(r["node"]), "degree": r["degree"]}
                for r in session.run(query, term=term, limit=limit)]


def document_entities(document_id: str) -> list[dict[str, Any]]:
    """Every entity extracted from one document."""
    query = f"""
    MATCH (n:{LABEL})-[:MENTIONED_IN]->(:{LABEL}:Document {{id: $id}})
    RETURN n {{.id, .name, .entity_type, .description}} AS node
    ORDER BY n.name
    """
    with neo4j().session() as session:
        return [dict(r["node"]) for r in session.run(query, id=document_id)]
