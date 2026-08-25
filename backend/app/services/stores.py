"""
Qdrant and Neo4j connections.

Both are lazy singletons: nothing connects at import time, so the API boots
even when a store is down and /health reports which one.

Neo4j namespacing: every node Siglum creates carries the extra `:LABEL` label
and every query filters on it. The database already holds unrelated nodes
(:Entity, :Tag, :Source) from another tool, and Community Edition gives you
one database. The marker label is the cheap way to share it without collisions.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from neo4j import Driver, GraphDatabase
from qdrant_client import QdrantClient

from ..config.settings import get_settings

log = logging.getLogger("siglum.stores")

LABEL = "SIG"  # marker label scoping every Siglum node


@lru_cache(maxsize=1)
def qdrant() -> QdrantClient:
    return QdrantClient(url=get_settings().qdrant_url, timeout=30)


@lru_cache(maxsize=1)
def neo4j() -> Driver:
    s = get_settings()
    return GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password))


@lru_cache(maxsize=1)
def registry():
    from .registry import Registry
    return Registry(get_settings().registry_db)


def init_neo4j() -> None:
    """Constraints and indexes. Idempotent — safe to call on every boot."""
    statements = [
        f"CREATE CONSTRAINT nr_entity_id IF NOT EXISTS "
        f"FOR (n:{LABEL}) REQUIRE n.id IS UNIQUE",
        f"CREATE INDEX nr_entity_norm IF NOT EXISTS "
        f"FOR (n:{LABEL}) ON (n.normalized_name)",
        f"CREATE INDEX nr_entity_type IF NOT EXISTS "
        f"FOR (n:{LABEL}) ON (n.entity_type)",
    ]
    with neo4j().session() as session:
        for stmt in statements:
            try:
                session.run(stmt)
            except Exception as exc:
                log.warning("neo4j init failed for %r: %s", stmt, exc)


def health() -> dict:
    """Per-store reachability. Never raises; the API reports what it finds."""
    out: dict = {}

    try:
        collections = [c.name for c in qdrant().get_collections().collections]
        out["qdrant"] = {"ok": True, "collections": collections}
    except Exception as exc:
        out["qdrant"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        with neo4j().session() as session:
            nodes = session.run(f"MATCH (n:{LABEL}) RETURN count(n) AS c").single()["c"]
            rels = session.run(
                f"MATCH (:{LABEL})-[r]->(:{LABEL}) RETURN count(r) AS c"
            ).single()["c"]
        out["neo4j"] = {"ok": True, "nodes": nodes, "relationships": rels}
    except Exception as exc:
        out["neo4j"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        out["registry"] = {"ok": True, **registry().stats()}
    except Exception as exc:
        out["registry"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    return out
