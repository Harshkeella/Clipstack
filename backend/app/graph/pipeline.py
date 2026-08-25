"""
Graph build pipeline.

    chunks -> LLM extraction -> ontology validation -> entity resolution
           -> relationship dedup -> Neo4j upsert

The ordering matters. Validation runs before resolution so a hallucinated type
never gets to mint a node. Resolution runs before upsert so the same company
under three spellings becomes one node rather than three. Dedup runs last,
because two windows of the same article routinely state the same fact twice
and only the resolved ids reveal that they are the same edge.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from ..extraction import extractor
from ..extraction.models import Extraction
from ..ingestion import chunker, vault
from ..models.schemas import Chunk, DocumentMeta
from ..ontology import schema
from ..services.stores import registry
from . import store
from .resolver import Resolver

log = logging.getLogger("siglum.graph.pipeline")


def build_document(meta: DocumentMeta, chunks: list[Chunk],
                   resolver: Resolver | None = None) -> dict[str, Any]:
    """Extract one document into the graph. Returns a per-document report."""
    started = time.monotonic()
    resolver = resolver or store.load_resolver()

    store.upsert_document(meta)
    # Taxonomy first, from frontmatter. Free, deterministic, and it stands even
    # when extraction returns nothing for a thin document.
    topics_written = store.upsert_hierarchy(meta)
    merged, per_window = extractor.extract_document(chunks)

    # -- resolve entities -------------------------------------------------
    resolutions: dict[str, Any] = {}          # lowercased surface name -> Resolution
    entity_rows: list[tuple[Any, Any]] = []
    for candidate in merged.entities:
        key = candidate.name.lower()
        if key in resolutions:
            continue
        resolution = resolver.resolve(candidate.name, candidate.type)
        resolutions[key] = resolution
        entity_rows.append((resolution, candidate))

    nodes_written = store.upsert_entities(entity_rows)

    # -- resolve and dedup relationships ----------------------------------
    seen: set[tuple[str, str, str, str]] = set()
    edges: list[tuple[str, str, str, Any, Any]] = []
    dropped: list[str] = []

    for extraction, window in per_window:
        chunk = window[0] if window else None
        for rel in extraction.relationships:
            source = resolutions.get(rel.source.lower())
            target = resolutions.get(rel.target.lower())
            if not source or not target:
                dropped.append(f"{rel.source} -{rel.relation}-> {rel.target}: unresolved")
                continue

            # Re-check after resolution: resolution can change an endpoint's
            # type when a name merges onto an existing node of another type,
            # and that can turn a legal triple illegal. Open predicates have no
            # domain/range to re-check, so they skip this the same way they
            # skipped it during extraction.
            if rel.in_ontology:
                ok, reason = schema.validate(source.entity_type, rel.relation,
                                             target.entity_type)
                if not ok:
                    dropped.append(f"{rel.source} -{rel.relation}-> {rel.target}: {reason}")
                    continue

            if source.id == target.id:
                dropped.append(f"{rel.relation}: self-loop on {source.name}")
                continue

            key = (source.id, rel.relation, target.id,
                   chunk.chunk_id if chunk else "")
            if key in seen:
                continue
            seen.add(key)
            edges.append((source.id, rel.relation, target.id, rel, chunk))

    # A refused API call and a triple the ontology threw out are different
    # failures with different fixes, and lumping them together reads as "the
    # schema is too strict" when the real answer is "half the article was
    # never sent". `llm: ` is set at the single place a call failure is caught.
    call_failures = [r for r in merged.rejected if r.startswith("llm: ")]
    ontology_rejects = [r for r in merged.rejected if not r.startswith("llm: ")]

    rels_written = store.upsert_relationships(edges, meta)
    store.link_document([r.id for r in resolutions.values()], meta.document_id)
    registry().mark_graph_extracted(meta.document_id)

    return {
        "document_id": meta.document_id,
        "title": meta.title,
        "windows": len(per_window),
        "windows_failed": len(call_failures),
        "topics_written": topics_written,
        "open_predicates": sorted({r.relation for r in merged.relationships
                                   if not r.in_ontology}),
        "entities_proposed": len(merged.entities),
        "entities_written": nodes_written,
        "relationships_proposed": len(merged.relationships),
        "relationships_written": rels_written,
        "rejected_by_ontology": len(ontology_rejects),
        "dropped_after_resolution": len(dropped),
        "samples": {
            "failed": call_failures[:3],
            "rejected": ontology_rejects[:5],
            "dropped": dropped[:5],
            "merges": [r.explain() for r in resolutions.values()
                       if r.matched_existing][:5],
        },
        "seconds": round(time.monotonic() - started, 1),
    }


def build(limit: int | None = None, force: bool = False) -> dict[str, Any]:
    """Extract every qualifying document that has not been extracted yet."""
    from ..config.settings import get_settings

    vault_path = get_settings().vault
    resolver = store.load_resolver()
    reports: list[dict[str, Any]] = []
    errors: list[str] = []

    for record in registry().all_documents():
        if record["graph_extracted"] and not force:
            continue
        path = vault_path / record["path"]
        if not path.is_file():
            continue

        try:
            meta, body = vault.read(vault_path, path)
        except Exception as exc:
            errors.append(f"{record['path']}: {exc}")
            continue

        if not vault.wants_graph(meta):
            continue

        if force:
            store.delete_document_facts(meta.document_id)

        try:
            reports.append(build_document(meta, chunker.chunk(meta, body), resolver))
        except Exception as exc:
            log.exception("graph build failed for %s", meta.path)
            errors.append(f"{meta.path}: {type(exc).__name__}: {exc}")

        if limit is not None and len(reports) >= limit:
            break

    # A window whose API call was refused contributed nothing. Left in the
    # per-document detail it goes unread, and the run looks like a success that
    # simply found few facts — so it is promoted to a top-level error.
    windows_failed = sum(r["windows_failed"] for r in reports)
    if windows_failed:
        sample = next((r["samples"]["failed"][0] for r in reports if r["samples"]["failed"]), "")
        errors.append(
            f"{windows_failed} of {sum(r['windows'] for r in reports)} sections were never "
            f"extracted — the model refused the call. Entities and relationships from them "
            f"are missing. First failure: {sample[:300]}"
        )

    return {
        "documents": reports,
        "errors": errors,
        "totals": {
            "documents": len(reports),
            "entities": sum(r["entities_written"] for r in reports),
            "relationships": sum(r["relationships_written"] for r in reports),
            "rejected": sum(r["rejected_by_ontology"] for r in reports),
            "windows_failed": windows_failed,
        },
        "graph": store.stats(),
    }
