"""
Ingestion pipeline.

scan -> read -> hash -> compare against the registry -> chunk -> index.

The hash comparison is the whole idempotency story: unchanged files never
reach the embedder, the extractor or Neo4j, so `ingest` is safe to run on a
timer. Only when the content hash moves does a document get reprocessed, and
reprocessing deletes the old chunks first so a shrinking document does not
leave orphans behind.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from ..config.settings import get_settings, tuned
from ..models.schemas import IngestReport
from ..services.stores import registry
from ..vector import index as vector_index
from . import chunker, vault

log = logging.getLogger("siglum.ingest")


def ingest(force: bool = False, limit: int | None = None) -> IngestReport:
    """Bring the index in line with the vault.

    Args:
        force: reprocess every document even if its hash is unchanged.
        limit: stop after this many *processed* documents. For smoke tests.
    """
    started = time.monotonic()
    settings = get_settings()
    vault_path = settings.vault
    reg = registry()
    report = IngestReport()

    if not vault_path.is_dir():
        report.errors.append(f"vault not found: {vault_path}")
        return report

    vector_index.ensure_collection()

    # The registry records which documents are indexed; Qdrant holds the actual
    # vectors. Those can disagree — the collection was renamed, its volume was
    # dropped, someone deleted it by hand. Because skipping is driven purely by
    # the content hash, that disagreement is silent: every document looks
    # "unchanged" and ingestion writes nothing into an empty index. Detect the
    # mismatch and rebuild instead.
    if not force and reg.stats()["documents"] and vector_index.count() == 0:
        log.warning("registry lists documents but the collection is empty; reindexing")
        force = True

    min_words = tuned("ingest.min_words", 120)
    seen_paths: set[str] = set()
    processed = 0

    for path in vault.scan(vault_path):
        report.scanned += 1
        try:
            meta, body = vault.read(vault_path, path)
        except Exception as exc:
            report.failed += 1
            report.errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
            log.exception("failed reading %s", path)
            continue

        seen_paths.add(meta.path)

        if meta.word_count < min_words:
            report.skipped += 1
            report.documents.append({"path": meta.path, "status": "skipped",
                                     "reason": f"{meta.word_count} words < {min_words}"})
            continue

        known = reg.hash_of(meta.document_id)
        if known == meta.content_hash and not force:
            report.unchanged += 1
            continue

        if limit is not None and processed >= limit:
            break

        try:
            chunks = chunker.chunk(meta, body)
            if known is not None:
                # Existing document: clear old points so a shorter revision
                # does not leave the tail of the previous one behind.
                vector_index.delete_document(meta.document_id)

            written = vector_index.upsert(chunks, meta={
                "category": meta.category,
                "subcategory": meta.subcategory,
                "source": meta.source,
                "tags": meta.tags,
                "published_date": meta.published_date,
            })
            reg.upsert(meta.model_dump(mode="json"), chunk_count=written)

            report.chunks_written += written
            processed += 1
            status = "updated" if known else "new"
            setattr(report, status, getattr(report, status) + 1)
            report.documents.append({
                "path": meta.path, "document_id": meta.document_id,
                "title": meta.title, "status": status, "chunks": written,
                "graph_candidate": vault.wants_graph(meta),
            })
            log.info("%s %s (%d chunks)", status, meta.path, written)

        except Exception as exc:
            report.failed += 1
            report.errors.append(f"{meta.path}: {type(exc).__name__}: {exc}")
            log.exception("failed ingesting %s", meta.path)

    _prune_deleted(seen_paths, report)
    report.duration_seconds = round(time.monotonic() - started, 2)
    return report


def _prune_deleted(seen_paths: set[str], report: IngestReport) -> None:
    """Drop index entries for files no longer in the vault."""
    reg = registry()
    for path, document_id in reg.known_paths().items():
        if path in seen_paths:
            continue
        try:
            vector_index.delete_document(document_id)
            reg.delete(document_id)
            report.documents.append({"path": path, "status": "removed"})
            log.info("removed %s (gone from vault)", path)
        except Exception as exc:
            report.errors.append(f"prune {path}: {exc}")


def graph_candidates() -> list[tuple[str, Path]]:
    """Documents that qualify for graph extraction and have not had it yet."""
    vault_path = get_settings().vault
    out = []
    for record in registry().all_documents():
        if record["graph_extracted"]:
            continue
        path = vault_path / record["path"]
        if path.is_file():
            meta, _ = vault.read(vault_path, path)
            if vault.wants_graph(meta):
                out.append((record["document_id"], path))
    return out
