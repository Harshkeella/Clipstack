"""
Qdrant index: dense + sparse in one collection.

Both representations live on the same point under named vectors, so a chunk is
stored once and reachable two ways. Dense catches paraphrase ("how do I make
retrieval better" -> a chunk about reranking); sparse BM25 catches the exact
tokens dense embeddings blur — model names, package names, `HNSW`, `bge-small`,
version numbers.

fastembed does both. It is already installed, runs ONNX on CPU, and ships
`Qdrant/bm25`, which produces genuine BM25 term weights rather than a learned
approximation of them. Qdrant applies the IDF half server-side.

Point ids are UUID5 of the chunk id, so re-indexing the same chunk overwrites
its point instead of adding a second copy. That is what makes ingestion
idempotent at the vector layer.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Iterable, Sequence

from qdrant_client import models

from ..config.settings import get_settings
from ..models.schemas import Chunk
from ..services.stores import qdrant

log = logging.getLogger("siglum.vector")

DENSE = "dense"
SPARSE = "sparse"
NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")

_dense_model = None
_sparse_model = None


def _models() -> tuple[Any, Any]:
    """Load the embedding models once, on first use.

    Deferred because importing fastembed pulls in ONNX runtime and the first
    call downloads ~150MB. The API should boot without paying for that.
    """
    global _dense_model, _sparse_model
    if _dense_model is None:
        from fastembed import SparseTextEmbedding, TextEmbedding

        settings = get_settings()
        log.info("loading embedding models (first run downloads them)")
        _dense_model = TextEmbedding(model_name=settings.embed_model)
        _sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
    return _dense_model, _sparse_model


def dense_dim() -> int:
    dense, _ = _models()
    return int(next(iter(dense.embed(["probe"]))).shape[0])


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(NAMESPACE, chunk_id))


def ensure_collection(recreate: bool = False) -> None:
    """Create the collection if absent. Idempotent."""
    client = qdrant()
    name = get_settings().qdrant_collection

    if recreate and client.collection_exists(name):
        client.delete_collection(name)

    if client.collection_exists(name):
        return

    client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE: models.VectorParams(size=dense_dim(), distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            # IDF lives server-side: term rarity is a property of the corpus,
            # so it has to be computed where the whole corpus is.
            SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    # Filterable fields. Without an index Qdrant still filters, just slowly.
    for field in ("document_id", "category", "subcategory", "source"):
        client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(name, "tags", models.PayloadSchemaType.KEYWORD)
    log.info("created collection %s", name)


def _embed_text(chunk: Chunk) -> str:
    """What actually gets embedded.

    The heading path is prepended so a chunk reading "They used 8000 GPUs"
    still carries the fact that it sits under "Training Infrastructure".
    Without it, chunks torn from their section retrieve badly.
    """
    prefix = " > ".join(chunk.heading_path)
    return f"{prefix}\n\n{chunk.text}" if prefix else chunk.text


def upsert(chunks: Sequence[Chunk], meta: dict[str, Any] | None = None) -> int:
    """Embed and store chunks. Overwrites points with the same chunk id."""
    if not chunks:
        return 0

    dense_model, sparse_model = _models()
    texts = [_embed_text(c) for c in chunks]

    dense_vectors = list(dense_model.embed(texts))
    sparse_vectors = list(sparse_model.embed(texts))
    extra = meta or {}

    points = [
        models.PointStruct(
            id=point_id(chunk.chunk_id),
            vector={
                DENSE: dense.tolist(),
                SPARSE: models.SparseVector(
                    indices=sparse.indices.tolist(), values=sparse.values.tolist()
                ),
            },
            payload={
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "position": chunk.position,
                "heading": chunk.heading,
                "heading_path": chunk.heading_path,
                "text": chunk.text,
                "word_count": chunk.word_count,
                "title": chunk.title,
                "source_url": chunk.source_url,
                **extra,
            },
        )
        for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors)
    ]

    qdrant().upsert(get_settings().qdrant_collection, points=points, wait=True)
    return len(points)


def delete_document(document_id: str) -> None:
    """Drop every chunk of a document.

    Needed when a document shrinks: re-upserting overwrites chunks 0..n but
    would leave orphaned points from the longer previous version behind.
    """
    qdrant().delete(
        get_settings().qdrant_collection,
        points_selector=models.FilterSelector(
            filter=models.Filter(must=[
                models.FieldCondition(key="document_id",
                                      match=models.MatchValue(value=document_id))
            ])
        ),
        wait=True,
    )


def _hits_to_dicts(hits: Iterable[Any], method: str) -> list[dict[str, Any]]:
    out = []
    for rank, hit in enumerate(hits, start=1):
        payload = dict(hit.payload or {})
        payload["score"] = float(hit.score)
        payload["rank"] = rank
        payload["method"] = method
        out.append(payload)
    return out


def search_dense(query: str, limit: int = 30,
                 flt: models.Filter | None = None) -> list[dict[str, Any]]:
    dense_model, _ = _models()
    vector = next(iter(dense_model.query_embed(query))).tolist()
    hits = qdrant().query_points(
        get_settings().qdrant_collection,
        query=vector, using=DENSE, limit=limit,
        query_filter=flt, with_payload=True,
    ).points
    return _hits_to_dicts(hits, "dense")


def search_sparse(query: str, limit: int = 30,
                  flt: models.Filter | None = None) -> list[dict[str, Any]]:
    _, sparse_model = _models()
    sparse = next(iter(sparse_model.query_embed(query)))
    hits = qdrant().query_points(
        get_settings().qdrant_collection,
        query=models.SparseVector(indices=sparse.indices.tolist(),
                                  values=sparse.values.tolist()),
        using=SPARSE, limit=limit, query_filter=flt, with_payload=True,
    ).points
    return _hits_to_dicts(hits, "bm25")


def get_chunk(chunk_id: str) -> dict[str, Any] | None:
    records = qdrant().retrieve(get_settings().qdrant_collection,
                                ids=[point_id(chunk_id)], with_payload=True)
    return dict(records[0].payload) if records else None


def chunks_for_document(document_id: str) -> list[dict[str, Any]]:
    records, _ = qdrant().scroll(
        get_settings().qdrant_collection,
        scroll_filter=models.Filter(must=[
            models.FieldCondition(key="document_id",
                                  match=models.MatchValue(value=document_id))
        ]),
        limit=1000, with_payload=True,
    )
    return sorted((dict(r.payload) for r in records),
                  key=lambda p: p.get("position", 0))


def count() -> int:
    name = get_settings().qdrant_collection
    if not qdrant().collection_exists(name):
        return 0
    return int(qdrant().count(name).count)
