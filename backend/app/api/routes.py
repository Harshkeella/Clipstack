"""
HTTP API.

Thin layer: parse, delegate, serialise. Every endpoint's real work lives in a
service module, so the pipeline is testable without a running server — which
is how every phase test so far has been able to run.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..config.settings import get_settings
from ..generation import answer as answer_service
from ..generation import llm
from ..graph import pipeline as graph_pipeline
from ..graph import store as graph_store
from ..ingestion import pipeline as ingest_pipeline
from ..ontology import schema
from ..retrieval import graph_retrieval
from ..retrieval import pipeline as retrieval_pipeline
from ..services.stores import registry
from ..vector import index as vector_index

log = logging.getLogger("siglum.api")
router = APIRouter(prefix="/api")


# ---------------------------------------------------------------------------
# Ingestion and documents
# ---------------------------------------------------------------------------

class IngestRequest(BaseModel):
    force: bool = False
    limit: int | None = None
    build_graph: bool = Field(
        default=False,
        description="Also run LLM graph extraction on qualifying documents.",
    )


@router.post("/ingest")
def ingest(request: IngestRequest) -> dict[str, Any]:
    """Scan the vault and index anything new or changed."""
    report = ingest_pipeline.ingest(force=request.force, limit=request.limit)
    payload: dict[str, Any] = {"ingest": report.model_dump()}

    if request.build_graph:
        if not llm.available():
            payload["graph"] = {"skipped": "no LLM API key configured"}
        else:
            payload["graph"] = graph_pipeline.build(limit=request.limit,
                                                    force=request.force)
    return payload


@router.post("/graph/build")
def build_graph(limit: int | None = None, force: bool = False) -> dict[str, Any]:
    """Run graph extraction over qualifying documents."""
    if not llm.available():
        raise HTTPException(503, "No LLM API key configured. Set GROQ_API_KEY in .env.")
    return graph_pipeline.build(limit=limit, force=force)


@router.get("/documents")
def documents() -> dict[str, Any]:
    return {"documents": registry().all_documents(), "stats": registry().stats()}


@router.get("/documents/{document_id}")
def document(document_id: str) -> dict[str, Any]:
    record = registry().get(document_id)
    if not record:
        raise HTTPException(404, f"No document {document_id}")
    return {
        **record,
        "chunks": vector_index.chunks_for_document(document_id),
        "entities": graph_store.document_entities(document_id),
    }


@router.get("/sources/{document_id}")
def sources(document_id: str) -> dict[str, Any]:
    """A document plus its chunks — what a source card links through to."""
    record = registry().get(document_id)
    if not record:
        raise HTTPException(404, f"No document {document_id}")
    return {"document": record, "chunks": vector_index.chunks_for_document(document_id)}


# ---------------------------------------------------------------------------
# Search and chat
# ---------------------------------------------------------------------------

class SearchRequest(BaseModel):
    query: str
    top_k: int = 10


@router.post("/search")
def search(request: SearchRequest) -> dict[str, Any]:
    """Retrieval without generation. The debugging endpoint."""
    if not request.query.strip():
        raise HTTPException(422, "Empty query")
    result = retrieval_pipeline.retrieve(request.query, top_k=request.top_k)
    return {
        "query": request.query,
        "plan": result["plan"].to_dict(),
        "evidence": result["evidence"],
        "graph_facts": result["graph_facts"],
        "trace": result["trace"],
    }


class ChatRequest(BaseModel):
    message: str
    conversation_id: str | None = None
    top_k: int | None = None
    stream: bool = True


@router.post("/chat")
def chat(request: ChatRequest):
    """Grounded answer with citations. Streams by default."""
    if not request.message.strip():
        raise HTTPException(422, "Empty message")

    conversation_id = request.conversation_id
    if conversation_id:
        registry().add_message(conversation_id, "user", request.message)

    if not request.stream:
        result = answer_service.answer(request.message, top_k=request.top_k)
        if conversation_id:
            registry().add_message(conversation_id, "assistant", result["answer"], {
                "sources": result["sources"],
                "graph_paths": result["graph_paths"],
                "retrieval_summary": result["retrieval_summary"],
            })
        return result

    def events():
        collected: list[str] = []
        final: dict[str, Any] = {}
        try:
            for event in answer_service.answer_stream(request.message,
                                                      top_k=request.top_k):
                if event["type"] == "token":
                    collected.append(event["text"])
                elif event["type"] in ("retrieval", "done"):
                    final.update(event)
                yield f"data: {json.dumps(event, default=str)}\n\n"
        except Exception as exc:
            log.exception("chat stream failed")
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

        # Persist after the stream closes: a half-written answer is still
        # worth keeping, so this runs even when generation errored midway.
        if conversation_id and collected:
            try:
                registry().add_message(conversation_id, "assistant",
                                       "".join(collected), {
                    "sources": final.get("sources", []),
                    "graph_paths": final.get("graph_paths", []),
                    "retrieval_summary": final.get("retrieval_summary", {}),
                })
            except Exception:
                log.exception("failed persisting assistant message")

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                 "Connection": "keep-alive"},
    )


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------

@router.get("/conversations")
def conversations() -> dict[str, Any]:
    return {"conversations": registry().conversations()}


@router.get("/conversations/{conversation_id}")
def conversation(conversation_id: str) -> dict[str, Any]:
    record = registry().conversation(conversation_id)
    if not record:
        raise HTTPException(404, f"No conversation {conversation_id}")
    return record


@router.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: str) -> dict[str, Any]:
    registry().delete_conversation(conversation_id)
    return {"ok": True}


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

@router.get("/graph")
def graph(
    node_types: str | None = Query(None, description="Comma-separated entity types"),
    relation_types: str | None = Query(None, description="Comma-separated relations"),
    document_id: str | None = None,
    search: str | None = None,
    min_degree: int = Query(1, ge=0, le=10,
                            description="0 includes entities with no relationships"),
    limit: int = Query(250, ge=1, le=2000),
    include_hierarchy: bool = Query(False,
                                    description="Include Topic/Tag taxonomy nodes"),
    include_documents: bool = Query(False,
                                    description="Include source documents as root nodes"),
) -> dict[str, Any]:
    """A filtered slice of the graph for the canvas."""
    return graph_store.overview(
        node_types=_split(node_types),
        relation_types=_split(relation_types),
        document_id=document_id,
        search=search,
        # A search is a deliberate hunt for one entity, so it has to be able to
        # reach an unconnected one.
        min_degree=0 if search else min_degree,
        limit=limit,
        include_hierarchy=include_hierarchy,
        include_documents=include_documents,
    )


@router.get("/graph/stats")
def graph_stats() -> dict[str, Any]:
    return graph_store.stats()


@router.get("/graph/search")
def graph_search(q: str, limit: int = 20) -> dict[str, Any]:
    return {"results": graph_store.search_entities(q, limit=limit)}


@router.get("/graph/node/{entity_id}")
def graph_node(entity_id: str, hops: int = Query(1, ge=1, le=3)) -> dict[str, Any]:
    node = graph_store.get_node(entity_id)
    if not node:
        raise HTTPException(404, f"No entity {entity_id}")
    return {"node": node, "neighbourhood": graph_retrieval.neighbourhood(entity_id, hops)}


@router.get("/graph/edge")
def graph_edge(source: str, relation: str, target: str) -> dict[str, Any]:
    """One relationship with all of its evidence. Answers 'why does this exist?'."""
    edge = graph_store.get_edge(source, relation, target)
    if not edge:
        raise HTTPException(404, f"No {relation} edge from {source} to {target}")
    return edge


@router.get("/ontology")
def ontology() -> dict[str, Any]:
    return schema.describe()


# ---------------------------------------------------------------------------
# Status and evaluation
# ---------------------------------------------------------------------------

@router.get("/stats")
def stats() -> dict[str, Any]:
    """Everything the sidebar shows."""
    settings = get_settings()
    try:
        graph = graph_store.stats()
    except Exception as exc:
        graph = {"nodes": 0, "relationships": 0, "error": str(exc)}

    return {
        "vault": str(settings.vault),
        "documents": registry().stats(),
        "chunks": vector_index.count(),
        "graph": graph,
        "llm": {"provider": settings.llm_provider,
                "model": settings.answer_model,
                "configured": llm.available()},
    }


@router.get("/queries")
def queries(limit: int = 50) -> dict[str, Any]:
    """Recent retrieval traces. Phase 8 failure analysis."""
    return {"queries": registry().recent_queries(limit=limit)}


def _split(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]
