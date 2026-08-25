"""
What the LLM is allowed to say.

Extraction output is untrusted input. It arrives as JSON from a model that
will, given the chance, invent a relationship type, mislabel a company as a
model, or assert a confident fact with no supporting sentence. These models
are the trust boundary: anything that does not fit the shape is dropped here,
before it can reach entity resolution or Neo4j.

Individual bad items are discarded, not raised on. One hallucinated triple in
a chunk should cost that triple, not the other nine good ones.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

from ..ontology import schema

log = logging.getLogger("siglum.extraction")

MAX_NAME = 120
MAX_EVIDENCE = 600


class ExtractedEntity(BaseModel):
    """A candidate node. Not yet resolved against the existing graph."""

    name: str
    type: str
    description: str = ""
    aliases: list[str] = Field(default_factory=list)

    @field_validator("name", "type", mode="before")
    @classmethod
    def _clean(cls, value: Any) -> str:
        return str(value or "").strip()

    @field_validator("type")
    @classmethod
    def _known_type(cls, value: str) -> str:
        if not schema.is_entity_type(value):
            raise ValueError(f"not an ontology entity type: {value!r}")
        return value

    @field_validator("name")
    @classmethod
    def _sane_name(cls, value: str) -> str:
        if not value or len(value) > MAX_NAME:
            raise ValueError(f"bad entity name: {value[:60]!r}")
        # A name that is a whole sentence is a summary the model smuggled into
        # the wrong field, not an entity.
        if value.count(" ") > 8:
            raise ValueError(f"name looks like prose: {value[:60]!r}")
        return value


class ExtractedRelationship(BaseModel):
    """A candidate edge, carrying the sentence that justifies it."""

    source: str
    relation: str
    target: str
    confidence: float = 0.8
    evidence: str = ""

    @field_validator("source", "relation", "target", "evidence", mode="before")
    @classmethod
    def _clean(cls, value: Any) -> str:
        return str(value or "").strip()

    @field_validator("relation")
    @classmethod
    def _known_relation(cls, value: str) -> str:
        """Fold to a usable predicate; ontology membership is decided later.

        An off-ontology predicate is no longer fatal — it becomes an open
        triple. What is still fatal is a predicate that cannot be safely used
        as a Neo4j relationship type, because that string is interpolated into
        Cypher rather than parameterised.
        """
        normalised = schema.normalize_predicate(value)
        if schema.is_relationship(normalised):
            return normalised
        if not schema.is_safe_predicate(normalised):
            raise ValueError(f"unusable predicate: {value!r}")
        return normalised

    @property
    def in_ontology(self) -> bool:
        """Whether the controlled schema names this predicate."""
        return schema.is_relationship(self.relation)

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp(cls, value: Any) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return 0.5

    @field_validator("evidence")
    @classmethod
    def _trim(cls, value: str) -> str:
        return value[:MAX_EVIDENCE]


class Extraction(BaseModel):
    """One chunk's worth of candidates, after per-item validation."""

    entities: list[ExtractedEntity] = Field(default_factory=list)
    relationships: list[ExtractedRelationship] = Field(default_factory=list)
    rejected: list[str] = Field(default_factory=list)

    @classmethod
    def from_raw(cls, payload: dict[str, Any]) -> "Extraction":
        """Build from raw LLM JSON, keeping the good and recording the bad."""
        entities: list[ExtractedEntity] = []
        relationships: list[ExtractedRelationship] = []
        rejected: list[str] = []

        for item in payload.get("entities") or []:
            if not isinstance(item, dict):
                rejected.append(f"entity not an object: {item!r:.60}")
                continue
            try:
                entities.append(ExtractedEntity(**item))
            except Exception as exc:
                rejected.append(f"entity {item.get('name', '?')!r}: {_reason(exc)}")

        by_name = {e.name.lower(): e.type for e in entities}

        for item in payload.get("relationships") or []:
            if not isinstance(item, dict):
                rejected.append(f"relationship not an object: {item!r:.60}")
                continue
            try:
                rel = ExtractedRelationship(**item)
            except Exception as exc:
                rejected.append(f"relationship {item.get('relation', '?')!r}: {_reason(exc)}")
                continue

            # Both ends must be entities the model declared in the same
            # response. An edge to an undeclared name has no type, so it
            # cannot be ontology-checked and cannot be resolved.
            source_type = by_name.get(rel.source.lower())
            target_type = by_name.get(rel.target.lower())
            if not source_type or not target_type:
                missing = rel.source if not source_type else rel.target
                rejected.append(f"{rel.relation}: endpoint {missing!r} was not declared")
                continue

            # Ontology relations get the full domain/range check. An open
            # predicate cannot: the schema says nothing about what may sit on
            # either end of it, so there is nothing to check it against. It is
            # kept on the strength of its evidence sentence alone.
            if rel.in_ontology:
                ok, reason = schema.validate(source_type, rel.relation, target_type)
                if not ok:
                    rejected.append(f"{rel.source} -{rel.relation}-> {rel.target}: {reason}")
                    continue

            if not rel.evidence:
                rejected.append(f"{rel.relation}: no evidence sentence")
                continue

            relationships.append(rel)

        return cls(entities=entities, relationships=relationships, rejected=rejected)


def _reason(exc: Exception) -> str:
    text = str(exc).replace("\n", " ")
    return text[:120]
