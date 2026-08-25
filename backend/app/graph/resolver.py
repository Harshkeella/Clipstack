"""
Entity resolution.

Deciding whether "OpenAI", "Open AI" and "OpenAI, Inc." are one node or three.
Get this wrong in one direction and the graph fragments into near-duplicates;
wrong in the other and you merge two different things and every downstream
answer inherits the error.

The rule here is that a merge must be *explainable*. Each candidate match
records how it was made, and the reason is stored on the node. In order:

    1. exact name
    2. normalised name (case, punctuation, corporate suffixes)
    3. known alias
    4. fuzzy similarity above a high threshold

Every one of them is gated on the entity types being equal first. Name
similarity alone never merges anything: "Claude" the model and "Claude" the
product are not the same node, and `difflib` cannot tell you that — the type
can. Fuzzy matching sits behind a 0.92 default precisely because it is the
only rung that can be wrong about identity rather than about spelling.

difflib is stdlib and this runs over a candidate list already narrowed by type
and first letter, so a similarity library would be a dependency for nothing.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from ..config.settings import tuned

log = logging.getLogger("siglum.resolver")

# Legal-entity suffixes carry no identity: "OpenAI, Inc." is "OpenAI".
SUFFIXES = re.compile(
    r"[,\s]+(inc|inc\.|llc|ltd|ltd\.|limited|corp|corp\.|corporation|co|co\.|"
    r"company|gmbh|plc|sa|ag|nv|bv|pty|labs|lab|technologies|technology|"
    r"holdings|group|foundation)\.?$",
    re.IGNORECASE,
)
PUNCT = re.compile(r"[^\w\s]")
SPACE = re.compile(r"\s+")


def normalize(name: str) -> str:
    """Casefold, drop punctuation and corporate suffixes, squash whitespace."""
    text = (name or "").strip().casefold()
    for _ in range(2):  # "Foo Labs, Inc." needs two passes
        text = SUFFIXES.sub("", text).strip()
    text = PUNCT.sub(" ", text)
    return SPACE.sub(" ", text).strip()


def entity_id(entity_type: str, normalized: str) -> str:
    """Deterministic id. Same type + same normalised name => same node, always.

    This is what makes graph upsert idempotent: re-ingesting an article MERGEs
    onto the existing node instead of creating a second one.
    """
    return hashlib.sha256(f"{entity_type}:{normalized}".encode("utf-8")).hexdigest()[:16]


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


@dataclass
class Resolution:
    """The outcome of resolving one candidate name."""

    id: str
    name: str
    entity_type: str
    normalized: str
    matched_existing: bool
    method: str          # exact | normalized | alias | fuzzy | new
    matched_name: str = ""
    score: float = 1.0

    def explain(self) -> str:
        if not self.matched_existing:
            return f"new node ({self.entity_type})"
        return (f"matched {self.matched_name!r} by {self.method}"
                + (f" @ {self.score:.2f}" if self.method == "fuzzy" else ""))


class Resolver:
    """Resolves candidate names against known entities.

    Seeded from the graph, then updated in-memory as a batch is processed so
    two mentions in the same document land on the same node.
    """

    def __init__(self, existing: list[dict] | None = None) -> None:
        # (entity_type, normalized) -> record
        self._by_norm: dict[tuple[str, str], dict] = {}
        # (entity_type, normalized_alias) -> record
        self._by_alias: dict[tuple[str, str], dict] = {}

        for record in existing or []:
            self.remember(record)

    def remember(self, record: dict) -> None:
        entity_type = record["entity_type"]
        norm = record.get("normalized_name") or normalize(record["name"])
        self._by_norm[(entity_type, norm)] = record
        for alias in record.get("aliases") or []:
            self._by_alias[(entity_type, normalize(alias))] = record

    def resolve(self, name: str, entity_type: str) -> Resolution:
        """Find or mint the canonical node for this name."""
        norm = normalize(name)
        if not norm:
            norm = (name or "").strip().casefold()

        # 1 & 2. exact and normalised name collapse to the same lookup, since
        # an exact match normalises identically.
        hit = self._by_norm.get((entity_type, norm))
        if hit:
            method = "exact" if hit["name"] == name else "normalized"
            return Resolution(hit["id"], hit["name"], entity_type, norm,
                              True, method, hit["name"])

        # 3. alias
        hit = self._by_alias.get((entity_type, norm))
        if hit:
            return Resolution(hit["id"], hit["name"], entity_type, norm,
                              True, "alias", hit["name"])

        # 4. fuzzy, same type only, high bar
        threshold = tuned("graph.fuzzy_threshold", 0.92)
        best, best_score = None, 0.0
        for (candidate_type, candidate_norm), record in self._by_norm.items():
            if candidate_type != entity_type:
                continue
            # Cheap prefilter: identity rarely survives a different first
            # letter or a big length gap, and this keeps the scan sane.
            if not candidate_norm or candidate_norm[0] != norm[0]:
                continue
            if abs(len(candidate_norm) - len(norm)) > max(4, len(norm) // 2):
                continue
            score = similarity(candidate_norm, norm)
            if score > best_score:
                best, best_score = record, score

        if best and best_score >= threshold:
            log.debug("fuzzy merge %r -> %r (%.3f)", name, best["name"], best_score)
            return Resolution(best["id"], best["name"], entity_type, norm,
                              True, "fuzzy", best["name"], best_score)

        # 5. new node
        new_id = entity_id(entity_type, norm)
        resolution = Resolution(new_id, name.strip(), entity_type, norm, False, "new")
        self.remember({"id": new_id, "name": name.strip(), "entity_type": entity_type,
                       "normalized_name": norm, "aliases": []})
        return resolution


def demo() -> None:
    """Self-check: the merges that should happen, and the ones that must not."""
    assert normalize("OpenAI, Inc.") == "openai"
    assert normalize("Open AI") == "open ai"
    assert normalize("Hugging Face Technologies Ltd") == "hugging face"

    r = Resolver([{"id": "a1", "name": "OpenAI", "entity_type": "Organization",
                   "normalized_name": "openai", "aliases": ["Open AI"]}])

    assert r.resolve("OpenAI", "Organization").method == "exact"
    assert r.resolve("OpenAI, Inc.", "Organization").method == "normalized"
    assert r.resolve("Open AI", "Organization").method == "alias"
    for name in ("OpenAI", "OpenAI, Inc.", "Open AI"):
        assert r.resolve(name, "Organization").id == "a1"

    # Same string, different type => different node. The whole point.
    assert r.resolve("OpenAI", "AI_Model").id != "a1"

    # Different companies that merely look alike must stay apart.
    assert r.resolve("OpenAI", "Organization").id != r.resolve("Anthropic", "Organization").id
    assert not r.resolve("Meta", "Organization").matched_existing

    # Two mentions in one batch converge on one node.
    first = r.resolve("Mistral AI", "Organization")
    second = r.resolve("Mistral AI", "Organization")
    assert first.id == second.id and second.method == "exact"

    print("resolver ok")


if __name__ == "__main__":
    demo()
