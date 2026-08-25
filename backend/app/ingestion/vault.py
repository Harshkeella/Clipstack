"""
Vault reader.

Turns a clipped .md file into DocumentMeta + body text, and decides whether a
file is worth indexing at all.

Frontmatter parsing is a split on the leading `---` fence plus yaml.safe_load.
The clipper writes that frontmatter itself, from a Jinja template we control,
so the shape is known; a dedicated frontmatter dependency would buy nothing.
"""

from __future__ import annotations

import fnmatch
import hashlib
import logging
import re
from pathlib import Path
from typing import Any, Iterator

import yaml

from ..config.settings import tuned
from ..models.schemas import DocumentMeta

log = logging.getLogger("siglum.vault")

FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def document_id(vault: Path, path: Path) -> str:
    """Stable id from the vault-relative path. Survives edits; dies on rename."""
    rel = path.resolve().relative_to(vault.resolve()).as_posix()
    return hashlib.sha256(rel.encode("utf-8")).hexdigest()[:16]


def content_hash(body: str) -> str:
    """SHA-256 of the body only.

    Frontmatter is excluded deliberately: re-clipping the same article bumps
    the `clipped:` timestamp, and hashing that would make every re-clip look
    like changed content and re-run the whole pipeline.
    """
    return hashlib.sha256(body.strip().encode("utf-8")).hexdigest()


def parse(text: str) -> tuple[dict[str, Any], str]:
    """(frontmatter, body). Malformed or absent frontmatter yields ({}, text)."""
    match = FRONTMATTER.match(text)
    if not match:
        return {}, text
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        log.warning("bad frontmatter: %s", exc)
        return {}, text[match.end():]
    return (meta if isinstance(meta, dict) else {}), text[match.end():]


def _as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return []


def read(vault: Path, path: Path) -> tuple[DocumentMeta, str]:
    """Read one vault file into metadata and body."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    front, body = parse(raw)
    rel = path.resolve().relative_to(vault.resolve()).as_posix()

    url = str(front.get("source") or front.get("url") or "")
    domain = ""
    if url:
        match = re.match(r"https?://(?:www\.)?([^/]+)", url)
        domain = match.group(1) if match else ""

    meta = DocumentMeta(
        document_id=document_id(vault, path),
        path=rel,
        title=str(front.get("title") or path.stem),
        url=url,
        source=domain,
        author=str(front.get("author") or ""),
        published_date=str(front.get("published") or front.get("published_date") or ""),
        category=str(front.get("category") or ""),
        subcategory=str(front.get("subcategory") or ""),
        tags=_as_list(front.get("tags")),
        content_hash=content_hash(body),
        word_count=len(body.split()),
    )
    return meta, body


def scan(vault: Path) -> Iterator[Path]:
    """Every vault file matching the include/exclude globs in tuning.yaml."""
    includes = tuned("ingest.include_globs", ["**/*.md"])
    excludes = tuned("ingest.exclude_globs", [])

    seen: set[Path] = set()
    for pattern in includes:
        for path in vault.glob(pattern):
            if not path.is_file() or path in seen:
                continue
            rel = path.relative_to(vault).as_posix()
            if any(fnmatch.fnmatch(rel, ex) for ex in excludes):
                continue
            seen.add(path)
            yield path


def wants_graph(meta: DocumentMeta) -> bool:
    """Whether this document earns an LLM extraction pass.

    Vector and BM25 indexing is local and cheap, so it runs over everything.
    Graph extraction costs an API call per section against an AI & Technology
    ontology, so a cricket report is a waste of a call and a source of noise.
    Any one matching rule qualifies the document.
    """
    if tuned("ingest.graph_all", False):
        return True

    rules = tuned("ingest.graph_filter", {}) or {}

    wanted = {s.lower() for s in rules.get("subcategory", [])}
    if wanted and meta.subcategory.lower() in wanted:
        return True

    wanted = {s.lower() for s in rules.get("tags", [])}
    if wanted and wanted & {t.lower() for t in meta.tags}:
        return True

    title = meta.title.lower()
    for needle in rules.get("title_contains", []):
        # Word-boundary match: "AI" must not fire on "Ukraine" or "said".
        if re.search(rf"\b{re.escape(needle.lower())}\b", title):
            return True

    return False
