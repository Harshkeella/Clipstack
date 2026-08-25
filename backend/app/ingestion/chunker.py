"""
Structure-aware chunking.

Split on the document's own boundaries — headings first, then paragraphs —
rather than a fixed window, so a chunk is a section of an argument instead of
an arbitrary slice through one. Code fences are atomic: a fence never splits,
and a `#` inside one is not a heading.

Each chunk carries its heading path (H1 > H2 > H3), which is both good context
for the reader and a cheap relevance signal for the reranker.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..config.settings import tuned
from ..models.schemas import Chunk, DocumentMeta

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
# Sentence end: terminator, optional closing quote/bracket, whitespace, then a
# capital or digit. Deliberately conservative — it only ever cuts a block that
# is already too big to keep whole, so a missed boundary costs a larger chunk,
# never a lost one.
SENTENCE_END = re.compile(r"""(?<=[.!?])["')\]]*\s+(?=[A-Z0-9])""")
FENCE = re.compile(r"^\s*(```|~~~)")
# Markdown image lines carry no retrievable text, only a local asset path.
IMAGE_ONLY = re.compile(r"^\s*!\[[^\]]*\]\([^)]*\)\s*$")


@dataclass
class Section:
    """A heading and the prose under it, before any size-based splitting."""

    heading: str = ""
    path: list[str] = field(default_factory=list)
    blocks: list[str] = field(default_factory=list)

    @property
    def words(self) -> int:
        return sum(len(b.split()) for b in self.blocks)


def _sections(body: str) -> list[Section]:
    """Walk the document once, cutting a new section at every heading."""
    stack: list[str] = []          # heading path by level
    current = Section()
    out: list[Section] = []
    buffer: list[str] = []
    in_fence = False

    def flush_block() -> None:
        text = "\n".join(buffer).strip()
        buffer.clear()
        if text and not IMAGE_ONLY.match(text):
            current.blocks.append(text)

    def flush_section() -> None:
        flush_block()
        if current.blocks:
            out.append(current)

    for line in body.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
            buffer.append(line)
            continue

        if in_fence:
            buffer.append(line)
            continue

        match = HEADING.match(line)
        if match:
            flush_section()
            level, text = len(match.group(1)), match.group(2).strip()
            stack[:] = stack[: level - 1]
            while len(stack) < level - 1:
                stack.append("")
            stack.append(text)
            current = Section(heading=text, path=[s for s in stack if s])
            continue

        if not line.strip():
            flush_block()
        else:
            buffer.append(line)

    flush_section()
    return out


def _split_sentences(block: str, target: int) -> list[str]:
    """Cut an oversized block on sentence boundaries.

    The last resort, and the one that matters most in practice: a scraped
    article is routinely a single paragraph of two thousand words with no blank
    line anywhere. Emitted whole it becomes one chunk — which means one
    extraction call for the entire document, so the model has to fit every fact
    of a long article into one bounded response and silently drops most of
    them. Cutting on sentences keeps the unit of meaning intact while restoring
    the granularity the rest of the pipeline already assumes it has.

    A code fence is never sentence-split: it has no sentences, and slicing it
    yields two fragments that are each invalid.
    """
    if block.lstrip().startswith(("```", "~~~")):
        return [block]

    sentences = SENTENCE_END.split(block)
    if len(sentences) < 2:
        return [block]

    out: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in sentences:
        size = len(sentence.split())
        if count and count + size > target:
            out.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += size
    if current:
        out.append(" ".join(current))
    return [piece for piece in out if piece.strip()]


def _pack(blocks: list[str], target: int, maximum: int, overlap: int) -> list[str]:
    """Greedily fill chunks up to `target` words, splitting on block edges.

    A block larger than `maximum` is cut on sentence boundaries rather than
    emitted whole — see `_split_sentences`. Overlap carries the tail of the
    previous chunk so a sentence spanning the seam still has both halves
    reachable.
    """
    blocks = [piece for block in blocks
              for piece in (_split_sentences(block, target)
                            if len(block.split()) > maximum else [block])]
    chunks: list[str] = []
    current: list[str] = []
    count = 0

    for block in blocks:
        size = len(block.split())

        if count and count + size > target:
            chunks.append("\n\n".join(current))
            tail = " ".join("\n\n".join(current).split()[-overlap:]) if overlap else ""
            current = [tail] if tail else []
            count = len(tail.split())

        current.append(block)
        count += size

        if count >= maximum:
            chunks.append("\n\n".join(current))
            current, count = [], 0

    if current:
        chunks.append("\n\n".join(current))
    return [c for c in chunks if c.strip()]


def chunk(meta: DocumentMeta, body: str) -> list[Chunk]:
    """Split one document into retrievable chunks."""
    target = tuned("chunking.target_words", 320)
    maximum = tuned("chunking.max_words", 550)
    overlap = tuned("chunking.overlap_words", 50)
    minimum = tuned("chunking.min_words", 40)

    texts: list[tuple[str, list[str], str]] = []   # (heading, path, text)

    for section in _sections(body):
        # A section within budget still needs the oversized-block check: one
        # wall-of-text paragraph can be the whole section and the whole document.
        oversized = any(len(b.split()) > maximum for b in section.blocks)
        pieces = ([("\n\n".join(section.blocks))]
                  if section.words <= maximum and not oversized
                  else _pack(section.blocks, target, maximum, overlap))
        for piece in pieces:
            texts.append((section.heading, section.path, piece))

    # Merge undersized fragments into their predecessor: a 12-word chunk is
    # noise in a vector index and a wasted row in a BM25 one. Only within the
    # same heading, though — merging across one would file the text under a
    # heading it does not belong to, and the heading path is both cited in the
    # UI and fed to the reranker.
    merged: list[tuple[str, list[str], str]] = []
    for heading, path, text in texts:
        if merged and len(text.split()) < minimum and merged[-1][1] == path:
            prev = merged[-1]
            merged[-1] = (prev[0], prev[1], prev[2] + "\n\n" + text)
        else:
            merged.append((heading, path, text))

    chunks: list[Chunk] = []
    for position, (heading, path, text) in enumerate(merged):
        chunks.append(Chunk(
            chunk_id=f"{meta.document_id}::{position:04d}",
            document_id=meta.document_id,
            position=position,
            heading=heading,
            heading_path=path,
            text=text.strip(),
            word_count=len(text.split()),
            title=meta.title,
            source_url=meta.url,
        ))
    return chunks
