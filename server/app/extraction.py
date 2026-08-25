"""
Content extraction.

One library, no per-site rules. Trafilatura combines XPath heuristics with
jusText and Readability as internal fallbacks, so when a site redesigns, the
library absorbs it rather than this codebase.

The browser sends fully rendered, post-login HTML, which removes the usual
weakness of server-side extraction: there is no fetch here and no session to
replicate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urljoin

import trafilatura
from markdownify import markdownify

# Markdown image links: ![alt](src)
_IMAGE_SRC = re.compile(r"(!\[[^\]]*\]\()([^)\s]+)(\)|\s)")

# The <body> of a full document. Selection mode ships a real <head> so that
# metadata still resolves, and markdownify would otherwise emit the <title>
# text as a stray first line of the note. (Script content it drops by itself.)
_BODY = re.compile(r"<body[^>]*>(.*)</body>", re.IGNORECASE | re.DOTALL)

# A leading '# Heading' line, which is usually the article's own <h1>.
_LEADING_H1 = re.compile(r"^\s*#\s+(.+?)\s*(?:\n|$)")


@dataclass
class Extracted:
    markdown: str
    title: str = ""
    author: str = ""
    description: str = ""
    published: str = ""
    site: str = ""
    image: str = ""
    language: str = ""
    categories: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    word_count: int = 0
    strategy: str = ""


def _absolutise_images(markdown: str, url: str) -> str:
    """Trafilatura resolves <a> against the page URL but leaves <img> relative."""
    if not url:
        return markdown
    return _IMAGE_SRC.sub(lambda m: m.group(1) + urljoin(url, m.group(2)) + m.group(3), markdown)


def _body_html(html: str) -> str:
    """The body of a document, or the input unchanged if it is a bare fragment."""
    match = _BODY.search(html)
    return match.group(1) if match else html


def _norm(text: str) -> str:
    """Loose comparison key: case, spacing and trailing punctuation ignored."""
    return re.sub(r"\s+", " ", text).strip().strip(".!?:;-–—").casefold()


def _strip_leading_title(markdown: str, title: str) -> str:
    """
    Drop the article's own <h1> when it just repeats the title.

    Every template renders '# {{ title }}' above '{{ content }}', so leaving
    trafilatura's heading in place puts the title in the note twice.
    """
    if not title:
        return markdown
    match = _LEADING_H1.match(markdown)
    if match and _norm(match.group(1)) == _norm(title):
        return markdown[match.end():].lstrip("\n")
    return markdown


def _metadata(html: str, url: str) -> dict[str, object]:
    """Title, author, date, sitename. Never raises — metadata is best-effort."""
    try:
        meta = trafilatura.extract_metadata(html, default_url=url)
    except Exception:
        return {}
    if meta is None:
        return {}

    return {
        "title": meta.title or "",
        "author": meta.author or "",
        "description": meta.description or "",
        "published": meta.date or "",
        "site": meta.sitename or meta.hostname or "",
        "image": meta.image or "",
        "language": getattr(meta, "language", "") or "",
        "categories": list(meta.categories or []),
        "tags": list(meta.tags or []),
    }


def extract(html: str, url: str, mode: str = "article") -> Extracted | None:
    """
    Turn raw page HTML into Markdown plus metadata.

    mode:
      article   — trafilatura at default precision. The normal path.
      page      — trafilatura with favor_recall, keeps more marginal content.
      selection — straight HTML->Markdown. The user already chose the content,
                  so content detection must not run over it.

    Returns None when nothing usable was found.
    """
    if not html or not html.strip():
        return None

    meta = _metadata(html, url)

    if mode == "selection":
        markdown = markdownify(_body_html(html), heading_style="ATX", bullets="-").strip()
        strategy = "selection"
    else:
        markdown = trafilatura.extract(
            html,
            url=url,
            output_format="markdown",
            include_links=True,
            include_images=True,
            include_tables=True,
            include_formatting=True,
            include_comments=False,
            favor_recall=(mode == "page"),
        )
        strategy = f"trafilatura ({mode})"

    if not markdown or not markdown.strip():
        return None

    markdown = _absolutise_images(markdown.strip(), url)
    # Raw conversion can leave long runs of blank lines.
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)
    markdown = _strip_leading_title(markdown, str(meta.get("title") or ""))

    if not markdown.strip():
        return None

    return Extracted(
        markdown=markdown,
        word_count=len(markdown.split()),
        strategy=strategy,
        **meta,  # type: ignore[arg-type]
    )
