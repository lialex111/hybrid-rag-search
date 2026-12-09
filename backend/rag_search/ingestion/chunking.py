"""Heading-aware HTML parsing and chunking."""

import hashlib
import re
from dataclasses import dataclass, replace
from pathlib import Path

from bs4 import BeautifulSoup, Tag


DEFAULT_CHUNK_SIZE = 1_200
DEFAULT_CHUNK_OVERLAP = 150


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    source: str
    section: str
    version: str
    path: str
    chunk_index: int

    @property
    def chunk_id(self) -> str:
        identity = f"{self.source}:{self.version}:{self.path}:{self.chunk_index}"
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]


def _clean_text(value: str) -> str:
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _remove_non_content(soup: BeautifulSoup) -> None:
    for tag in soup.select(
        "script, style, nav, header, footer, "
        "form, table.ofcontents, #pgNavbar, #pgSideNav"
    ):
        tag.decompose()


def _heading_path(soup: BeautifulSoup) -> list[tuple[str, list[Tag]]]:
    _remove_non_content(soup)
    content_root = (
        soup.select_one("#docContent")
        or soup.select_one("div.body")
        or soup.find("main")
        or soup.find("article")
        or soup
    )
    heading_sections: list[tuple[str, list[Tag]]] = []
    headings = content_root.find_all(re.compile("^h[1-6]$"))

    if not headings:
        body = content_root.find("body") or content_root
        text = _clean_text(body.get_text(" ", strip=True))
        if text:
            heading_sections.append(("Document", [soup.new_tag("p")]))
            heading_sections[-1][1][0].string = text
        return heading_sections

    stack: list[tuple[int, str]] = []
    for heading in headings:
        level = int(heading.name[1])
        title = _clean_text(heading.get_text(" ", strip=True))
        if not title:
            continue

        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        section = " > ".join(item[1] for item in stack)

        content: list[Tag] = []
        for sibling in heading.next_elements:
            if isinstance(sibling, Tag):
                if sibling is not content_root and content_root not in sibling.parents:
                    break
                if sibling.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
                    break
                if sibling.name in {"p", "li", "pre", "dt", "dd", "blockquote"}:
                    if not any(
                        ancestor in content
                        for ancestor in sibling.parents
                        if ancestor is not content_root
                    ):
                        content.append(sibling)

        heading_sections.append((section, content))

    return heading_sections


def _section_text(title: str, content: list[Tag]) -> str:
    parts = [title]
    seen: set[int] = set()
    for tag in content:
        identity = id(tag)
        if identity in seen:
            continue
        seen.add(identity)
        text = _clean_text(tag.get_text(" ", strip=True))
        if text:
            parts.append(text)
    return "\n".join(parts)


def split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    text = _clean_text(text)
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def chunk_html(
    html_path: Path,
    source: str,
    version: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    soup = BeautifulSoup(html_path.read_bytes(), "html.parser")
    relative_path = html_path.as_posix()
    chunks: list[DocumentChunk] = []

    for section, content in _heading_path(soup):
        text = _section_text(section, content)
        for piece in split_text(text, chunk_size=chunk_size, overlap=overlap):
            chunks.append(
                DocumentChunk(
                    text=piece,
                    source=source,
                    section=section,
                    version=version,
                    path=relative_path,
                    chunk_index=len(chunks),
                )
            )

    return chunks


def chunk_corpus(
    corpus_root: Path,
    source: str,
    version: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for html_path in sorted(corpus_root.rglob("*.html")):
        relative_path = html_path.relative_to(corpus_root).as_posix()
        filename = html_path.name.lower()
        if (
            filename in {"contents.html", "bookindex.html"}
            or filename.startswith("genindex")
            or source in {"python", "postgresql"} and relative_path == "index.html"
        ):
            continue
        document_chunks = chunk_html(
            html_path,
            source=source,
            version=version,
            chunk_size=chunk_size,
            overlap=overlap,
        )
        chunks.extend(replace(chunk, path=relative_path) for chunk in document_chunks)
    return chunks
