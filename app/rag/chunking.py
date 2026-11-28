"""Heading-aware markdown chunking. Each chunk carries its section heading so it is meaningful alone."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_HEADING = re.compile(r"^(#{1,3})\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    source: str  # file name
    title: str  # document title (first H1)
    index: int
    text: str


def _split_long(paragraph: str, max_chars: int, overlap: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    step = max(1, max_chars - overlap)
    return [paragraph[i : i + max_chars] for i in range(0, len(paragraph), step)]


def chunk_markdown(text: str, *, source: str, max_chars: int = 900, overlap: int = 120) -> list[Chunk]:
    title = source
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            if m.group(1) == "#" and title == source:
                title = m.group(2).strip()
            sections.append((m.group(2).strip(), []))
        else:
            sections[-1][1].append(line)

    chunks: list[Chunk] = []
    for heading, lines in sections:
        paragraphs = [p.strip() for p in "\n".join(lines).split("\n\n") if p.strip()]
        buf = ""
        pieces: list[str] = []
        for para in paragraphs:
            for part in _split_long(para, max_chars, overlap):
                if buf and len(buf) + len(part) + 2 > max_chars:
                    pieces.append(buf)
                    buf = part
                else:
                    buf = f"{buf}\n\n{part}" if buf else part
        if buf:
            pieces.append(buf)
        for piece in pieces:
            prefix = f"{title} > {heading}\n" if heading else f"{title}\n"
            chunks.append(Chunk(source=source, title=title, index=len(chunks), text=prefix + piece))
    return chunks


def load_chunks(directory: str | Path) -> list[Chunk]:
    out: list[Chunk] = []
    for path in sorted(Path(directory).glob("*.md")):
        out.extend(chunk_markdown(path.read_text(encoding="utf-8"), source=path.name))
    return out
