from __future__ import annotations

from ..core.schemas import Passage
from .chunking import Chunk
from .embeddings import Embedder, cosine


class InMemoryRetriever:
    """Brute-force cosine search. Used by tests/evals; production uses pgvector (db/repos.py)."""

    def __init__(self, embedder: Embedder):
        self._embedder = embedder
        self._rows: list[tuple[Chunk, list[float]]] = []

    async def add_chunks(self, chunks: list[Chunk]) -> None:
        vectors = await self._embedder.embed([c.text for c in chunks], kind="document")
        self._rows.extend(zip(chunks, vectors, strict=True))

    async def search(self, query: str, k: int = 4) -> list[Passage]:
        (qv,) = await self._embedder.embed([query], kind="query")
        scored = sorted(((cosine(qv, v), c) for c, v in self._rows), key=lambda t: t[0], reverse=True)
        return [Passage(title=c.title, source=c.source, text=c.text, score=round(s, 4)) for s, c in scored[:k]]
