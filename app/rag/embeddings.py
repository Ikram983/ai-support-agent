"""Embedders. `HashEmbedder` is offline + deterministic (dev/tests). `VoyageEmbedder` is for real use."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Literal, Protocol

Kind = Literal["document", "query"]

_STOP = {"the", "a", "an", "and", "or", "of", "to", "is", "are", "in", "on", "for", "my", "i", "it",
         "me", "can", "do", "how", "what", "with", "be", "this", "that", "you", "your", "we", "our"}


class Embedder(Protocol):
    dim: int

    async def embed(self, texts: list[str], *, kind: Kind = "document") -> list[list[float]]: ...


def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


class HashEmbedder:
    """Signed feature hashing of unigrams+bigrams. Keyword-ish, no network, stable across processes."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        toks = [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
        v = [0.0] * self.dim
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    async def embed(self, texts: list[str], *, kind: Kind = "document") -> list[list[float]]:
        return [self._vec(t) for t in texts]


class VoyageEmbedder:
    """Voyage AI embeddings (Anthropic's recommended embedding provider). Not exercised in unit tests."""

    def __init__(self, api_key: str, dim: int = 256, model: str = "voyage-3.5"):
        self.dim, self._key, self._model = dim, api_key, model

    async def embed(self, texts: list[str], *, kind: Kind = "document") -> list[list[float]]:
        import httpx

        out: list[list[float]] = []
        async with httpx.AsyncClient(timeout=30) as client:
            for i in range(0, len(texts), 64):
                resp = await client.post(
                    "https://api.voyageai.com/v1/embeddings",
                    headers={"Authorization": f"Bearer {self._key}"},
                    json={"input": texts[i : i + 64], "model": self._model, "input_type": kind,
                          "output_dimension": self.dim},
                )
                resp.raise_for_status()
                out.extend(d["embedding"] for d in resp.json()["data"])
        return out


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
