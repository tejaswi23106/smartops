"""Hybrid retrieval over SOP chunks: Qdrant vector search + BM25, fused with Reciprocal Rank Fusion.

Why both: embeddings match meaning ("how fast must we respond" ~ "acknowledge within 5 minutes"),
BM25 matches exact terms the embedding blurs ("RPO", "SEV2", "break-glass"). RRF combines the two
rankings without having to calibrate their very different score scales:
    score(chunk) = sum over rankings of 1 / (k + rank)
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from .config import Settings
from .docs import Chunk

TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STOP = set("a an the of to for and or in on at is are be by with as it its this that from any every "
           "what which who how when do does can must our we i my".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class HashEmbedder:
    """Offline stand-in for tests: a hashed bag of words. Not semantic; never used for real results."""

    dim = 256

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for tok in tokenize(t):
                v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class FastEmbedder:
    """Local embedding model (BAAI/bge-small-en-v1.5, 384 dims); downloads ~70 MB on first use."""

    def __init__(self, model: str):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model)
        self.dim = len(next(iter(self.model.embed(["probe"]))))

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts)]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = sum(map(len, docs)) / max(1, len(docs))
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for d, tf in zip(self.docs, self.tf):
            s = 0.0
            for t in query:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out.append(s)
        return out


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion of several ranked lists of item indices."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, 1):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=lambda i: (-score[i], i))


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    COLLECTION = "sops"

    def __init__(self, chunks: list[Chunk], settings: Settings, embedder=None):
        self.chunks, self.settings = chunks, settings
        if embedder is None:
            embedder = HashEmbedder() if settings.embedder == "hash" else FastEmbedder(settings.embed_model)
        self.embedder = embedder
        # Section heading and document title are part of the indexed text: they carry strong keywords.
        self.texts = [f"{c.title}. {c.section}. {c.text}" for c in chunks]
        self.bm25 = BM25([tokenize(t) for t in self.texts])
        self.qdrant = QdrantClient(":memory:")
        self.qdrant.create_collection(self.COLLECTION, vectors_config=models.VectorParams(
            size=embedder.dim, distance=models.Distance.COSINE))
        self.qdrant.upsert(self.COLLECTION, points=[
            models.PointStruct(id=i, vector=v, payload={"doc": c.doc, "page": c.page})
            for i, (c, v) in enumerate(zip(chunks, embedder.embed(self.texts)))])

    def _vector_ranking(self, query: str, n: int) -> list[int]:
        vec = self.embedder.embed([query])[0]
        res = self.qdrant.query_points(self.COLLECTION, query=vec, limit=n)
        return [p.id for p in res.points]

    def _bm25_ranking(self, query: str, n: int) -> list[int]:
        s = self.bm25.scores(tokenize(query))
        return [i for i in sorted(range(len(s)), key=lambda i: -s[i]) if s[i] > 0][:n]

    def search(self, queries: list[str] | str, mode: str | None = None, k: int | None = None) -> list[Hit]:
        """Rank chunks for one or more queries (an agent may split a question into several)."""
        if isinstance(queries, str):
            queries = [queries]
        mode, k = mode or self.settings.retrieval, k or self.settings.top_k
        pool = max(20, 4 * k)
        rankings: list[list[int]] = []
        for q in queries:
            if mode in ("vector", "hybrid"):
                rankings.append(self._vector_ranking(q, pool))
            if mode in ("bm25", "hybrid"):
                rankings.append(self._bm25_ranking(q, pool))
        fused = rrf(rankings, self.settings.rrf_k) if len(rankings) > 1 else rankings[0]
        return [Hit(self.chunks[i], 0.0) for i in fused[:k]]
