"""Hybrid retriever.

Pipeline:
  1. Dense recall via FAISS over sentence-transformer embeddings.
  2. Sparse recall via BM25 over tokenized chunks.
  3. Fuse the two ranked lists with Reciprocal Rank Fusion (RRF).
  4. Rerank top-N with a cross-encoder for final ordering.

Indices are persisted to disk so we don't rebuild on every API start.
"""
from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from app.core.config import settings
from app.retrieval.loader import Chunk, load_corpus


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    rerank_score: Optional[float] = None


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class HybridRetriever:
    """Owns the FAISS index, BM25 index, embedder, and reranker."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.embedder = None  # lazy
        self.reranker = None  # lazy
        self.faiss_index = None
        self.bm25 = None
        self._embeddings: np.ndarray | None = None

    # ---------- model loading (lazy so import is cheap) ----------
    def _ensure_embedder(self):
        if self.embedder is None:
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer(settings.embed_model)
        return self.embedder

    def _ensure_reranker(self):
        if self.reranker is None:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(settings.reranker_model)
        return self.reranker

    # ---------- build ----------
    def build(self, chunks: list[Chunk] | None = None) -> None:
        import faiss
        from rank_bm25 import BM25Okapi

        self.chunks = chunks if chunks is not None else load_corpus()
        if not self.chunks:
            raise RuntimeError(
                "Corpus is empty. Place .txt/.md/.pdf files under data/corpus and re-run build."
            )

        embedder = self._ensure_embedder()
        texts = [c.text for c in self.chunks]
        embs = embedder.encode(
            texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True
        ).astype("float32")
        self._embeddings = embs

        dim = embs.shape[1]
        index = faiss.IndexFlatIP(dim)  # cosine via normalized vectors
        index.add(embs)
        self.faiss_index = index

        tokenized = [_tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized)

    # ---------- persistence ----------
    def save(self, index_dir: Path | None = None) -> None:
        import faiss
        index_dir = index_dir or settings.index_dir
        index_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.faiss_index, str(index_dir / "faiss.index"))
        np.save(index_dir / "embeddings.npy", self._embeddings)

        # serialize chunks as JSONL for transparency + a pickle of bm25 for speed
        with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(
                    json.dumps(
                        {
                            "chunk_id": c.chunk_id,
                            "source": c.source,
                            "title": c.title,
                            "text": c.text,
                            "section": c.section,
                            "chunk_index": c.chunk_index,
                        }
                    )
                    + "\n"
                )
        with (index_dir / "bm25.pkl").open("wb") as f:
            pickle.dump(self.bm25, f)

    def load(self, index_dir: Path | None = None) -> None:
        import faiss
        index_dir = index_dir or settings.index_dir
        if not (index_dir / "faiss.index").exists():
            raise FileNotFoundError(
                f"No prebuilt index at {index_dir}. Run `python -m scripts.build_index` first."
            )

        self.faiss_index = faiss.read_index(str(index_dir / "faiss.index"))
        self._embeddings = np.load(index_dir / "embeddings.npy")

        self.chunks = []
        with (index_dir / "chunks.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                self.chunks.append(Chunk(**d))

        with (index_dir / "bm25.pkl").open("rb") as f:
            self.bm25 = pickle.load(f)

    # ---------- search ----------
    def _dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        embedder = self._ensure_embedder()
        q = embedder.encode([query], normalize_embeddings=True).astype("float32")
        scores, idxs = self.faiss_index.search(q, k)
        return list(zip(idxs[0].tolist(), scores[0].tolist()))

    def _sparse_search(self, query: str, k: int) -> list[tuple[int, float]]:
        tokens = _tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top]

    @staticmethod
    def _reciprocal_rank_fusion(
        dense: list[tuple[int, float]],
        sparse: list[tuple[int, float]],
        k: int,
    ) -> dict[int, float]:
        fused: dict[int, float] = {}
        for rank, (idx, _) in enumerate(dense):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
        for rank, (idx, _) in enumerate(sparse):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return fused

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        top_k = top_k or settings.top_k_rerank

        dense = self._dense_search(query, settings.top_k_dense)
        sparse = self._sparse_search(query, settings.top_k_sparse)
        fused = self._reciprocal_rank_fusion(dense, sparse, settings.rrf_k)

        dense_rank = {i: r for r, (i, _) in enumerate(dense)}
        sparse_rank = {i: r for r, (i, _) in enumerate(sparse)}

        # Rerank top 2*top_k candidates with a cross-encoder for precision.
        candidates = sorted(fused.items(), key=lambda x: -x[1])[: max(top_k * 2, top_k)]
        if not candidates:
            return []

        reranker = self._ensure_reranker()
        pairs = [(query, self.chunks[i].text) for i, _ in candidates]
        rerank_scores = reranker.predict(pairs).tolist()

        ranked = sorted(
            zip(candidates, rerank_scores), key=lambda x: -x[1]
        )[:top_k]

        out: list[RetrievedChunk] = []
        for (idx, fused_score), rscore in ranked:
            out.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=float(fused_score),
                    dense_rank=dense_rank.get(idx),
                    sparse_rank=sparse_rank.get(idx),
                    rerank_score=float(rscore),
                )
            )
        return out


# Module-level singleton for the API to share.
_retriever: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        r = HybridRetriever()
        r.load()
        _retriever = r
    return _retriever
