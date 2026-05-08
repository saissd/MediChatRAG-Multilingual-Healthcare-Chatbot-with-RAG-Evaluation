"""Build hybrid (FAISS + BM25) indices from the corpus directory.

Run once after adding documents to data/corpus/:
  python -m scripts.build_index
"""
from __future__ import annotations

import time

from app.core.config import settings
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.loader import load_corpus


def main() -> None:
    print(f"[build_index] corpus: {settings.corpus_dir}")
    chunks = load_corpus()
    print(f"[build_index] loaded {len(chunks)} chunks from "
          f"{len({c.source for c in chunks})} documents")
    if not chunks:
        print("[build_index] No documents found. Add .txt/.md/.pdf files to data/corpus/.")
        return

    retriever = HybridRetriever()
    t0 = time.time()
    retriever.build(chunks)
    print(f"[build_index] embeddings + indices built in {time.time()-t0:.1f}s")
    retriever.save()
    print(f"[build_index] saved to {settings.index_dir}")


if __name__ == "__main__":
    main()
