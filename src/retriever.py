"""FAISS vector retrieval module using IndexFlatIP on L2-normalized embeddings."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import faiss

from src.chunker import Chunk
from src.embedder import Embedder


@dataclass
class RetrievedChunk:
    """A retrieved policy chunk paired with its cosine similarity score."""

    chunk: Chunk
    score: float


class FaissRetriever:
    """Exact cosine-similarity retriever backed by FAISS IndexFlatIP."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[Chunk] = []

    def build_index(self, chunks: List[Chunk]) -> None:
        """Embed all chunks and populate a fresh FAISS IndexFlatIP."""
        if not chunks:
            raise ValueError("Cannot build FAISS index from empty chunk list.")

        self.chunks = list(chunks)
        embeddings = self.embedder.encode_texts([c.text for c in self.chunks])
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.0,
    ) -> List[RetrievedChunk]:
        """Return the top_k most similar chunks for the given query."""
        if self.index is None or not self.chunks:
            raise RuntimeError("FAISS index is not built. Call build_index() first.")

        k = min(top_k, len(self.chunks))
        query_vec = self.embedder.encode_query(query)
        scores, indices = self.index.search(query_vec, k)

        results: List[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            if float(score) >= min_score:
                results.append(RetrievedChunk(chunk=self.chunks[idx], score=float(score)))
        return results

    def save_index(self, index_dir: str | Path) -> None:
        """Persist FAISS index and chunk metadata to disk."""
        if self.index is None:
            raise RuntimeError("No FAISS index to save.")
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out_dir / "policy.faiss"))
        with open(out_dir / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

    def load_index(self, index_dir: str | Path) -> None:
        """Load a previously saved FAISS index and chunk metadata."""
        in_dir = Path(index_dir)
        self.index = faiss.read_index(str(in_dir / "policy.faiss"))
        with open(in_dir / "chunks.pkl", "rb") as f:
            self.chunks = pickle.load(f)
