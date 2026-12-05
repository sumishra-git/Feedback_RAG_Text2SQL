"""
FAISS Index (Section 3.6 "Store in FAISS Index").

Wraps a FAISS IndexFlatIP (exact inner-product search — appropriate since
the selected databases are small, 8-14 tables each). Stores table metadata
alongside the index so retrieval results can be mapped straight back to
TableSchema objects without a separate lookup table.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import faiss
import numpy as np

from src.data.schema_extractor import TableSchema


class FaissSchemaIndex:
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.metadata: list[TableSchema] = []  # index position -> TableSchema

    def add(self, embeddings: np.ndarray, tables: list[TableSchema]) -> None:
        assert embeddings.shape[0] == len(tables), "embeddings/tables length mismatch"
        self.index.add(embeddings)
        self.metadata.extend(tables)

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[tuple[TableSchema, float]]:
        """Returns up to top_k (TableSchema, similarity_score) pairs, best first."""
        query = query_embedding.reshape(1, -1).astype("float32")
        scores, indices = self.index.search(query, min(top_k, self.index.ntotal))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.metadata[idx], float(score)))
        return results

    def save(self, directory: Path, db_id: str) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / f"{db_id}.faiss"))
        with open(directory / f"{db_id}.meta.pkl", "wb") as f:
            pickle.dump(self.metadata, f)

    @classmethod
    def load(cls, directory: Path, db_id: str) -> "FaissSchemaIndex":
        directory = Path(directory)
        index = faiss.read_index(str(directory / f"{db_id}.faiss"))
        with open(directory / f"{db_id}.meta.pkl", "rb") as f:
            metadata = pickle.load(f)
        obj = cls(dimension=index.d)
        obj.index = index
        obj.metadata = metadata
        return obj
