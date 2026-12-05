"""
Schema Retriever (Section 3.8).

Given a query embedding, retrieves the top-K most relevant complete table
representations from the FAISS index. Called both for the initial retrieval
pass and for every feedback-driven refinement iteration — it is stateless
with respect to iteration number, which is what allows the Iterative
Refinement Loop (Section 3.13) to simply call it again with a new embedding.
"""
from __future__ import annotations

import numpy as np

from src.data.schema_extractor import TableSchema
from src.retrieval.faiss_index import FaissSchemaIndex


class SchemaRetriever:
    def __init__(self, index: FaissSchemaIndex, top_k: int = 5):
        self.index = index
        self.top_k = top_k

    def retrieve(
        self, query_embedding: np.ndarray, top_k: int | None = None
    ) -> list[tuple[TableSchema, float]]:
        k = top_k or self.top_k
        return self.index.search(query_embedding, top_k=k)
