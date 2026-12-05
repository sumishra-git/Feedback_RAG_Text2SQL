"""
Schema Embedder (Section 3.5).

Converts a list of TableSchema objects into dense vector embeddings,
treating each full table as a single retrieval unit (no chunking — see
Section 3.5's rationale: 8-14 tables per selected database, each fits
comfortably within BGE-M3's 8,192-token context window).
"""
from __future__ import annotations

import numpy as np

from src.data.schema_extractor import TableSchema
from src.embedding.bge_encoder import BgeEncoder


class SchemaEmbedder:
    def __init__(self, encoder: BgeEncoder | None = None):
        self.encoder = encoder or BgeEncoder()

    def embed_tables(
        self, tables: list[TableSchema]
    ) -> tuple[np.ndarray, list[TableSchema]]:
        """
        Returns:
            embeddings: (N, D) array, one row per table, in the same order as `tables`.
            tables: the same list passed in, returned alongside for convenient zipping.
        """
        texts = [t.to_text() for t in tables]
        embeddings = self.encoder.encode(texts)
        return embeddings, tables
