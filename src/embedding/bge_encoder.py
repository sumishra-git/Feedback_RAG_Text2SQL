"""
Shared BAAI BGE-M3 encoder (Section 3.5 "Schema Embedding" / 3.7 "Query Encoder").

Both the Schema Embedder and the Query Encoder call into this single class,
so schema representations and question embeddings always live in the same
vector space, as required by the design in Section 3.7.
"""
from __future__ import annotations

import numpy as np

from src.config import settings


class BgeEncoder:
    """
    Thin wrapper around sentence-transformers for embedding models.

    Lazily loads the model on first use so importing this module (e.g. in
    unit tests that don't need the real model) doesn't trigger a slow model
    download.
    """

    _model = None  # class-level cache — load once, reuse everywhere

    def __init__(self, model_name: str | None = None, use_fp16: bool | None = None):
        self.model_name = model_name or settings.embedding_model_name
        self.use_fp16 = use_fp16 if use_fp16 is not None else settings.embedding_use_fp16

    def _get_model(self):
        if BgeEncoder._model is None:
            from sentence_transformers import SentenceTransformer  # deferred import

            BgeEncoder._model = SentenceTransformer(self.model_name)
        return BgeEncoder._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """
        Encode a list of texts into dense, L2-normalised vectors.
        Returns an (N, D) float32 numpy array ready for FAISS IndexFlatIP.
        """
        model = self._get_model()
        embeddings = model.encode(
            texts,
            batch_size=8,
            convert_to_numpy=True,
            normalize_embeddings=True,  # L2-normalize for cosine similarity
        )
        return embeddings.astype("float32")

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1e-12
        return vectors / norms
