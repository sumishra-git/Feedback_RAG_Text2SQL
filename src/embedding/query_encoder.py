"""
Query Encoder (Section 3.7).

Converts a natural-language question — or a Feedback-Controller-reformulated
retrieval query — into an embedding in the same vector space as the schema
embeddings, using the shared BgeEncoder.
"""
from __future__ import annotations

import numpy as np

from src.embedding.bge_encoder import BgeEncoder


class QueryEncoder:
    def __init__(self, encoder: BgeEncoder | None = None):
        self.encoder = encoder or BgeEncoder()

    def encode_question(self, question: str) -> np.ndarray:
        return self.encoder.encode_one(question)
