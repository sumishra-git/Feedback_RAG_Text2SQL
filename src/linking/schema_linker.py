"""
Schema Linker (Section 3.9).

Combines lexical (edit-distance) and semantic (embedding cosine similarity)
matching into a single LinkScore per candidate schema element:

    LinkScore(e) = alpha * SemanticScore(e) + (1 - alpha) * LexicalScore(e)

Elements with LinkScore(e) below tau are dropped from the final context.
Primary/foreign-key relationships for retained elements are preserved to
support valid join selection.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rapidfuzz import fuzz

from src.data.schema_extractor import ColumnInfo, TableSchema
from src.embedding.bge_encoder import BgeEncoder


@dataclass
class LinkedElement:
    table_name: str
    column: ColumnInfo | None  # None => the element is the table itself
    link_score: float
    semantic_score: float
    lexical_score: float


class SchemaLinker:
    def __init__(
        self,
        alpha: float = 0.7,
        tau: float = 0.5,
        encoder: BgeEncoder | None = None,
    ):
        self.alpha = alpha
        self.tau = tau
        self.encoder = encoder or BgeEncoder()

    def link(
        self, question: str, retrieved_tables: list[TableSchema]
    ) -> list[LinkedElement]:
        """
        For every table AND every column within the retrieved tables,
        compute LinkScore(e) and keep elements at or above tau.
        """
        candidates: list[tuple[str, ColumnInfo | None, str]] = []
        for table in retrieved_tables:
            candidates.append((table.table_name, None, table.table_name))
            for col in table.columns:
                candidates.append(
                    (table.table_name, col, f"{table.table_name}.{col.name}")
                )

        semantic_scores = self._semantic_scores(question, [c[2] for c in candidates])
        lexical_scores = [
            self._lexical_score(question, c[2]) for c in candidates
        ]

        linked: list[LinkedElement] = []
        for (table_name, col, _label), sem, lex in zip(
            candidates, semantic_scores, lexical_scores
        ):
            score = self.alpha * sem + (1 - self.alpha) * lex
            if score >= self.tau:
                linked.append(
                    LinkedElement(
                        table_name=table_name,
                        column=col,
                        link_score=score,
                        semantic_score=sem,
                        lexical_score=lex,
                    )
                )
        return sorted(linked, key=lambda e: e.link_score, reverse=True)

    # -- scoring helpers --------------------------------------------------------

    def _semantic_scores(self, question: str, labels: list[str]) -> list[float]:
        if not labels:
            return []
        q_vec = self.encoder.encode_one(question)
        label_vecs = self.encoder.encode(labels)
        # both are L2-normalised -> dot product == cosine similarity, in [-1, 1]
        sims = label_vecs @ q_vec
        # rescale from [-1, 1] to [0, 1] so it combines sensibly with LexicalScore
        return list(((sims + 1.0) / 2.0).astype(float))

    def _lexical_score(self, question: str, label: str) -> float:
        """Edit-distance-based similarity, normalised to [0, 1]."""
        return fuzz.token_set_ratio(question, label) / 100.0

    def build_context_prompt_block(
        self, linked_elements: list[LinkedElement], all_tables: list[TableSchema]
    ) -> str:
        """
        Groups retained linked elements back under their parent table and
        renders a compact structured text block for the SQL Generator's
        prompt (question, relevant tables, columns, data types, relationships,
        sample values), as described at the end of Section 3.9.
        """
        tables_by_name = {t.table_name: t for t in all_tables}
        kept_tables = {e.table_name for e in linked_elements}

        blocks = []
        for table_name in kept_tables:
            table = tables_by_name[table_name]
            kept_cols = {
                e.column.name
                for e in linked_elements
                if e.table_name == table_name and e.column is not None
            }
            # Always include the table block; if specific columns were linked,
            # note them, otherwise fall back to the full table (whole-table match).
            block = table.to_text()
            if kept_cols:
                block += f"\n(Linked columns: {', '.join(sorted(kept_cols))})"
            blocks.append(block)

        return "\n\n".join(blocks)
